"""All chunking strategies, and a registry to pick one by name.

Every chunker has the same signature:

    chunk(path: str, src: bytes, embedder) -> list[Chunk]

`embedder` is only used by the "semantic" chunker; the others ignore it.

Chunkers, from simplest to smartest
-----------------------------------
lines      Fixed windows of N lines with some overlap. Knows nothing about code.
chars      Fixed windows of N characters with overlap: the classic RAG default.
           Can cut a function (or a word) in half.
recursive  Try to split on the "biggest" boundary first (class/def lines,
           then blank lines, then single lines, then spaces) until every piece
           fits, then pack small neighbouring pieces back together. Popularised
           by LangChain's RecursiveCharacterTextSplitter.
semantic   Cut the file into small pieces, embed each one, and start a new chunk
           wherever two neighbouring pieces are dissimilar (a topic change).
ast        Parse the code with tree-sitter and make one chunk per function /
           class / method (app/chunker.py). The original Repo Chat strategy.

Sizes are in characters, not tokens, to keep things dependency-free. As a rule of
thumb one token is about 3-4 characters of code.
"""
from __future__ import annotations

import bisect
import re
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from .chunker import Chunk, chunk_file as ast_chunk_file, window_chunks


# ---------------------------------------------------------------- lines

def lines_chunker(path: str, src: bytes, embedder=None) -> list[Chunk]:
    lines = src.decode("utf-8", errors="replace").split("\n")
    return window_chunks(path, lines, size=config.LINES_SIZE, overlap=config.LINES_OVERLAP)


# ---------------------------------------------------------------- shared helpers

class _LineIndex:
    """Maps character offsets in a string to 1-based line numbers."""

    def __init__(self, text: str):
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line(self, offset: int) -> int:
        return bisect.bisect_right(self.starts, offset)


def _spans_to_chunks(path: str, text: str, spans: list[tuple[int, int]], kind: str) -> list[Chunk]:
    idx = _LineIndex(text)
    out = []
    for start, end in spans:
        content = text[start:end]
        if not content.strip():
            continue
        # Trim surrounding blank lines so citations point at real content.
        lead = len(content) - len(content.lstrip("\n"))
        content = content.strip("\n")
        s = start + lead
        e = s + len(content) - 1
        out.append(Chunk(path, None, kind, idx.line(s), idx.line(max(e, s)), content))
    return out


# ---------------------------------------------------------------- chars

def chars_chunker(path: str, src: bytes, embedder=None) -> list[Chunk]:
    text = src.decode("utf-8", errors="replace")
    size, overlap = config.CHARS_SIZE, config.CHARS_OVERLAP
    spans = []
    i = 0
    while i < len(text):
        spans.append((i, min(i + size, len(text))))
        if i + size >= len(text):
            break
        i += size - overlap
    return _spans_to_chunks(path, text, spans, "window")


# ---------------------------------------------------------------- recursive

# Separators are tried in order. Each regex matches at the *start* of a piece,
# so the separator stays attached to the text that follows it (e.g. "\ndef foo"
# stays with foo's body). Language-specific ones go first; this is how the
# recursive splitter gets a rough sense of code structure without a parser.
_GENERIC_SEPARATORS = [r"\n\s*\n", r"\n", r" "]
_LANG_SEPARATORS = {
    ".py": [r"\n(?=class )", r"\n(?=(?:async )?def )", r"\n(?=    (?:async )?def )", r"\n(?=\s*@)"],
    ".js": [r"\n(?=(?:export )?(?:default )?(?:async )?function )", r"\n(?=(?:export )?class )", r"\n(?=(?:export )?const )"],
    ".ts": [r"\n(?=(?:export )?(?:default )?(?:async )?function )", r"\n(?=(?:export )?(?:abstract )?class )",
            r"\n(?=(?:export )?(?:interface|type|const) )"],
    ".go": [r"\n(?=func )", r"\n(?=type )"],
    ".java": [r"\n(?=\s*(?:public|private|protected)\s)"],
    ".rs": [r"\n(?=(?:pub )?fn )", r"\n(?=(?:pub )?(?:struct|enum|trait|impl|mod) )"],
    ".rb": [r"\n(?=\s*class )", r"\n(?=\s*def )"],
    ".md": [r"\n(?=# )", r"\n(?=## )", r"\n(?=### )"],
    ".rst": [r"\n(?=\S.*\n[=\-~^]{3,}\n)"],
}
_LANG_SEPARATORS[".tsx"] = _LANG_SEPARATORS[".ts"]
_LANG_SEPARATORS[".jsx"] = _LANG_SEPARATORS[".mjs"] = _LANG_SEPARATORS[".js"]


def _separators_for(path: str) -> list[str]:
    return _LANG_SEPARATORS.get(Path(path).suffix.lower(), []) + _GENERIC_SEPARATORS


def _split_spans(text: str, start: int, end: int, seps: list[str], size: int) -> list[tuple[int, int]]:
    """Recursively split text[start:end] until every span is <= size."""
    if end - start <= size:
        return [(start, end)]
    for i, sep in enumerate(seps):
        cuts = [m.start() + start for m in re.finditer(sep, text[start:end]) if m.start() > 0]
        if not cuts:
            continue
        bounds = [start] + cuts + [end]
        out: list[tuple[int, int]] = []
        for a, b in zip(bounds, bounds[1:]):
            out.extend(_split_spans(text, a, b, seps[i + 1:], size) if b - a > size else [(a, b)])
        return out
    # No separator left (e.g. one enormous line): hard cut.
    return [(a, min(a + size, end)) for a in range(start, end, size)]


def _merge_spans(spans: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Pack neighbouring small spans together while they fit in `size`."""
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if merged and b - merged[-1][0] <= size:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def recursive_spans(path: str, text: str, size: int) -> list[tuple[int, int]]:
    return _merge_spans(_split_spans(text, 0, len(text), _separators_for(path), size), size)


def recursive_chunker(path: str, src: bytes, embedder=None) -> list[Chunk]:
    text = src.decode("utf-8", errors="replace")
    return _spans_to_chunks(path, text, recursive_spans(path, text, config.RECURSIVE_SIZE), "window")


# ---------------------------------------------------------------- semantic

def semantic_chunker(path: str, src: bytes, embedder) -> list[Chunk]:
    """1. Cut the file into small pieces (~SEMANTIC_PIECE chars, with the recursive splitter).
    2. Embed every piece.
    3. Compare each piece with the next one (cosine similarity).
    4. Start a new chunk where similarity is in the lowest SEMANTIC_BREAK_PERCENTILE
       of this file's similarities, or when the chunk would get too big.

    Slow: it embeds every file twice (pieces here, chunks later)."""
    text = src.decode("utf-8", errors="replace")
    pieces = recursive_spans(path, text, config.SEMANTIC_PIECE)
    pieces = [p for p in pieces if text[p[0]:p[1]].strip()]
    if len(pieces) <= 2:
        return _spans_to_chunks(path, text, _merge_spans(pieces, config.SEMANTIC_MAX), "window")

    vecs = np.asarray(embedder.embed_documents([text[a:b] for a, b in pieces]))
    sims = (vecs[:-1] * vecs[1:]).sum(axis=1)  # vectors are normalised, so dot = cosine
    threshold = np.percentile(sims, config.SEMANTIC_BREAK_PERCENTILE)

    spans = [pieces[0]]
    for (a, b), sim in zip(pieces[1:], sims):
        cur_a, _ = spans[-1]
        if sim < threshold or b - cur_a > config.SEMANTIC_MAX:
            spans.append((a, b))
        else:
            spans[-1] = (cur_a, b)
    return _spans_to_chunks(path, text, spans, "window")


# ---------------------------------------------------------------- ast

def ast_chunker(path: str, src: bytes, embedder=None) -> list[Chunk]:
    return ast_chunk_file(path, src)


# ---------------------------------------------------------------- registry

CHUNKERS: dict[str, Callable[..., list[Chunk]]] = {
    "ast": ast_chunker,
    "lines": lines_chunker,
    "chars": chars_chunker,
    "recursive": recursive_chunker,
    "semantic": semantic_chunker,
}

DESCRIPTIONS = {
    "ast": "one chunk per function/class/method (tree-sitter); line windows for non-code",
    "lines": f"fixed windows of {config.LINES_SIZE} lines, {config.LINES_OVERLAP} lines overlap",
    "chars": f"fixed windows of {config.CHARS_SIZE} chars, {config.CHARS_OVERLAP} chars overlap",
    "recursive": f"split on def/class, blank lines, lines, spaces until <= {config.RECURSIVE_SIZE} chars",
    "semantic": f"break where neighbouring ~{config.SEMANTIC_PIECE}-char pieces are least similar",
}


def get_chunker(name: str) -> Callable[..., list[Chunk]]:
    try:
        return CHUNKERS[name]
    except KeyError:
        raise ValueError(f"Unknown chunker {name!r}. Choose from: {', '.join(CHUNKERS)}") from None
