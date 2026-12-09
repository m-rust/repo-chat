"""Index profiles: which chunker + which embedder (+ options) built an index.

A profile is written as a string so it's easy to type on the command line:

    ast+bge-small               the original setup
    recursive+jina-code         recursive splitter, code embedding model
    ast+bge-small+noheader      same as the first, without the File:/Symbol: header
    lines+st:BAAI/bge-large-en-v1.5

The same repo can be indexed under many profiles side by side; search, ask and
eval take `--profile` to say which index to use.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config
from .chunkers import get_chunker
from .embedder import get_embedder

OPTIONS = {"noheader"}


@dataclass(frozen=True)
class Profile:
    chunker: str
    embedder: str
    header: bool = True

    @property
    def name(self) -> str:
        return f"{self.chunker}+{self.embedder}" + ("" if self.header else "+noheader")

    def chunk_fn(self):
        return get_chunker(self.chunker)

    def embedder_obj(self):
        return get_embedder(self.embedder)

    def __str__(self) -> str:
        return self.name


def parse(name: str | None) -> Profile:
    name = (name or config.DEFAULT_PROFILE).strip()
    parts = name.split("+")
    if len(parts) < 2:
        raise ValueError(f"Profile {name!r} should look like <chunker>+<embedder>, e.g. ast+bge-small")
    chunker, embedder, *opts = parts
    bad = set(opts) - OPTIONS
    if bad:
        raise ValueError(f"Unknown profile option(s) {bad}. Known: {', '.join(OPTIONS)}")
    get_chunker(chunker)  # validate early, with a helpful error
    if not embedder.startswith("st:"):
        get_embedder(embedder)
    return Profile(chunker, embedder, header="noheader" not in opts)
