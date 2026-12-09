"""Clone a repo, chunk every indexable file, embed, and store in Postgres."""
from __future__ import annotations

import hashlib
import re
import subprocess
import time
from pathlib import Path

from . import config, profiles
from .chunker import Chunk, detect_language, is_indexable
from .db import connect_vector, ensure_vector_index


def repo_name(url: str) -> str:
    """https://github.com/owner/name(.git) -> owner__name"""
    m = re.search(r"github\.com[/:]([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if not m:
        raise ValueError(f"Not a GitHub repo URL: {url}")
    return f"{m.group(1)}__{m.group(2)}"


def clone_or_pull(url: str) -> tuple[Path, str]:
    dest = config.REPOS_DIR / repo_name(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").exists():
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-q", url, str(dest)], check=True)
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                         check=True, capture_output=True, text=True).stdout.strip()
    return dest, sha


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in config.SKIP_DIRS for part in rel.parts):
            continue
        if p.name in config.SKIP_FILES or p.name.endswith((".min.js", ".min.css", ".map")):
            continue
        if not is_indexable(p) or p.stat().st_size > config.MAX_FILE_BYTES:
            continue
        yield p, rel.as_posix()


def _read_files(root: Path) -> list[tuple[str, str | None, str, bytes]]:
    out = []
    for p, rel in iter_files(root):
        src = p.read_bytes()
        if b"\x00" in src[:1024]:  # binary
            continue
        out.append((rel, detect_language(p), hashlib.sha256(src).hexdigest(), src))
    return out


def _upsert_repo_and_files(cur, url: str, root: Path, sha: str | None, files) -> tuple[int, dict[str, int]]:
    """Files are shared by every profile of a repo, so we update them in place
    instead of deleting the repo (which would wipe the other profiles)."""
    name = repo_name(url) if "github.com" in url else root.name
    cur.execute(
        """INSERT INTO repos (url, name, commit_sha) VALUES (%s, %s, %s)
           ON CONFLICT (url) DO UPDATE SET commit_sha = EXCLUDED.commit_sha, indexed_at = now()
           RETURNING id""",
        (url, name, sha),
    )
    repo_id = cur.fetchone()[0]
    paths = [f[0] for f in files]
    # Files that disappeared from the repo: their chunks go too (ON DELETE CASCADE).
    cur.execute("DELETE FROM files WHERE repo_id = %s AND NOT (path = ANY(%s))", (repo_id, paths))
    file_ids = {}
    for rel, lang, h, _src in files:
        cur.execute(
            """INSERT INTO files (repo_id, path, language, content_hash) VALUES (%s,%s,%s,%s)
               ON CONFLICT (repo_id, path) DO UPDATE
                   SET language = EXCLUDED.language, content_hash = EXCLUDED.content_hash
               RETURNING id""",
            (repo_id, rel, lang, h),
        )
        file_ids[rel] = cur.fetchone()[0]
    return repo_id, file_ids


def ingest_local(root: Path, url: str, sha: str | None = None, profile: str | None = None) -> dict:
    """Index a directory that's already on disk under one profile.
    Re-indexing replaces that profile's old data and leaves other profiles alone."""
    prof = profiles.parse(profile)
    chunk_fn, emb = prof.chunk_fn(), prof.embedder_obj()

    files = _read_files(root)
    t0 = time.time()
    chunked: list[tuple[str, list[Chunk]]] = [(rel, chunk_fn(rel, src, emb)) for rel, _l, _h, src in files]
    chunk_seconds = time.time() - t0

    all_chunks = [c for _, chunks in chunked for c in chunks]
    if not all_chunks:
        raise RuntimeError("No indexable files found.")
    t1 = time.time()
    vectors = emb.embed_documents([c.embed_text(header=prof.header) for c in all_chunks])
    embed_seconds = time.time() - t1
    dim = emb.dimension()

    with connect_vector() as conn, conn.cursor() as cur:
        repo_id, file_ids = _upsert_repo_and_files(cur, url, root, sha, files)
        cur.execute("DELETE FROM indexes WHERE repo_id = %s AND profile = %s",
                    (repo_id, prof.name))  # cascades to this profile's chunks
        avg_chars = round(sum(len(c.content) for c in all_chunks) / len(all_chunks))
        cur.execute(
            """INSERT INTO indexes (repo_id, profile, chunker, embedder, header, dim, files,
                                    chunks, avg_chars, chunk_seconds, embed_seconds)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (repo_id, prof.name, prof.chunker, prof.embedder, prof.header, dim, len(files),
             len(all_chunks), avg_chars, chunk_seconds, embed_seconds),
        )
        rows, vi = [], 0
        for rel, chunks in chunked:
            for c in chunks:
                rows.append((repo_id, file_ids[rel], prof.name, c.path, c.symbol, c.kind,
                             c.start_line, c.end_line, c.content, vectors[vi]))
                vi += 1
        cur.executemany(
            """INSERT INTO chunks (repo_id, file_id, profile, path, symbol, kind, start_line,
                                   end_line, content, embedding)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            rows,
        )
        ensure_vector_index(conn, repo_id, prof.name, dim)
        conn.commit()

    return {"repo_id": repo_id, "profile": prof.name, "files": len(files), "chunks": len(all_chunks),
            "avg_chars": avg_chars, "chunk_seconds": round(chunk_seconds, 1),
            "embed_seconds": round(embed_seconds, 1), "seconds": round(time.time() - t0, 1)}


def ingest_repo(url: str, profile: str | None = None) -> dict:
    root, sha = clone_or_pull(url)
    return ingest_local(root, url, sha, profile) | {"commit": sha[:10]}
