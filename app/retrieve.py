"""Retrieval. Stage 1 is vector-only; hybrid (vector + full-text, fused) comes next."""
from __future__ import annotations

from dataclasses import dataclass

from psycopg import sql

from . import config, profiles
from .db import connect_vector


@dataclass
class Hit:
    chunk_id: int
    path: str
    symbol: str | None
    kind: str
    start_line: int
    end_line: int
    content: str
    score: float

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


def get_repo_id(conn, repo: str) -> int:
    """Accepts a repo id, full URL, or the owner__name slug."""
    row = conn.execute(
        "SELECT id FROM repos WHERE url = %s OR name = %s OR id::text = %s",
        (repo, repo, repo),
    ).fetchone()
    if row is None:
        raise LookupError(f"Repo not indexed: {repo}")
    return row[0]


def get_index(conn, repo_id: int, profile: str) -> int:
    """Returns the embedding size of this repo's index for `profile`."""
    row = conn.execute("SELECT dim FROM indexes WHERE repo_id = %s AND profile = %s",
                       (repo_id, profile)).fetchone()
    if row is None:
        have = [r[0] for r in conn.execute(
            "SELECT profile FROM indexes WHERE repo_id = %s ORDER BY profile", (repo_id,))]
        raise LookupError(f"No {profile!r} index for this repo. "
                          f"Indexed profiles: {', '.join(have) or 'none'}")
    return row[0]


def vector_search(repo: str, query: str, k: int | None = None, profile: str | None = None) -> list[Hit]:
    k = k or config.TOP_K
    prof = profiles.parse(profile)
    with connect_vector() as conn:
        repo_id = get_repo_id(conn, repo)
        dim = get_index(conn, repo_id, prof.name)
        qvec = prof.embedder_obj().embed_query(query)
        # The cast and the WHERE clause match the partial HNSW index that
        # db.ensure_vector_index() created, so Postgres can use it. Values are
        # inlined as literals because a partial index is only chosen when the
        # planner can see they match.
        q = sql.SQL(
            """SELECT id, path, symbol, kind, start_line, end_line, content,
                      1 - (embedding::vector({dim}) <=> %s::vector({dim})) AS score
               FROM chunks
               WHERE repo_id = {repo} AND profile = {profile}
               ORDER BY embedding::vector({dim}) <=> %s::vector({dim})
               LIMIT %s"""
        ).format(dim=sql.Literal(dim), repo=sql.Literal(repo_id), profile=sql.Literal(prof.name))
        rows = conn.execute(q, (qvec, qvec, k)).fetchall()
    return [Hit(*r) for r in rows]


def search(repo: str, query: str, k: int | None = None, profile: str | None = None) -> list[Hit]:
    return vector_search(repo, query, k, profile)
