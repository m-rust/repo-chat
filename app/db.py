import hashlib

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from . import config

# One repo can have several indexes ("profiles"), e.g. ast+bge-small and
# recursive+jina-code, stored side by side in the same chunks table.
#
# Different embedding models produce vectors of different sizes (384, 768, 1536...),
# so `embedding` is declared as plain `vector` with no fixed size. An HNSW index
# needs a fixed size though, so ensure_vector_index() creates one *partial*
# index per (repo, profile) that casts to that profile's size.
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS repos (
    id          SERIAL PRIMARY KEY,
    url         TEXT UNIQUE NOT NULL,
    name        TEXT NOT NULL,
    commit_sha  TEXT,
    indexed_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS files (
    id            SERIAL PRIMARY KEY,
    repo_id       INT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    path          TEXT NOT NULL,
    language      TEXT,
    content_hash  TEXT NOT NULL,          -- used later for incremental re-indexing
    UNIQUE (repo_id, path)
);

-- One row per (repo, profile): what built the index and how big/slow it was.
CREATE TABLE IF NOT EXISTS indexes (
    repo_id     INT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    profile     TEXT NOT NULL,            -- e.g. "recursive+bge-small"
    chunker     TEXT NOT NULL,
    embedder    TEXT NOT NULL,
    header      BOOLEAN NOT NULL,
    dim         INT NOT NULL,
    files       INT,
    chunks      INT,
    avg_chars   INT,
    chunk_seconds  REAL,
    embed_seconds  REAL,
    indexed_at  TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (repo_id, profile)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    repo_id     INT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    file_id     INT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    profile     TEXT NOT NULL,
    path        TEXT NOT NULL,
    symbol      TEXT,                     -- e.g. "QueueWorker.retry"
    kind        TEXT NOT NULL,            -- function | class | method | module | window
    start_line  INT NOT NULL,
    end_line    INT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector NOT NULL,          -- size depends on the profile's embedder
    -- Full-text column for keyword search (hybrid retrieval comes in a later stage).
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('simple', coalesce(symbol, '') || ' ' || path || ' ' || content)
                ) STORED,
    FOREIGN KEY (repo_id, profile) REFERENCES indexes(repo_id, profile) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_repo_profile_idx ON chunks (repo_id, profile);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=False)
    return conn


def _has_old_schema(conn) -> bool:
    """True if the chunks table is from before profiles existed."""
    row = conn.execute(
        """SELECT count(*) FILTER (WHERE column_name = 'profile'), count(*)
           FROM information_schema.columns WHERE table_name = 'chunks'"""
    ).fetchone()
    return row[1] > 0 and row[0] == 0


def init_schema(reset: bool = False) -> None:
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
        if reset:
            conn.execute("DROP TABLE IF EXISTS chunks, indexes, files, repos CASCADE")
        elif _has_old_schema(conn):
            raise RuntimeError(
                "The database still has the old single-model schema. "
                "Run `python cli.py init --reset` once (this deletes existing indexes) "
                "and ingest your repos again."
            )
        conn.execute(SCHEMA)


def vector_index_name(repo_id: int, profile: str) -> str:
    return "chunks_hnsw_" + hashlib.md5(f"{repo_id}:{profile}".encode()).hexdigest()[:12]


def ensure_vector_index(conn, repo_id: int, profile: str, dim: int) -> None:
    """HNSW index over just this repo's chunks for this profile.

    The search query must use the same `embedding::vector(dim)` expression and the
    same WHERE clause for Postgres to pick this index (see retrieve.py)."""
    conn.execute(sql.SQL(
        "CREATE INDEX IF NOT EXISTS {name} ON chunks "
        "USING hnsw ((embedding::vector({dim})) vector_cosine_ops) "
        "WHERE repo_id = {repo} AND profile = {profile}"
    ).format(name=sql.Identifier(vector_index_name(repo_id, profile)), dim=sql.Literal(dim),
             repo=sql.Literal(repo_id), profile=sql.Literal(profile)))


def connect_vector() -> psycopg.Connection:
    conn = connect()
    register_vector(conn)
    return conn
