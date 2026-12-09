"""Measure retrieval quality for one or more profiles.

The question file (YAML) lists questions and the file(s) that answer them:

    repo: rq__rq
    questions:
      - q: How are failed jobs retried?
        expect: [rq/job.py, rq/worker.py]     # any one of these counts as a hit

A path ending in "/" matches anything under that directory.

Metrics (higher is better)
--------------------------
hit@1, hit@5, hit@10   share of questions where an expected file appears in the
                       top 1 / 5 / 10 retrieved chunks. hit@5 is the main one:
                       ask() sends the top TOP_K chunks to the LLM, so a file
                       ranked 30th might as well not exist.
MRR@10                 mean reciprocal rank: 1 if the first correct chunk is
                       ranked 1st, 0.5 if 2nd, 0.33 if 3rd... 0 if not in the
                       top 10. Rewards putting the right answer *first*.
ms/query               average search latency (embedding the question + SQL).

This only tests retrieval, not the LLM's answer: it's cheap, deterministic and
it's where chunking and embedding choices show up.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .db import connect
from .retrieve import get_repo_id, search

K = 10


@dataclass
class Result:
    profile: str
    n: int = 0
    hit1: float = 0.0
    hit5: float = 0.0
    hit10: float = 0.0
    mrr: float = 0.0
    ms_per_query: float = 0.0
    chunks: int | None = None
    avg_chars: int | None = None
    index_seconds: float | None = None
    misses: list[str] = field(default_factory=list)   # questions with no hit in the top 10


def load_questions(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in data["questions"]:
        if isinstance(item["expect"], str):
            item["expect"] = [item["expect"]]
    return data


def _matches(path: str, expected: list[str]) -> bool:
    return any(path.startswith(e) if e.endswith("/") else path == e for e in expected)


def evaluate(repo: str, questions: list[dict], profile: str) -> Result:
    res = Result(profile=profile, n=len(questions))
    total_ms = 0.0
    for item in questions:
        t = time.perf_counter()
        hits = search(repo, item["q"], K, profile)
        total_ms += (time.perf_counter() - t) * 1000
        rank = next((i for i, h in enumerate(hits, 1) if _matches(h.path, item["expect"])), None)
        if rank is None:
            res.misses.append(item["q"])
            continue
        res.hit1 += rank <= 1
        res.hit5 += rank <= 5
        res.hit10 += 1
        res.mrr += 1 / rank
    n = max(res.n, 1)
    res.hit1, res.hit5, res.hit10, res.mrr = (res.hit1 / n, res.hit5 / n, res.hit10 / n, res.mrr / n)
    res.ms_per_query = total_ms / n

    with connect() as conn:
        repo_id = get_repo_id(conn, repo)
        row = conn.execute(
            "SELECT chunks, avg_chars, chunk_seconds + embed_seconds FROM indexes "
            "WHERE repo_id = %s AND profile = %s", (repo_id, profile)).fetchone()
    if row:
        res.chunks, res.avg_chars, res.index_seconds = row[0], row[1], row[2]
    return res


def indexed_profiles(repo: str) -> list[str]:
    with connect() as conn:
        repo_id = get_repo_id(conn, repo)
        return [r[0] for r in conn.execute(
            "SELECT profile FROM indexes WHERE repo_id = %s ORDER BY profile", (repo_id,))]


def format_table(results: list[Result]) -> str:
    results = sorted(results, key=lambda r: (r.hit5, r.mrr), reverse=True)
    head = ["profile", "hit@1", "hit@5", "hit@10", "MRR@10", "ms/query", "chunks", "avg chars", "index s"]
    rows = [[r.profile, f"{r.hit1:.2f}", f"{r.hit5:.2f}", f"{r.hit10:.2f}", f"{r.mrr:.3f}",
             f"{r.ms_per_query:.0f}", str(r.chunks or "-"), str(r.avg_chars or "-"),
             f"{r.index_seconds:.0f}" if r.index_seconds is not None else "-"] for r in results]
    widths = [max(len(x) for x in col) for col in zip(head, *rows)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths))
    return "\n".join([line(head), line(["-" * w for w in widths])] + [line(r) for r in rows])
