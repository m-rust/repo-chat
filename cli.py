"""Command-line entry point.

  python cli.py init [--reset]
  python cli.py profiles                                   # list chunkers, embedders, indexes
  python cli.py ingest https://github.com/owner/name [-p PROFILE ...]
  python cli.py search owner__name "where are failed jobs retried?" [-p PROFILE]
  python cli.py ask    owner__name "where are failed jobs retried?" [-p PROFILE]
  python cli.py chunks path/to/file.py [--chunker recursive]   # preview chunking
  python cli.py eval    eval/rq_questions.yaml [-p PROFILE ...]  # score profiles
  python cli.py compare eval/rq_questions.yaml               # score every indexed profile

A PROFILE is <chunker>+<embedder>[+noheader], e.g. recursive+bge-small.
Without -p, DEFAULT_PROFILE from .env is used (ast+bge-small).
"""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path


def _profile_arg(parser, many: bool = False) -> None:
    if many:
        parser.add_argument("-p", "--profile", action="append",
                            help="chunker+embedder; repeat to build/score several")
    else:
        parser.add_argument("-p", "--profile", help="chunker+embedder, e.g. recursive+bge-small")


def main() -> None:
    p = argparse.ArgumentParser(prog="repo-chat")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init"); s.add_argument("--reset", action="store_true")
    sub.add_parser("profiles")
    s = sub.add_parser("ingest"); s.add_argument("url"); _profile_arg(s, many=True)
    s = sub.add_parser("search"); s.add_argument("repo"); s.add_argument("question"); s.add_argument("-k", type=int); _profile_arg(s)
    s = sub.add_parser("ask"); s.add_argument("repo"); s.add_argument("question"); s.add_argument("-k", type=int); _profile_arg(s)
    s = sub.add_parser("chunks"); s.add_argument("file"); s.add_argument("--chunker", default="ast")
    s.add_argument("--embedder", default="bge-small", help="only used by the semantic chunker")
    s = sub.add_parser("eval"); s.add_argument("questions"); s.add_argument("--repo"); _profile_arg(s, many=True)
    s.add_argument("--csv", help="also write results to this CSV file")
    s.add_argument("--misses", action="store_true", help="list the questions each profile missed")
    s = sub.add_parser("compare"); s.add_argument("questions"); s.add_argument("--repo")
    s.add_argument("--csv"); s.add_argument("--misses", action="store_true")
    a = p.parse_args()

    if a.cmd == "init":
        from app.db import init_schema
        init_schema(reset=a.reset)
        print("Schema ready.")

    elif a.cmd == "profiles":
        from app import chunkers, config, embedder
        print(f"Default profile: {config.DEFAULT_PROFILE}\n\nChunkers:")
        for name, desc in chunkers.DESCRIPTIONS.items():
            print(f"  {name:<12} {desc}")
        print("\nEmbedders:")
        for name, desc in embedder.DESCRIPTIONS.items():
            print(f"  {name:<12} {desc}")
        print("\nOption: add +noheader to embed chunks without the File:/Symbol: header.")
        try:
            from app.db import connect
            with connect() as conn:
                rows = conn.execute(
                    """SELECT r.name, i.profile, i.chunks, i.avg_chars,
                              round((i.chunk_seconds + i.embed_seconds)::numeric, 1)
                       FROM indexes i JOIN repos r ON r.id = i.repo_id ORDER BY 1, 2""").fetchall()
        except Exception as e:  # DB not running / not initialised: the lists above still help
            print(f"\n(Couldn't list indexed profiles: {e})")
            return
        print("\nIndexed:" if rows else "\nNothing indexed yet.")
        for name, prof, n, avg, secs in rows:
            print(f"  {name:<20} {prof:<32} {n:>6} chunks  avg {avg} chars  {secs}s")

    elif a.cmd == "ingest":
        from app.db import init_schema
        from app.ingest import clone_or_pull, ingest_local
        init_schema()
        root, sha = clone_or_pull(a.url)
        for prof in a.profile or [None]:
            print(json.dumps(ingest_local(root, a.url, sha, prof) | {"commit": sha[:10]}, indent=2))

    elif a.cmd == "search":
        from app.retrieve import search
        for i, h in enumerate(search(a.repo, a.question, a.k, a.profile), 1):
            print(f"[{i}] {h.score:.3f}  {h.citation}  {h.kind} {h.symbol or ''}")

    elif a.cmd == "ask":
        from app.answer import ask
        res = ask(a.repo, a.question, a.k, a.profile)
        print(res["answer"], "\n\nSources:")
        for s in res["sources"]:
            print(f"  [{s['n']}] {s['citation']}  {s['kind']} {s['symbol'] or ''}")

    elif a.cmd == "chunks":
        from app.chunkers import get_chunker
        from app.embedder import get_embedder
        path = Path(a.file)
        emb = get_embedder(a.embedder) if a.chunker == "semantic" else None
        for c in get_chunker(a.chunker)(path.as_posix(), path.read_bytes(), emb):
            print(f"{c.start_line:>5}-{c.end_line:<5} {c.kind:<8} {c.symbol or ''}  ({len(c.content)} chars)")

    elif a.cmd in ("eval", "compare"):
        from app.evaluate import evaluate, format_table, indexed_profiles, load_questions
        data = load_questions(a.questions)
        repo = a.repo or data.get("repo")
        if not repo:
            raise SystemExit("Say which repo: put `repo:` in the question file or pass --repo.")
        if a.cmd == "compare":
            profs = indexed_profiles(repo)
        else:
            profs = a.profile or [None]
        results = []
        for prof in profs:
            from app.profiles import parse
            name = parse(prof).name
            print(f"Scoring {name} on {len(data['questions'])} questions...", flush=True)
            results.append(evaluate(repo, data["questions"], name))
        print("\n" + format_table(results))
        if a.misses:
            for r in results:
                if r.misses:
                    print(f"\nMissed by {r.profile} (not in top 10):")
                    for q in r.misses:
                        print(f"  - {q}")
        if a.csv:
            with open(a.csv, "w", newline="", encoding="utf-8") as f:
                rows = [asdict(r) | {"misses": len(r.misses)} for r in results]
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"\nWrote {a.csv}")


if __name__ == "__main__":
    main()
