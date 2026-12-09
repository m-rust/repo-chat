# Repo Chat

Ask questions about any GitHub repository and get answers with `file:line` citations.

**Stage 1 (this version):** clone → chunk code by function/class with tree-sitter → embed locally → store in Postgres + pgvector → vector top-k → LLM answer with citations.

## Run it (Windows PowerShell)

```powershell
docker compose up -d
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
python cli.py init
python cli.py ingest https://github.com/rq/rq
python cli.py search rq__rq "how are failed jobs retried?"
python cli.py ask rq__rq "how are failed jobs retried?"
```

Upgrading from the single-model version? Run `python cli.py init --reset` once; the schema changed.

The first run downloads the embedding model (~130 MB) and the tree-sitter grammars.

API: `uvicorn app.api:app --reload`, then open http://localhost:8000/docs
- `POST /repos` `{"url": "..."}`: index a repo
- `POST /search` `{"repo": "...", "question": "..."}`: retrieval only (no LLM)
- `POST /ask` `{"repo": "...", "question": "..."}`: answer + sources

Debug chunking for a single file: `python cli.py chunks path\to\file.py --chunker recursive`

## Comparing chunkers and embedders

An index is built with a **profile**: `<chunker>+<embedder>`, e.g. `ast+bge-small` (the default)
or `recursive+jina-code`. One repo can have many profiles side by side, so you can compare them
on the same questions. `python cli.py profiles` lists everything.

| Chunker | What it does |
|---|---|
| `ast` | One chunk per function/class/method via tree-sitter (the original) |
| `lines` | Fixed 60-line windows, 10 lines overlap |
| `chars` | Fixed 1500-char windows, 200 chars overlap; ignores structure |
| `recursive` | Split on `def`/`class`/headings, then blank lines, lines, spaces, until pieces fit; then pack neighbours |
| `semantic` | Embed ~300-char pieces, start a new chunk where neighbours are least similar. Slow |

| Embedder | Model | Dim | Where |
|---|---|---|---|
| `bge-small` | BAAI/bge-small-en-v1.5 | 384 | local |
| `bge-base` | BAAI/bge-base-en-v1.5 | 768 | local |
| `minilm` | all-MiniLM-L6-v2 | 384 | local |
| `jina-code` | jinaai/jina-code-embeddings-0.5b | 896 | local, trained on code, slow on CPU |
| `openai-small` | text-embedding-3-small | 1536 | API (`OPENAI_API_KEY`) |
| `voyage-code` | voyage-code-3 | 1024 | API (`VOYAGE_API_KEY`) |
| `st:<id>` | any sentence-transformers model | auto | local |

Add `+noheader` (e.g. `ast+bge-small+noheader`) to embed chunks without the `File:`/`Symbol:` header.

```powershell
# build several indexes of the same repo (it's cloned once)
python cli.py ingest https://github.com/rq/rq -p ast+bge-small -p recursive+bge-small -p lines+bge-small -p ast+jina-code
python cli.py search rq__rq "how are failed jobs retried?" -p recursive+bge-small

# score them on the question set: hit@1/5/10, MRR, chunk count, index time
python cli.py compare eval\rq_questions.yaml --misses --csv results.csv
python cli.py eval eval\rq_questions.yaml -p ast+jina-code     # just one
```

Change one thing at a time: compare chunkers with the same embedder, then embedders with the
best chunker. `eval/rq_questions.yaml` has 32 questions with the file(s) that answer them; add
your own the same way. The API endpoints take an optional `"profile"` too.

## Layout

```
app/
  chunker.py   "ast" chunker: definitions → chunks, comments attached, line-window fallback
  chunkers.py  lines / chars / recursive / semantic chunkers + registry
  embedder.py  embedders (local sentence-transformers, OpenAI, Voyage) + registry
  profiles.py  "<chunker>+<embedder>" profile names
  ingest.py    clone, file filtering, hashing, chunk, embed, insert (per profile)
  db.py        schema: repos → files, indexes (one per profile) → chunks
  retrieve.py  vector search (cosine, per-profile HNSW index)
  evaluate.py  hit@k / MRR over a question file
eval/
  rq_questions.yaml   test questions for rq/rq
  answer.py    prompt with <source n=...> snippets, OpenAI-compatible LLM call
  api.py       FastAPI
cli.py
```

## Design decisions so far

| Decision | Why |
|---|---|
| Chunk by function/class, not fixed size | A chunk is a complete unit of meaning and can be cited precisely |
| Comments above a definition stay with it | Docstrings/JSDoc describe the code in plain language, which is what queries look like |
| Embed `File + Symbol` header + code | Code bodies often don't mention their own file or function name |
| Big classes split into methods, giant functions into line windows | Keeps chunks under ~4000 chars without cutting mid-function where avoidable |
| Postgres + pgvector, not a separate vector DB | One store for vectors, full-text and metadata; filters and joins in SQL |
| `tsv` column and `content_hash` already in the schema | Ready for hybrid search and incremental re-indexing |
| Profiles stored side by side; `vector` column without a fixed size + one partial HNSW index per repo/profile | Models output different sizes (384, 768, 1536...) and we want to compare them without wiping anything |
| Local embeddings by default, any OpenAI-compatible LLM | No embedding API cost; swap between OpenAI, Gemini and Ollama by editing `.env` |

## Next stages

1. ~~**Evaluation set**~~ done: `eval/rq_questions.yaml` + `cli.py compare`
2. **Hybrid retrieval:** full-text + vector, merged with reciprocal rank fusion
3. **Incremental re-indexing:** skip unchanged files using `content_hash`
4. **Background ingestion:** Redis queue, so `POST /repos` returns immediately
