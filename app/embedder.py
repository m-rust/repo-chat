"""Embedding models, and a registry to pick one by name.

Each embedder turns text into a vector of `dim` numbers, normalised to length 1
so that cosine similarity is just a dot product. Two methods matter:

    embed_documents(texts)  for chunks, at index time
    embed_query(text)       for the user's question, at search time

They're separate because many retrieval models are trained *asymmetrically*:
the question gets a different prefix ("instruction") than the documents.
Forgetting that prefix quietly costs a few points of recall.

Built-in names (use them in a profile, e.g. `ast+jina-code`):

    bge-small   BAAI/bge-small-en-v1.5        384-d  local  (the original default)
    bge-base    BAAI/bge-base-en-v1.5         768-d  local  (same family, ~3x bigger)
    minilm      all-MiniLM-L6-v2              384-d  local  (tiny, older; a weak baseline)
    jina-code   jinaai/jina-code-embeddings-0.5b  896-d  local  (trained for code search)
    openai-small  text-embedding-3-small     1536-d  API, needs OPENAI_API_KEY
    voyage-code   voyage-code-3              1024-d  API, needs VOYAGE_API_KEY

Any other sentence-transformers model works too: `st:<huggingface id>`,
e.g. `recursive+st:BAAI/bge-large-en-v1.5`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------- local models

@dataclass
class SentenceTransformerEmbedder:
    name: str
    model_id: str
    dim: int | None = None            # None = ask the model
    query_prefix: str = ""
    doc_prefix: str = ""
    query_prompt_name: str | None = None   # some models ship named prompts instead of prefixes
    doc_prompt_name: str | None = None
    model_kwargs: dict = field(default_factory=dict)
    tokenizer_kwargs: dict = field(default_factory=dict)
    batch_size: int = 32
    kind: str = "local"

    @property
    def model(self):
        return _load_st(self.model_id, tuple(sorted(self.model_kwargs.items())),
                        tuple(sorted(self.tokenizer_kwargs.items())))

    def dimension(self) -> int:
        if self.dim is None:
            self.dim = self.model.get_sentence_embedding_dimension()
        return self.dim

    def _encode(self, texts: list[str], prefix: str, prompt_name: str | None) -> np.ndarray:
        kwargs = {"prompt_name": prompt_name} if prompt_name else {}
        return self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200, **kwargs)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.doc_prefix, self.doc_prompt_name)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], self.query_prefix, self.query_prompt_name)[0]


@lru_cache(maxsize=2)
def _load_st(model_id: str, model_kwargs: tuple, tokenizer_kwargs: tuple):
    from sentence_transformers import SentenceTransformer
    mk = dict(model_kwargs)
    if "torch_dtype" in mk and isinstance(mk["torch_dtype"], str):
        import torch
        mk["torch_dtype"] = getattr(torch, mk["torch_dtype"])
    return SentenceTransformer(model_id, model_kwargs=mk or None,
                               tokenizer_kwargs=dict(tokenizer_kwargs) or None)


# ---------------------------------------------------------------- API models

def _batched(texts: list[str], n: int):
    for i in range(0, len(texts), n):
        yield texts[i:i + n]


@dataclass
class OpenAIEmbedder:
    """Any OpenAI-compatible /embeddings endpoint (OpenAI itself, or e.g. Ollama
    via EMBED_OPENAI_BASE_URL). The text-embedding-3 models are symmetric: no prefixes."""
    name: str
    model_id: str
    dim: int
    batch_size: int = 128
    kind: str = "api"

    def _client(self):
        from openai import OpenAI
        key = os.getenv("EMBED_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(f"{self.name} needs OPENAI_API_KEY (or EMBED_OPENAI_API_KEY) in .env")
        return OpenAI(api_key=key, base_url=os.getenv("EMBED_OPENAI_BASE_URL") or None)

    def dimension(self) -> int:
        return self.dim

    def _embed(self, texts: list[str]) -> np.ndarray:
        client, out = self._client(), []
        for batch in _batched(texts, self.batch_size):
            resp = client.embeddings.create(model=self.model_id, input=batch, dimensions=self.dim)
            out.extend(d.embedding for d in resp.data)
        return _normalise(np.array(out))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


@dataclass
class VoyageEmbedder:
    """Voyage AI's REST API. Asymmetric: input_type tells it query vs document."""
    name: str
    model_id: str
    dim: int
    batch_size: int = 64
    kind: str = "api"

    def dimension(self) -> int:
        return self.dim

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        import httpx
        key = os.getenv("VOYAGE_API_KEY")
        if not key:
            raise RuntimeError(f"{self.name} needs VOYAGE_API_KEY in .env")
        out = []
        with httpx.Client(timeout=120) as http:
            for batch in _batched(texts, self.batch_size):
                r = http.post("https://api.voyageai.com/v1/embeddings",
                              headers={"Authorization": f"Bearer {key}"},
                              json={"input": batch, "model": self.model_id,
                                    "input_type": input_type, "output_dimension": self.dim})
                r.raise_for_status()
                out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return _normalise(np.array(out))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "query")[0]


# ---------------------------------------------------------------- registry

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

EMBEDDERS = {
    "bge-small": lambda: SentenceTransformerEmbedder(
        "bge-small", "BAAI/bge-small-en-v1.5", 384, query_prefix=BGE_QUERY_PREFIX),
    "bge-base": lambda: SentenceTransformerEmbedder(
        "bge-base", "BAAI/bge-base-en-v1.5", 768, query_prefix=BGE_QUERY_PREFIX),
    "minilm": lambda: SentenceTransformerEmbedder(
        "minilm", "sentence-transformers/all-MiniLM-L6-v2", 384),
    "jina-code": lambda: SentenceTransformerEmbedder(
        "jina-code", "jinaai/jina-code-embeddings-0.5b", 896,
        query_prompt_name="nl2code_query", doc_prompt_name="nl2code_document",
        tokenizer_kwargs={"padding_side": "left"}, batch_size=8),
    "openai-small": lambda: OpenAIEmbedder("openai-small", "text-embedding-3-small", 1536),
    "voyage-code": lambda: VoyageEmbedder("voyage-code", "voyage-code-3", 1024),
}

DESCRIPTIONS = {
    "bge-small": "BAAI/bge-small-en-v1.5, 384-d, local, ~130 MB",
    "bge-base": "BAAI/bge-base-en-v1.5, 768-d, local, ~440 MB",
    "minilm": "all-MiniLM-L6-v2, 384-d, local, ~90 MB, weak baseline",
    "jina-code": "jinaai/jina-code-embeddings-0.5b, 896-d, local, ~1 GB, trained on code; slow on CPU",
    "openai-small": "text-embedding-3-small, 1536-d, API (OPENAI_API_KEY)",
    "voyage-code": "voyage-code-3, 1024-d, API (VOYAGE_API_KEY), code-specialised",
    "st:<hf id>": "any sentence-transformers model from Hugging Face",
}


@lru_cache(maxsize=None)
def get_embedder(name: str):
    if name.startswith("st:"):
        return SentenceTransformerEmbedder(name, name[3:])
    try:
        return EMBEDDERS[name]()
    except KeyError:
        raise ValueError(f"Unknown embedder {name!r}. Choose from: "
                         f"{', '.join(EMBEDDERS)}, or st:<huggingface id>") from None
