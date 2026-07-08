"""Embedding backends.

Three implementations sit behind one interface so the system can run with
genuine semantic retrieval by default, fall back to a no-dependency lexical
path when the heavier model is unavailable, and swap to a hosted embedding
API in production without touching any calling code.

  SentenceTransformerEmbedder : real local semantic embeddings via
                                sentence-transformers (default model:
                                all-MiniLM-L6-v2). No API key needed; first
                                use downloads the model weights.
  LocalTfidfEmbedder          : deterministic lexical fallback in numpy only.
                                Useful for CI, tests, and any environment
                                where the sentence-transformers stack is not
                                available.
  RemoteEmbedder              : placeholder for a hosted embedding API
                                (Voyage, OpenAI, Cohere, etc.). Wire your
                                key in and implement embed().

Swap point: config.get_embedder() chooses one based on the RC_EMBEDDER env var.
"""

from __future__ import annotations

import math
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")

# A compact English stopword list. Dropping function words keeps lexical
# similarity focused on content terms, which is the difference between "mobile
# app problems" matching mobile quotes versus matching any long sentence that
# happens to share words like "what", "are", and "the".
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "here",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "me",
    "more",
    "most",
    "my",
    "no",
    "not",
    "of",
    "on",
    "or",
    "our",
    "out",
    "she",
    "so",
    "some",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "us",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


def _tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOPWORDS:
            continue
        # light plural stemming: integrations -> integration, plans -> plan.
        # applied symmetrically to queries and documents, so exact linguistic
        # correctness matters less than consistency. Leaves words ending in
        # "ss" (access, business) untouched.
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        toks.append(t)
    return toks


class Embedder(Protocol):
    """Anything that turns text into vectors and reports its dimension."""

    def fit(self, corpus: list[str]) -> Embedder: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class LocalTfidfEmbedder:
    """A compact TF-IDF vectorizer in numpy.

    Deterministic and dependency-light (numpy only). It produces L2-normalized
    vectors so a dot product equals cosine similarity. Retrieval quality is
    lexical rather than semantic, which is plenty to exercise the pipeline and
    to make precision metrics meaningful on the demo corpus.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, corpus: list[str]) -> LocalTfidfEmbedder:
        vocab: dict[str, int] = {}
        doc_freq: dict[int, int] = {}
        for doc in corpus:
            seen = set()
            for tok in _tokenize(doc):
                idx = vocab.setdefault(tok, len(vocab))
                if idx not in seen:
                    doc_freq[idx] = doc_freq.get(idx, 0) + 1
                    seen.add(idx)
        n_docs = max(len(corpus), 1)
        idf = np.zeros(len(vocab), dtype=np.float64)
        for idx in range(len(vocab)):
            df = doc_freq.get(idx, 0)
            # smoothed idf, always positive
            idf[idx] = math.log((1 + n_docs) / (1 + df)) + 1.0
        self.vocab = vocab
        self.idf = idf
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("LocalTfidfEmbedder.embed called before fit")
        dim = len(self.vocab)
        out = np.zeros((len(texts), dim), dtype=np.float64)
        for row, text in enumerate(texts):
            counts: dict[int, int] = {}
            for tok in _tokenize(text):
                idx = self.vocab.get(tok)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1
            for idx, c in counts.items():
                out[row, idx] = c * self.idf[idx]
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    """Real local semantic embeddings via sentence-transformers.

    Uses a small bi-encoder (all-MiniLM-L6-v2, 384 dimensions) by default.
    Runs entirely on the local machine: no API key, no network after the
    first run that downloads the model weights. Returns L2-normalized
    vectors so the store's dot product still equals cosine similarity.

    fit() is a no-op: the underlying model is pretrained and corpus-agnostic.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install it with "
                "`pip install sentence-transformers`, or set RC_EMBEDDER=tfidf "
                "to use the no-dependency lexical fallback."
            ) from exc
        self._model = SentenceTransformer(self.model_name)

    def fit(self, corpus: list[str]) -> SentenceTransformerEmbedder:
        self._ensure_loaded()
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float64)


class RemoteEmbedder:
    """Placeholder for a hosted embedding API.

    Anthropic does not serve embeddings directly, so in production this would
    call Voyage, OpenAI, or Cohere. Keep the same fit/embed shape: fit is a
    no-op (the remote model is already trained) and embed batches the texts.
    """

    def __init__(self, model: str = "voyage-3") -> None:
        self.model = model

    def fit(self, corpus: list[str]) -> RemoteEmbedder:
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError(
            "Wire a real embedding client here (Voyage / OpenAI / Cohere), "
            "return an (n, dim) float array of L2-normalized vectors."
        )
