"""Wiring: load the corpus, build the store, and pick backends from env.

Environment variables:
  RC_MODEL     mock | anthropic                (default: mock)
  RC_EMBEDDER  minilm | tfidf | remote         (default: minilm)

  RC_EMBEDDER values:
    minilm  real local semantic embeddings via sentence-transformers
            (all-MiniLM-L6-v2). No API key; downloads weights on first use.
    tfidf   no-dependency lexical fallback (numpy only). Use this when
            sentence-transformers is unavailable or when a strictly offline,
            zero-download run is required.
    remote  placeholder for a hosted embedding API (Voyage, OpenAI, Cohere).

The default (minilm + mock) runs offline after the first weights download.
Set RC_MODEL=anthropic to swap in real synthesis.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .embeddings import (
    Embedder,
    LocalTfidfEmbedder,
    RemoteEmbedder,
    SentenceTransformerEmbedder,
)
from .model import AnthropicModel, MockModel, Model
from .store import VectorStore, chunk_transcripts

DATA_DIR = Path(__file__).parent / "data"


def get_embedder() -> Embedder:
    choice = os.environ.get("RC_EMBEDDER", "minilm").lower()
    if choice in ("minilm", "sbert", "local"):
        return SentenceTransformerEmbedder()
    if choice in ("tfidf", "local-tfidf"):
        return LocalTfidfEmbedder()
    if choice == "remote":
        return RemoteEmbedder()
    raise ValueError(
        f"Unknown RC_EMBEDDER={choice!r}. Expected one of: minilm, tfidf, remote."
    )


def get_model() -> Model:
    choice = os.environ.get("RC_MODEL", "mock").lower()
    if choice == "anthropic":
        return AnthropicModel()
    return MockModel()


def load_transcripts() -> list[dict]:
    path = DATA_DIR / "transcripts.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m rc.generate_data"
        )
    return json.loads(path.read_text())


def load_questions() -> list[dict]:
    return json.loads((DATA_DIR / "questions.json").read_text())


@lru_cache(maxsize=1)
def build_store() -> VectorStore:
    transcripts = load_transcripts()
    chunks = chunk_transcripts(transcripts)
    return VectorStore(get_embedder()).index(chunks)
