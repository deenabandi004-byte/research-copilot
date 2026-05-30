"""Chunking and an in-memory vector store.

A transcript is split into turns; each participant turn becomes one chunk (a
quotable unit). The store embeds every chunk once and answers similarity
queries with a cosine ranking. For a demo corpus an in-memory numpy matrix is
the right call: no external vector database to stand up, and the math is easy
to inspect. The Embedder is injected so the store does not care whether vectors
come from the local TF-IDF backend or a remote API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder


@dataclass
class Chunk:
    chunk_id: str        # e.g. "GQ-003#2"
    transcript_id: str   # e.g. "GQ-003"
    turn_index: int
    speaker: str         # "participant" or "interviewer"
    text: str
    persona: str
    primary_theme: str


@dataclass
class SearchHit:
    chunk_id: str
    transcript_id: str
    score: float
    speaker: str
    text: str


def chunk_transcripts(transcripts: list[dict]) -> list[Chunk]:
    """Turn raw transcript dicts into participant-turn chunks.

    Only participant turns are indexed as quotable chunks; interviewer prompts
    are skipped so search returns things a customer actually said.
    """
    chunks: list[Chunk] = []
    for t in transcripts:
        for i, turn in enumerate(t["turns"]):
            if turn["speaker"] != "participant":
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{t['id']}#{i}",
                    transcript_id=t["id"],
                    turn_index=i,
                    speaker=turn["speaker"],
                    text=turn["text"],
                    persona=t.get("persona", "unknown"),
                    primary_theme=t.get("primary_theme", "unknown"),
                )
            )
    return chunks


class VectorStore:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._by_id: dict[str, Chunk] = {}

    def index(self, chunks: list[Chunk]) -> "VectorStore":
        self.chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}
        self.embedder.fit([c.text for c in chunks])
        self._matrix = self.embedder.embed([c.text for c in chunks])
        return self

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if self._matrix is None:
            raise RuntimeError("VectorStore.search called before index")
        q = self.embedder.embed([query])[0]
        # vectors are L2-normalized, so dot product is cosine similarity
        scores = self._matrix @ q
        order = np.argsort(-scores)[:k]
        hits: list[SearchHit] = []
        for idx in order:
            c = self.chunks[int(idx)]
            hits.append(
                SearchHit(
                    chunk_id=c.chunk_id,
                    transcript_id=c.transcript_id,
                    score=float(scores[int(idx)]),
                    speaker=c.speaker,
                    text=c.text,
                )
            )
        return hits
