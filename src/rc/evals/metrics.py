"""Retrieval metrics.

Ground truth comes from the corpus: a question about theme T is "relevant" to
exactly the transcripts whose primary_theme is T. Against that we score two
things that matter for a research copilot:

  precision_at_k : of the top k retrieved quotes, what fraction come from a
                   relevant transcript. Measures how clean the top of the
                   ranking is, which is what a summary will actually read.
  recall_at_k    : of the relevant transcripts, what fraction appear at least
                   once in the top k. Measures coverage across participants.
"""

from __future__ import annotations


def precision_at_k(retrieved: list[dict], relevant_transcripts: set[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if r["transcript_id"] in relevant_transcripts)
    return hits / len(top)


def recall_at_k(retrieved: list[dict], relevant_transcripts: set[str], k: int) -> float:
    if not relevant_transcripts:
        return 0.0
    seen = {r["transcript_id"] for r in retrieved[:k]}
    found = len(seen & relevant_transcripts)
    return found / len(relevant_transcripts)


def relevant_transcripts_for(theme: str, transcripts: list[dict]) -> set[str]:
    return {t["id"] for t in transcripts if t["primary_theme"] == theme}
