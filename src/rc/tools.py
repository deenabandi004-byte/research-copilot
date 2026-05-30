"""The three research tools, as pure functions over a store and a model.

These are deliberately transport-agnostic: the MCP server (server.py) wraps
them as MCP tools, and the eval suite calls them in-process. Same logic, two
front doors, so the protocol layer never hides a bug in the logic layer.

  semantic_search      : rank participant quotes by similarity to a query.
  quote_retrieval      : fetch verbatim quotes by id (the grounding step).
  theme_summarization  : retrieve then synthesize a cited summary for a theme.
"""

from __future__ import annotations

from .model import Model
from .store import VectorStore


def semantic_search(store: VectorStore, query: str, k: int = 5) -> list[dict]:
    hits = store.search(query, k=k)
    return [
        {
            "chunk_id": h.chunk_id,
            "transcript_id": h.transcript_id,
            "score": round(h.score, 4),
            "text": h.text,
        }
        for h in hits
    ]


def quote_retrieval(store: VectorStore, chunk_ids: list[str]) -> list[dict]:
    out: list[dict] = []
    for cid in chunk_ids:
        c = store.get(cid)
        if c is None:
            out.append({"chunk_id": cid, "found": False})
            continue
        out.append(
            {
                "chunk_id": c.chunk_id,
                "transcript_id": c.transcript_id,
                "speaker": c.speaker,
                "text": c.text,
                "found": True,
            }
        )
    return out


def theme_summarization(
    store: VectorStore,
    model: Model,
    query: str,
    k: int = 6,
    max_quotes: int = 3,
) -> dict:
    """Retrieve the most relevant quotes, then ask the model to summarize them.

    One quote per transcript is kept (up to max_quotes) so the summary spans
    multiple participants rather than over-weighting a single talkative one.
    """
    hits = store.search(query, k=k)
    picked: list[dict] = []
    seen_transcripts: set[str] = set()
    for h in hits:
        if h.transcript_id in seen_transcripts:
            continue
        seen_transcripts.add(h.transcript_id)
        verbatim = quote_retrieval(store, [h.chunk_id])[0]
        picked.append({"chunk_id": h.chunk_id, "text": verbatim["text"]})
        if len(picked) >= max_quotes:
            break
    summary = model.synthesize(query, picked)
    return {
        "summary": summary,
        "citations": [q["chunk_id"] for q in picked],
        "supporting_quotes": picked,
    }
