"""Sanity tests for the pipeline. Run: pytest -q (from repo root).

These run fully offline against the mock model and local embedder. They check
the logic the evals depend on, so a green suite means the eval numbers reflect
real behavior rather than a broken metric.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rc import generate_data  # noqa: E402
from rc.agent import LocalAgent  # noqa: E402
from rc.config import load_transcripts  # noqa: E402
from rc.evals import metrics  # noqa: E402
from rc.evals.judges import HeuristicJudge, citation_validity  # noqa: E402


def setup_module(_module):
    # ensure data exists for tests
    generate_data.main()


def test_search_surfaces_relevant_theme():
    agent = LocalAgent()
    transcripts = load_transcripts()
    # use the canonical eval question for the mobile theme
    questions = {q["theme"]: q["text"] for q in __import__("json").loads(
        (Path(__file__).resolve().parents[1] / "src/rc/data/questions.json").read_text()
    )}
    ans = agent.answer(questions["mobile"], k=6)
    relevant = metrics.relevant_transcripts_for("mobile", transcripts)
    # a mobile transcript should appear near the top, and the top of the ranking
    # should be mostly on-theme. Lexical retrieval is not asked to be perfect.
    top3 = {r["transcript_id"] for r in ans.retrieved[:3]}
    assert top3 & relevant
    assert metrics.precision_at_k(ans.retrieved, relevant, 5) >= 0.6


def test_answer_only_cites_retrieved_ids():
    agent = LocalAgent()
    ans = agent.answer("How do users feel about pricing?", k=6)
    valid = {r["chunk_id"] for r in ans.retrieved}
    cite = citation_validity(ans.answer, valid)
    assert cite["score"] == 1.0
    assert cite["invalid_ids"] == []


def test_groundedness_high_for_quote_backed_answer():
    agent = LocalAgent()
    ans = agent.answer("What do users say about support?", k=6)
    quotes_by_id = {r["chunk_id"]: r["text"] for r in ans.retrieved}
    ground = HeuristicJudge().score(ans.answer, quotes_by_id)
    assert ground["score"] >= 0.8


def test_quote_retrieval_flags_missing_ids():
    from rc.config import build_store
    from rc.tools import quote_retrieval

    store = build_store()
    res = quote_retrieval(store, ["GQ-001#1", "DOES-NOT-EXIST#9"])
    found = {r["chunk_id"]: r["found"] for r in res}
    assert found["GQ-001#1"] is True
    assert found["DOES-NOT-EXIST#9"] is False
