"""Run the eval suite and produce a scored report.

For each question in the suite it runs the agent, then scores:
  - retrieval precision@k and recall@k against the theme ground truth
  - citation validity of the answer
  - groundedness of the answer's cited claims

Prints a per-question table and a summary, and writes eval_report.json.

Run:  python -m rc.evals.run_evals
Env:  RC_MODEL / RC_EMBEDDER select backends (default mock/local, fully offline).
      RC_JUDGE=llm uses the LLM groundedness judge (needs ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..agent import LocalAgent
from ..config import load_questions, load_transcripts
from . import metrics
from .judges import HeuristicJudge, LLMJudge, citation_validity

K = 5


def _judge():
    if os.environ.get("RC_JUDGE", "heuristic").lower() == "llm":
        return LLMJudge()
    return HeuristicJudge()


def run() -> dict:
    transcripts = load_transcripts()
    questions = load_questions()
    agent = LocalAgent()
    judge = _judge()

    rows = []
    for q in questions:
        ans = agent.answer(q["text"], k=6, max_quotes=3)
        relevant = metrics.relevant_transcripts_for(q["theme"], transcripts)
        prec = metrics.precision_at_k(ans.retrieved, relevant, K)
        rec = metrics.recall_at_k(ans.retrieved, relevant, K)

        valid_ids = {r["chunk_id"] for r in ans.retrieved}
        quotes_by_id = {r["chunk_id"]: r["text"] for r in ans.retrieved}
        cite = citation_validity(ans.answer, valid_ids)
        ground = judge.score(ans.answer, quotes_by_id)

        rows.append(
            {
                "id": q["id"],
                "theme": q["theme"],
                "precision_at_k": round(prec, 3),
                "recall_at_k": round(rec, 3),
                "citation_validity": round(cite["score"], 3),
                "groundedness": round(ground["score"], 3),
            }
        )

    def avg(key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 3)

    summary = {
        "k": K,
        "n_questions": len(rows),
        "precision_at_k": avg("precision_at_k"),
        "recall_at_k": avg("recall_at_k"),
        "citation_validity": avg("citation_validity"),
        "groundedness": avg("groundedness"),
    }
    report = {"summary": summary, "per_question": rows}

    out = Path("eval_report.json")
    out.write_text(json.dumps(report, indent=2))
    _print_report(report)
    print(f"\nWrote {out.resolve()}")
    return report


def _print_report(report: dict) -> None:
    rows = report["per_question"]
    print(f"\nResearch Copilot eval report (k={report['summary']['k']})")
    header = f"{'Q':<4}{'theme':<14}{'prec@k':>8}{'rec@k':>8}{'cite':>8}{'ground':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['id']:<4}{r['theme']:<14}{r['precision_at_k']:>8}"
            f"{r['recall_at_k']:>8}{r['citation_validity']:>8}{r['groundedness']:>8}"
        )
    s = report["summary"]
    print("-" * len(header))
    print(
        f"{'AVG':<4}{'':<14}{s['precision_at_k']:>8}{s['recall_at_k']:>8}"
        f"{s['citation_validity']:>8}{s['groundedness']:>8}"
    )


if __name__ == "__main__":
    run()
