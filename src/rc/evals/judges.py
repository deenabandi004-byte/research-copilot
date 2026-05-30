"""Answer-quality judges.

Two questions about an answer matter most for a research tool that people will
trust enough to act on:

  citation validity : do the ids the answer cites actually resolve to real
                      retrieved quotes. Catches fabricated or stale citations.
  groundedness      : is each cited claim actually supported by the quote it
                      points to. Catches an answer that cites a real quote but
                      misrepresents it.

Citation validity is exact and deterministic. Groundedness is a judgment call,
so it sits behind an interface: HeuristicJudge runs offline (lexical overlap
between the cited sentence and the quote), and LLMJudge is the production swap
(ask a model "does this quote support this claim, yes or no").
"""

from __future__ import annotations

import os
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+")
_CITE = re.compile(r"\[([A-Za-z0-9\-#]+)\]")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def cited_ids(text: str) -> list[str]:
    return _CITE.findall(text)


def citation_validity(answer: str, valid_ids: set[str]) -> dict:
    """Fraction of cited ids that resolve to a real chunk."""
    ids = cited_ids(answer)
    if not ids:
        return {"score": 0.0, "cited": 0, "valid": 0, "invalid_ids": []}
    invalid = [i for i in ids if i not in valid_ids]
    return {
        "score": (len(ids) - len(invalid)) / len(ids),
        "cited": len(ids),
        "valid": len(ids) - len(invalid),
        "invalid_ids": invalid,
    }


class GroundednessJudge(Protocol):
    def score(self, answer: str, quotes_by_id: dict[str, str]) -> dict: ...


class HeuristicJudge:
    """Offline groundedness check.

    For every sentence that carries a citation, measure token overlap between
    the sentence and the quote it cites. A sentence counts as grounded if its
    overlap with any cited quote clears the threshold. Sentences with no
    citation at all are flagged as unsupported claims.
    """

    def __init__(self, threshold: float = 0.25) -> None:
        self.threshold = threshold

    def score(self, answer: str, quotes_by_id: dict[str, str]) -> dict:
        sentences = split_sentences(answer)
        claim_sentences = 0
        grounded = 0
        unsupported: list[str] = []
        for sent in sentences:
            ids = cited_ids(sent)
            if not ids:
                # an intro/framing line with no claim is fine; a claim without a
                # citation is not. Heuristic: short framing lines are ignored.
                if len(_tokens(sent)) > 12:
                    unsupported.append(sent)
                continue
            claim_sentences += 1
            sent_tokens = _tokens(sent)
            best = 0.0
            for cid in ids:
                quote = quotes_by_id.get(cid, "")
                qt = _tokens(quote)
                if not qt:
                    continue
                overlap = len(sent_tokens & qt) / len(qt)
                best = max(best, overlap)
            if best >= self.threshold:
                grounded += 1
        score = grounded / claim_sentences if claim_sentences else 0.0
        return {
            "score": score,
            "claim_sentences": claim_sentences,
            "grounded": grounded,
            "unsupported_sentences": unsupported,
        }


class LLMJudge:
    """Production groundedness judge. Active only with ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._client = None

    def _client_or_raise(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY required for LLMJudge")
            from anthropic import Anthropic

            self._client = Anthropic()
        return self._client

    def score(self, answer: str, quotes_by_id: dict[str, str]) -> dict:
        client = self._client_or_raise()
        sentences = [s for s in split_sentences(answer) if cited_ids(s)]
        grounded = 0
        for sent in sentences:
            quotes = "\n".join(f"[{c}] {quotes_by_id.get(c, '')}" for c in cited_ids(sent))
            verdict = client.messages.create(
                model=self.model,
                max_tokens=5,
                system=(
                    "Answer only YES or NO. Does the cited quote support the claim "
                    "in the sentence?"
                ),
                messages=[{"role": "user", "content": f"Sentence: {sent}\nQuotes:\n{quotes}"}],
            )
            text = "".join(b.text for b in verdict.content if b.type == "text").strip().upper()
            grounded += 1 if text.startswith("YES") else 0
        return {
            "score": grounded / len(sentences) if sentences else 0.0,
            "claim_sentences": len(sentences),
            "grounded": grounded,
            "unsupported_sentences": [],
        }
