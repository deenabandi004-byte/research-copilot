"""LLM backends for synthesis.

The model's job in this system is narrow: given a research question and a set of
retrieved participant quotes, write a short grounded summary that cites the
quotes it uses by id. Keeping the surface this small makes the mock honest (it
exercises the real call shape) and makes the production swap a one-method job.

  MockModel      : deterministic, offline. Stitches the top quotes into a
                   cited summary. Lets the whole pipeline and the eval suite run
                   with no API key and no flakiness.
  AnthropicModel : real synthesis via the Anthropic API when ANTHROPIC_API_KEY
                   is set. The prompt is written to force quote-id citations.

Swap point: config.get_model() chooses one based on the RC_MODEL env var.
"""

from __future__ import annotations

import os
from typing import Protocol


class Quote(Protocol):
    chunk_id: str
    text: str


class Model(Protocol):
    def synthesize(self, question: str, quotes: list[dict]) -> str: ...


def _format_quotes(quotes: list[dict]) -> str:
    lines = []
    for q in quotes:
        lines.append(f"[{q['chunk_id']}] {q['text']}")
    return "\n".join(lines)


class MockModel:
    """Deterministic synthesis used for offline runs and tests.

    Produces a one-line intro plus one cited sentence per quote. Every sentence
    that makes a claim carries a [chunk_id] citation, which is exactly what the
    groundedness and citation evals check for.
    """

    def synthesize(self, question: str, quotes: list[dict]) -> str:
        if not quotes:
            return "No relevant participant quotes were retrieved for this question."
        intro = f"Across the interviews, several participants spoke to this question."
        body = []
        for q in quotes:
            snippet = q["text"].strip()
            body.append(f'One participant said: "{snippet}" [{q["chunk_id"]}].')
        return intro + " " + " ".join(body)


class AnthropicModel:
    """Real synthesis. Active only when ANTHROPIC_API_KEY is present."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._client = None

    def _client_or_raise(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Set RC_MODEL=mock to run offline, "
                    "or export a key to use the real model."
                )
            from anthropic import Anthropic

            self._client = Anthropic()
        return self._client

    def synthesize(self, question: str, quotes: list[dict]) -> str:
        client = self._client_or_raise()
        system = (
            "You are a UX research analyst. Answer the question using ONLY the "
            "participant quotes provided. Every claim must cite the quote id it "
            "comes from in square brackets, for example [GQ-003#2]. Do not invent "
            "quotes or ids. If the quotes do not support an answer, say so."
        )
        user = f"Question: {question}\n\nRetrieved quotes:\n{_format_quotes(quotes)}"
        resp = client.messages.create(
            model=self.model,
            max_tokens=600,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")
