# Research Copilot

[![CI](https://github.com/deenabandi004-byte/research-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/deenabandi004-byte/research-copilot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**An evals-first MCP agent for questions over user-interview transcripts.**

<p align="center">
  <img src="docs/demo.svg" alt="make demo — the agent answers an onboarding question with citations to specific participant quotes" width="820">
</p>

Wiring an agent that answers questions from a corpus is easy. Knowing whether
its answers are grounded, cited correctly, and reproducible is the part most
demos skip — and it is what this repo focuses on. Three research tools exposed
over the Model Context Protocol, plus an eval harness that scores retrieval
quality, citation validity, and groundedness on every run.

## Quick example

Same question as the demo above, but run with the real Anthropic backend
(`RC_EMBEDDER=minilm RC_MODEL=anthropic`) — every claim carries the exact
quote id it came from:

> **Q:** What frustrates users about onboarding and initial setup?
>
> Users are frustrated by having to complete numerous steps before they can
> actually use the product. One participant described having to *"create an
> account, verify my email, then walk through five setup screens before I
> could do anything useful"* **[GQ-001#3]**. This is reinforced by another
> participant who recommended that *"trying the product comes before any team
> invitation step in onboarding"* **[GQ-003#5]**. For users in larger
> organizations the flow fails to account for real-world setup complexity: a
> PM at a large company noted that *"setup involved coordinating with IT for
> SSO, which the onboarding flow did not anticipate"* **[GQ-002#1]**.

The offline path (`RC_MODEL=mock`) produces the same citations
deterministically without an API key.

## Eval results

Every answer and every retrieval is scored against ground truth baked into the
corpus (a question about theme *T* is relevant to exactly the transcripts on
theme *T*). Four measures on **k=5**, **N=15 synthetic transcripts**, 5
questions:

| Backend                                                 | precision@5 | recall@5 | citation validity | groundedness |
| ------------------------------------------------------- | ----------: | -------: | ----------------: | -----------: |
| **Offline** (`tfidf` + `mock` + `heuristic` judge)      |        0.84 |    0.933 |               1.0 |          1.0 |
| **Real** (`minilm` + `claude-sonnet-4-6` + LLM judge)   |    **0.96** |    0.867 |               1.0 |        0.933 |

*Real backend uses `sentence-transformers/all-MiniLM-L6-v2` for retrieval and
`claude-sonnet-4-6` for both synthesis and judging. Numbers reproduce exactly
via `python -m rc.evals.run_evals`.*

Two things to read out of this:

1. **Semantic embeddings lift precision** (0.84 → 0.96). With four participant
   turns per transcript, lexical retrieval mixes a couple of off-theme quotes
   into the top-5; the bi-encoder puts the right transcript on essentially
   every hit. Recall dips to 0.867 because the embedder packs the top-5 with
   multiple high-scoring turns from the *same* transcript, which crowds out a
   third transcript for two themes. Raising k recovers it.
2. **The LLM judge is stricter than the heuristic** (1.0 → 0.933). The
   heuristic says *"enough token overlap counts as grounded"*; the LLM will
   flag a sentence whose framing overshoots the quote even when the citation
   itself is real. This is the failure mode a judge interface exists to catch.

## How it works

```mermaid
flowchart LR
  Q[Research question] --> SS[semantic_search]
  SS --> TS[theme_summarization]
  TS -->|one quote per participant| QR[quote_retrieval]
  QR --> Syn[model.synthesize]
  Syn --> A[Cited answer<br/>GQ-003#5, GQ-002#1, ...]
  A -.-> E[eval harness<br/>prec@k · rec@k · cite · ground]
```

Three design choices worth calling out:

- **One logic layer, two front doors.** The tools in `src/rc/tools.py` are
  pure functions. The MCP server (`src/rc/server.py`) wraps them for the
  protocol path; the eval suite calls the same functions directly. The
  protocol layer cannot hide a bug in the logic layer, because both paths run
  the same code.
- **Backends behind interfaces.** `Embedder`, `Model`, and the groundedness
  `Judge` each have an offline implementation and a production stub. Nothing
  in the calling code changes when you swap them — you set an env var.
- **Deterministic offline path.** `RC_EMBEDDER=tfidf RC_MODEL=mock
  RC_JUDGE=heuristic` runs the demo and the entire eval suite with no
  network, no API key, and no flakiness. `tests/conftest.py` pins the test
  suite to this path, so the documented fallback is self-verifying.

## Quickstart

```bash
git clone https://github.com/deenabandi004-byte/research-copilot.git
cd research-copilot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

One-liners via `make` (all default to the fully-offline path):

```bash
make demo        # ask a real question, print a cited answer
make eval        # score the pipeline; writes eval_report.json
make test        # 4 sanity tests, no network
```

Without `make`:

```bash
export PYTHONPATH=src
python -m rc.generate_data                                  # build the corpus
RC_EMBEDDER=tfidf RC_MODEL=mock python scripts/demo.py \
    "How do users feel about pricing?"                      # in-process agent
python scripts/demo.py --mcp "..."                          # via real MCP server
RC_EMBEDDER=tfidf RC_MODEL=mock RC_JUDGE=heuristic \
    python -m rc.evals.run_evals                            # scored report
```

### Backend selection

| Variable       | Values                    | Default     | Notes                                                        |
| -------------- | ------------------------- | ----------- | ------------------------------------------------------------ |
| `RC_EMBEDDER`  | `minilm` `tfidf` `remote` | `minilm`    | `minilm` downloads ~80MB on first use; `tfidf` needs nothing |
| `RC_MODEL`     | `mock` `anthropic`        | `mock`      | `anthropic` needs `ANTHROPIC_API_KEY`                        |
| `RC_JUDGE`     | `heuristic` `llm`         | `heuristic` | `llm` needs `ANTHROPIC_API_KEY`                              |

Set `ANTHROPIC_API_KEY` (or `CLAUDE_API_KEY`) in the shell or in a local
`.env` file (see `.env.example`).

## Project layout

```
src/rc/
  tools.py          the three MCP tools as pure functions
  server.py         FastMCP server exposing the tools over stdio
  agent.py          LocalAgent (in-process) + MCPAgent (over MCP)
  embeddings.py     Embedder interface + minilm / tfidf / remote stub
  store.py          chunking + in-memory cosine vector store
  model.py          Model interface + mock synthesis + Anthropic client
  config.py         env-driven backend selection and store construction
  generate_data.py  synthetic transcript + question generator
  evals/
    metrics.py      precision@k, recall@k
    judges.py       citation_validity + heuristic / LLM groundedness judge
    run_evals.py    entrypoint that prints the table and writes eval_report.json
scripts/demo.py     end-to-end CLI (in-process or over MCP)
tests/              offline sanity tests pinned to the deterministic path
```

## What's interesting

The eval layer is where most retrieval demos hand-wave. Four ideas the code
tries to make concrete:

- **A judge is an interface, not an implementation.** Groundedness is a
  judgment call, so `GroundednessJudge` is a protocol with two backends: a
  heuristic that runs offline and an LLM that runs in production. Swapping
  them is a one-env-var change, and the eval harness reports whichever one
  ran — including when they disagree.
- **Exact citation-id validation catches a real failure mode.** Fabricated
  citations (ids that look plausible but do not exist) are a common LLM
  failure; a two-line check on `[GQ-003#5]` matches against the retrieved
  set and either passes or names the offending id. No ambiguity.
- **Groundedness ≠ citation validity.** Citation validity checks the *id*.
  Groundedness checks whether the cited *quote* actually supports the
  sentence around it. The LLM judge sometimes flags a real citation as
  ungrounded — that is the point; that is the failure a plausible-but-wrong
  answer creates.
- **Full determinism offline.** `tests/conftest.py` pins the whole suite to
  `tfidf + mock + heuristic`. The eval numbers on that path are byte-for-byte
  reproducible on any machine with no key. That is the demo mode; the LLM
  path is opt-in and additive.

## Scope

This is a small, deliberate demo. **~15 synthetic transcripts** authored so
retrieval has meaningful ground truth; the metrics matter because the corpus
was designed for them to matter. It is not a production system, not a
customer-facing tool, and does not include a UI or persistence beyond
in-memory numpy.

The natural next step would be a fourth tool — `follow_up`, which proposes
the next interview question given a participant answer — and a matching eval
on whether the proposed follow-up stays grounded in what the participant
actually said. Same discipline, applied to a live conversation instead of a
static corpus.

## License

MIT — see [LICENSE](LICENSE).
