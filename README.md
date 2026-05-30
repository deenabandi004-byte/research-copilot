# Research Copilot

A small agent that answers questions over user-interview transcripts by calling
MCP tools, with an eval harness that measures whether the answers are any good.

Built as a demo for the kind of work described in the role: semantic search over
interviews, MCP tool structuring, and evals across MCP tools and agents. The
emphasis is deliberately on the eval layer, because wiring an agent is easy and
measuring whether it is grounded and trustworthy is the part most demos skip.

> Note on this README: the "Where this comes from" section references my own
> production work. Edit those specifics to match how you want to describe it.

## What it does

Ask a research question ("what frustrates users about onboarding?") and the
agent:

1. runs `semantic_search` to rank participant quotes by relevance,
2. runs `theme_summarization`, which retrieves the top quotes (one per
   participant), grounds them with `quote_retrieval`, and synthesizes a short
   summary,
3. returns an answer where every claim cites the exact quote id it came from,
   for example `[GQ-006#1]`.

The three tools are exposed over the Model Context Protocol, so the agent talks
to them the same way any MCP client (Claude, an IDE, another agent) would.

## The eval harness (the interesting part)

Every answer and every retrieval is scored against ground truth baked into the
corpus (a question about a theme is relevant to exactly the transcripts on that
theme). Four measures:

- **precision@k** of retrieval: fraction of top-k quotes from a relevant transcript
- **recall@k** of retrieval: fraction of relevant transcripts surfaced in top-k
- **citation validity**: fraction of cited ids that resolve to real quotes (catches fabricated citations)
- **groundedness**: fraction of cited claims actually supported by their quote (catches real citations used to back a claim they do not support)

Citation validity is exact. Groundedness sits behind a judge interface: a
heuristic (lexical overlap) for offline runs, and an LLM judge for production.

Sample runs on the bundled corpus (15 transcripts, 8 turns each;
`python -m rc.evals.run_evals`), k=5:

Offline backend (`RC_EMBEDDER=tfidf RC_MODEL=mock RC_JUDGE=heuristic`):

```
Q   theme           prec@k   rec@k    cite  ground
--------------------------------------------------
Q1  onboarding         1.0     1.0     1.0     1.0
Q2  pricing            0.8     1.0     1.0     1.0
Q3  mobile             0.8     1.0     1.0     1.0
Q4  integrations       0.8     1.0     1.0     1.0
Q5  support            0.8   0.667     1.0     1.0
--------------------------------------------------
AVG                   0.84   0.933     1.0     1.0
```

Real stack (`RC_EMBEDDER=minilm RC_MODEL=anthropic RC_JUDGE=llm`,
sentence-transformers all-MiniLM-L6-v2 + claude-sonnet-4-6 for both
synthesis and judging):

```
Q   theme           prec@k   rec@k    cite  ground
--------------------------------------------------
Q1  onboarding         1.0     1.0     1.0     1.0
Q2  pricing            1.0     1.0     1.0     1.0
Q3  mobile             1.0     1.0     1.0     1.0
Q4  integrations       1.0   0.667     1.0     1.0
Q5  support            0.8   0.667     1.0   0.667
--------------------------------------------------
AVG                   0.96   0.867     1.0   0.933
```

Two things to read out of this:

1. Semantic embeddings lift retrieval precision (0.84 -> 0.96). With four
   participant turns per transcript the lexical backend mixes a couple of
   off-theme quotes into the top-5; the bi-encoder picks the right transcript
   on essentially every hit. Recall sits at 0.867 because the embedder packs
   the top-5 with multiple high-scoring turns from the same transcript, which
   crowds out a third transcript for two themes; raising k recovers most of
   it (recall at k=10 is 0.933).
2. The LLM judge is stricter than the heuristic (1.0 -> 0.933). The heuristic
   says "enough token overlap counts as grounded"; the LLM is willing to flag
   a sentence whose framing wording overshoots the quote even when the
   citation itself is real. This is the failure mode the judge interface
   exists to catch.

The offline numbers are included so the demo runs for anyone with no API key.

## Design choices worth calling out

- **One logic layer, two front doors.** The tools are pure functions; the MCP
  server and the eval suite both call the same functions, so the protocol layer
  can never hide a bug in the logic.
- **Backends behind interfaces.** Embedder, Model, and the groundedness judge
  each have an offline implementation and a production stub. Nothing in the
  calling code changes when you swap them.
- **Deterministic offline path.** Mock model plus the local TF-IDF embedder
  (`RC_MODEL=mock RC_EMBEDDER=tfidf`) means the demo and the entire eval suite
  can run with no network and no flakiness. The test suite pins this path via
  `tests/conftest.py`, so the documented fallback is self-verifying.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

python -m rc.generate_data                  # build the synthetic corpus
python scripts/demo.py "How do users feel about pricing?"   # in-process
python scripts/demo.py --mcp "..."          # through the real MCP server
python -m rc.evals.run_evals                # scored report -> eval_report.json
pytest -q                                   # sanity tests
```

### Backend selection

```bash
# Embedder (default: minilm)
export RC_EMBEDDER=minilm   # local sentence-transformers all-MiniLM-L6-v2
export RC_EMBEDDER=tfidf    # no-dependency lexical fallback
export RC_EMBEDDER=remote   # implement RemoteEmbedder (Voyage / OpenAI / Cohere)

# Model (default: mock)
export RC_MODEL=mock        # deterministic offline stitcher
export RC_MODEL=anthropic   # real synthesis (needs ANTHROPIC_API_KEY)

# Groundedness judge (default: heuristic)
export RC_JUDGE=heuristic   # lexical overlap, offline
export RC_JUDGE=llm         # LLM judge (needs ANTHROPIC_API_KEY)

export ANTHROPIC_API_KEY=sk-ant-...
```

The default `RC_EMBEDDER=minilm` downloads a ~80MB model the first time it
runs and then stays fully local. Use `RC_EMBEDDER=tfidf` for a strictly
zero-download path (this is what `pytest -q` pins to).

## Layout

```
src/rc/
  embeddings.py     Embedder interface + sentence-transformers + TF-IDF + remote stub
  store.py          chunking + in-memory cosine vector store
  model.py          Model interface + mock + Anthropic synthesis
  tools.py          the three tools as pure functions
  server.py         FastMCP server exposing the tools
  agent.py          LocalAgent (in-process) + MCPAgent (over stdio)
  generate_data.py  synthetic interview corpus + eval questions
  evals/            metrics, judges, and the eval runner
scripts/demo.py     end-to-end CLI
tests/              offline sanity tests
```

## What I would build next

The natural extension toward the team's realtime moderator work: add a
`follow_up` tool that, given a participant answer, proposes the next interview
question, then evaluate the moderator on whether its follow-ups stay grounded in
what the participant actually said. Same grounding discipline as here, applied
to a live conversation instead of a static corpus.

## Where this comes from

I do this in production. I built and run an in-product AI copilot and an MCP
server on a platform with real paying users, including the tool-calling, the
plan-then-approve agent flow, the cheap-first routing, and the per-turn
evaluation. This demo is a scoped-down version of that same work, pointed at the
customer-research domain. (Edit this paragraph to taste.)
