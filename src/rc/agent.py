"""The research agent.

Given a research question, the agent runs a small pipeline: search for relevant
participant quotes, then summarize them into a cited answer. It is exposed two
ways so the same behavior can be demonstrated and measured:

  LocalAgent : calls the tool functions in-process. Fast and deterministic, used
               by the demo and the eval suite.
  MCPAgent   : connects to the MCP server over stdio and calls the same tools
               through the Model Context Protocol. This is the production-shaped
               path and the one to show in the walkthrough.

Both return the same AgentAnswer, so evals do not care which path produced it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import tools
from .config import build_store, get_model


@dataclass
class AgentAnswer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


class LocalAgent:
    """In-process agent. Same pipeline the MCP path runs, no transport layer."""

    def __init__(self) -> None:
        self.store = build_store()
        self.model = get_model()

    def answer(self, question: str, k: int = 6, max_quotes: int = 3) -> AgentAnswer:
        trace: list[str] = []
        retrieved = tools.semantic_search(self.store, question, k=k)
        trace.append(f"semantic_search(k={k}) -> {len(retrieved)} hits")
        result = tools.theme_summarization(
            self.store, self.model, question, k=k, max_quotes=max_quotes
        )
        trace.append(
            f"theme_summarization -> {len(result['citations'])} quotes cited"
        )
        return AgentAnswer(
            question=question,
            answer=result["summary"],
            citations=result["citations"],
            retrieved=retrieved,
            trace=trace,
        )


class MCPAgent:
    """Agent that drives the tools through a real MCP stdio session.

    Spawns server.py as an MCP server and calls its tools over the protocol.
    Use this in the demo video to show genuine MCP tool structuring; use
    LocalAgent for fast eval runs.
    """

    def __init__(self) -> None:
        # source dir that contains the rc package, so the spawned server can be
        # launched as a module (python -m rc.server) with imports intact
        self._src = str(Path(__file__).resolve().parents[1])

    async def answer(self, question: str, k: int = 6, max_quotes: int = 3) -> AgentAnswer:
        import os

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {**os.environ, "PYTHONPATH": self._src}
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "rc.server"], env=env
        )
        trace: list[str] = []
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                trace.append("tools: " + ", ".join(t.name for t in listed.tools))

                search_res = await session.call_tool(
                    "semantic_search", {"query": question, "k": k}
                )
                retrieved = _content_json(search_res)
                trace.append(f"semantic_search(k={k}) -> {len(retrieved)} hits")

                summ_res = await session.call_tool(
                    "theme_summarization",
                    {"query": question, "k": k, "max_quotes": max_quotes},
                )
                result = _content_json(summ_res)
                trace.append(
                    f"theme_summarization -> {len(result['citations'])} quotes cited"
                )
                return AgentAnswer(
                    question=question,
                    answer=result["summary"],
                    citations=result["citations"],
                    retrieved=retrieved,
                    trace=trace,
                )


def _content_json(call_result) -> dict | list:
    """Pull the structured JSON payload out of an MCP tool result."""
    import json

    if getattr(call_result, "structuredContent", None):
        sc = call_result.structuredContent
        # FastMCP wraps list returns under a "result" key
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    for block in call_result.content:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise RuntimeError("No structured content in MCP tool result")
