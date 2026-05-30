"""MCP server exposing the three research tools.

Run standalone (stdio transport):
    python -m rc.server

The MCPAgent spawns this module and calls these tools over the protocol. Each
tool is a thin wrapper around the pure functions in tools.py, so the protocol
layer adds no logic of its own.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from . import tools
from .config import build_store, get_model

mcp = FastMCP("research-copilot")

_store = build_store()
_model = get_model()


@mcp.tool()
def semantic_search(query: str, k: int = 5) -> list[dict]:
    """Rank participant quotes by semantic similarity to the query.

    Returns the top k quotes with their chunk_id, source transcript_id, a
    similarity score, and the quote text.
    """
    return tools.semantic_search(_store, query, k=k)


@mcp.tool()
def quote_retrieval(chunk_ids: list[str]) -> list[dict]:
    """Fetch verbatim quotes by chunk_id. Use this to ground a claim in exact
    participant wording before citing it."""
    return tools.quote_retrieval(_store, chunk_ids)


@mcp.tool()
def theme_summarization(query: str, k: int = 6, max_quotes: int = 3) -> dict:
    """Retrieve the most relevant quotes for a theme and synthesize a short,
    cited summary. Returns the summary text plus the list of cited chunk_ids."""
    return tools.theme_summarization(_store, _model, query, k=k, max_quotes=max_quotes)


if __name__ == "__main__":
    mcp.run()
