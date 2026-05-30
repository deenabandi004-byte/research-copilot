"""End-to-end demo: ask a research question, print the cited answer.

Usage:
    python scripts/demo.py "What problems are users hitting on mobile?"
    python scripts/demo.py --mcp "How do users feel about pricing?"

--mcp drives the answer through the real MCP server over stdio. Without it the
in-process LocalAgent is used (same pipeline, no transport).
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rc.agent import LocalAgent, MCPAgent  # noqa: E402


def _print(ans) -> None:
    print(f"\nQ: {ans.question}\n")
    print("Trace:")
    for step in ans.trace:
        print(f"  - {step}")
    print(f"\nAnswer:\n{ans.answer}\n")
    print(f"Citations: {', '.join(ans.citations)}")


def main() -> None:
    args = sys.argv[1:]
    use_mcp = "--mcp" in args
    args = [a for a in args if a != "--mcp"]
    question = args[0] if args else "What frustrates users about onboarding and setup?"
    if use_mcp:
        ans = asyncio.run(MCPAgent().answer(question))
    else:
        ans = LocalAgent().answer(question)
    _print(ans)


if __name__ == "__main__":
    main()
