"""Research Copilot package.

Loads .env at import time when python-dotenv is available so RC_MODEL,
RC_EMBEDDER, RC_JUDGE, and ANTHROPIC_API_KEY can live in a project-local
.env file (see .env.example). The dependency is optional: if it is not
installed, env vars must come from the shell as usual.

Also normalizes CLAUDE_API_KEY to ANTHROPIC_API_KEY so either name works.
"""

import os as _os

try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except ImportError:
    pass

if not _os.environ.get("ANTHROPIC_API_KEY") and _os.environ.get("CLAUDE_API_KEY"):
    _os.environ["ANTHROPIC_API_KEY"] = _os.environ["CLAUDE_API_KEY"]
