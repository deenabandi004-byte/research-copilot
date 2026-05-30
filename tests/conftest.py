"""Pin the test suite to the no-dependency fallback path.

The default backend (sentence-transformers + Anthropic) requires a model
download and an API key. Tests run the deterministic TF-IDF + mock path so
they stay fast, offline, and self-verify that the documented fallback keeps
working. Set RC_EMBEDDER / RC_MODEL explicitly to override.
"""

import os

os.environ.setdefault("RC_EMBEDDER", "tfidf")
os.environ.setdefault("RC_MODEL", "mock")
os.environ.setdefault("RC_JUDGE", "heuristic")
