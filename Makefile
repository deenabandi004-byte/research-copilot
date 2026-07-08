.PHONY: install data demo eval eval-online test clean

PY ?= python
export PYTHONPATH := src

install:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

data:
	$(PY) -m rc.generate_data

demo: data
	RC_EMBEDDER=tfidf RC_MODEL=mock $(PY) scripts/demo.py "What frustrates users about onboarding and initial setup?"

eval: data
	RC_EMBEDDER=tfidf RC_MODEL=mock RC_JUDGE=heuristic $(PY) -m rc.evals.run_evals

eval-online: data
	RC_EMBEDDER=minilm RC_MODEL=anthropic RC_JUDGE=llm $(PY) -m rc.evals.run_evals

test:
	pytest -q

clean:
	rm -rf .pytest_cache eval_report.json src/rc/__pycache__ src/rc/evals/__pycache__ tests/__pycache__
