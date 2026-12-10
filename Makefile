PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
UVICORN ?= .venv/bin/uvicorn
STREAMLIT ?= .venv/bin/streamlit
EVAL_MODELS ?= openai:gpt-4o-mini ollama:llama3.1
EVAL_VARIANTS ?= zero_shot few_shot cot_style
EVAL_OUT ?= eval/results/full.jsonl

.PHONY: install seed run-api run-ui test eval eval-smoke

install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

seed:
	$(PYTHON) -m src.ingestion.seed_tickets

run-api:
	$(UVICORN) src.main:app --reload --host 0.0.0.0 --port 8000

run-ui:
	$(STREAMLIT) run frontend/app.py

test:
	$(PYTHON) -m pytest -q tests

eval:
	$(PYTHON) -m eval.ground_truth
	$(PYTHON) -m eval.run_eval --models $(EVAL_MODELS) --variants $(EVAL_VARIANTS) --out $(EVAL_OUT)

eval-smoke:
	$(PYTHON) -m eval.ground_truth
	$(PYTHON) -m eval.run_eval --models openai:mock-cloud ollama:mock-local --variants $(EVAL_VARIANTS) --limit 5 --out eval/results/smoke.jsonl --mock-llm
