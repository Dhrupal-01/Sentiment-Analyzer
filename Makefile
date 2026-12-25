.PHONY: help install lint format test eval explain report run-api frontend-install frontend-test frontend-lint frontend-build docker-build docker-up docker-down clean

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,$(shell which python3))
BIN = $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/,)
# The runtime estimate, measured on a T4, that decides the faithfulness run's sample (ADR-061)
ESTIMATE ?= reports/explainability/runtime_estimate.json

help:
	@echo "News Sentiment Analyzer - Available commands:"
	@echo "  make install         Install package and dev dependencies"
	@echo "  make lint            Run ruff check, ruff format check, and mypy"
	@echo "  make format          Format code with ruff"
	@echo "  make test            Run unit and integration tests with coverage"
	@echo "  make eval            Run benchmark evaluations and update documentation"
	@echo "  make explain         Run the faithfulness evaluation (normalized AOPC) with the"
	@echo "                       sample the T4 estimate ESTIMATE=... decides (ADR-061)"
	@echo "  make report          Generate report figures/tables and compile LaTeX PDF"
	@echo "  make run-api         Start FastAPI development server with reload"
	@echo "  make frontend-test   Run frontend Vitest component tests"
	@echo "  make frontend-lint   Run frontend ESLint checks"
	@echo "  make frontend-build  Build frontend production bundle"
	@echo "  make docker-build    Build Docker container images"
	@echo "  make docker-up       Run the backend via Docker Compose"
	@echo "  make docker-down     Stop Docker Compose stack"
	@echo "  make clean           Remove cache files and build artifacts"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"
	-$(BIN)pre-commit install

lint:
	$(BIN)ruff check src tests scripts
	$(BIN)ruff format --check src tests scripts
	$(BIN)mypy src
	$(PYTHON) scripts/check_claims.py

check-claims:
	$(PYTHON) scripts/check_claims.py

format:
	$(BIN)ruff check --fix src tests scripts
	$(BIN)ruff format src tests scripts

test:
	$(BIN)pytest

eval:
	$(PYTHON) scripts/evaluate.py

explain:
	$(PYTHON) scripts/faithfulness.py --sample-size auto --from-estimate $(ESTIMATE)

report:
	$(PYTHON) scripts/report_figures.py
	tectonic docs/report/main.tex
	cp docs/report/main.pdf docs/report/report.pdf

run-api:
	$(BIN)uvicorn news_sentiment.api.main:app --host 127.0.0.1 --port 8000 --reload

frontend-install:
	cd frontend && npm install

frontend-test:
	cd frontend && npm test

frontend-lint:
	cd frontend && npm run lint

frontend-build:
	cd frontend && npm run build

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} +
