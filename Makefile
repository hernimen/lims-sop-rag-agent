PORT ?= 8000

.PHONY: help dev ingest install test lint typecheck lock benchmark

help:
	@echo "Targets:"
	@echo "  make install         - uv sync (creates .venv, installs from uv.lock)"
	@echo "  make lock            - Regenerate uv.lock"
	@echo "  make ingest          - Build/refresh the Chroma index from data/sops and data/equipment_manuals"
	@echo "  make dev             - Run API locally with uvicorn (reload)"
	@echo "  make test            - Run pytest"
	@echo "  make benchmark       - Run the end-to-end RAG benchmark against the real agent"
	@echo "  make lint            - Run ruff"
	@echo "  make typecheck       - Run mypy"

install:
	uv sync --group groq

ingest:
	uv run python -m rag.ingest

dev:
	uv run uvicorn api.main:app --reload --host 0.0.0.0 --port $(PORT)

test:
	uv run pytest

benchmark:
	uv run python -m eval.runner

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy

lock:
	uv lock
