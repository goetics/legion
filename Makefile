.PHONY: check

SHELL := bash

check:
	uv lock --check
	uv run --no-sync ruff check
	uv run --no-sync ruff format --check
	uv run --no-sync mypy --strict src
	uv run --no-sync pytest -rs
