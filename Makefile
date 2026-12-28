.PHONY: check check-pi

SHELL := bash

check:
	uv lock --check
	uv run --no-sync ruff check
	uv run --no-sync ruff format --check
	uv run --no-sync mypy --strict src
	uv run --no-sync pytest -rs

check-pi: check
	node --no-warnings tests/pi/tools.mjs
	node --no-warnings tests/pi/replay.mjs
	node --no-warnings tests/pi/direct.mjs
	node --no-warnings tests/pi/capacity.mjs
	uv run --no-sync python tests/pi/integration.py
