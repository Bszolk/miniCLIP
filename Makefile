.PHONY: install run test lint format clean clean-venv

install:
	uv sync

run:
	uv run python main.py

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

clean:
	rm -rf src/*.egg-info
	rm -rf .pytest_cache/ .ruff_cache/ 
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[co]" -delete

clean-venv:
	rm -rf .venv
