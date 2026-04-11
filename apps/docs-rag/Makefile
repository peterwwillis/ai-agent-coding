
.PHONY: test test-rag update-cache poetry-install

update-cache: poetry-install

test: poetry-install
	poetry run pytest tests/ -v
	# OR: poetry shell && pytest tests/ -v
	# DO NOT run: python -m pytest (uses system Python, not venv)

poetry-install:
	poetry install

clean:
	rm -rf __pycache__/ .pytest_cache/
