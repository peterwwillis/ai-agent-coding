.PHONY: test test-agents test-python update-cache poetry-install ruff-format

update-cache: poetry-install
	./ollama-to-llamacpp-modelcache.sh --hardlink --sudo
	poetry run ./llama-swap-config-gen.py --verbose --prune-missing

test: test-agents test-python

test-agents:
	./tests/test_agents_md_sync.sh
	./tests/test_agents_shims.sh
	./tests/test_agents_skills_link.sh
	./tests/test_agents_skills_install.sh
	./tests/test_agents_install.sh
	./tests/test_check_repo.sh
	./tests/test_pi_setting_set.sh

test-python: poetry-install
	poetry run pytest tests/ -v

poetry-install:
	poetry install

ruff-format:
	ruff format --line-length 320

clean:
	rm -rf __pycache__/ .pytest_cache/
