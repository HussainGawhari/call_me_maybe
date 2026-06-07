# Make configurations
PYTHON = python3
UV = uv
# export UV_CACHE_DIR=/goinfre/hgawhari/
# export HF_HOME=/goinfre/hgawhari/huggingface
.PHONY: install run debug clean lint

install:
	$(UV) sync

run:
	$(UV) run python -m src

debug:
	$(UV) run python -m pdb -m src

clean:
	rm -rf __pycache__ src/__pycache__ .mypy_cache .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

fclean:
	find . -type d -name "venv" -exec rm -rf {} + 

lint:
	$(UV) run flake8 src/
	$(UV) run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs src/
