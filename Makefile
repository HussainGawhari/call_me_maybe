# Make configurations
PYTHON = python3
UV = uv
SRC=src
export UV_CACHE_DIR=/goinfre/hgawhari/
export HF_HOME=/goinfre/hgawhari/huggingface

.PHONY: help install run debug clean fclean lint

help:
	@echo "Usage:"
	@echo "  make run ARGS='<options>'"
	@echo ""
	@echo "Options:"
	@echo "  -d, --functions_definition <file>   JSON file defining the functions and their parameters"
	@echo "      Default: data/input/functions_definition.json"
	@echo "  -i, --input <file>				  JSON file containing the prompts to process"
	@echo "      Default: data/input/function_calling_tests.json"
	@echo "  -m, --model <name>                 Model name"
	@echo "      Default: Qwen/Qwen3-0.6B"
	@echo ""
	@echo "Examples:"
	@echo "  make run"
	@echo "  make run ARGS='-i my_input.json -o result.json'"


install:
	$(UV) sync

debug:
	$(UV) run python -m pdb -m src $(ARGS)

run:
	$(UV) run python -m src

clean:
	rm -rf __pycache__ src/__pycache__ .mypy_cache .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

fclean:
	find . -type d -name "venv" -exec rm -rf {} + 

lint:
	$(UV) run flake8 $(SRC)
	$(UV) run mypy $(SRC) \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	$(UV) run flake8 src/
	$(UV) run mypy src/ \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs