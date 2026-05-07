# -----------------------------
#  Project Makefile
# -----------------------------

PYTHON = uv run python
SRC = src

# -----------------------------
#  Installation
# -----------------------------
install:
    uv sync

# -----------------------------
#  Run the program
# -----------------------------
run:
    $(PYTHON) -m $(SRC)

# -----------------------------
#  Debug mode
# -----------------------------
debug:
    $(PYTHON) -m pdb -m $(SRC)

# -----------------------------
#  Clean cache & temp files
# -----------------------------
clean:
    rm -rf __pycache__ */__pycache__ .mypy_cache .pytest_cache

# -----------------------------
#  Linting (mandatory)
# -----------------------------
lint:
    flake8 .
    mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

# -----------------------------
#  Strict linting (optional)
# -----------------------------
lint-strict:
    flake8 .
    mypy . --strict
