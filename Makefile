.PHONY: install lint format-check test build check clean all

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .

format-check:
	$(PYTHON) -m ruff format --check .

test:
	$(PYTHON) -m pytest -q

build:
	$(PYTHON) -m build

check:
	$(PYTHON) -m twine check --strict dist/*

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['build', 'dist', '.pytest_cache', '.ruff_cache', 'opmem.egg-info']]"

all: lint test build check
