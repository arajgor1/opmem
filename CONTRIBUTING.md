# Contributing

Thanks for helping. The flow is simple: fork, branch, change, open a pull request. There is no DCO or CLA step.

## Dev setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
make install                     # pip install -e ".[dev]"
```

## Make targets

| Target | What it does |
|---|---|
| `make install` | editable install with dev extras |
| `make lint` | `ruff check .` |
| `make format-check` | `ruff format --check .` (informational) |
| `make test` | `pytest -q` |
| `make build` | build the sdist and wheel into `dist/` |
| `make check` | `twine check --strict dist/*` |
| `make clean` | remove build output and caches |
| `make all` | lint, test, build, check |

## Tests

Tests run offline, with no GPU and no API key. They use fake model clients. Never add a test that calls a real model or
needs a key. Tests marked `slow` need a model download and run only with `OPM_SLOW=1`.

## Style

Type hints, short docstrings, small modules, no dead code. Ruff settings live in `pyproject.toml`. Install the hooks
with `pre-commit install` if you like.

## Changes that can move benchmark numbers

The numbers in the README and `evaluation/results/` were measured on specific package code. If you change `opmem/`
logic in a way that can affect retrieval, prompts, note writing or answering, then:

1. Re-run the affected evaluation (see `evaluation/README.md`) and include the result in the pull request.
2. Add a CHANGELOG entry saying that the measured code changed and what you re-ran.

Pure refactors, docs and tests do not need a re-run, but say so in the pull request.

## Reporting benchmarks honestly

- State the model, the judge, the dataset split, the number of questions and the protocol.
- Report one run as one run. Give confidence intervals when you have them.
- Report regressions next to gains. Do not pick the favourable subset.
- Do not compare against other vendors' self-reported numbers as if they were measured under the same protocol.
- Do not commit dataset text (questions, gold answers, conversations or model predictions). Per-item files carry ids,
  labels and numeric metrics only.

## Security

Report vulnerabilities privately, see `SECURITY.md`.
