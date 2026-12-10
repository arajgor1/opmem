# Guide for coding agents

OPM (Origin-Paged Memory): long-term memory for LLM agents in one local SQLite file. Package `opmem`, MCP command
`opmem-mcp`.

## Layout

- `opmem/` the installed package (library and MCP server).
- `tests/` offline unit tests (fake model clients).
- `evaluation/` benchmark code, judges and per-item result files (not installed).
- `examples/`, `docs/` usage material.

## Commands

- `make install` then `make lint`, `make test`. `make all` also builds and checks the wheel.

## Rules

- Do not change `opmem/` logic casually. The published benchmark numbers were measured on this code. A logic change
  that can affect results needs a re-run of the affected evaluation and a CHANGELOG note (see `CONTRIBUTING.md`).
- Tests run offline with no key and no GPU. Never add a test that calls a real model.
- Never write or print an API key. Keys come from environment variable names only.
- Do not commit benchmark dataset text (questions, gold answers, conversations, predictions). Result files carry ids,
  labels and numbers only.
- Every number you write in docs must trace to a file under `evaluation/results/`.
- Do not add telemetry. Do not publish or push on your own.
