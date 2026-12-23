# MnemoGraph

MnemoGraph is a local-first memory and evidence retrieval engine. Milestone 1
provides the transactional SQLite foundation only: typed document/chunk storage,
provenance-bearing graph tables, embedding blob validation, schema migration
guardrails, and single-process ownership.

## Development

The project targets Python 3.12 on Linux/WSL2. The current development host has
Python 3.10, so the package declares Python 3.10+ compatibility for this
dependency-free foundation; CI should exercise the target 3.12 runtime.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Storage is authoritative SQLite on a local path. A cooperating process holds an
adjacent `.lock` file with an advisory Linux `flock`; the lock does not protect
against arbitrary external SQLite writers. Every connection enables foreign
keys, uses explicit transactions, and attempts WAL mode for disk databases.

M1 intentionally does not include graph traversal, ingestion/entity resolution,
vector search, BM25, hybrid ranking, CLI, REST, MCP, or incremental derived
indexes. Those belong to later milestones.

