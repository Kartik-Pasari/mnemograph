# MnemoGraph

MnemoGraph is a local-first memory and evidence retrieval engine. Milestone 4
adds optional local embeddings, exact cosine search and bounded approximate
search over the same chunk IDs used by the source-backed SQLite graph.
Dense and graph retrieval are separate; no hybrid ranking yet.

## Development

Target: Python 3.12 on Linux/WSL2.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Storage is authoritative SQLite on a local path. A cooperating process holds an
adjacent `.lock` file with an advisory Linux `flock`; the lock does not protect
against arbitrary external SQLite writers. Every connection enables foreign
keys, uses explicit transactions, and attempts WAL mode for disk databases.

## Ingest a developer decision

Prefer explicit assertions when the facts are known. Mention keys are local
to the request. Offsets count characters in the original text starting at zero.

```python
from pathlib import Path
from mnemograph import (
    Assertions,
    DatabaseConfig,
    MemoryEngine,
    Mention,
    Relation,
    SQLiteMemoryStore,
)

with SQLiteMemoryStore(DatabaseConfig(Path(":memory:"))) as store:
    engine = MemoryEngine(store)
    text = "Relay uses Cache."
    facts = Assertions(
        (Mention("api", "Relay", 0), Mention("db", "Cache", 11)),
        (Relation("api", "uses", "db", text, 0, 0.9),),
    )
    result = engine.remember("design", text, facts)
    assert not engine.remember("design", text, facts).changed
    engine.remember("overview", "# Relay")  # no assertions: offline rules
    relay, cache = store.resolutions("design")
    assert store.resolutions("overview")[0].entity_id == relay.entity_id
    walk = store.graph_snapshot().bfs(relay.entity_id)
    (step,) = walk.path(walk.best[cache.entity_id])
    assert step.chunk_id == result.document.chunks[0].id
    print(step.predicate, step.weight)
```

Passing even empty assertions disables rules. Rules recognize capitalized
titles and a few statement forms, not arbitrary prose. Use a distinct
case-sensitive context for homonyms and specify the kind for people.
See [ingestion decisions and limits](docs/adr-003-ingestion.md).

## Walk a graph with the low-level store

```python
from pathlib import Path
from mnemograph import ChunkInput, DatabaseConfig, SQLiteMemoryStore
from mnemograph.graph import Limits

with SQLiteMemoryStore(DatabaseConfig(Path(":memory:"))) as store:
    api = store.create_entity("service", "Relay", "relay").id
    db = store.create_entity("component", "Cache", "cache").id
    text = "Relay uses Cache"
    seed = store.remember("overview", "Relay", [ChunkInput(0, "Relay", 0, 5)])
    fact = store.remember("design", text, [ChunkInput(0, text, 0, len(text))])
    seed_id = seed.document.chunks[0].id
    store.add_mention(api, seed_id, "Relay", 1.0)
    relation = store.create_relation(api, "uses", db)
    store.add_relation_evidence(relation, fact.document.chunks[0].id, 0.9)

    graph = store.graph_snapshot()
    shortest = graph.bfs(api)
    print(shortest.path(shortest.best[db]))
    walk = graph.expand({seed_id: 1.0}, direction="outgoing", limits=Limits(max_hops=2))
    for hit in walk.candidates:
        print(hit.chunk_id, hit.score, walk.seed_chunk(hit.state), walk.path(hit.state))
    print(walk.truncated)
```

The one-hop entity score is 0.70 × 0.9 = 0.63. The supporting chunk scores
0.63 × 0.9 = 0.567. These are ranking heuristics, not probabilities or proof.
Rebuild the snapshot after changes; it describes its recorded generation only.
See [graph decisions](docs/adr-002-graph.md) and [references](docs/references.md).

## Search chunks locally (optional)

The dev extra includes NumPy and Ruff, not model packages or weights.
Use `.[vector]` for just NumPy and the low-level vector index. For the real
English-oriented MiniLM encoder, install CPU PyTorch first and explicitly
download the pinned Apache-2.0 model to the Hugging Face cache. Only the
installation and download steps below need network access.

```bash
.venv/bin/python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[model]'
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from mnemograph.embeddings import MiniLM

snapshot_download(MiniLM.identity.model_id, revision=MiniLM.identity.revision,
                  allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
PY
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python bench/model_smoke.py
.venv/bin/python bench/ann_smoke.py
```

For a venv managed by uv without pip, use `uv pip install` instead of
`.venv/bin/python -m pip install`. The smoke deliberately tests an over-limit
input; a tokenizer length warning before rejection is expected.

```python
from pathlib import Path
from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore
from mnemograph.embeddings import MiniLM

with SQLiteMemoryStore(DatabaseConfig(Path(":memory:"))) as store:
    engine = MemoryEngine(store, provider=MiniLM())
    engine.remember("design", "Relay uses Redis.")
    engine.remember("billing", "Invoices are archived at midnight.")
    print(engine.search_dense("What cache does Relay use?", k=1))
    print(engine.search_dense("What cache does Relay use?", k=1, use_ann=True, exact_fallback=True))
```

Start with a fresh database or one fully embedded with the same identity.
There is no automatic conversion of older graph-only stores. Inference is
cache-only; missing weights never select a test provider. Both queries and
chunks must fit 256 model tokens including special tokens. Shorten a query
or reduce the chunk window and overlap if rejected. See the
[dense search decision and measured limitations](docs/adr-004-vectors.md).
