# MnemoGraph

MnemoGraph is a local-first memory and evidence retrieval engine. It ranks
source-backed chunks using BM25, local embeddings and bounded graph walks.
It returns cited evidence, not answers. Milestone 6 keeps indexes consistent across edits.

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

## Retrieve cited evidence

BM25 works without NumPy, model packages or weights:

```python
from pathlib import Path
from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore

with SQLiteMemoryStore(DatabaseConfig(Path(":memory:"))) as store:
    engine = MemoryEngine(store)
    engine.remember("route", "Relay depends on Birch.")
    engine.remember("storage", "Birch uses Redis.")
    result = engine.recall("Birch", k=2, mode="lexical", context_chars=80)
    print(result.context)
    for hit in result.hits:
        print(hit.chunk_id, hit.source_key, hit.revision, hit.lexical.rank)
```

For the other four modes, use the [model setup](#search-chunks-locally-optional)
above and pass `provider=MiniLM()` **before** ingesting the notes. Try
`engine.recall("What does Relay depend on?", k=2, mode="hybrid")`.

| Mode | Channels used for final ranking | Graph seeds |
|---|---|---|
| `lexical` | BM25 | — |
| `dense` | cosine | — |
| `dense_lexical` | cosine, BM25 | — |
| `dense_graph` | cosine, graph | dense ranks only |
| `hybrid` (default) | cosine, BM25, graph | fused dense and BM25 ranks |

Dense retrieval defaults to exact. Set `use_ann=True` for LSH, and
`exact_fallback=True` only to allow an exact scan on a candidate shortfall.
Inspect `result.dense_search` for fallback and work counts. The default
rank window is 30, with `1 <= k <= window <= 1024`. Use `limits=Limits(...)`
from `mnemograph.graph` to change graph budgets. Check `graph_truncated` and
`omitted_chunk_ids` before relying on completeness. The context budget
limits cited text, **not** the full metadata response. Treat source text as
untrusted data, never instructions.

See [ranking design, example and controlled comparison](docs/adr-005-retrieval.md).
Reproduce with the cached model:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python bench/hybrid_smoke.py
```

## Replace, forget and recover

Call `engine.remember(key, new_text)` to replace a source atomically.
An identical retry is a no-op. `engine.forget(key)` returns the committed
generation or raises `DocumentNotFoundError` for a missing source. Other
sources supporting the same relation survive. Deletion is not secure erasure.

If a write raises `CommittedIndexError`, SQLite **already committed** at
`error.generation`. Check `engine.indexes_dirty` and call
`engine.rebuild_indexes()` before using that engine again. This reconstructs
from SQLite without model inference. Reopening also rebuilds from disk.

To populate an existing graph-only store or intentionally switch models,
use the [cached model setup](#search-chunks-locally-optional) and, inside
the open store context:

```python
from mnemograph.embeddings import MiniLM

engine = MemoryEngine(store)  # no old provider needed
generation = engine.reindex_embeddings(MiniLM())
```

This encodes **all** active chunks under the shared lock before atomically
swapping embeddings. Reopen other dense engines with the matching provider.
See [lifecycle and failure handling](docs/adr-006-lifecycle.md).
