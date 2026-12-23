# MnemoGraph

MnemoGraph is a local-first memory and evidence retrieval engine. Milestone 3
turns structured assertions or simple developer notes into a source-backed
SQLite graph with bounded traversal. No embeddings or hybrid retrieval yet.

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
