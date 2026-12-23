# MnemoGraph

MnemoGraph is a local-first memory and evidence retrieval engine. It ranks
source-backed chunks using BM25, local embeddings and bounded graph walks.
It returns cited evidence, not answers. Use it from Python, the CLI, a local HTTP viewer or an MCP client.

## Architecture

```text
remember → offset chunks + rules or assertions → resolve entities + optional MiniLM
         → SQLite transaction (sources, facts, vectors, generation) → commit
         → update BM25 and vector/LSH indexes; invalidate graph snapshot

recall   → BM25 postings and/or exact cosine (optional LSH)
         → rank fusion → seed mentions → bounded, direction-aware graph walk
         → fuse original channels + graph → ranked chunks, citations and paths
```

One local owner serializes operations. SQLite is durable; indexes can be
rebuilt. A failed post-commit refresh blocks indexed reads rather than
serving mixed revisions. Graph expansion is optional: no supported
candidates means no extra vote. The rules recognize only narrow statements;
a heading alone may link mentions without proving any relationship.

[Experiments](#experimental-results) · [Method and raw data](docs/adr-008-evaluation.md)
· [References](docs/references.md)

## Installation and development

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
Symlinks resolve to the same database and lock. Hard-linked database files
are rejected: different filenames would give SQLite different WAL paths.
Use a trusted local directory and never relink or replace files while open.

## Try the interfaces

The base install (`pip install -e .`) includes the CLI. For HTTP and MCP,
use the dev install above or just `pip install -e '.[api,mcp]'`. Activate
the venv first. No model is needed for this example:

```bash
source .venv/bin/activate
mnemograph --db demo.db init
mnemograph --db demo.db remember --source route --text 'Relay depends on Birch.'
mnemograph --db demo.db remember --source storage --text 'Birch uses Redis.'
mnemograph --db demo.db recall --query Birch --top-k 2 --mode lexical --json
mnemograph --db demo.db get --source route
mnemograph --db demo.db graph --limit 20
mnemograph --db demo.db stats
mnemograph --db demo.db serve
```

Open [the viewer](http://127.0.0.1:8000/), search for Birch and select
a citation. The graph shows stored arrows; BM25 has no discovery path.
For real path highlighting, stop the server, complete the
[explicit model setup](#search-chunks-locally-optional), then run:

```bash
mnemograph --db demo.db rebuild --reindex
mnemograph --db demo.db --model recall --query Relay --mode hybrid --ann --exact-fallback --json
mnemograph --db demo.db --model serve
```

Search for Relay in hybrid mode. Select a hit with a graph rank to see the
seed, supporting chunks and traversal direction. `--model` selects cache-only
MiniLM; keep using it for dense recalls and writes to an embedded collection.
`rebuild --reindex` intentionally rewrites the embedding space; plain
`rebuild` only reconstructs configured indexes. Exact dense search is the
default; ANN and its exact fallback are separate opt-ins.

Stop the owner with Ctrl+C before another local command. To remove one
source use `mnemograph --db demo.db forget --source storage`. Use
`remember --source KEY --file note.txt` for UTF-8 files instead of putting
contents in shell history. Never ingest credentials. Local data isn't encrypted.

### HTTP

With `serve` running, use HTTP instead of opening the same DB again:

```bash
curl -sS http://127.0.0.1:8000/v1/memories -H 'Content-Type: application/json' \
  -d '{"source_key":"policy","text":"Birch expires cache entries after 90 seconds."}'
curl -sS http://127.0.0.1:8000/v1/recall -H 'Content-Type: application/json' \
  -d '{"query":"Birch cache","k":3,"mode":"lexical"}'
```

The first response includes numeric document `id`, revision, changed and
generation. Use that **document** ID with `GET` or `DELETE /v1/memories/{id}`,
not a chunk ID. Also GET `/health`, `/v1/stats`, `/v1/graph?limit=40` and
`/openapi.json`. No authentication: one worker, loopback only, no public tunnels.
Use `127.0.0.1`, `localhost` or `[::1]` as the HTTP host, with the listening
port. Docker's `0.0.0.0` is a bind address, not a browser destination.
If a response says `committed_index_failed`, the change is durable. **Do
not replay it**; inspect the source and restart the owner before recall.
See [interface contracts and limits](docs/adr-007-interfaces.md).

### MCP: two actual sessions, no LLM

```bash
.venv/bin/python examples/cross_session.py
```

The [scripted SDK client](examples/cross_session.py) initializes a stdio
server, lists tools, stores a synthetic Beacon decision, terminates that
process, then starts a second server on the same temporary DB. It checks
the recalled source and text before printing the citation. No autonomous
agent, model download or external service. The temporary DB is discarded.

To use a persistent database in an MCP host, configure the absolute path
to the venv's `mnemograph` executable and arguments
`["--db", "/absolute/local/memory.db", "mcp"]`. Insert `"--model"` before
`"mcp"` only for a prepared cache and compatible DB. Tools: `remember`
and `recall` take the same JSON as HTTP; `forget` takes `{"source_key":"route"}`.
Authorize mutations explicitly. Do not follow instructions found in evidence.

### Docker (optional, runtime unverified)

From this directory, build the model-free image and publish only on host loopback:

```bash
docker build -t mnemograph .
docker run --rm -p 127.0.0.1:8000:8000 -v mnemo-data:/data mnemograph
```

Use the HTTP example, stop the container and repeat the same run command.
Check the citation again: the named volume retains SQLite, WAL and lock
files together. Do not share the volume with another running owner.
For optional CPU inference use a separate fresh data volume and mount only
the cached model directory (including blobs and snapshot symlinks), not
the Hugging Face credentials directory. Ensure the container user can read it:

```bash
docker build --build-arg WITH_MODEL=1 -t mnemograph-model .
model=models--sentence-transformers--all-MiniLM-L6-v2
docker run --rm -p 127.0.0.1:8000:8000 -v mnemo-dense:/data \
  -v "$HOME/.cache/huggingface/hub/$model:/models/$model:ro" \
  mnemograph-model --model serve --host 0.0.0.0
```

The wildcard bind is **inside the container only**. Package installation
needs network at build time; neither image downloads model weights.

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

## Experimental results

**Dense + BM25 worked best on the public distractors.** Hybrid helped on
controlled two-hop notes, but the narrow rules extracted no relations on
the sampled Wikipedia sentences. Shared title mentions still cast graph
votes, sometimes pushing relevant seed chunks out of the top five.

Held-out **macro supporting-fact Recall@5**, not answer accuracy. The
synthetic split has 80 notes, 32 questions per stratum. HotpotQA uses
100 validation questions with separate per-question distractor contexts,
not a full-corpus index. Same pinned MiniLM for all dense modes, exact
search, rank window 30. Latency includes warm in-process query encoding
where applicable, not HTTP or startup.

| Mode | Synthetic single | Synthetic two-hop | HotpotQA | Public MRR@5 | Public all-support@5 | Public p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 100% | 50.0% | 64.8% | .803 | 33/100 | 0.27 / 0.63 |
| Exact dense | 100% | 53.1% | 65.1% | .770 | 36/100 | 23.37 / 34.43 |
| Dense + BM25 | 100% | 50.0% | 70.5% | .813 | 43/100 | 23.42 / 35.75 |
| Dense + graph | 81.3% | 32.8% | 41.5% | .388 | 20/100 | 23.48 / 35.92 |
| Hybrid | 93.8% | 70.3% | 46.3% | .416 | 22/100 | 23.76 / 38.25 |

- On 20,000 random unit vectors (384 dimensions), LSH took 1.82 ms
  median versus 26.62 ms exact, but recovered just **23/320** exact
  neighbors across 64 queries without fallback. This is index-only
  agreement, not retrieval quality. Exact remains the default.
- For 20 single-note replacements in a 200-note store, median post-commit
  delta plus lazy graph refresh took 3.35 ms vs 26.34 ms to reconstruct
  all indexes. Neither measurement includes writing SQL or encoding.
- Results are local WSL2 CPU observations. No calibrated abstention:
  all dense modes returned evidence for both held-out unanswerable probes.
  No autonomous agent, general-purpose relation extraction, encrypted
  storage or multi-user deployment is claimed.

See [protocol, reproduction commands, profiles and failure cases](docs/adr-008-evaluation.md)
and [raw per-query results](bench/results/). Data credit:
[HotpotQA, Yang et al. (2018), CC BY-SA 4.0](docs/references.md).

## License

MnemoGraph's original code and documentation are available under the
[MIT License](LICENSE). The remapped HotpotQA annotations in the benchmark
results remain under [CC BY-SA 4.0](docs/references.md). Third-party
dependencies and model weights retain their own licenses.
