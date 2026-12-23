# M8 decision: evaluate ranked evidence separately from index speed

Use the existing engine, defaults and model, not a benchmark-specific
ranker. No parameter search, no generated answers, no test provider. The
earlier [vector](adr-004-vectors.md) and [retrieval](adr-005-retrieval.md)
smokes are separate experiments, not pooled observations.

## Reproduce

From the repository root, follow the [dev install](../README.md#installation-and-development)
and [cached model setup](../README.md#search-chunks-locally-optional).
Run sequentially on Linux. These write fresh files outside the repository:

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
out=$(mktemp -d)
python -m bench.quality > "$out/synthetic.json"
python -m bench.performance > "$out/performance.json"
```

Optional public evaluation: network for the dataset and isolated reader
only. The official download host failed DNS here; use the validation
[mirror and attribution](references.md). No dataset dependency in the
project or CI. The [converter](../bench/prepare_hotpot.py) checks the
Parquet SHA-256 before parsing and omits answers. The runner checks the
serialized subset hash. Do not redistribute the inputs with the repository.

```bash
curl -fLsS --max-time 120 https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet -o "$out/valid.parquet"
uv run --no-project --python 3.12 --with arro3-io==0.6.5 python bench/prepare_hotpot.py "$out/valid.parquet" > "$out/hotpot.json"
python -m bench.quality "$out/hotpot.json" > "$out/distractor.json"
```

Recorded environment: i7-1255U, WSL2 Linux x86-64, 7.61 GiB visible RAM,
Python 3.12.16, SQLite 3.55.0, NumPy 2.2.6, CPU Torch 2.16.0+cpu,
Sentence Transformers 5.1.2, Transformers 4.57.3. Pinned all-MiniLM-L6-v2
revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, 384 dimensions.
Raw [synthetic](../bench/results/synthetic.json),
[public](../bench/results/distractor.json) and
[performance](../bench/results/performance.json) reports include environment,
configuration, counts, rankings and monotonic perf_counter_ns timings in ms.
No absolute paths or public text required. Timings are not reproducible to
the last digit; the [offline checks](../tests/test_evaluation.py) rescore
the recorded ranks rather than enforcing speed thresholds.

## Protocol fixed before scoring

- [Synthetic generator](../bench/quality.py): shuffle 24 service IDs
  with Python Random(8042), first 8 dev, last 16 held. Separate databases,
  5 one-chunk notes per service: dependency, storage, location, operations
  distractor and a similarly named legacy app sharing a hub. Two direct
  or paraphrased questions and two bridges per service. Templates and some
  cities/stores recur, so this measures controlled behavior, not domain
  generalization. Two extra unanswerable probes per split. An initial run
  reused one negative control; changed only the dev charter wording and
  made control IDs unique, then reran without changing retrieval settings.
- Public: shuffle 7,405 sorted validation IDs with the same seed, take 40
  for dev then the first 100 with no exact context title in dev. Zero
  cross-split ID/title overlap; titles can recur within a split. This
  excludes some popular topics and does not detect all near duplicates.
  Held out from this experiment, not an official test split or necessarily
  unseen by MiniLM. One fresh in-memory store per question, **only** its
  supplied distractor contexts. Index every sentence as one source prefixed
  with its paragraph title. Keys are zero-based paragraph/sentence positions;
  join gold (title, sentence index) only after indexing. Reject ambiguous
  titles, missing positions and unexpected chunk splits; no skipped questions.
  Count distinct sentences, not paragraphs. This is not full-Wikipedia QA.
- Build from text only with rules:v1 and default chunking, batch backfill
  embeddings, then explicitly rebuild all indexes. No question, label,
  answer, manual edge or query-derived feature enters the build. Coverage =
  chunks with ≥1 persisted mention or supporting a relation / all chunks;
  not extraction precision. Every mode sees the same committed generation.
- K=5, window 30, unique BM25 terms (1.2, 0.75), exact cosine, equal RRF
  votes (60), top 8 seeds, both directions, 2 hops, decay 0.70, reverse
  factor 0.85. Full limits and per-row truncations are in JSON. No ANN or
  fallback in quality runs. Only ranked chunks count, never trace citations.
- Macro Recall@5 averages per-question fractions of distinct supports found.
  Also report pooled hits/total; these differ for variable support counts.
  MRR@5 averages reciprocal first relevant rank (zero on miss). All-support
  counts questions with every required fact in the five. Exclude negatives
  from these metrics; report whether unrelated hits were returned.
- Time whole in-process recall including validation, encoding if needed,
  ranking, graph and citations, not transport or ingestion. One warmup then
  three repeats per query, rotating starting mode, checking rank stability.
  Linear p50/p95 over warm calls, **not** three times the quality sample.
  First model load + encode and build times are separate. Paired percentile
  intervals resample question-level hybrid minus dense+BM25 recall differences
  10,000 times (NumPy seed 8042). Descriptive only: related questions and
  repeated templates violate independence, particularly on synthetic data.

## Public distractor results

| Mode | Dev hits /102 · macro R · MRR · complete /40 | Held hits /240 · macro R · MRR · complete /100 | Held p50/p95 ms |
|---|---|---|---:|
| BM25 | 64 · .6425 · .7529 · 15 | 153 · .6475 · .8032 · 33 | 0.27 / 0.63 |
| Exact dense | 51 · .5396 · .7092 · 8 | 153 · .6508 · .7703 · 36 | 23.37 / 34.43 |
| Dense + BM25 | 64 · .6408 · .8488 · 12 | 166 · .7050 · .8133 · 43 | 23.42 / 35.75 |
| Dense + graph | 27 · .2800 · .3129 · 2 | 100 · .4152 · .3882 · 20 | 23.48 / 35.92 |
| Hybrid | 39 · .3700 · .3758 · 4 | 111 · .4628 · .4160 · 22 | 23.76 / 38.25 |

One held question required more than five supports; it stays in the denominator.
Mentions: 870/1,697 dev and 1,869/3,926 held. **Zero relation-bearing
sentences in either split.** Rules recognize some headings but not ordinary
Wikipedia prose. This tests shared-mention expansion, not successful public
relation traversal. The graph is not empty: zero-hop non-seed chunks sharing
a title can get a full RRF vote, while the seed itself cannot at depth zero.
Hybrid had graph-ranked hits on 76/100 held queries and hit the seed cap on
100/100. Compared with dense + BM25 it gained recall on 7, lost on 43 and
tied on 50: −24.22 percentage points (paired interval −32.00 to −16.67).
For ID 5ae47ae05542995ad6573d4f, dense + BM25 ranked support 4/3 first;
hybrid returned 4/1, 4/2, 5/0, 5/1, 5/4, missing both 4/3 and 5/3.
Prefer dense + BM25 here. A relation-coverage gate would be a **new**
hypothesis requiring fresh evaluation, not a post-hoc correction.

## Scale: exact vs raw LSH

[Runner](../bench/performance.py). Synthetic scale only: NumPy default_rng
8042, 20,000 independent Gaussian float32 rows, nested prefixes, then 64
independent queries, 384 dimensions, L2 normalization in the index. No
text inference, SQL or fallback. Eight 12-bit tables, seed 42, radius one,
104 probes, 8,192 visits and 512 candidates maximum. Alternate method order,
one warm pass then three passes (192 timings per method/size). Count overlap
once per query against the same exact heap, not 192 independent questions.
A missing neighbor counts against min(5,N). No shortfall is required for
poor agreement. This distribution is not a proxy for semantic relevance.

| N | Overlap@5 | Exact p50/p95 ms | LSH p50/p95 ms | Reranked p50/p95 | Visits p50/p95 | Capped /64 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 18/320 | 1.38 / 2.40 | 0.35 / 0.72 | 24 / 33 | 25 / 33 | 0 |
| 5,000 | 15/320 | 6.68 / 10.75 | 0.68 / 1.12 | 128.5 / 152.85 | 130 / 154 | 0 |
| 20,000 | 23/320 | 26.62 / 37.70 | 1.82 / 2.99 | 512 / 512 | 538.5 / 592.95 | 43 |

| N | Reference map / combined build ms | Vector payload bytes | Memberships | Estimated LSH extra bytes |
|---:|---:|---:|---:|---:|
| 1,000 | 34.34 / 62.28 | 1,536,000 | 8,000 | 1,258,388 |
| 5,000 | 131.70 / 381.90 | 7,680,000 | 40,000 | 3,953,584 |
| 20,000 | 359.09 / 911.83 | 30,720,000 | 160,000 | 5,805,520 |

Single builds, not distributions. The real index always constructs both;
the reference only normalizes and stores rows in a dictionary. Incremental
memory estimate = plane payload (147,456 bytes) + shallow Python sizes of
table list, dicts, keys and bucket lists including pointer capacity. Excludes
shared IDs, array headers, allocator overhead and temporary arrays; not RSS.
Near-orthogonal random rows rarely share enough signs. Even at 1k without
candidate clipping, most exact neighbors never get reranked. Keep exact as
default. The smaller [real-embedding smoke](adr-004-vectors.md) also showed
that probing can cost *more* than scanning.

**Bottleneck.** Separate cProfile pass over ten 20k exact queries:
790 calls to NumPy stack consumed 179.3 ms inclusive of 394.1 ms profiled
(~45%), versus 17.6 ms in einsum; 200,000 heap offers consumed 68.3 ms
inclusive. Each scan assembles 256-row blocks from independently owned rows.
Copying and Python iteration matter more here than the dot products.
Profiler overhead affects these numbers; do not add nested inclusive times.
Contiguous blocks could avoid stacking but complicate deletion, compaction
and ID stability. No speedup attributed to an unimplemented optimization.

## Maintenance and request stages

One temporary WAL database with 200 one-chunk MiniLM notes. Initial writes
totaled 4,942 ms; engine reconstruction on reopening the store took 31.46 ms
plus 2.14 ms for the first graph, excluding connection creation and process
startup. First model load + encode was 6,416 ms, not cold filesystem I/O.
Replace one source at a time (one warmup, 20 measured); time the actual
post-commit hook, force the lazy graph refresh, then compare a full rebuild
of that same generation without inference. Hybrid responses matched before
and after every reconstruction. Fixed order, warm OS caches, one small
workload, no throughput or concurrency extrapolation.

| Measurement | p50 / p95 ms |
|---|---:|
| Whole replacement including inference, SQL and delta | 23.63 / 51.46 |
| Post-commit delta including graph invalidation | 0.88 / 1.32 |
| Lazy graph refresh | 2.36 / 4.09 |
| Per-edit delta + graph refresh | 3.35 / 5.14 |
| Full reconstruction including graph | 26.34 / 29.51 |
| Warm hybrid recall | 17.75 / 22.47 |
| Separate encode / exact window-30 scan / expansion probes (p50) | 14.75 / 0.62 / 1.15 |

The last three probes rerun stages independently with the same query and
actual seeds; they are not additive parts of a single timed call. The
maintenance comparison excludes model inference and the write transaction
on **both** sides. Graph construction is still a full refresh, not a delta.

## Synthetic results

Cells give hits / available facts, MRR@5 and count of complete questions.
For single-hop, every hit completes the question. Timings are p50/p95 ms.

| Mode | Held single (32) | Held two-hop (32) | Single ms | Two-hop ms |
|---|---|---|---:|---:|
| BM25 | 32/32 · .667 · 32 | 32/64 · .750 · 0 | 0.29 / 0.55 | 0.17 / 0.35 |
| Exact dense | 32/32 · 1.000 · 32 | 34/64 · .693 · 2 | 19.03 / 29.55 | 19.08 / 26.47 |
| Dense + BM25 | 32/32 · .750 · 32 | 32/64 · .844 · 0 | 19.24 / 31.64 | 19.51 / 27.77 |
| Dense + graph | 26/32 · .409 · 26 | 21/64 · .347 · 5 | 20.62 / 36.18 | 20.26 / 29.41 |
| Hybrid | 30/32 · .613 · 30 | 45/64 · .906 · 13 | 19.91 / 32.35 | 20.49 / 30.51 |

Dev: every mode found all 16 single facts. In table order, two-hop hits
were 16, 20, 17, 24, 24 of 32, complete on 0, 4, 1, 8, 8 of 16.
Both mentions and relations covered 32/40 dev and 64/80 held chunks.
Against dense + BM25, held hybrid gained 20.31 points on bridges
(13 wins, 0 losses; interval +12.50 to +29.69) but lost 6.25 points on
single-hop (0 wins, 2 losses; interval −15.63 to 0). On 8/storage,
hybrid added 8/data at rank four. On 22/direct, legacy distractors took
all five positions. The hub and equal votes can crowd out exact matches.
Hybrid flagged depth and seed caps on all 32 held bridges, window on 30.
For each split BM25 returned hits on one of two unanswerable probes,
all dense modes on both. The corrected run matched every initial held
ranking and every answerable dev ranking; no tuning on either split.
