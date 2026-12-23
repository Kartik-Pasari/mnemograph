# M5 decision: fuse chunk ranks, then return the sources behind them

## One generation, five comparisons

[MemoryEngine.recall](../src/mnemograph/ingestion.py) holds the store's RLock
through query encoding, ranking and attribution. It rejects open transactions.
Build only the requested channels. Reuse generation-matched snapshots;
otherwise build fresh from SQLite and publish each only when complete.
Check the generation after encoding (a provider can re-enter the lock),
on dense and graph snapshots and before returning. Fail rather than mix
old scores with new citations. These are full builds, not incremental
engine updates. Rebuilding blocks other cooperating requests and may
temporarily retain two generations. No protection against external SQL writers.

The [mode table](../README.md#retrieve-cited-evidence) shows which channels
vote. Lexical mode needs no provider. All dense modes use the same encoder
and exact search unless explicitly switched to LSH. An empty graph yields
the corresponding non-graph ranking, not an error or an extra vote.

## Sparse index

[LexicalIndex](../src/mnemograph/lexical.py) casefolds and extracts Unicode
`\w+` runs. Digits and underscores survive; punctuation splits terms
(`C++` becomes `c`). No stemming, stopword filtering or accent stripping.
Sort distinct query terms for consistent floating-point accumulation.
Each posting maps chunk ID to occurrence count. Its size is df, **not**
the sum of counts. Count even zero-token chunks in N; avgdl is total
token count / N. No postings or zero average means no results. A reverse
term list lets a low-level deletion remove exactly its own postings.

For each matching term, add:

    ln(1 + (N − df + 0.5)/(df + 0.5)) × tf × 2.2
    ------------------------------------------------
           tf + 1.2 × (0.25 + 0.75 × dl/avgdl)

Repeated occurrences help less as tf grows. Longer chunks need more
occurrences to earn the same contribution. With lengths 0, 3, 1 and a
term appearing twice only in the middle chunk, its contribution is
ln(4/1.5) × 4.4 / 4.325. Accumulate only matching chunks, then keep a
bounded min-heap of (score, −ID). The worst retained hit is always at
the root. A late lower ID wins an equal-score tie. See the separate
[full-scan oracle](../tests/test_lexical.py).

## Seed once, vote once

[Rank fusion](../src/mnemograph/retrieval.py) gives each present channel
one vote of 1/(60 + rank), starting at rank one. Absent means zero.
Sum votes, not BM25, cosine and graph magnitudes. Sort descending, lower
chunk ID first on ties. Even a single channel returns this rank-derived
fused score alongside the raw score. RRF discards score margins; a weak
match in multiple channels can beat a strong isolated hit. An alternative
would be learned calibration, requiring representative relevance labels.

1. Retrieve up to W=30 per active base channel. Fuse their ranks. For
   graph modes, take up to eight chunks and divide by the best fused score.
   A dense-only seed at rank two starts at 61/62, even for negative cosine.
2. Feed the selected chunks into [bounded expansion](adr-002-graph.md).
   Use their strongest confidence-weighted entity mentions. A seed does
   not earn graph credit merely for its zero-hop mention. Other sources
   mentioning the same entity can be discovered without crossing an edge.
   Nonzero walks can revisit seeds. A max over paths limits hub inflation.
3. Keep at most W graph candidates. Recompute RRF from the **original**
   channel lists plus graph, never the intermediate fusion. For example,
   lexical rank 1, dense rank 3 and graph rank 2 contribute exactly
   1/61 + 1/63 + 1/62, not another 1/61 for winning seed selection.
4. Attach each winner's source key, revision, text, ID, final rank and
   channel ranks/scores. Reconstruct the candidate's actual layered state,
   not the endpoint's best state. Return its seed, endpoint, mention/edge
   confidence and ordered steps with the strongest source per relation.
   An alternative supporting chunk can itself win a place in the results.
   Reverse traversal preserves the stored triple. A trace explains discovery,
   not truth. See [direction and provenance tests](../tests/test_retrieval.py).

For example, seed a heading “# Relay” at 1. With rule confidence 0.8,
Relay → Birch → Redis yields a Redis heading score of
0.8 × (0.70 × 0.8)² × 0.8 = 0.200704. The two relation sources travel with
the trace even when outside the top K. They are not additional ranked hits.

The context builder tries the ranked hits in order, skipping whole lines
that do not fit and reporting every omitted ID. Count Python characters,
including the [ID] label, space and newlines; default 4,096, maximum
1,000,000. Identical text at distinct IDs retains distinct citations.
A zero budget leaves the full evidence response intact. A query is
nonblank and at most 4,096 characters, subject also to MiniLM's token
limit. Recall accepts up to 16 hops and 1,024 seed chunks. Graph caps,
ANN shortfall/fallback and context omissions are separate diagnostics.

## Cost

- For T input characters, N chunks and P distinct term/chunk pairs, expected
  build time O(T + N), space O(N + P) plus vocabulary strings. After
  tokenizing, Q unique query terms, S postings visited and M distinct
  matches cost O(Q log(Q+1) + S + M log(W+1)) including heap ranking.
  Scratch O(Q + M + W); a common term can still touch every chunk.
- Up to three lists of W entries: each fusion takes O(W log(W+1)) time
  and O(W) space. [Vector](adr-004-vectors.md) and [graph](adr-002-graph.md)
  costs are additional. Graph heap work depends on scanned layered edges
  and seeds, not just distinct entities. With H hops, attribution needs
  O(K(H+1)) path/seed/hit references and at most that many indexed SQL
  lookups, cached per distinct ID for the request, plus text output.

## Controlled synthetic evaluation

[Script](../bench/hybrid_smoke.py) · [Raw rows and configuration](../bench/hybrid_smoke.json).
Eight original service groups, one chunk per source, 32 notes. Rules v1
found mentions in 24/32 sources and 24 relations. Eight operational notes
are distractors. Questions and gold keys are not ingestion inputs. No tuning,
no ANN or fallback. All modes share generation 32, K=5 and W=30.
Four single-hop and four two-hop queries, plus a separate unanswerable query.
Only ranked hits count, not incidental citations in graph traces.

| Mode | Single recall / MRR | Two-hop recall | Both sources | Two-hop MRR | Warm p50/p95 ms |
|---|---:|---:|---:|---:|---:|
| lexical | 4/4 / .833 | 5/8 | 1/4 | .875 | 0.077 / 0.110 |
| dense | 4/4 / .875 | 4/8 | 0/4 | .750 | 16.899 / 19.970 |
| dense_lexical | 4/4 / .875 | 4/8 | 0/4 | .875 | 17.925 / 22.317 |
| dense_graph | 4/4 / 1.000 | 5/8 | 1/4 | 1.000 | 17.976 / 25.144 |
| hybrid | 4/4 / .875 | 5/8 | 1/4 | 1.000 | 18.011 / 22.316 |

Single-hop all-support was 4/4 for every mode. MRR measures the first
support only: hybrid ranked a support first on every two-hop query but
missed the second on three. Hybrid and lexical completed Quartz; dense_graph
completed Beacon instead. For Relay, hybrid returned routing but missed
Birch/storage. On the unanswerable query lexical returned nothing; all
dense modes returned five unrelated chunks. There is no calibrated abstention.

End-to-end warm recall including query encoding where applicable, one warmup
pass then three fixed-order repeats of all nine queries (27 timings per mode).
WSL2 Linux, i7-1255U, about 7.6 GiB visible RAM, Python 3.12.16, NumPy 2.2.6,
pinned CPU MiniLM, OMP and OpenBLAS threads set to one. The fixture is too
small and regular for general conclusions. These are supporting-source
metrics, not ANN overlap, answer accuracy or public benchmark results.
