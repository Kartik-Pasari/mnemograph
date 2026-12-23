# M4 decision: exact by default, LSH as an explicit candidate generator

## From text to a committed generation

The [encoder boundary](../src/mnemograph/embeddings.py) separates optional
inference from storage. Pass a provider explicitly; otherwise existing
graph-only workflows need neither NumPy nor a model. MiniLM loads once per
provider on first use from a pinned local snapshot, on CPU. The model ID,
revision, preprocessing version (including library versions) and dimension
form one identity. Equal dimensions alone do not make vector spaces compatible.

1. Prepare source-backed chunks as before. Under the owner lock, skip exact
   retries. Encode at most 32 texts per batch before BEGIN. MiniLM counts
   WordPieces on stripped input with special tokens and truncation disabled.
   Reject over 256 rather than silently losing suffixes or changing evidence
   offsets. Whitespace token counts cannot predict subword expansion. This
   doesn't prevent the tokenizer mapping unfamiliar strings to unknown tokens.
2. Reject bad shapes, non-real, nonfinite or zero vectors. Compute norms in
   float64 over float32 inputs. Persist unit vectors as little-endian float32
   alongside chunks and graph evidence in one transaction. The first managed
   dense write binds the store in meta, even across deletion. Existing manual
   rows must match; incomplete collections cannot be searched. No reindex yet.
3. Build a private [index](../src/mnemograph/vector.py) at dense engine open
   and rebuild on demand after generation changes. Read all chunks in ID
   order with a left join so missing rows cannot disappear. Validate identity,
   byte length, dimension, finiteness and unit norm before publication.
   A failed build raises; an older generation cannot satisfy the next search.
   No incremental engine refresh. This costs time under the lock and may
   temporarily hold two indexes. Low-level mutations clear the index stamp.
4. The query uses the same encoder. Return chunk IDs, scores, generation,
   method and work counters, not generated answers or inferred facts.

## Exact and approximate ranking

For unit vectors, cosine is the dot product; scores can be negative. Scan
blocks of 256 rows and keep a min-heap of at most K pairs (score, −ID).
For equal scores on IDs 9 and 2, (score, −9) is worse and evicted first.
Reverse-sort only the survivors. For N rows of dimension d, this costs
O(Nd + N log(K+1)) time and O(256d + K) temporary space. Float32 rounding
can affect near-ties; [tests](../tests/test_vector.py) use a separate
double-precision full-sort oracle and explicit equal-score fixtures.

A random isotropic plane separates two unit vectors at angle θ with
probability θ/π. One sign bit agrees with probability p = 1 − θ/π. With
independent planes, b bits agree with probability p^b; at least one of L
tables matches with probability 1 − (1 − p^b)^L **before** neighboring
probes and caps. More bits make smaller buckets but miss more neighbors.
More tables cost projections and memberships. Near-orthogonal vectors in
high dimensions are particularly hard to distinguish with few bits.

Use L=8 Gaussian tables, b=12, seed 42. Probe every direct hash first,
then flip one bit at a time in table order. At most 104 lookups and 8,192
membership visits, counting repeated IDs. Buckets hold sorted unique IDs:
a scan cut inside a large bucket favors lower IDs, but never needs to sort
or copy the whole bucket. Count collisions per ID. Above 512 unique IDs,
keep the most collisions then lowest IDs using the same bounded heap.
Rerank by exact cosine, not collisions. A cap may drop a good neighbor.

`unique_seen` precedes selection; `candidate_count` follows it. `shortfall`
is max(0, min(K,N) − candidate_count) before fallback. `truncated` lists
work omitted by caps. With explicit exact fallback and positive shortfall,
the full scan replaces the ANN ranking and `fallback` is true. Enough
candidates never guarantees that the true neighbors were found.

ID-ordered build costs O(NLbd); storing rows, planes and memberships costs
O(Nd + Lbd + NL) plus dictionary/list overhead. Arbitrary insertion and
deletion add up to O(LN) shifts in pathological buckets. Delete empty
buckets. Query cost for P probes, S visits, U distinct IDs and C candidates:
O(Lbd + P + S + U log(C+1) + Cd + C log(K+1)) with expected constant-time
dictionary operations, excluding optional full scan. Without caps C can
reach N. Scratch includes O(U + C + Lb) beyond exact ranking.

## Small real-model smoke, not a relevance benchmark

[Script](../bench/ann_smoke.py) and [raw measurements](../bench/ann_smoke.json).
96 original developer notes (8 services × 12 templates), 12 separate
queries never indexed, pinned MiniLM, no tuning, no fallback. Overlap@5 =
sum of intersection sizes / (12 × 5) = **17/60 (28.3%)**. Two queries
had fewer than five candidates; none hit work caps. This measures agreement
with exact neighbors, not evidence relevance or answering accuracy.

One warmup pass then five passes in fixed order (60 timings per method,
exact first), using perf_counter_ns, excluding inference, SQL and build.
Index-only p50/p95: exact **0.113/0.164 ms**, LSH **0.160/0.280 ms**.
Candidate counts 8/17 and membership visits 9/18 (p50/p95). The 104
lookups and projection work did not pay off on this small corpus. Build
5.55 ms; vectors and planes each 147,456 bytes, 768 memberships across
644 buckets, not process RSS. WSL2 Linux x86-64, i7-1255U, about 7.6 GiB
visible RAM, Python 3.12.16, NumPy 2.2.6, CPU Torch 2.16.0, OMP and OpenBLAS
threads set to 1. Timings vary; no speedup or scale claim.
