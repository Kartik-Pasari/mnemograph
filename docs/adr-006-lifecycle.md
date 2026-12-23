# M6 decision: one committed generation, private incremental indexes

This supersedes the full-refresh policy in [M4](adr-004-vectors.md) and
[M5](adr-005-retrieval.md). SQLite remains the only durable index source.
Several engines may share **one** store and its RLock, not competing
connections. The adjacent advisory file lock only coordinates cooperating
owners. Arbitrary SQL writers bypass this protocol.

At open, resolve the path once for SQLite, WAL and the lock, except for
`:memory:`. A symlink and its target therefore contend for the same lock.
Hard links have no unique canonical path. Reject existing files with multiple
links rather than risk two sets of journal files. This check assumes a trusted
local directory: it does not prevent concurrent relinking, lock removal,
file replacement or access through unrelated mount namespaces.

## A replacement, step by step

1. Prepare and validate the source as in [M3](adr-003-ingestion.md).
   Under the store lock, reject an open transaction or dirty engine. Compare
   both cache stamps to SQLite. If another engine or low-level store write
   advanced generation, reconstruct from SQL **before** applying another delta.
   No missed-delta log or engine registry. A provider-bound engine must still
   match the model; use a providerless engine for independent lexical access.
2. Read the source's old chunk IDs. A canonical duplicate returns its original
   IDs and generation without encoding or touching the indexes. The low-level
   store also validates literal source slices and compares the ordered chunk
   definitions, including offsets, before accepting a retry. Otherwise encode
   before BEGIN. Check generation again after inference: a callback can
   re-enter an RLock even though other threads cannot enter.
3. Replace rows in one transaction. Preserve document ID, increment revision,
   allocate fresh chunk IDs. Deleting chunks cascades to vectors, removes
   aliases, mentions and support, and prunes only unsupported managed facts.
   Schema v3 adds an endpoint check after managed relation deletion: manually
   attached evidence may outlive both endpoint mentions. The migration installs
   the trigger without changing data generation or rewriting historical rows.
   Manual entities and unmanaged triples remain legal.
4. The transaction helper compares the connection's total changes before and
   after the body, not the last statement's row count. Bump generation **once**
   inside a changed transaction, regardless of cascades. An aborted statement
   or failed COMMIT rolls back the stamp too. The next transaction samples a
   new baseline; total changes itself is not a durable generation.
5. Only after COMMIT, close the engine's dirty gate and invalidate its graph.
   Require the immediate predecessor generation. Remove old IDs via reverse
   term lists and the stored vectors' hashes. Insert new text and read back
   just the new committed vectors through the same decoder as a fresh build.
   Stamp both caches, then reopen the gate under the lock. No full copy of
   either index per edit. A missing forget key raises DocumentNotFoundError
   without advancing generation.

Example: sources A and B support Relay → Cache at 0.8 and 0.3. Replacing A
with unrelated text retires only A's IDs. The next graph query sees the same
edge at 0.3 citing B. Forgetting B drops the managed edge and any now-unused
endpoints. Deletion is logical, not secure erasure of disk pages or old results.

## Managed names after deletion (schema v4)

Removing the last alias with the exact displayed spelling promotes the oldest
remaining alias by ID, including its normalized key. This happens inside the
delete or replacement transaction, before resolving new facts. A case variant
can preserve identity but not the deleted display spelling. Surviving edges,
entity IDs and historical resolution decisions do not change. A managed
endpoint kept alive only by manual support is displayed as `[unnamed]` with
an empty lookup key; manually created entities are not relabeled.

The new spelling becomes the sole canonical fuzzy anchor, subject to the
usual uniqueness checks. Names can therefore drift across successive removals;
use explicit contexts for distinct services. The alias spelling index supports
the literal check, and the entity index orders aliases by row ID within each
entity. Opening a v2/v3 database repairs previously unsupported names in the
migration transaction and advances generation once if any names changed.
Older binaries reject v4. Back up existing databases before upgrading.

## Graph and recovery

A removed source may change the winning edge weight, citation, tie ordering,
both adjacency directions and both mention maps. Rather than maintaining
all these dependencies separately, discard the snapshot in O(1) reference
updates (releasing the old objects can take linear time). Build from supported
rows on the next graph request, once per queried generation. Multiple writes
can share that cost. A failed graph read raises and can be retried; it never
falls back to an earlier graph. Explicit rebuild also constructs the graph.

- An exception during post-commit delta application or publication of a new
  model raises **CommittedIndexError** with the durable generation and chained
  cause. Do not assume rollback. A dirty engine rejects retrieval and ordinary
  mutations. Other engines independently check SQLite.
- **rebuild_indexes()** builds fresh local objects and swaps only after
  validation. It does not encode, change generation or fix damaged SQL rows.
  A failed repair stays dirty. Reopening also starts from SQL, not cached
  objects. No dirty flag needs persisting, even if the process dies after COMMIT.
- **reindex_embeddings(provider)** explicitly encodes every active chunk in
  ID order, at most 32 per batch. Validate shape, identity, finite nonzero
  vectors and generation; stage normalized little-endian float32 bytes before
  opening the transaction. Swap the binding and rows together, never individual
  model generations. Identical binding and bytes skip the write. This works
  from a providerless engine, including on incomplete or corrupt collections.
  On success the initiating engine uses the new provider; stale peers with
  incompatible identities must reopen with the matching provider. Reindexing
  never changes source keys, revisions, chunk offsets or assertions.

## Costs and evidence

For C removed plus added chunks, T new characters and U removed term/chunk
pairs, expected sparse maintenance is O(C + T + U). Dense maintenance costs
O(C L b d + S) for L tables of b planes in dimension d, where S is the sum
of bucket lengths inspected or shifted on removal (up to O(C L N) for N
active chunks). Increasing IDs append on insert. Add indexed SQL reads,
writes, resolution and inference separately. The graph takes linear space
in entities, supported edges, evidence and mentions; after SQL grouping,
build time is linear plus the sum of m log(m+1) over sorted lists of size m.
See [graph details](adr-002-graph.md).

A full reconstruction reads all text and vectors, O(total characters + N +
N L b d) for nonempty dense collections, plus graph costs when requested.
Full reindex also stages O(Nd) bytes and runs inference. Rebuild can hold
two cache sets. Frequent alternating writers can force repeated full builds;
a durable change log would reduce that cost but add retention, replay and
gap handling. All these operations block other store users.

[Lifecycle tests](../tests/test_lifecycle.py) compare live postings, lengths,
vectors, sorted buckets, exact and approximate results and cited paths to a
new engine after each of 100 seeded operations. This checks maintenance, not
ranking quality or extraction truth. SQL assertions and targeted fault tests
cover shared support, rollback, incompatible models and dirty recovery.
