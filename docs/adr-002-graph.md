# M2 decision: traverse a committed graph snapshot

**Decision.** Build fresh under the SQLite owner's lock. The read refuses an
open write transaction. Each result carries the snapshot generation. Old
snapshots remain historical, not live views; never combine them with newer
source rows. Full builds block other owner operations but require no cache
invalidation or incremental repair. No migration or inferred relation writes.

An inner join drops unsupported triples. Use the maximum surviving evidence
confidence as weight, preserving separate predicates and alternate support IDs.
Collapse multiple surfaces per entity/chunk by maximum mention confidence.
Sort once by descending confidence then IDs, so a hub does not require a full
sort or scan per visit. Store outgoing, incoming and combined lists; the last
costs extra references but makes a shared degree limit cheap. In combined mode
self-loops appear once, forward. Reverse steps retain the original triple.

**Paths.** BFS defaults to outgoing edges. Mark on enqueue to give each entity
one shortest-hop parent in the selected adjacency. Weighted expansion defaults
to both directions. For normalized seed chunks, take the best chunk score
times mention confidence per entity. Seed ties keep the first in descending
chunk score, ascending ID order. Pop by highest score, fewest hops, then entity
ID. Extend by decay (0.70), weight and, only backwards, a penalty (0.85).
Never replace an equal state score; adjacency ties use neighbor ID then relation ID.
A stale pop costs budget but cannot change a path. Multipliers never exceed one,
so a settled state cannot improve. Different depths have different remaining
budgets; keep both. Parents always reduce depth, even on a cycle.

For example, take A → C (0.2), A → B (1), B → C (1), C → D (1).
With two hops and A at 1, C scores 0.49 via B but 0.14 directly. Only the
latter can reach D (0.098). A visited-by-entity heap would miss D.

**Evidence.** Offer mentions and the final edge's supporting chunks for each
settled state, multiplied by their own confidence. Earlier edges were already
offered at equal or higher prefix scores. Only winning paths per state contribute;
this is not enumeration of every possible citation. Take max per chunk, prefer
fewer hops on ties, then first deterministic discovery. Exclude seed chunks at
depth zero. Follow the candidate's state, not necessarily the endpoint's best
state. Max avoids accumulating repeated walks, unlike summation; it also ignores
corroboration. Personalized PageRank would distribute mass across paths but
would not directly supply this one best bounded explanation.

**Bounds.** Inspect result.truncated for skipped work, not proof of a missing
answer. Depth cuts count even if further edges only lead back. Degree, edge and
node caps apply to both walks. Weighted search accepts up to 1024 input scores,
selects a bounded seed window and limits heap pops, minimum state score, mentions
in either direction and support per edge. These traversal caps can hide a
weak bridge or useful citation. A hub can still crowd out other
results. See [defaults](../src/mnemograph/graph.py) and [tests](../tests/test_graph.py).

**Bounded candidates.** Keep the best K distinct chunks among the evidence
actually inspected, not the first K encountered. The map holds each retained
chunk's strongest score and explanation. A min-heap keyed by (score, −chunk ID)
exposes the weakest score, largest ID on ties. A better late offer evicts that
entry. An equal score for the same ID only changes its explanation if it uses
fewer hops. The cutoff never decreases: a discarded score cannot qualify later,
but a stronger offer for that ID can re-enter. Report max_candidates on either
eviction or rejection of a distinct ID; K = 0 retains no evidence.

Improvements push new keys. Discard obsolete roots before comparing offers.
All obsolete keys for an ID are smaller than its current key, so they leave
before it can be evicted. Rebuild from the map when the heap exceeds 2K keys.
This bounds memory even under repeated improvements. The O(K) rebuild requires
at least K intervening pushes, and each stale key is popped at most once.

**Cost.** With V entities, E supported relations, M distinct mention pairs and
R evidence rows, indexes use O(V + E + M + R) space. After SQL grouping, build
time is linear plus the sum of O(d log d) over sorted lists of length d.
BFS takes O(reached nodes + scanned edges) time and O(reached nodes) space.
After seed selection, for S initial states, F scanned layered edges, L mention
and support entries inspected and C ≤ K retained chunks, weighted time is
O((S + F) log(2 + S + F) + L log(2 + K) + C log(2 + C)). This includes amortized
O(log(2 + K)) per offer and sorting the final C hits. The pool uses O(K) space,
independent of the number of offers. Total space is O((H + 1)V + F + K)
for hop limit H; F is at most 2HE before scan caps. Reconstructing a path of h
steps takes O(h) time and output space.
