# M3 decision: validate source spans, resolve locally, commit once

## Inputs and evidence

[MemoryEngine.remember](../src/mnemograph/ingestion.py) uses caller assertions
**instead of** rules if supplied. An empty tuple pair means "index no facts".
Otherwise a versioned [extractor](../src/mnemograph/extraction.py) reads the
original document once, not once per overlapping window. Both paths use the
same validation. No model, remote call or fallback on extraction failure.

- The default window is 150 whitespace tokens with 20 tokens of overlap.
  Choose the last paragraph break in the latter half, otherwise the last
  sentence end there, otherwise the full window. Overlap cannot exceed half
  the window, so each cut advances. Split unbroken runs into pieces of up to
  128 characters. A 4,096-character hard boundary resets overlap. Whitespace
  outside windows is omitted; every chunk equals raw_text[start:end].
  These are Python character indices, not byte, grapheme or model token counts.
  Chunking does not enforce subword limits. The [encoder](adr-004-vectors.md)
  rejects over-limit inputs rather than silently truncating them.
- Rules recognize "# Relay" and "Title: Relay" headings or capitalized names
  around uses, works on, depends on, authored by, located in. Spaces in these
  predicates become underscores. Names contain one to four words; each must
  start uppercase. Periods, question marks, exclamation marks and newlines
  separate statements; questions and exclamations are skipped. A rule labels
  both endpoints as components with heuristic confidence 0.8. Dotted names,
  negation, hypothetical statements and people are not reliably interpreted.
  A literal quote proves occurrence, not truth. Use structured input for kinds,
  contexts and aliases; a rule can yield no facts.
- Defaults: 2,000,000 UTF-8 text bytes, 10,000 chunks, 512 mention keys,
  256 relations, 128 characters per surface and normalized name. Check unique
  keys, allowlisted predicates, confidence in (0,1], literal offsets and both
  referenced endpoint spans inside each quote. Reject a span that no chunk
  contains. Record each containing chunk, not just the first. Sorted starts
  and ends let two binary searches find this contiguous range.
- For N characters, C chunks and F assertions, fixed window and field limits
  give O(N + C + F log(2+C) + F log(2+F)) preparation time including sorting,
  plus emitted text. Pending token storage is bounded by the window; prepared
  chunks and facts take O(C + F) records plus their strings.

## Identity and conservative matching

[Resolution](../src/mnemograph/entities.py) keeps the literal spelling but
applies NFKC, casefold and whitespace collapse to name and kind keys. Context
is opaque and case-sensitive. An unkeyed person gets a distinct ID
(needs_context). A trusted alias_of names a primary mention in this request
with matching kind and context; chains and cycles are invalid. It adds an
alias, never rewrites all references to an existing entity.

1. Seek the first entity for an exact alias, then seek a greater ID under
   the same key. Repeated support for one ID is not ambiguity. Multiple IDs
   mean create a separate entity, not "choose the oldest".
2. On a miss, only component, technology, service or project names of at
   least 12 characters can match fuzzily. Look up the three-character prefix
   within kind and context using a SQLite expression index. Read at most 65
   rows: on overflow create a separate entity without scoring a partial set.
   Compare only canonical names with unique surviving alias support and the
   same nonletter sequence. Thus MigrationWorker1 and MigrationWorker2 stay
   distinct despite high similarity. Learned typos support exact lookup but
   cannot become additional fuzzy anchors. If the original spelling loses
   support, [schema v4](adr-006-lifecycle.md) promotes a surviving alias.
3. For prefixes of lengths i and j, D(i,0)=i and D(0,j)=j. Take the minimum
   of D(i-1,j)+1 (delete), D(i,j-1)+1 (insert), D(i-1,j-1)+[aᵢ ≠ bⱼ]
   (substitute or match). Keep only previous and current rows, shorter name
   across columns: O(mn) time, O(min(m,n)) working space for nonempty names.
   The edit script is not retained. With A alias rows, E entities and B ≤ 64
   candidates of length at most L, indexed resolution per mention costs
   O(log(2+E) + (B+1) log(2+A) + B L²) for bounded keys, excluding writes.
4. Score 1 - distance/max(m,n). Require ≥0.92 and a gap ≥0.08 over the
   runner-up, even if that runner-up fails the threshold. Use fractions to
   preserve inclusive boundaries. Observabilitx vs Observability scores
   12/13, enough alone. A tie creates a distinct entity. Avoid fuzzy reuse if
   the winning canonical spelling occurs in the same document. Reject a
   relation if two differently named primary endpoints collapse to one ID.
   Inspect store.resolutions(source_key) for each decision and chunk.

The thresholds are heuristics, not probabilities. Prefix errors and crowded
buckets miss matches; similar real names in separate documents can still
collide. Prior sources affect resolution. Exact-only matching would be cheaper
and avoid fuzzy false positives but disconnect misspelled mentions.

## Atomicity

Schema v2 migrates existing v1 data without resetting generation. Legacy
manual entities have NULL context and no inferred identity. The store checks
source key, text digest and versioned identity (mode, chunk settings and
canonical sorted assertions) before replacing anything. Reordering assertions
or using 1 instead of 1.0 confidence does not create a revision.

Under the owner lock, one BEGIN IMMEDIATE encloses document/revision, chunks,
resolution, aliases with source offsets, mentions, directed triples, evidence
and a single generation increment. A retry is a no-op. On replacement, chunk
deletion removes aliases before the legacy SET NULL action, then support,
then mentions. Only unsupported managed edges and unreferenced managed nodes
are pruned. IDs without surviving support may change on replacement. Per
chunk keep maximum confidence per mention surface/entity and per triple, with
the winning quote offsets. Different sources keep different supporting chunks.

A statement or COMMIT failure rolls back the transaction. Tests inject both
an error after evidence insertion and a deferred foreign key failure. See
[lifecycle](adr-006-lifecycle.md) for current cache invalidation and rebuilds.
See [ingestion tests](../tests/test_ingestion.py) and
[resolver tests](../tests/test_entities.py).
