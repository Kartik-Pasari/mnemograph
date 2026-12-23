# M7 decision: one owner, three adapters

The [CLI](../src/mnemograph/cli.py) opens one store and constructs one
MemoryEngine. The same context encloses the lifetime of Uvicorn or the
official stdio server. An adjacent flock excludes other cooperating local
owners, not arbitrary SQL writers. A conflict at startup fails **before**
binding a port or completing a handshake. Use one canonical local path,
never delete the lock, and stop the owner before switching transports.
An HTTP proxy for MCP would allow simultaneous access but require another
running service and a strategy for ambiguous network write failures.

## Request trace and boundaries

1. A client calls recall with query Relay, k=2 and mode hybrid. The
   [HTTP](../src/mnemograph/api.py) handler runs in a worker thread;
   [MCP](../src/mnemograph/mcp_server.py) dispatches via asyncio.to_thread.
   Both use the same [strict request models](../src/mnemograph/contracts.py);
   the CLI uses argparse and calls the same engine without importing web
   dependencies. No transport computes its own matches or ranking.
2. Under the store RLock, the [engine](../src/mnemograph/ingestion.py)
   checks the dirty gate and generation. Dense and lexical hits seed graph
   expansion. An edge Relay → Birch can discover a chunk mentioning Birch.
   The returned hit and the edge's support may be **different chunks**.
   The [ranking decision](adr-005-retrieval.md) defines the channel votes.
3. Frozen results include the generation, source key, revision, chunk ID,
   ranks, scores, graph reasons, cited context and any trace. HTTP uses
   dataclass response schemas. The dense result type lives in dependency-free
   [types](../src/mnemograph/types.py) so even a lexical-only API can resolve
   its OpenAPI schema. MCP returns structured content and JSON text.
4. The read-only [viewer](../src/mnemograph/static/viewer.js) requests a
   separate graph sample and refuses to combine different generations. It
   renders text nodes, not HTML, and never executes evidence. Selecting a
   hit highlights relation IDs, preserves arrow orientation and labels
   backward traversal. Nodes outside the sample use IDs in the path. This
   explains discovery, not factual correctness.

## Contracts, costs and failure modes

- Require exactly one HTTP Host: `localhost`, `127.0.0.1` or `[::1]`, optionally
  with port 1–65535. Reject other hosts with 400 before routing. Docker may
  bind to all interfaces inside the container; publish only on host loopback
  and use a loopback URL. This check is not authentication. Invalid JSON and
  decoding failures use the same redacted 422 contract as schema errors.
- The adapters ingest explicit text through the existing rules; structured
  assertions remain a Python API. Nonblank source keys up to 4,096 UTF-8
  bytes; nonblank text up to 2,000,000 bytes. HTTP requires application/json,
  at most 2,100,000 bytes including escapes, with a 15-second upload deadline.
  Count actual streamed bytes. The SDK parses stdio frames before application
  validation; use a trusted local host. No hard inference deadline or forced
  cancellation of a transaction. A lost reply does not imply rollback.
- Interface default lexical, k=5, range 1–30, query up to 4,096 characters.
  The Python library's default remains hybrid. Model selection is explicit
  and cache-only. Health indicates the dirty gate and configured provider,
  not a model load check. A missing cache never triggers a mock.
- Remember returns document ID, revision, changed and generation. Source
  keys are opaque and may contain slashes. HTTP uses numeric document IDs
  for inspection and deletion. Resolve ID and delete by key under the same
  lock so a concurrent delete/recreate cannot redirect the operation.
- [Failures](../src/mnemograph/interfaces.py) include code, safe message
  and nullable generation. CLI reports operational failures on stderr with
  exit 1; argument syntax exits 2. MCP sets isError. HTTP uses 404 missing,
  409 busy, 408 timeout, 413 oversized body, 422 invalid input, 503 unavailable
  or dirty, 500 unexpected. Do not forward exception details to clients.
  A committed_index_failed response includes the **durable** generation.
  Document reads and counts remain authoritative; subsequent indexed calls
  fail closed. Stop the owner and reopen or [repair](adr-006-lifecycle.md).
  Logical deletion is not erasure. Local access is not authentication.
- Serialization adds O(B) time and space for B bytes of output; context
  limits do not bound the separate evidence fields. Each CLI process pays
  startup reconstruction; one long-lived owner amortizes it but serializes
  engine access. First graph read after mutation pays the full M6 snapshot
  cost. For limit L (default 40, max 100), read L+1 entity rows by ID,
  inspect at most L+1 sorted outgoing edges per visible node, return at
  most L visible directed edges and L nodes, and flag omitted nodes or
  edges. Warm sample O(L²) worst-case time and O(L) extra space. A hub can
  crowd out visible edges; this is not an exhaustive neighborhood query.

## Implementation size

Physical lines including blanks/comments via `wc -l` at M7:

| Scope | Lines |
| --- | ---: |
| Core Python (package excluding five transport modules below) | 2,735 |
| api, cli, contracts, interfaces, mcp_server | 424 |
| Total package Python | 3,159 |
| Static HTML, CSS and JS | 143 |
| Tests including fixtures | 2,385 |
| Scripted MCP example | 53 |

```bash
wc -l src/mnemograph/*.py
wc -l src/mnemograph/{api,cli,contracts,interfaces,mcp_server}.py
wc -l src/mnemograph/static/*
wc -l tests/*.py
wc -l examples/cross_session.py
```
