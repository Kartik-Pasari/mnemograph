# Design references

Conceptual context, not sources of code, fixtures or performance claims:

- [SQLite foreign keys](https://www.sqlite.org/foreignkeys.html) and
  [transactions](https://www.sqlite.org/lang_transaction.html): source rows
  cascade independently of the derived graph.
- [Graphiti](https://github.com/getzep/graphiti): provenance in a changing
  graph. Here a relation is traversable only while a source chunk supports it;
  there is no temporal query engine.
- [HippoRAG](https://arxiv.org/abs/2405.14831): graph-assisted multi-hop
  retrieval. MnemoGraph uses a bounded maximum-product walk, not PageRank.
- Python 3.12 [deque](https://docs.python.org/3.12/library/collections.html#collections.deque)
  and [heapq](https://docs.python.org/3.12/library/heapq.html): standard
  queue and heap primitives for our traversals.
- Python 3.12 [Unicode normalization](https://docs.python.org/3.12/library/unicodedata.html#unicodedata.normalize)
  and [case folding](https://docs.python.org/3.12/library/stdtypes.html#str.casefold):
  build lookup keys independently of the source text and offsets.
- SQLite [indexes on expressions](https://www.sqlite.org/expridx.html):
  the resolver uses the same prefix expression in its query and index.
- Wagner and Fischer, [The String-to-String Correction Problem](https://doi.org/10.1145/321796.321811):
  minimum edit cost on prefixes. Our unit-cost implementation retains two
  rows and is tested against a separate full matrix.
