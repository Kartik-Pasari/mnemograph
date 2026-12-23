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
- [Pinned all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
  (Apache-2.0, weights not distributed here) and [SentenceTransformer API](https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html):
  384 dimensions, 256-token limit, local loading and batch encoding.
- Charikar, [Similarity Estimation Techniques from Rounding Algorithms](https://doi.org/10.1145/509907.509965):
  angular collision probability. The seeded tables, capped probing, membership
  maintenance and reranking here are independent implementations.
