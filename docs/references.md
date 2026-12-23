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
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019):
  saturation and length normalization. MnemoGraph indexes chunks and uses
  positive log-one-plus IDF and unique query terms.
- Cormack, Clarke and Buettcher, [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114):
  combine rank positions rather than comparing unlike score scales. The seed
  pass and final channel assembly are separate in MnemoGraph.
- SQLite [total changes](https://www.sqlite.org/c3ref/total_changes.html) and
  [triggers](https://www.sqlite.org/lang_createtrigger.html): transaction-local
  change detection and source-backed cleanup. The committed generation is
  persisted separately, not inferred from a connection counter on restart.
- [Official MCP Python SDK v1](https://github.com/modelcontextprotocol/python-sdk/tree/v1.30.0):
  checked installed 1.30.0 server, stdio and client API documentation;
  initialized real SDK sessions, listed tools and called them over pipes.
- [FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/),
  [custom request classes](https://fastapi.tiangolo.com/how-to/custom-request-and-route/)
  and [Uvicorn settings](https://uvicorn.dev/settings/): typed synchronous
  routes, bounded JSON bodies and a single local process.
- [Engrava](https://github.com/sovantica/engrava) and
  [LightRAG](https://arxiv.org/abs/2410.05779): conceptual comparisons for
  embedded memory and graph-assisted retrieval. No imported implementation
  or performance figures.
- Yang et al., [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/)
  (EMNLP 2018). [Project and license](https://hotpotqa.github.io/),
  [distractor validation mirror](https://huggingface.co/datasets/hotpotqa/hotpot_qa).
  HotpotQA and its processed Wikipedia material are distributed under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  The evaluation selects questions, prefixes sentences with titles and
  remaps supporting annotations to numeric paragraph/sentence positions.
  No article text, questions, answers or weights are bundled. The remapped
  HotpotQA annotations in [these results](../bench/results/distractor.json)
  retain CC BY-SA 4.0; this does not license the project code.
