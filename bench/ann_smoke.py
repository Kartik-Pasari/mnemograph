"""Small real-model overlap experiment; not a relevance or scaling benchmark."""

import json
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np

from mnemograph.embeddings import MiniLM, encode
from mnemograph.vector import LSHConfig, VectorIndex

SERVICES = ("Relay", "Maple", "Quartz", "Beacon", "Piper", "Drift", "Orbit", "Finch")
NOTES = (
    "stores retry messages in a durable queue",
    "limits requests per client with a token bucket",
    "keeps database connections in a shared pool",
    "logs slow SQL statements for debugging",
    "renews TLS certificates every month",
    "uses a read replica for dashboard queries",
    "evicts expired session keys from Redis",
    "exports request latency histograms to Prometheus",
    "backs up invoices to object storage nightly",
    "uses a circuit breaker for upstream timeouts",
    "deploys releases to a small canary group first",
    "partitions event history by calendar day",
)
QUERIES = (
    "Where do failed Relay jobs wait?",
    "How does Maple throttle traffic?",
    "Does Quartz reuse database connections?",
    "How can I investigate Beacon query slowness?",
    "When are Piper certificates rotated?",
    "Which database serves Drift reports?",
    "How are old Orbit sessions cleaned up?",
    "Where does Finch send timing metrics?",
    "How often does Relay archive bills?",
    "What happens when Maple dependencies stop responding?",
    "Does Quartz roll out changes gradually?",
    "How is Beacon event data organized?",
)


def main() -> None:
    model = MiniLM()
    corpus = [f"{service} {note}." for service in SERVICES for note in NOTES]
    vectors = encode(model, corpus)
    queries = encode(model, QUERIES)
    k = 5
    config = LSHConfig()
    start = perf_counter_ns()
    index = VectorIndex(model.identity.dimension, config)
    for i, vector in enumerate(vectors, 1):
        index.insert(i, vector)
    build_ns = perf_counter_ns() - start

    def run(query, ann):
        start = perf_counter_ns()
        result = index.search(query, k, use_ann=ann, exact_fallback=False)
        elapsed = perf_counter_ns() - start
        return [h.chunk_id for h in result.hits], result, elapsed

    for query in queries:
        run(query, False)
        run(query, True)
    rows = []
    for repeat in range(5):
        for i, query in enumerate(queries):
            exact, _, exact_ns = run(query, False)
            ann, result, ann_ns = run(query, True)
            assert not result.fallback
            assert len(set(ann)) == len(ann)
            assert all(1 <= chunk_id <= len(corpus) for chunk_id in ann)
            assert list(result.hits) == sorted(result.hits, key=lambda h: (-h.score, h.chunk_id))
            rows.append(
                {
                    "repeat": repeat,
                    "query": i,
                    "exact": exact,
                    "ann": ann,
                    "overlap": len(set(exact) & set(ann)),
                    "candidates": result.candidate_count,
                    "scanned": result.scanned,
                    "truncated": result.truncated,
                    "shortfall": result.shortfall,
                    "exact_ns": exact_ns,
                    "ann_ns": ann_ns,
                }
            )
    metrics = {
        field: np.percentile([r[field] for r in rows], [50, 95]).tolist()
        for field in ("exact_ns", "ann_ns", "candidates", "scanned")
    }
    matches = sum(r["overlap"] for r in rows if r["repeat"] == 0)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": version("torch"),
                "platform": platform.platform(),
                "threads": {
                    key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                },
                "model": asdict(model.identity),
                "config": asdict(config),
                "k": k,
                "fallback": False,
                "queries": QUERIES,
                "stats": index.stats(),
                "build_ns": build_ns,
                "p50_p95": metrics,
                "matches": matches,
                "total": k * len(queries),
                "recall": matches / (k * len(queries)),
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
