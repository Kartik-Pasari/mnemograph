"""Controlled rule-extraction comparison; no model download or parameter search."""

import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np

from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore
from mnemograph.embeddings import MiniLM
from mnemograph.graph import Limits

# Original synthetic notes. The builder takes neither questions nor supporting labels.
SYSTEMS = (
    ("Relay", "Birch", "Redis", "Dublin"),
    ("Quartz", "Nimbus", "Postgres", "Oslo"),
    ("Beacon", "Cedar", "Kafka", "Madrid"),
    ("Orchid", "Atlas", "RabbitMQ", "Lima"),
    ("Coral", "Delta", "Cassandra", "Taipei"),
    ("Comet", "Ash", "MongoDB", "Paris"),
    ("Harbor", "Flint", "SQLite", "Berlin"),
    ("Frost", "Spruce", "Nats", "Rome"),
)
MODES = ("lexical", "dense", "dense_lexical", "dense_graph", "hybrid")
K, WINDOW = 5, 30
LIMITS = Limits()


def populate(engine):
    for app, worker, database, city in SYSTEMS:
        engine.remember(f"{app}/routing", f"{app} depends on {worker}.")
        engine.remember(f"{worker}/storage", f"{worker} uses {database}.")
        engine.remember(f"{worker}/region", f"{worker} located in {city}.")
        engine.remember(f"{app}/ops", f"{app} storage and region health checks run hourly.")


CASES = (
    ("What does Relay depend on?", ("Relay/routing",)),
    ("Which database does Nimbus use?", ("Nimbus/storage",)),
    ("Where is Cedar based?", ("Cedar/region",)),
    ("Which service is required by Frost?", ("Frost/routing",)),
    ("Which datastore is used by Relay's dependency?", ("Relay/routing", "Birch/storage")),
    ("Where is the worker behind Quartz located?", ("Quartz/routing", "Nimbus/region")),
    ("What storage does the component behind Beacon use?", ("Beacon/routing", "Cedar/storage")),
    ("Which city hosts Orchid's dependency?", ("Orchid/routing", "Atlas/region")),
    ("Who approved the lunar migration?", ()),
)


def main():
    provider = MiniLM()
    with SQLiteMemoryStore(DatabaseConfig(Path(":memory:"))) as store:
        engine = MemoryEngine(store, provider=provider)
        populate(engine)
        stats = store.stats()
        coverage = sum(
            bool(store.resolutions(f"{name}/{key}"))
            for app, worker, _, _ in SYSTEMS
            for name, key in (
                (app, "routing"),
                (worker, "storage"),
                (worker, "region"),
                (app, "ops"),
            )
        )
        report = {
            "model": asdict(provider.identity),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "threads": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "store": asdict(stats),
            "sources_with_mentions": coverage,
            "extractor": engine.extractor.identity,
            "k": K,
            "window": WINDOW,
            "limits": asdict(LIMITS),
            "use_ann": False,
            "modes": {},
        }
        for mode in MODES:
            rows = []
            for query, gold in CASES:
                result = engine.recall(query, K, mode, window=WINDOW, limits=LIMITS)
                assert result.generation == stats.generation
                keys = [h.source_key for h in result.hits]
                ranks = [r for r, key in enumerate(keys, 1) if key in gold]
                rows.append(
                    {
                        "query": query,
                        "gold": gold,
                        "retrieved": keys,
                        "matches": len(ranks),
                        "rr": 1 / ranks[0] if ranks else 0,
                        "truncated": result.graph_truncated,
                        "fallback": bool(result.dense_search and result.dense_search.fallback),
                        "warm_ns": [],
                    }
                )
            for _ in range(3):
                for row in rows:
                    start = perf_counter_ns()
                    result = engine.recall(row["query"], K, mode, window=WINDOW, limits=LIMITS)
                    row["warm_ns"].append(perf_counter_ns() - start)
                    assert [h.source_key for h in result.hits] == row["retrieved"]
            summary = {}
            for hops in (1, 2):
                group = [r for r in rows if len(r["gold"]) == hops]
                matched = sum(r["matches"] for r in group)
                total = hops * len(group)
                summary[str(hops)] = {
                    "matches": matched,
                    "total": total,
                    "recall": matched / total,
                    "all_support": mean(r["matches"] == hops for r in group),
                    "mrr": mean(r["rr"] for r in group),
                }
            times = [ns / 1e6 for row in rows for ns in row["warm_ns"]]
            report["modes"][mode] = {
                "summary": summary,
                "p50_p95_ms": np.percentile(times, [50, 95]).tolist(),
                "rows": rows,
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
