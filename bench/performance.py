"""Scale on synthetic vectors; lifecycle and stage probes on real MiniLM notes."""

import cProfile
import json
import pstats
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore
from mnemograph.embeddings import MiniLM, encode, normalize
from mnemograph.vector import LSHConfig, VectorIndex

from .measure import environment, model_versions, percentiles, timed

SEED, DIM, K = 8042, 384, 5
SIZES = (1000, 5000, 20000)
N_QUERIES, REPEATS = 64, 3


def profile_scan(index, queries):
    profiler = cProfile.Profile()
    with profiler:
        for query in queries:
            index.search(query, K)
    stats = pstats.Stats(profiler)
    rows = []
    for (file, line, name), (_, calls, own, cumulative, _) in stats.stats.items():
        if name in ("search", "_rank", "_offer", "stack", "einsum"):
            rows.append(
                {
                    "function": f"{Path(file).name}:{line}:{name}",
                    "calls": calls,
                    "self_ms": own * 1000,
                    "inclusive_ms": cumulative * 1000,
                }
            )
    return {"queries": len(queries), "total_ms": stats.total_tt * 1000, "functions": rows}


def build_index(rows):
    index = VectorIndex(DIM)
    for i, vector in enumerate(rows, 1):
        index.insert(i, vector)
    return index


def vector_only(rows):
    # Reference cost without projections/buckets. VectorIndex always builds both.
    return {i: normalize(v, (DIM,)) for i, v in enumerate(rows, 1)}


def overhead(index):
    # IDs are shared with the vector map; list allocations include ID pointers.
    tables = index._tables
    return (
        index._planes.nbytes
        + sys.getsizeof(tables)
        + sum(
            sys.getsizeof(table)
            + sum(sys.getsizeof(key) + sys.getsizeof(ids) for key, ids in table.items())
            for table in tables
        )
    )


def sweep(rows, queries):
    baseline, base_ms = timed(vector_only, rows)
    index, build_ms = timed(build_index, rows)
    assert len(baseline) == index.stats()["vectors"]
    del baseline
    samples = []
    for repeat in range(REPEATS + 1):
        for i, query in enumerate(queries):
            results = {}
            for ann in (bool((i + repeat) % 2), not (i + repeat) % 2):
                results[ann] = timed(index.search, query, K, use_ann=ann, exact_fallback=False)
            exact, exact_ms = results[False]
            approx, ann_ms = results[True]
            expected = [h.chunk_id for h in exact.hits]
            found = [h.chunk_id for h in approx.hits]
            assert not approx.fallback and len(found) == len(set(found))
            assert all(1 <= i <= len(rows) for i in found)
            assert list(approx.hits) == sorted(approx.hits, key=lambda h: (-h.score, h.chunk_id))
            if not repeat:
                samples.append(
                    {
                        "query": i,
                        "exact": expected,
                        "lsh": found,
                        "matches": len(set(found).intersection(expected)),
                        "candidates": approx.candidate_count,
                        "unique": approx.unique_seen,
                        "scans": approx.scanned,
                        "probes": approx.probes,
                        "caps": approx.truncated,
                        "shortfall": approx.shortfall,
                        "exact_ms": [],
                        "lsh_ms": [],
                    }
                )
            else:
                sample = samples[i]
                assert sample["exact"] == expected and sample["lsh"] == found
                sample["exact_ms"].append(exact_ms)
                sample["lsh_ms"].append(ann_ms)
    matches = sum(s["matches"] for s in samples)
    total = len(samples) * min(K, len(rows))
    timings = {
        key: percentiles(x for s in samples for x in s[key]) for key in ("exact_ms", "lsh_ms")
    }
    counts = {
        key: percentiles(s[key] for s in samples) for key in ("scans", "candidates", "unique")
    }
    return {
        **index.stats(),
        "lsh_estimated_extra_bytes": overhead(index),
        "reference_vector_map_ms": base_ms,
        "combined_build_ms": build_ms,
        "matches": matches,
        "total": total,
        "recall": matches / total,
        "p50_p95": {**timings, **counts},
        "capped": sum(bool(s["caps"]) for s in samples),
        "profile": profile_scan(index, queries[:10]) if len(rows) == max(SIZES) else None,
        "rows": samples,
    }


class MeasuredEngine(MemoryEngine):
    """Observe the existing post-commit hook, not SQL or model time."""

    def _apply_delta(self, *args):
        _, self.delta_ms = timed(super()._apply_delta, *args)


def maintenance(path):
    provider = MiniLM()
    config = DatabaseConfig(path)
    _, load = timed(encode, provider, ["Startup probe."])
    with SQLiteMemoryStore(config) as store:
        engine = MeasuredEngine(store, provider=provider)
        writes = []
        for i in range(200):
            _, elapsed = timed(engine.remember, str(i), f"Worker{i} uses Cache{i % 10}.")
            writes.append(elapsed)
    with SQLiteMemoryStore(config) as store:
        engine, reopen = timed(MeasuredEngine, store, provider=provider)
        with store._mutex:
            _, graph = timed(engine._current_graph, store.stats().generation)
        samples = []
        for i in range(21):
            query = f"Worker{i}"
            receipt, write = timed(engine.remember, str(i), f"Worker{i} depends on Router{i % 5}.")
            with store._mutex:
                snapshot, lazy = timed(engine._current_graph, receipt.generation)
            result, recall = timed(engine.recall, query)
            with store._mutex:
                vector, inference = timed(encode, provider, [query])
                _, scan = timed(engine._index.search, vector[0], 30)
                _, walk = timed(snapshot.expand, {h.chunk_id: h.score for h in result.seeds})
            del snapshot
            generation, full = timed(engine.rebuild_indexes)
            assert receipt.changed and generation == result.generation
            assert engine.recall(query) == result
            sample = {
                "replace_ms": write,
                "delta_ms": engine.delta_ms,
                "graph_refresh_ms": lazy,
                "delta_plus_graph_ms": engine.delta_ms + lazy,
                "full_ms": full,
                "hybrid_ms": recall,
                "encode_ms": inference,
                "dense_ms": scan,
                "expand_ms": walk,
            }
            if i:
                samples.append(sample)
    return {
        "first_encode_ms": load,
        "initial_ingest_ms": writes,
        "engine_reopen_ms": reopen,
        "first_graph_ms": graph,
        "warmup_edits": 1,
        "p50_p95": {key: percentiles(s[key] for s in samples) for key in samples[0]},
        "rows": samples,
    }


def run():
    rng = np.random.default_rng(SEED)
    vectors = rng.standard_normal((max(SIZES), DIM), dtype=np.float32)
    queries = rng.standard_normal((N_QUERIES, DIM), dtype=np.float32)
    report = {
        "environment": environment(),
        "packages": model_versions(),
        "seed": SEED,
        "distribution": "iid Gaussian float32; normalized on insert/search",
        "dimension": DIM,
        "k": K,
        "lsh": asdict(LSHConfig()),
        "fallback": False,
        "warmups": 1,
        "repeats": REPEATS,
        "queries": N_QUERIES,
        "scale": [sweep(vectors[:n], queries) for n in SIZES],
        "maintenance_model": asdict(MiniLM.identity),
    }
    with TemporaryDirectory() as directory:
        report["maintenance"] = maintenance(Path(directory) / "test.db")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
