"""Fixed, exact-search ablation. Run as python -m bench.quality [subset.json]."""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from mnemograph import DatabaseConfig, MemoryEngine, SQLiteMemoryStore
from mnemograph.embeddings import MiniLM, encode
from mnemograph.graph import Limits

from .measure import environment, model_versions, percentiles, timed
from .prepare_hotpot import SEED, SHA256

MODES = ("lexical", "dense", "dense_lexical", "dense_graph", "hybrid")
K, WINDOW, REPEATS = 5, 30, 3
LIMITS = Limits()
APPS = [
    "Aster",
    "Flint",
    "Indigo",
    "Sable",
    "Gale",
    "Volt",
    "Fern",
    "Jet",
    "Pine",
    "Nova",
    "Crane",
    "Wren",
    "Dune",
    "Brook",
    "Elm",
    "Fernwood",
    "Slate",
    "Iris",
    "Kestrel",
    "Pearl",
    "Vesta",
    "Grove",
    "Lark",
    "Vine",
]
WORKERS = [
    "Dahlia",
    "Copper",
    "Lotus",
    "Robin",
    "Granite",
    "Teal",
    "Lilac",
    "Violet",
    "Mint",
    "Osprey",
    "Topaz",
    "Aspen",
    "Maple",
    "Ebony",
    "Amber",
    "Finch",
    "Dusk",
    "Sage",
    "Poppy",
    "Gull",
    "Oak",
    "Coral",
    "Zinc",
    "Larch",
]
STORES = ["Redis", "SQLite", "Postgres", "Kafka", "MariaDB", "Cassandra"]
CITIES = ["Turin", "Perth", "Pune", "Kyoto", "Boston", "Lagos", "Sofia", "Prague"]


def groups():
    order = list(range(len(APPS)))
    random.Random(SEED).shuffle(order)
    return {"dev": order[:8], "held": order[8:]}


def notes(ids):
    for i in ids:
        app, worker = APPS[i], WORKERS[i]
        yield f"{i}/link", f"{app} depends on {worker}."
        yield f"{i}/data", f"{worker} uses {STORES[i % len(STORES)]}."
        yield f"{i}/site", f"{worker} located in {CITIES[i % len(CITIES)]}."
        yield f"{i}/ops", f"{app} database and regional failover checks run daily."
        yield f"{i}/collision", f"{app} Legacy depends on {WORKERS[ids[0]]}."


def questions(ids):
    for i in ids:
        app, worker = APPS[i], WORKERS[i]
        yield f"{i}/direct", f"What does {app} depend on?", [f"{i}/link"]
        yield f"{i}/paraphrase", f"Which city hosts {worker}?", [f"{i}/site"]
        yield (
            f"{i}/storage",
            f"Which database does {app}'s dependency use?",
            [f"{i}/link", f"{i}/data"],
        )
        yield (
            f"{i}/location",
            f"Where is the service behind {app} based?",
            [f"{i}/link", f"{i}/site"],
        )
    charter = "lunar" if ids == groups()["held"] else "maritime"
    yield f"{ids[0]}/unknown-policy", f"Who signed the {charter} charter?", []
    yield f"{ids[0]}/unknown-date", f"When will {APPS[ids[0]]} retire?", []


def sentences(context):
    for p, (title, group) in enumerate(zip(context["title"], context["sentences"], strict=True)):
        for i, text in enumerate(group):
            yield f"{p}/{i}", f"Title: {title}\n{text.strip()}"


def supporting_keys(context, labels):
    titles = context["title"]
    if len(set(titles)) != len(titles):
        raise ValueError("ambiguous title")
    keys = []
    for title, i in zip(labels["title"], labels["sent_id"], strict=True):
        p = titles.index(title)
        if not 0 <= i < len(context["sentences"][p]):
            raise ValueError("unmapped sentence")
        keys.append(f"{p}/{i}")
    if not keys:
        raise ValueError("missing public labels")
    return sorted(set(keys))


def score(gold, ranked):
    facts = set(gold)
    if not facts:
        return {"nonempty": bool(ranked[:K])}
    ranks = [i for i, key in enumerate(ranked[:K], 1) if key in facts]
    hits = len(facts.intersection(ranked[:K]))
    return {
        "matched": hits,
        "recall": hits / len(facts),
        "complete": hits == len(facts),
        "rr": 1 / ranks[0] if ranks else 0,
    }


def build(store, corpus, model):
    # Batch backfill after rule ingestion. No labels, queries, answers or question type.
    engine = MemoryEngine(store)
    for key, text in corpus:
        receipt = engine.remember(key, text)
        if not receipt.changed or len(receipt.document.chunks) != 1:
            raise ValueError("expected one unique chunk per fact unit")
    engine.reindex_embeddings(model)
    engine.rebuild_indexes()
    with store._mutex:
        db = store._require_connection()
        mentions = db.execute("SELECT count(DISTINCT chunk_id) FROM mentions").fetchone()[0]
        edges = db.execute("SELECT count(DISTINCT chunk_id) FROM relation_evidence").fetchone()[0]
    return engine, {**asdict(store.stats()), "with_mentions": mentions, "with_edges": edges}


def evaluate(engine, qid, query, gold, stratum):
    row = {"id": qid, "stratum": stratum, "gold": gold, "modes": {}}
    generation = engine.stats().generation
    for repeat in range(REPEATS + 1):
        # Rotate the first method; never time score computation or validation.
        for mode in MODES[repeat:] + MODES[:repeat]:
            result, ms = timed(engine.recall, query, K, mode, window=WINDOW, limits=LIMITS)
            keys = [h.source_key for h in result.hits]
            assert result.generation == generation
            assert not result.dense_search or not result.dense_search.fallback
            if not repeat:
                row["modes"][mode] = {
                    "ranked": keys,
                    **score(gold, keys),
                    "caps": result.graph_truncated,
                    "graph_votes": sum(h.graph is not None for h in result.hits),
                    "warm_ms": [],
                }
            else:
                record = row["modes"][mode]
                assert record["ranked"] == keys
                record["warm_ms"].append(ms)
    return row


def summarize(rows):
    summary = {}
    for group in sorted({r["stratum"] for r in rows}):
        subset = [r for r in rows if r["stratum"] == group]
        stats = summary[group] = {
            "questions": len(subset),
            "facts": sum(len(r["gold"]) for r in subset),
        }
        for mode in MODES:
            runs = [r["modes"][mode] for r in subset]
            samples = [x for r in runs for x in r["warm_ms"]]
            metrics = stats[mode] = {
                "p50_p95_ms": percentiles(samples),
                "caps": dict(Counter(c for r in runs for c in r["caps"])),
                "queries_with_graph_votes": sum(bool(r["graph_votes"]) for r in runs),
            }
            if not stats["facts"]:
                metrics["nonempty"] = sum(r["nonempty"] for r in runs)
                continue
            metrics.update(
                matched=sum(r["matched"] for r in runs),
                macro_recall=mean(r["recall"] for r in runs),
                all_support=mean(r["complete"] for r in runs),
                complete=sum(r["complete"] for r in runs),
                mrr=mean(r["rr"] for r in runs),
            )
        if stats["facts"]:
            delta = np.array(
                [
                    r["modes"]["hybrid"]["recall"] - r["modes"]["dense_lexical"]["recall"]
                    for r in subset
                ]
            )
            samples = np.random.default_rng(SEED).choice(delta, (10000, len(delta))).mean(axis=1)
            stats["hybrid_minus_dense_lexical"] = {
                "mean": float(delta.mean()),
                "paired_bootstrap_95": np.percentile(samples, [2.5, 97.5]).tolist(),
                "wins": int(sum(delta > 0)),
                "losses": int(sum(delta < 0)),
            }
    return summary


def run(path):
    model = MiniLM()
    _, first_ms = timed(encode, model, ["Startup probe."])
    report = {
        "environment": environment(),
        "packages": model_versions(),
        "model": asdict(model.identity),
        "first_encode_ms": first_ms,
        "seed": SEED,
        "k": K,
        "window": WINDOW,
        "limits": asdict(LIMITS),
        "bm25": [1.2, 0.75],
        "rrf_c": 60,
        "decay": 0.70,
        "reverse": 0.85,
        "extractor": "rules:v1",
        "ann": False,
        "fallback": False,
        "warmups": 1,
        "repeats": REPEATS,
        "splits": {},
    }
    if path:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != "7f0f4f77a8f6bff4bacd6eb65b24ee37419a8c28112c99fdbf716e0e31494c4a":
            raise ValueError("expected the frozen subset from prepare_hotpot")
        splits = json.loads(data)
        report.update(
            dataset="HotpotQA distractor validation",
            parquet_sha256=SHA256,
            subset_sha256=digest,
        )
        titles = [
            {t for r in splits[s].values() for t in r["context"]["title"]} for s in ("dev", "held")
        ]
        if set(splits["dev"]) & set(splits["held"]) or titles[0] & titles[1]:
            raise ValueError("public split leakage")
        report["shared_titles"] = 0
    else:
        report["dataset"] = "synthetic"
        splits = groups()
    for split in ("dev", "held"):
        rows, builds = [], []
        if path:
            for qid, item in splits[split].items():
                with SQLiteMemoryStore(DatabaseConfig(":memory:")) as store:
                    (engine, counts), ms = timed(build, store, sentences(item["context"]), model)
                    builds.append({"id": qid, **counts, "build_ms": ms})
                    gold = supporting_keys(item["context"], item["supporting_facts"])
                    rows.append(evaluate(engine, qid, item["question"], gold, "multi"))
        else:
            ids = splits[split]
            with SQLiteMemoryStore(DatabaseConfig(":memory:")) as store:
                (engine, counts), ms = timed(build, store, notes(ids), model)
                builds.append({**counts, "build_ms": ms})
                for qid, query, gold in questions(ids):
                    rows.append(
                        evaluate(
                            engine, qid, query, gold, ("unknown", "single", "multi")[len(gold)]
                        )
                    )
        report["splits"][split] = {"builds": builds, "summary": summarize(rows), "rows": rows}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subset", nargs="?", type=Path)
    print(json.dumps(run(parser.parse_args().subset), indent=2, allow_nan=False))
