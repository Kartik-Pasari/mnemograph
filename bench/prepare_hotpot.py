"""Optional, isolated Parquet conversion. No model, inference or network calls."""

import hashlib
import json
import random
import sys
from pathlib import Path

SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
SEED = 8042


def select(records, dev=40, held=100):
    ids = sorted(records)
    random.Random(SEED).shuffle(ids)
    development = ids[:dev]
    titles = {title for i in development for title in records[i]["context"]["title"]}
    evaluation = [i for i in ids[dev:] if titles.isdisjoint(records[i]["context"]["title"])][:held]
    if len(development) != dev or len(evaluation) != held:
        raise ValueError("not enough disjoint questions")
    return {"dev": development, "held": evaluation}


def main(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected validation file")
    from arro3.io import read_parquet

    table = read_parquet(str(path)).read_all()
    records = {
        key: {
            field: table[field][i].as_py() for field in ("context", "question", "supporting_facts")
        }
        for i, key in enumerate(table["id"].to_pylist())
    }
    if len(records) != 7405:
        raise ValueError("unexpected number of unique IDs")
    subset = {s: {i: records[i] for i in ids} for s, ids in select(records).items()}
    print(json.dumps(subset))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
