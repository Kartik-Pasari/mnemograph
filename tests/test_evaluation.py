"""Offline protocol tests: no model load, public corpus or timing thresholds."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench.performance import DIM, sweep
from bench.prepare_hotpot import select
from bench.quality import (
    MODES,
    REPEATS,
    groups,
    notes,
    questions,
    score,
    sentences,
    summarize,
    supporting_keys,
)

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"


def test_disjoint_synthetic_questions_and_sources():
    dev, held = groups().values()
    assert set(dev).isdisjoint(held)
    assert set(dict(notes(dev)).values()).isdisjoint(dict(notes(held)).values())
    for field in (0, 1):
        assert {r[field] for r in questions(dev)}.isdisjoint(r[field] for r in questions(held))
    for ids in (dev, held):
        corpus = dict(notes(ids))
        for _, question, keys in questions(ids):
            assert set(keys) <= corpus.keys()
            assert question not in corpus.values()


def test_selection_ignores_order_and_rejects_title_overlap():
    data = {str(i): {"context": {"title": [str(i // 2)]}} for i in range(20)}
    splits = select(data, 3, 6)
    assert splits == select(dict(reversed(data.items())), 3, 6)
    dev, held = ({int(i) // 2 for i in ids} for ids in splits.values())
    assert not dev & held
    with pytest.raises(ValueError):
        select(data, 3, 17)


def test_positions_are_local_to_title_and_deduplicated():
    context = {"title": ["A", "B"], "sentences": [["same"], ["same", "next"]]}
    assert dict(sentences(context)) == {
        "0/0": "Title: A\nsame",
        "1/0": "Title: B\nsame",
        "1/1": "Title: B\nnext",
    }
    assert supporting_keys(context, {"title": ["B", "B"], "sent_id": [0, 0]}) == ["1/0"]
    for invalid in (-1, 1):
        with pytest.raises(ValueError):
            supporting_keys(context, {"title": ["A"], "sent_id": [invalid]})
    with pytest.raises(ValueError):
        supporting_keys({**context, "title": ["A", "A"]}, {"title": ["A"], "sent_id": [0]})


def test_cutoff_duplicates_misses_and_unknowns():
    assert score(["a", "b", "a"], ["x", "a", "a", "x", "x", "b"]) == {
        "matched": 1,
        "recall": 0.5,
        "rr": 0.5,
        "complete": False,
    }
    assert score(["a"], []) == {"matched": 0, "recall": 0, "rr": 0, "complete": False}
    assert score([], []) == {"nonempty": False}
    assert score([], ["noise"]) == {"nonempty": True}


def test_scale_denominator_is_not_candidates_or_repeats():
    rng = np.random.default_rng(7)
    result = sweep(rng.normal(size=(3, DIM)), rng.normal(size=(2, DIM)))
    assert result["total"] == 6
    assert result["matches"] == sum(len(set(r["exact"]) & set(r["lsh"])) for r in result["rows"])


@pytest.mark.parametrize(("dataset", "sizes"), [("synthetic", (34, 66)), ("distractor", (40, 100))])
def test_archived_metrics_follow_ranked_evidence_only(dataset, sizes):
    report = json.loads((RESULTS / f"{dataset}.json").read_text())
    seen = set()
    for name, size in zip(("dev", "held"), sizes, strict=True):
        split = report["splits"][name]
        rows = split["rows"]
        assert len(rows) == size
        for row in rows:
            assert row["id"] not in seen
            seen.add(row["id"])
            assert set(row["modes"]) == set(MODES)
            for mode in row["modes"].values():
                assert len(mode["warm_ms"]) == REPEATS
                assert len(set(mode["ranked"])) == len(mode["ranked"]) <= 5
                expected = score(row["gold"], mode["ranked"])
                assert expected.items() <= mode.items()
        assert summarize(rows) == split["summary"]
