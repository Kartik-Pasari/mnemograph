import math

import numpy as np
import pytest

from mnemograph import ValidationError
from mnemograph.vector import LSHConfig, VectorIndex


def ids(result):
    return [hit.chunk_id for hit in result.hits]


def test_heap_vs_independent_full_sort_across_blocks():
    rng = np.random.default_rng(81)
    rows = rng.normal(size=(581, 17))
    index = VectorIndex(17)
    for i in rng.permutation(len(rows)):
        index.insert(int(i) + 1, rows[i])
    for query in rng.normal(size=(4, 17)):
        # No production normalization, heap or dot product code in this oracle.
        scores = [
            math.fsum(x * y for x, y in zip(row, query)) / (math.hypot(*row) * math.hypot(*query))
            for row in rows
        ]
        order = sorted(range(len(rows)), key=lambda i: (-scores[i], i))
        for k in (1, 5, 256, 1000):
            result = index.search(query, k)
            assert ids(result) == [i + 1 for i in order[:k]]
            assert [h.score for h in result.hits] == pytest.approx(
                [scores[i] for i in order[:k]], abs=2e-7
            )


def test_ties_negatives_and_owned_vector_storage():
    index = VectorIndex(2)
    vector = np.array([-4, 0], dtype=np.float32)
    for i in (10, 6, 2):
        index.insert(i, vector)
    vector[0] = 1
    index.insert(20, [0, 1])
    result = index.search(vector, 3)
    assert ids(result) == [20, 2, 6]
    assert [h.score for h in result.hits] == [0, -1, -1]
    with pytest.raises(ValidationError):
        index.insert(2, vector)
    assert index.search(vector, 3) == result


@pytest.mark.parametrize(
    "values",
    [
        [0, 0],
        [1, math.inf],
        [math.nan, 0],
        [1e100, 1],
        [1e-100, 0],
        [1],
        [[1, 2]],
        [1j, 0],
        ["1", "2"],
    ],
)
def test_invalid_vectors(values):
    index = VectorIndex(2)
    with pytest.raises(ValidationError):
        index.insert(1, values)
    for ann in (False, True):
        with pytest.raises(ValidationError):
            index.search(values, use_ann=ann)
    assert not index.stats()["vectors"]


def test_empty_and_no_collision_explicit_fallback():
    index = VectorIndex(3, LSHConfig(radius=0))
    query = [1, 2, 3]
    assert not index.search(query).hits
    assert not index.search(query, use_ann=True, exact_fallback=True).fallback
    index.insert(7, [-1, -2, -3])
    raw = index.search(query, use_ann=True)
    assert not raw.fallback and not raw.hits and raw.probes == 8
    full = index.search(query, use_ann=True, exact_fallback=True)
    assert raw.shortfall == full.shortfall == 1
    assert full.fallback and full.candidate_count == 0
    assert full.hits == index.search(query).hits


def test_collisions_dedup_caps_deletion_and_reconstruction():
    cfg = LSHConfig(tables=3, bits=4, max_scans=13, max_candidates=2)
    query = [1, 0]

    def build(order):
        index = VectorIndex(2, cfg)
        for i in order:
            index.insert(i, query)
        return index

    index = build(range(10, 0, -1))
    raw = index.search(query, 3, use_ann=True)
    assert raw == build(range(1, 11)).search(query, 3, use_ann=True)
    assert raw.scanned == 13 and raw.unique_seen == 10 and raw.candidate_count == 2
    assert raw.truncated == ("max_scans", "max_candidates")
    assert ids(raw) == [1, 2]
    full = index.search(query, 3, use_ann=True, exact_fallback=True)
    assert full.fallback and ids(full) == [1, 2, 3] and full.candidate_count == 2
    index.delete(1)
    assert ids(index.search(query, 3, use_ann=True)) == [2, 3]
    assert index._tables == build(range(2, 11))._tables
    for i in range(2, 11):
        index.delete(i)
    assert index.stats()["buckets"] == 0
    with pytest.raises(KeyError):
        index.delete(1)
    index.insert(1, query)
    assert ids(index.search(query, use_ann=True)) == [1]


def test_radius_one_and_probe_work_bound():
    for probes, expected in ((1, [2]), (2, [2, 1])):
        index = VectorIndex(2, LSHConfig(bits=1, tables=1, max_probes=probes))
        index.insert(1, [-1, 0])
        index.insert(2, [1, 0])
        result = index.search([1, 0], use_ann=True)
        assert ids(result) == expected
        assert result.probes == probes
        assert result.truncated == (("max_probes",) if probes == 1 else ())


def test_collision_priority_before_cap_then_exact_rerank():
    rng = np.random.default_rng(7)
    rows = rng.normal(size=(80, 8))
    query = rng.normal(size=8)
    cfg = LSHConfig(bits=3, tables=7, radius=0, max_candidates=9)
    index = VectorIndex(8, cfg)
    for i, row in enumerate(rows, 1):
        index.insert(i, row)
    # Count direct sign matches independently, without using packed hashes or buckets.
    planes = np.random.default_rng(cfg.seed).standard_normal((7, 3, 8), dtype=np.float32)
    counts = [np.all((planes @ row >= 0) == (planes @ query >= 0), axis=1).sum() for row in rows]
    selected = sorted(range(80), key=lambda i: (-counts[i], i))[:9]
    assert counts[selected[-1]] > 0 and selected != list(range(9))
    expected = sorted(selected, key=lambda i: -(rows[i] @ query) / np.linalg.norm(rows[i]))
    result = index.search(query, 9, use_ann=True)
    assert expected != selected
    assert ids(result) == [i + 1 for i in expected]
    assert result.scanned == sum(counts)
    assert result.truncated == ("max_candidates",)


@pytest.mark.parametrize(
    "field,value",
    [
        ("bits", 0),
        ("tables", 65),
        ("radius", 2),
        ("max_candidates", -1),
        ("max_probes", True),
        ("max_scans", 1.5),
        ("seed", -2),
    ],
)
def test_bounds(field, value):
    with pytest.raises(ValidationError):
        LSHConfig(**{field: value})


@pytest.mark.parametrize("k", [0, -1, True, 10001])
def test_invalid_k(k):
    with pytest.raises(ValidationError):
        VectorIndex(2).search([1, 0], k)


def test_fallback_must_be_explicit_boolean():
    with pytest.raises(ValidationError):
        VectorIndex(2).search([1, 0], use_ann=True, exact_fallback="false")
