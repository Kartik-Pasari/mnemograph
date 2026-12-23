"""Offline, deterministic channel and provenance tests. No real model is loaded."""

import json
from dataclasses import asdict, replace

import pytest

from mnemograph import Assertions, MemoryEngine, SQLiteMemoryStore, StorageError, ValidationError
from mnemograph.embeddings import ModelIdentity
from mnemograph.graph import Limits
from mnemograph.retrieval import ranks, rrf
from mnemograph.types import Hit
from mnemograph.vector import LSHConfig

MODES = ("lexical", "dense", "dense_lexical", "dense_graph", "hybrid")


class OfflineDirections:
    """Test double: headings and their queries align, other rows tie orthogonally."""

    identity = ModelIdentity("offline-test-directions", "v1", "fixture", 3)

    def encode_batch(self, texts):
        directions = {
            "# Relay": [1, 0, 0],
            "Relay": [1, 0, 0],
            "needle": [1, 0, 0],
            "opposite": [-1, 0, 0],
            "# Redis": [0, 1, 0],
            "Redis": [0, 1, 0],
        }
        return [directions.get(t, [0, 0, 1]) for t in texts]


def chain(store):
    engine = MemoryEngine(store, provider=OfflineDirections())
    for key, text in (
        ("start", "# Relay"),
        ("bridge", "Relay depends on Birch."),
        ("fact", "Birch uses Redis."),
        ("end", "# Redis"),
    ):
        engine.remember(key, text)
    return engine


def test_rrf_ignores_raw_scores_and_breaks_rank_ties_by_id():
    a = ranks([Hit(9, 10**6), Hit(2, 0.01), Hit(8, 0.001)])
    b = ranks([Hit(2, -0.1), Hit(9, -0.2), Hit(7, -0.9)])
    expected = [Hit(2, 1 / 61 + 1 / 62), Hit(9, 1 / 61 + 1 / 62), Hit(7, 1 / 63), Hit(8, 1 / 63)]
    assert rrf(a, b) == rrf(b, a) == expected
    assert not rrf({}, {})


@pytest.mark.parametrize("mode", MODES)
def test_empty_and_repeatable_modes(store, mode):
    engine = MemoryEngine(store, provider=OfflineDirections())
    empty = engine.recall("Relay", mode=mode)
    assert empty.generation == 0 and not empty.hits and not empty.seeds and not empty.context
    engine = chain(store)
    result = engine.recall("Relay", mode=mode)
    assert result == engine.recall("Relay", mode=mode)
    assert result.generation == 4
    assert bool(result.seeds) == (mode in ("dense_graph", "hybrid"))
    assert bool(result.dense_search) == (mode != "lexical")
    if result.dense_search:
        assert result.dense_search.method == "exact"
        assert result.dense_search.generation == result.generation
    assert any(h.lexical for h in result.hits) == (mode in ("lexical", "dense_lexical", "hybrid"))
    assert len({h.chunk_id for h in result.hits}) == len(result.hits)
    for rank, h in enumerate(result.hits, 1):
        assert rank == h.rank
        # Only original lists vote, never a separate seed ranking.
        assert h.fused_score == pytest.approx(
            sum(1 / (60 + c.rank) for c in (h.lexical, h.dense, h.graph) if c)
        )
        assert bool(h.graph) == bool(h.trace)
    json.dumps(asdict(result), allow_nan=False)


def test_lexical_without_model_and_context_preserves_all_citations(store):
    engine = MemoryEngine(store)
    engine.remember("first", "café")
    engine.remember("second", "café")
    with pytest.raises(ValidationError, match="provider"):
        engine.recall("café")
    line = "[1] café"
    result = engine.recall("CAFÉ", mode="lexical", context_chars=len(line))
    assert result.context == line and result.omitted_chunk_ids == (2,)
    assert [h.source_key for h in result.hits] == ["first", "second"]
    full = engine.recall("café", mode="lexical", context_chars=2 * len(line) + 1)
    assert full.context == line + "\n[2] café" and not full.omitted_chunk_ids
    none = engine.recall("café", mode="lexical", context_chars=0)
    assert none.hits == full.hits and none.context == "" and none.omitted_chunk_ids == (1, 2)
    assert not engine.recall("?!", mode="lexical").hits


def test_seed_modes_normalization_and_empty_graph_fallback(store):
    engine = MemoryEngine(store, provider=OfflineDirections())
    engine.remember("dense", "# Relay", Assertions())
    engine.remember("lex", "needle is here", Assertions())
    result = engine.recall("needle", mode="dense_graph")
    assert [s.chunk_id for s in result.seeds] == [1, 2]
    assert [s.score for s in result.seeds] == pytest.approx([1, 61 / 62])
    assert result.hits == engine.recall("needle", mode="dense").hits
    hybrid = engine.recall("needle")
    assert [s.chunk_id for s in hybrid.seeds] == [2, 1]
    assert hybrid.seeds[1].score == pytest.approx((1 / 61) / (1 / 61 + 1 / 62))
    assert hybrid.hits == engine.recall("needle", mode="dense_lexical").hits
    assert all(h.graph is None for h in hybrid.hits)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_hop_walk_has_original_triples_and_cited_sources(store, reverse):
    engine = chain(store)
    query, seed, target = ("Redis", "end", "start") if reverse else ("Relay", "start", "end")
    result = engine.recall(query, limits=Limits(max_seeds=1))
    assert len(result.seeds) == 1 and result.seeds[0].score == 1
    assert "max_seeds" in result.graph_truncated
    hit = next(h for h in result.hits if h.source_key == target)
    trace = hit.trace
    assert trace.seed.source_key == seed and trace.seed.chunk_id == result.seeds[0].chunk_id
    assert trace.via == "mention" and trace.endpoint == store.resolutions(target)[0].entity_id
    assert hit.graph.score == pytest.approx(0.8**2 * (0.7 * 0.8 * (0.85 if reverse else 1)) ** 2)
    expected = [("bridge", "depends_on"), ("fact", "uses")]
    if reverse:
        expected.reverse()
    assert len(trace.path) == len(trace.support) == 2
    for step, source, (key, predicate) in zip(trace.path, trace.support, expected, strict=True):
        assert step.reverse is reverse and step.predicate == predicate
        doc = store.get_document(key)
        assert step.chunk_id == source.chunk_id == doc.chunks[0].id
        assert (source.source_key, source.revision, source.text) == (
            key,
            doc.revision,
            doc.raw_text,
        )
        left, right = store.resolutions(key)
        assert (step.source, step.target) == (left.entity_id, right.entity_id)
    shallow = engine.recall(query, limits=Limits(max_seeds=1, max_hops=1))
    assert "max_hops" in shallow.graph_truncated
    assert next(h for h in shallow.hits if h.source_key == target).graph is None


def test_graph_finds_a_chunk_outside_dense_window_and_excludes_zero_hop_seed(store):
    engine = MemoryEngine(store, provider=OfflineDirections())
    engine.remember("seed", "# Relay")
    engine.remember("noise", "distractor")
    engine.remember("extra", "Relay uses Birch.")
    result = engine.recall(
        "Relay", 2, "dense_graph", window=2, limits=Limits(max_seeds=1, max_hops=0)
    )
    seed, extra = result.hits
    assert seed.source_key == "seed" and seed.graph is None
    assert extra.source_key == "extra" and extra.dense is None
    assert extra.trace.path == () and extra.trace.seed.chunk_id == seed.chunk_id
    assert extra.trace.endpoint == store.resolutions("seed")[0].entity_id
    limited = engine.recall("Relay", 2, "dense_graph", window=2, limits=Limits(max_candidates=0))
    assert limited.hits == engine.recall("Relay", 2, "dense", window=2).hits
    assert "max_candidates" in limited.graph_truncated


def test_generation_change_refreshes_all_channels_and_restarts(store):
    engine = chain(store)
    old = engine.recall("Relay", limits=Limits(max_seeds=1))
    old_id = store.get_document("fact").chunks[0].id
    new = engine.remember("fact", "Birch uses Maple.")
    current = engine.recall("Relay", limits=Limits(max_seeds=1))
    assert current.generation == new.generation == old.generation + 1
    assert all(h.chunk_id != old_id for h in current.hits)
    assert next(h for h in current.hits if h.source_key == "fact").revision == 2
    assert next(h for h in current.hits if h.source_key == "end").trace is None
    assert [h.source_key for h in engine.recall("Redis", mode="lexical").hits] == ["end"]
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        fresh = MemoryEngine(reopened, provider=OfflineDirections())
        assert fresh.recall("Relay", limits=Limits(max_seeds=1)) == current


def test_reject_uncommitted_and_mismatched_channels(store, monkeypatch):
    engine = chain(store)
    with store._transaction(), pytest.raises(StorageError, match="uncommitted"):
        engine.recall("Relay", mode="lexical")
    dense = engine.search_dense("Relay")
    with monkeypatch.context() as patch:
        patch.setattr(engine, "search_dense", lambda *a, **kw: replace(dense, generation=0))
        with pytest.raises(StorageError, match="dense generation"):
            engine.recall("Relay")
    old = store.graph_snapshot()
    engine.remember("other", "# Elm")
    monkeypatch.setattr(store, "graph_snapshot", lambda: old)
    with pytest.raises(StorageError, match="graph generation"):
        engine.recall("Relay")


def test_ann_is_opt_in_and_shortfall_is_visible(store):
    engine = MemoryEngine(store, provider=OfflineDirections(), lsh=LSHConfig(radius=0))
    engine.remember("one", "# Relay")
    raw = engine.recall("opposite", use_ann=True)
    assert raw.dense_search.shortfall == 1 and not raw.dense_search.fallback
    assert not raw.hits and not raw.seeds
    full = engine.recall("opposite", use_ann=True, exact_fallback=True)
    assert full.dense_search.fallback and full.dense_search.method == "lsh"
    assert full.hits == engine.recall("opposite").hits


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "unknown"},
        {"k": 0},
        {"k": True},
        {"k": 4, "window": 3},
        {"window": 1025},
        {"context_chars": -1},
        {"context_chars": False},
        {"use_ann": "yes"},
        {"mode": "lexical", "use_ann": True},
        {"exact_fallback": True},
        {"limits": Limits(max_hops=17)},
    ],
)
def test_invalid_options(store, kwargs):
    with pytest.raises(ValidationError):
        MemoryEngine(store).recall("q", **kwargs)


@pytest.mark.parametrize("query", ["", "  ", "a" * 4097, None])
def test_invalid_queries(store, query):
    with pytest.raises(ValidationError):
        MemoryEngine(store).recall(query, mode="lexical")


def test_edge_candidate_distinguishes_returned_source_from_strongest_support(store):
    engine = MemoryEngine(store, provider=OfflineDirections())
    seed = engine.remember("start", "# Relay").document.chunks[0]
    root = store.resolutions("start")[0].entity_id
    target = store.create_entity("component", "Birch", "birch").id
    relation = store.create_relation(root, "uses", target)
    for key, confidence in (("alternate", 0.5), ("primary", 0.9)):
        chunk = engine.remember(key, "Relay uses Birch.", Assertions()).document.chunks[0]
        store.add_relation_evidence(relation, chunk.id, confidence)
    result = engine.recall("Relay", limits=Limits(max_seeds=1))
    alternate = next(h for h in result.hits if h.source_key == "alternate")
    trace = alternate.trace
    assert trace.via == "edge" and trace.confidence == 0.5
    assert trace.seed.chunk_id == seed.id
    assert trace.support[0].source_key == "primary"
    assert trace.path[0].chunk_id == trace.support[0].chunk_id != alternate.chunk_id
    assert trace.path[0].weight == 0.9
    assert alternate.graph.score == pytest.approx(0.8 * 0.7 * 0.9 * 0.5)


def test_reentrant_provider_cannot_mix_generations(store, monkeypatch):
    provider = OfflineDirections()
    engine = MemoryEngine(store, provider=provider)
    engine.remember("one", "# Relay")
    encode = provider.encode_batch

    def mutate(texts):
        store.delete_document("one")
        return encode(texts)

    with monkeypatch.context() as patch:
        patch.setattr(provider, "encode_batch", mutate)
        with pytest.raises(StorageError, match="generation changed"):
            engine.recall("Relay")
    assert not engine.recall("Relay").hits


def test_graph_window_and_seed_limits(store):
    engine = chain(store)
    result = engine.recall("Relay", k=1, window=1, limits=Limits(max_seeds=1))
    assert "window" in result.graph_truncated
    assert not engine.recall("Relay", limits=Limits(max_seeds=0)).seeds
    with pytest.raises(ValidationError, match="seeds"):
        engine.recall("Relay", limits=Limits(max_seeds=1025))
