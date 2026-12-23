"""Synthetic developer-memory facts; no extraction or embedding model involved."""

import random

import pytest

from mnemograph import ChunkInput, SQLiteMemoryStore, StorageError, ValidationError
from mnemograph.graph import GraphSnapshot, Limits


def note(store, key):
    return store.remember(key, key, (ChunkInput(0, key, 0, len(key)),)).document.chunks[0].id


def test_sqlite_support_direction_and_generation(store):
    api, db, isolated = [
        store.create_entity("component", name, name.lower()).id
        for name in ("Relay", "Cache", "Worker")
    ]
    seed = note(store, "Cache")
    store.add_mention(db, seed, "Cache", 0.5)
    store.add_mention(db, seed, "cache", 0.8)
    rel = store.create_relation(api, "uses", db)
    assert store.graph_snapshot().bfs(api).best == {api: (api, 0)}
    first = note(store, "Relay uses Cache")
    second = note(store, "Cache is used by Relay")
    store.add_relation_evidence(rel, first, 0.6)
    store.add_relation_evidence(rel, second, 0.9)
    snapshot = store.graph_snapshot()
    assert snapshot.generation == store.stats().generation
    assert snapshot.bfs(db).best == {db: (db, 0)}
    assert snapshot.bfs(isolated).path((isolated, 0)) == ()
    with pytest.raises(KeyError):
        snapshot.bfs(999)
    result = snapshot.expand({seed: 0.5}, direction="incoming")
    assert result.seed_chunk(result.best[api]) == seed
    assert result.scores[db, 0] == pytest.approx(0.4)
    score = 0.4 * 0.70 * 0.9 * 0.85
    assert result.scores[api, 1] == pytest.approx(score)
    (step,) = result.path(result.best[api])
    assert (step.source, step.predicate, step.target, step.reverse) == (api, "uses", db, True)
    assert (step.relation_id, step.chunk_id, step.weight) == (rel, second, 0.9)
    assert [c.chunk_id for c in result.candidates] == [second, first]
    assert [c.score for c in result.candidates] == pytest.approx([score * 0.9, score * 0.6])
    assert snapshot.bfs(db, direction="incoming").path((api, 1)) == (step,)
    assert snapshot.expand({seed: 1}, direction="outgoing").candidates == ()

    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        assert reopened.graph_snapshot().expand({seed: 0.5}, direction="incoming") == result
        reopened.delete_document("Cache is used by Relay")
        updated = reopened.graph_snapshot()
        assert updated.generation == snapshot.generation + 1
        assert updated.bfs(api).path((db, 1))[0].weight == 0.6
        reopened.delete_document("Relay uses Cache")
        assert db not in reopened.graph_snapshot().bfs(api).best
        assert snapshot.bfs(api).path((db, 1))[0].weight == 0.9


def test_invalid_support_is_atomic_and_snapshot_refuses_uncommitted_data(store):
    node = store.create_entity("service", "Relay", "relay").id
    rel = store.create_relation(node, "calls", node)
    chunk = note(store, "Relay calls itself")
    before = store.stats().generation
    store.add_relation_evidence(rel, chunk, 1)
    for args in [
        (rel, chunk, 0.1),
        (rel, 999, 1),
        (999, chunk, 1),
        (rel, chunk, 0),
        (rel, chunk, float("nan")),
        (rel, chunk, 2),
    ]:
        with pytest.raises(ValidationError):
            store.add_relation_evidence(*args)
    assert store.stats().generation == before + 1
    with store._mutex, store._transaction(), pytest.raises(StorageError, match="uncommitted"):
        store.graph_snapshot()


def graph(edges, mentions=((1, 100, 1.0),)):
    rows = [(i, a, f"uses_{i}", b, i + 200, w) for i, (a, b, w) in enumerate(edges, 1)]
    return GraphSnapshot(7, range(1, 7), rows, mentions)


def test_shortest_is_not_strongest_and_weaker_prefix_can_reach_farther():
    g = graph(
        [(1, 3, 0.2), (1, 2, 1), (2, 3, 1), (3, 4, 1)], [(1, 100, 1), (3, 101, 0.5), (4, 102, 1)]
    )
    bfs = g.bfs(1)
    assert bfs.best == {1: (1, 0), 2: (2, 1), 3: (3, 1), 4: (4, 2)}
    assert [s.relation_id for s in bfs.path(bfs.best[4])] == [1, 4]
    result = g.expand({100: 1}, direction="outgoing")
    assert result.best[3] == (3, 2)
    assert result.scores[3, 2] == pytest.approx(0.49)
    assert result.scores[4, 2] == pytest.approx(0.098)
    assert [s.chunk_id for s in result.path(result.best[4])] == [201, 204]
    hit = next(c for c in result.candidates if c.chunk_id == 101)
    assert result.seed_chunk(hit.state) == 100
    assert hit.via == "mention" and hit.score == pytest.approx(0.245)
    assert [s.chunk_id for s in result.path(hit.state)] == [202, 203]
    assert result.truncated == {"max_hops"}


def test_stale_heap_entries_count_against_budget_but_never_expand():
    g = graph([(1, 2, 1), (1, 3, 0.9), (2, 4, 0.5), (3, 4, 1), (4, 5, 0.1)])
    result = g.expand({100: 1}, direction="outgoing", limits=Limits(max_hops=3))
    assert result.stale_pops == 1 and result.edges_scanned == 5
    assert [s.neighbor for s in result.path((4, 2))] == [3, 4]
    limited = g.expand({100: 1}, direction="outgoing", limits=Limits(max_hops=3, max_pops=5))
    assert limited.pops == 5 and limited.stale_pops == 1
    assert limited.truncated == {"max_pops"}
    assert (5, 3) not in limited.parents and 5 not in limited.best


def test_cycles_self_loops_parallel_predicates_and_ties():
    rows = [
        (5, 1, "calls", 2, 35, 1),
        (3, 1, "uses", 2, 34, 1),
        (3, 1, "uses", 2, 33, 1),
        (2, 2, "calls", 1, 32, 1),
        (1, 1, "calls", 1, 31, 1),
    ]
    for order in (rows, reversed(rows)):
        g = GraphSnapshot(1, [1, 2], order, [(1, 100, 1)])
        bfs = g.bfs(1)
        assert len(bfs.best) == 2 and bfs.edges_scanned == 4
        assert bfs.path((2, 1))[0].predicate == "uses"
        result = g.expand({100: 1}, decay=1, direction="outgoing", limits=Limits(max_hops=4))
        assert result.best == {1: (1, 0), 2: (2, 1)}
        assert len(result.scores) == 9 and set(result.scores.values()) == {1}
        assert result.path((2, 1))[0].chunk_id == 33
        assert len(result.path((1, 4))) == 4
        assert [c.chunk_id for c in result.candidates] == [31, 33, 34, 100]


@pytest.mark.parametrize(
    "limits,reason,count",
    [
        (Limits(max_hops=0), "max_hops", 0),
        (Limits(max_degree=1), "max_degree", 1),
        (Limits(max_edges=1), "max_edges", 1),
        (Limits(max_nodes=1), "max_nodes", 0),
    ],
)
def test_hub_limits(limits, reason, count):
    g = graph([(1, 2, 0.1), (1, 4, 1), (1, 3, 1)])
    for result in (
        g.bfs(1, limits=limits),
        g.expand({100: 1}, limits=limits, direction="outgoing"),
    ):
        assert result.truncated == {reason}
        assert set(result.best) == ({1, 3} if count else {1})
        assert result.edges_scanned <= limits.max_edges
        if reason != "max_nodes":
            assert result.edges_scanned == count


def test_seed_and_candidate_caps_max_not_sum_and_minimum():
    g = GraphSnapshot(
        3,
        [1, 2, 3],
        [(1, 1, "uses", 2, 80, 0.5), (1, 1, "uses", 2, 81, 1)],
        [(1, 10, 0.5), (1, 11, 1), (3, 11, 0.1), (2, 12, 1), (2, 13, 0.2)],
    )
    result = g.expand({10: 1, 11: 0.8}, direction="outgoing")
    assert result.seeds[1] == 11 and result.scores[1, 0] == 0.8
    assert [c.chunk_id for c in result.candidates] == [12, 81, 80, 13]
    limited = g.expand(
        {10: 0.4, 11: 1},
        direction="outgoing",
        limits=Limits(max_seeds=1, max_mentions=1, max_evidence=1, max_candidates=1),
    )
    assert limited.truncated == {"max_seeds", "max_mentions", "max_evidence", "max_candidates"}
    assert [c.chunk_id for c in limited.candidates] == [12]
    assert set(limited.best) == {1, 2}
    weak = g.expand({11: 1}, limits=Limits(min_score=0.8))
    assert weak.truncated == {"min_score"} and set(weak.best) == {1}
    assert [c.chunk_id for c in weak.candidates] == [10]
    assert g.expand({}).best == {}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 1.01])
def test_reject_invalid_scores(bad):
    g = graph([])
    with pytest.raises(ValueError):
        g.expand({100: bad})
    with pytest.raises(ValueError):
        g.expand({}, decay=bad)
    with pytest.raises(ValueError):
        g.expand({}, reverse_penalty=bad)
    with pytest.raises(ValueError):
        Limits(min_score=bad)


def test_reject_invalid_bounds_and_direction():
    for kwargs in ({"max_hops": -1}, {"max_degree": 0.5}, {"max_nodes": 0}):
        with pytest.raises(ValueError):
            Limits(**kwargs)
    with pytest.raises(ValueError):
        graph([]).bfs(1, direction="sideways")
    with pytest.raises(ValueError):
        graph([]).expand(dict.fromkeys(range(1025), 1))


def exhaustive_walks(edges, direction):
    expected = {}
    shortest = {}

    def visit(node, depth, score):
        state = (node, depth)
        expected[state] = max(score, expected.get(state, 0))
        shortest[node] = min(depth, shortest.get(node, depth))
        if depth == 4:
            return
        for a, b, weight in edges:
            if a == node and direction != "incoming":
                visit(b, depth + 1, score * 0.7 * weight)
            if b == node and direction != "outgoing":
                visit(a, depth + 1, score * 0.7 * weight * 0.85)

    visit(1, 0, 1.0)
    return expected, shortest


@pytest.mark.parametrize("direction", ["outgoing", "incoming", "both"])
def test_exhaustive_bounded_walk_oracle(direction):
    """Enumerate every walk from raw triples, with no heap, pruning or visited set."""
    rng = random.Random(731)
    for _ in range(40):
        edges = [
            (rng.randint(1, 6), rng.randint(1, 6), rng.choice([0.2, 0.6, 1.0])) for _ in range(10)
        ]
        g = graph(edges)
        expected, shortest = exhaustive_walks(edges, direction)
        limits = Limits(max_hops=4)
        bfs = g.bfs(1, direction=direction, limits=limits)
        assert {n: state[1] for n, state in bfs.best.items()} == shortest
        result = g.expand({100: 1}, direction=direction, limits=limits)
        assert result.scores == pytest.approx(expected)
        assert result.truncated <= {"max_hops"}
        bounded = g.expand(
            {100: 1}, direction=direction, limits=Limits(max_hops=4, max_candidates=3)
        )
        assert bounded.candidates == result.candidates[:3]
        for node in shortest:
            states = [s for s in expected if s[0] == node]
            assert result.best[node] == min(states, key=lambda s: (-expected[s], s[1]))
        for state, score in expected.items():
            path = result.path(state)
            assert len(path) == state[1]
            current, product = 1, 1.0
            for step in path:
                a, b, weight = edges[step.relation_id - 1]
                assert current == (b if step.reverse else a)
                assert step.chunk_id == 200 + step.relation_id
                current = a if step.reverse else b
                product *= 0.7 * weight * (0.85 if step.reverse else 1)
            assert current == state[0] and product == pytest.approx(score)


def test_competing_roots_and_equal_score_paths_have_stable_origins():
    edges = [(1, 3, 1), (2, 3, 1), (2, 4, 1), (3, 4, 1)]
    g = graph(edges, [(2, 20, 1), (1, 11, 1), (1, 10, 1), (4, 40, 1)])
    first = g.expand({20: 1, 11: 1, 10: 1}, direction="outgoing", decay=1)
    second = g.expand({10: 1, 11: 1, 20: 1}, direction="outgoing", decay=1)
    assert first == second
    assert first.seed_chunk((3, 1)) == 10
    assert first.seed_chunk((4, 2)) == 10
    assert first.seed_chunk(first.best[4]) == 20
    assert [c.state for c in first.candidates if c.chunk_id == 40] == [(4, 1)]
    with pytest.raises(KeyError):
        first.path((5, 0))


def test_bad_snapshot_rows_cannot_amplify_or_misattribute_evidence():
    with pytest.raises(ValueError, match="confidence"):
        graph([(1, 2, 1.1)])
    with pytest.raises(ValueError, match="mention"):
        graph([], [(1, 10, float("nan"))])
    with pytest.raises(ValueError, match="conflicting"):
        GraphSnapshot(1, [1, 2], [(1, 1, "uses", 2, 9, 1), (1, 2, "uses", 1, 8, 1)], [])


@pytest.mark.parametrize("budget", [0, 1, 2, 3])
def test_full_candidate_budget_keeps_best_distinct_chunks_with_provenance(budget):
    # Weak root mentions fill the budget. Later, 30 improves, 20 re-enters
    # after eviction, and edge evidence 15 wins a score tie against 20.
    g = GraphSnapshot(
        1,
        [1, 2, 3],
        [(1, 1, "calls", 2, 90, 1), (2, 2, "uses", 3, 15, 1)],
        [(1, 100, 1), (1, 30, 0.2), (1, 20, 0.1), (1, 40, 0.3), (2, 30, 1), (3, 20, 1)],
    )
    full = g.expand({100: 1}, direction="outgoing")
    assert [c.chunk_id for c in full.candidates] == [30, 90, 15, 20, 40]
    limited = g.expand({100: 1}, direction="outgoing", limits=Limits(max_candidates=budget))
    assert limited.truncated == {"max_candidates"}
    assert limited.candidates == full.candidates[:budget]
    for hit in limited.candidates:
        assert limited.path(hit.state) == full.path(hit.state)
        assert limited.seed_chunk(hit.state) == 100


def test_repeated_improvements_do_not_leave_a_stale_eviction_threshold():
    # Force many updates to one retained ID, then offer an intermediate score.
    mentions = [(i, 100, 1) for i in range(1, 11)]
    mentions.extend((i, 10, i / 10) for i in range(1, 10))
    mentions.extend([(1, 20, 0.4), (10, 30, 0.6)])
    g = GraphSnapshot(1, range(1, 11), [], mentions)
    result = g.expand({100: 1}, limits=Limits(max_candidates=2))
    assert [(c.chunk_id, c.score, c.state) for c in result.candidates] == [
        (10, 0.9, (9, 0)),
        (30, 0.6, (10, 0)),
    ]
