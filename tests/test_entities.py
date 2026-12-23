"""Resolution examples use only synthetic developer names."""

from itertools import product

import pytest

from mnemograph import (
    Assertions,
    MemoryEngine,
    Mention,
    SQLiteMemoryStore,
    ValidationError,
    entities,
)
from mnemograph.entities import levenshtein, normalize


def matrix_distance(a, b):
    grid = [[i + j for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            if x == y:
                grid[i][j] = grid[i - 1][j - 1]
            else:
                grid[i][j] = 1 + min(grid[i - 1][j], grid[i][j - 1], grid[i - 1][j - 1])
    return grid[-1][-1]


def test_rolling_rows_match_full_matrix_in_both_orientations():
    words = ["".join(chars) for n in range(5) for chars in product("a界", repeat=n)]
    for a, b in product(words, repeat=2):
        assert levenshtein(a, b) == matrix_distance(a, b)
    assert levenshtein("abc", "acb") == 2
    assert levenshtein("", "long" * 2000) == 8000


def record(store, source, name, **kwargs):
    facts = Assertions((Mention("value", name, 0, **kwargs),))
    MemoryEngine(store).remember(source, name, facts)
    (decision,) = store.resolutions(source)
    return decision.entity_id, decision.decision


def test_unicode_lookup_preserves_literal_provenance_across_restart(store):
    original = "Ｓtraße\t  Cafe\u0301"
    assert normalize(original) == "strasse café"
    entity, decision = record(store, "one", original)
    assert decision == "new"
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        assert record(reopened, "two", "STRASSE Café") == (entity, "exact")
        with reopened._mutex:
            row = reopened._connection.execute(
                "SELECT display_alias,canonical_name FROM aliases a "
                "JOIN entities e ON e.id=a.entity_id ORDER BY a.id"
            ).fetchone()
            assert tuple(row) == (original, original)


def test_kind_and_opaque_context_partition_exact_and_fuzzy_matches(store):
    first, _ = record(store, "a", "Alex", kind="person")
    second, decision = record(store, "b", "Alex", kind="PERSON")
    assert second != first and decision == "needs_context"
    known, _ = record(store, "c", "Alex", kind="person", context="team:A")
    assert record(store, "d", "alex", kind="person", context="team:A") == (known, "exact")
    assert record(store, "e", "Alex", kind="person", context="team:a")[0] != known
    assert record(store, "f", "Alex", kind="project", context="team:A")[0] != known
    record(store, "g", "Observability", context="A")
    assert record(store, "h", "Observabilitx", context="B")[1] == "new"


def test_asserted_alias_collision_is_not_a_global_merge(store):
    engine = MemoryEngine(store)
    for name in ("First", "Other"):
        engine.remember(
            name,
            name + " Hub",
            Assertions(
                (
                    Mention("short", "Hub", 6, alias_of="long"),
                    Mention("long", name, 0),
                )
            ),
        )
        if name == "First":
            first, decision = record(store, "ref", "HUB")
            assert decision == "exact"
    ambiguous, decision = record(store, "extra", "Hub")
    assert decision == "ambiguous" and ambiguous != first
    assert store.stats().entities == 3
    with pytest.raises(ValidationError, match="alias"):
        engine.remember(
            "bad",
            "One Hub",
            Assertions(
                (
                    Mention("a", "One", 0),
                    Mention("b", "Hub", 4, "person", alias_of="a"),
                )
            ),
        )


def test_typo_becomes_exact_alias_but_not_a_transitive_fuzzy_anchor(store):
    entity, _ = record(store, "s1", "Observability")
    assert record(store, "s2", "Observabilitx") == (entity, "fuzzy")
    assert record(store, "s3", "OBSERVABILITX") == (entity, "exact")
    assert record(store, "s4", "Observabilxx")[0] != entity
    store.delete_document("s2")
    store.delete_document("s3")
    assert record(store, "s5", "Observabilitx")[1] == "ambiguous"


def test_close_runner_up_below_threshold_still_blocks_winner(store):
    # Query is one edit from A, two from B. At length 14 the gap is only 1/14.
    a = "DeploymentPlan"
    b = "DeploymentPlxx"
    assert record(store, "a", a)[1] == "new"
    assert record(store, "b", b)[1] == "new"
    assert record(store, "c", "DeploymentPlay")[1] == "ambiguous"
    assert store.stats().entities == 3


@pytest.mark.parametrize(
    "left,right",
    [
        ("Api", "Apt"),
        ("MigrationWorker1", "MigrationWorker2"),
        ("Migration-Worker", "Migration_Worker"),
        ("DeploymentPlan", "XeploymentPlan"),
        ("Observability", "Observations"),
    ],
)
def test_do_not_merge_unreliable_or_versioned_names(store, left, right):
    entity, _ = record(store, "a", left)
    assert record(store, "b", right)[0] != entity


def test_near_names_in_same_statement_are_not_collapsed_into_self_loop(store):
    MemoryEngine(store).remember("design", "MigrationWorkerA uses MigrationWorkerB.")
    graph = store.graph_snapshot()
    a, b = sorted(graph.entities)
    assert graph.bfs(a).path((b, 1))[0].target == b


def test_block_and_overflow_never_compare_outside_candidates(store, monkeypatch):
    calls = []

    def counted(left, right):
        calls.append(right)
        return levenshtein(left, right)

    monkeypatch.setattr(entities, "levenshtein", counted)
    record(store, "a", "Observability")
    record(store, "b", "Observability", kind="project")
    record(store, "c", "AnotherService")
    record(store, "d", "Observabilitx")
    assert calls == ["observability"]
    for i in range(entities.MAX_CANDIDATES):
        record(store, str(i), f"Obs{i}")
    calls.clear()
    assert record(store, "over", "Observabilitz")[1] == "overflow"
    assert not calls


def test_known_typo_cannot_silently_turn_distinct_endpoints_into_self_loop(store):
    record(store, "first", "Observability")
    assert record(store, "second", "Observabilitx")[1] == "fuzzy"
    before = store.stats()
    with pytest.raises(ValidationError, match="distinct endpoints"):
        MemoryEngine(store).remember("third", "Observability uses Observabilitx.")
    assert store.stats() == before


def test_exact_similarity_and_margin_boundaries(store):
    # Length 25, two edits (0.92) vs four (0.84): both gates inclusive.
    prefix = "abcdefghijklmnopqrstu"
    record(store, "a", prefix + "aabb")
    record(store, "b", prefix + "cccc")
    assert record(store, "c", prefix + "aaaa")[1] == "fuzzy"


def test_ambiguous_canonical_spelling_is_not_fuzzy_evidence(store):
    record(store, "a", "Observability")
    MemoryEngine(store).remember(
        "other",
        "Metric Observability",
        Assertions(
            (Mention("main", "Metric", 0), Mention("short", "Observability", 7, alias_of="main"))
        ),
    )
    assert record(store, "typo", "Observabilitx")[1] == "new"


@pytest.mark.parametrize("replace", [False, True])
def test_last_canonical_support_promotes_surviving_alias_and_preserves_edge(store, replace):
    engine = MemoryEngine(store)
    engine.remember("first", "# PaymentService")
    engine.remember("duplicate", "# PaymentService")
    engine.remember("survivor", "PaymentServicex uses Cache.")
    entity = store.resolutions("first")[0].entity_id
    assert store.resolutions("survivor")[0].entity_id == entity
    edge = engine.get_graph().edges[0]
    engine.forget("first")
    assert engine.get_graph().nodes[0].canonical_name == "PaymentService"
    if replace:
        engine.remember("duplicate", "unrelated text")
    else:
        engine.forget("duplicate")
    view = engine.get_graph()
    assert view.edges == (edge,)
    node = view.nodes[0]
    assert node.id == entity
    assert (node.canonical_name, node.normalized_name) == ("PaymentServicex", "paymentservicex")
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        assert MemoryEngine(reopened).get_graph() == view
        # Two edits from the forgotten name, one from the new canonical anchor.
        assert record(reopened, "later", "PaymentServicxx") == (entity, "fuzzy")


def test_promotion_requires_literal_support_and_uses_oldest_survivor(store):
    entity, _ = record(store, "first", "RELAY")
    record(store, "next", "Relay")
    record(store, "last", "relay")
    store.delete_document("first")
    (node,) = MemoryEngine(store).get_graph().nodes
    assert node.id == entity and node.canonical_name == "Relay"
    store.delete_document("next")
    assert MemoryEngine(store).get_graph().nodes[0].canonical_name == "relay"


def test_v3_repair_of_unsupported_display_name_is_persistent(store):
    entity, _ = record(store, "first", "PaymentService")
    record(store, "next", "PaymentServicex")
    db = store._require_connection()
    db.executescript("""DROP TRIGGER refresh_name;
                        DROP INDEX idx_alias_spelling;
                        UPDATE meta SET value='3' WHERE key='schema_version';
                        PRAGMA user_version=3;""")
    store.delete_document("first")
    before = store.stats().generation
    assert MemoryEngine(store).get_graph().nodes[0].canonical_name == "PaymentService"
    store.close()
    for _ in range(2):
        with SQLiteMemoryStore(store.config) as reopened:
            view = MemoryEngine(reopened).get_graph()
            assert view.generation == before + 1
            assert view.nodes[0].id == entity
            assert view.nodes[0].canonical_name == "PaymentServicex"


def test_failed_replacement_rolls_back_name_promotion(store, monkeypatch):
    engine = MemoryEngine(store)
    engine.remember("a", "# PaymentService")
    engine.remember("b", "PaymentServicex uses Cache.")
    before = engine.get_graph()

    def fail(db, *args):
        assert (
            db.execute(
                "SELECT canonical_name FROM entities WHERE id=?", (before.nodes[0].id,)
            ).fetchone()[0]
            == "PaymentServicex"
        )
        raise RuntimeError("after promotion")

    monkeypatch.setattr(store, "_insert_chunks", fail)
    with pytest.raises(RuntimeError, match="after promotion"):
        engine.remember("a", "unrelated")
    assert MemoryEngine(store).get_graph() == before
