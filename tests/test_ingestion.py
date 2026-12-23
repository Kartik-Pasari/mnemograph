"""Offline tests for M3. All source text is synthetic."""

import sqlite3
from dataclasses import replace

import pytest

from mnemograph import (
    Assertions,
    ChunkConfig,
    DatabaseConfig,
    MemoryEngine,
    Mention,
    Relation,
    RuleExtractor,
    SQLiteMemoryStore,
    ValidationError,
    chunk_text,
)
from mnemograph.storage import SCHEMA_SQL

TEXT = "Relay uses Cache."
FACTS = Assertions(
    (Mention("api", "Relay", 0, "service"), Mention("db", "Cache", 11)),
    (Relation("api", "uses", "db", TEXT, 0, 0.9),),
)


def rows(store, query):
    with store._mutex:
        return [tuple(row) for row in store._connection.execute(query)]


def test_chunk_boundaries_overlap_and_literal_offsets():
    text = "  一 two three.   four five\n\nsix seven eight nine ten"
    config = ChunkConfig(6, 2)
    chunks = chunk_text(text, config)
    assert chunks == chunk_text(text, config)
    assert [c.ordinal for c in chunks] == [0, 1, 2]
    assert [c.text for c in chunks] == [
        "一 two three.   four five",
        "four five\n\nsix seven eight nine",
        "eight nine ten",
    ]
    assert all(text[c.start_offset : c.end_offset] == c.text for c in chunks)
    assert chunk_text("A B C. D E F", ChunkConfig(5, 1))[0].text == "A B C."
    assert not chunk_text("  \r\n\t")
    assert [c.text for c in chunk_text("a b c", ChunkConfig(1, 0))] == ["a", "b", "c"]


def test_long_tokens_whitespace_and_bounds(tmp_path):
    text = "界" * 9500 + " " * 5000 + "last"
    chunks = chunk_text(text)
    assert all(0 < len(c.text) <= 4096 for c in chunks)
    assert "".join(c.text for c in chunks) == "界" * 9500 + "last"
    for config in [(0, 0), (3, 2), (2, -1), (True, 0), (181, 0)]:
        with pytest.raises(ValidationError):
            ChunkConfig(*config)
    config = DatabaseConfig(tmp_path / "limits.db", max_text_bytes=5, max_chunks_per_document=1)
    with SQLiteMemoryStore(config) as store:
        engine = MemoryEngine(store, chunking=ChunkConfig(1, 0))
        for value in ("界界", "a b"):
            with pytest.raises(ValidationError):
                engine.remember("key", value)
        assert store.stats().generation == 0


def test_structured_retry_revision_and_evidence(store):
    engine = MemoryEngine(store)
    first = engine.remember("design", TEXT, FACTS)
    retry = engine.remember("design", TEXT, replace(FACTS, mentions=FACTS.mentions[::-1]))
    assert not retry.changed and first.document == retry.document
    assert first.generation == retry.generation == 1
    chunk = first.document.chunks[0].id
    assert rows(store, "SELECT surface,chunk_id FROM mentions ORDER BY id") == [
        ("Relay", chunk),
        ("Cache", chunk),
    ]
    assert rows(store, "SELECT start_offset,end_offset,chunk_id FROM relation_evidence") == [
        (0, len(TEXT), chunk)
    ]
    graph = store.graph_snapshot()
    api, db = sorted(graph.entities)
    (step,) = graph.bfs(api).path((db, 1))
    assert (step.chunk_id, step.predicate, step.weight) == (chunk, "uses", 0.9)

    stronger = replace(FACTS.relations[0], confidence=1.0)
    replacement = engine.remember("design", TEXT, replace(FACTS, relations=(stronger,)))
    assert replacement.document.revision == 2 and replacement.generation == 2
    assert store.stats().entities == 2 and store.stats().relations == 1
    assert rows(store, "SELECT confidence FROM relation_evidence") == [(1.0,)]
    changed = MemoryEngine(store, chunking=ChunkConfig(60, 10)).remember(
        "design", TEXT, replace(FACTS, relations=(stronger,))
    )
    assert changed.document.revision == 3
    engine.remember("design", TEXT, Assertions())
    assert store.stats().entities == store.stats().relations == 0
    assert not rows(store, "SELECT * FROM aliases")


def test_extractor_identity_and_repeated_observations(store):
    class RevisedRules(RuleExtractor):
        identity = "rules:test-revision"

    text = TEXT + " " + TEXT
    first = MemoryEngine(store).remember("a", text)
    assert first.document.extractor_identity.startswith("rules:v1:")
    assert len(rows(store, "SELECT * FROM mentions")) == 2
    assert len(rows(store, "SELECT * FROM relation_evidence")) == 1
    second = MemoryEngine(store, extractor=RevisedRules()).remember("a", text)
    assert second.changed and second.document.revision == 2
    MemoryEngine(store).remember("b", text)
    assert store.stats().relations == 1
    assert len(rows(store, "SELECT * FROM relation_evidence")) == 2
    store.delete_document("b")
    assert store.stats().entities == 2 and store.stats().relations == 1
    assert len(rows(store, "SELECT * FROM relation_evidence")) == 1
    assert not rows(store, "SELECT * FROM aliases WHERE source_chunk_id IS NULL")


def test_overlap_indexes_each_containing_chunk_once(store):
    engine = MemoryEngine(store, chunking=ChunkConfig(6, 3))
    result = engine.remember("key", "first three words. Relay uses Cache. more words")
    assert len(result.document.chunks) == 2
    for c in result.document.chunks:
        assert TEXT in c.text
    assert rows(store, "SELECT chunk_id FROM relation_evidence ORDER BY chunk_id") == [
        (c.id,) for c in result.document.chunks
    ]
    assert len(rows(store, "SELECT * FROM mentions")) == 4
    assert store.stats().entities == 2 and store.stats().relations == 1


def test_rule_grammar_and_offsets():
    text = (
        "  Delta Works depends on Cache.\nMira works on Relay. "
        "Relay authored by Mira. Relay located in New York."
    )
    facts = RuleExtractor().extract(text)
    assert [r.predicate for r in facts.relations] == [
        "depends_on",
        "works_on",
        "authored_by",
        "located_in",
    ]
    for r in facts.relations:
        assert text[r.start : r.start + len(r.quote)] == r.quote
    for m in facts.mentions:
        assert text[m.start : m.start + len(m.surface)] == m.surface
    for prose in [
        "Relay does not use Cache.",
        "Relay uses Cache?",
        "Relay likes Cache.",
        "maybe Relay uses Cache",
        "relay uses Cache",
        "Relay uses cache",
    ]:
        assert RuleExtractor().extract(prose) == Assertions()
    with pytest.raises(ValidationError):
        RuleExtractor().extract(TEXT * 257)


@pytest.mark.parametrize(
    "change",
    [
        {"target": "unknown"},
        {"predicate": "exec"},
        {"start": -1},
        {"quote": "Cache"},
        {"quote": "Relay"},
        {"quote": ""},
        {"quote": "Relay uses Other."},
        {"confidence": float("nan")},
        {"confidence": 0},
        {"confidence": True},
    ],
)
def test_bad_relationship_does_not_replace_source(store, change):
    engine = MemoryEngine(store)
    old = engine.remember("key", TEXT, FACTS)
    bad = replace(FACTS.relations[0], **change)
    with pytest.raises(ValidationError):
        engine.remember("key", TEXT, replace(FACTS, relations=(bad,)))
    assert store.get_document("key") == old.document
    assert store.stats().generation == 1


@pytest.mark.parametrize(
    "facts",
    [
        Assertions((Mention("a", "Other", 0),)),
        Assertions((Mention("a", "Relay", True),)),
        Assertions((Mention("a", "Relay", 0, confidence=float("inf")),)),
        Assertions((Mention("a", "Relay", 0, alias_of="a"),)),
        Assertions((Mention("a", "Relay", 0, kind=" "),)),
        Assertions(FACTS.mentions * 2),
        Assertions(FACTS.mentions * 257),
        Assertions(FACTS.mentions, FACTS.relations * 257),
        Assertions(("bad",)),
        "not assertions",
    ],
)
def test_malformed_extractor_output_rejected_before_write(store, facts):
    class Invalid:
        identity = "offline-test:invalid"

        def extract(self, text):
            return facts

    with pytest.raises(ValidationError):
        MemoryEngine(store, extractor=Invalid()).remember("a", TEXT)
    assert not store.stats().documents and not store.stats().generation


def test_split_quote_and_extractor_failure(store):
    with pytest.raises(ValidationError, match="inside a chunk"):
        MemoryEngine(store, chunking=ChunkConfig(2, 0)).remember("a", TEXT, FACTS)

    class Broken:
        identity = "offline-test:broken"

        def extract(self, text):
            assert not store._connection.in_transaction
            raise RuntimeError("extractor failed")

    with pytest.raises(RuntimeError, match="extractor failed"):
        MemoryEngine(store, extractor=Broken()).remember("a", TEXT)
    assert store.stats().generation == 0


@pytest.mark.parametrize("existing", [True, False])
def test_late_sql_failure_rolls_back_all_tables_and_generation(store, existing):
    engine = MemoryEngine(store)
    if existing:
        engine.remember("a", TEXT)
    with store._mutex:
        db = store._connection
        db.execute("""CREATE TEMP TRIGGER fail_late AFTER INSERT ON relation_evidence
                      BEGIN SELECT RAISE(ABORT,'injected after evidence'); END""")
        before = list(db.iterdump())
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        engine.remember("a", "Worker uses Queue.")
    with store._mutex:
        assert not db.in_transaction and list(db.iterdump()) == before
        db.execute("DROP TRIGGER fail_late")
    assert engine.remember("a", "Worker uses Queue.").changed


def test_upgrade_existing_v1_preserves_data_and_generation(tmp_path):
    path = tmp_path / "prior.db"
    db = sqlite3.connect(path)
    db.executescript(
        SCHEMA_SQL
        + """
        PRAGMA user_version=1;
        INSERT INTO meta VALUES ('schema_version','1'),('data_generation','7');
        INSERT INTO entities VALUES (31,'component','Relay','relay');
    """
    )
    db.close()
    with SQLiteMemoryStore(DatabaseConfig(path)) as store:
        assert store.stats().generation == 7 and store.stats().schema_version == 2
        assert store.graph_snapshot().entities == {31}
        MemoryEngine(store).remember("a", TEXT)
        assert store.stats().generation == 8
        store.delete_document("a")
        assert store.graph_snapshot().entities == {31}


def test_title_and_statement_support_the_same_graph_node(store):
    engine = MemoryEngine(store)
    seed = engine.remember("overview", "  # Relay")
    design = engine.remember("design", TEXT)
    (title,) = store.resolutions("overview")
    api, db = store.resolutions("design")
    assert title.entity_id == api.entity_id and api.decision == "exact"
    assert title.surface == "Relay" and title.start_offset == 4
    assert title.chunk_id == seed.document.chunks[0].id
    walk = store.graph_snapshot().expand({title.chunk_id: 1}, direction="outgoing")
    (step,) = walk.path(walk.best[db.entity_id])
    assert step.chunk_id == design.document.chunks[0].id
    assert (step.source, step.target, step.weight) == (api.entity_id, db.entity_id, 0.8)


def test_repeated_fact_uses_strongest_source_span_not_sum(store):
    text = TEXT + " " + TEXT
    facts = Assertions(
        FACTS.mentions
        + (
            Mention("another", "Relay", len(TEXT) + 1, "service"),
            Mention("other", "Cache", len(TEXT) + 12),
        ),
        FACTS.relations + (Relation("another", "uses", "other", TEXT, len(TEXT) + 1, 1),),
    )
    engine = MemoryEngine(store)
    engine.remember("design", text, facts)
    assert rows(store, "SELECT confidence, start_offset FROM relation_evidence") == [
        (1.0, len(TEXT) + 1)
    ]
    revised = replace(facts.relations[1], confidence=1.0)
    retry = replace(facts, relations=(revised, facts.relations[0]))
    assert not engine.remember("design", text, retry).changed


def test_deferred_foreign_key_failure_at_commit_rolls_back(store):
    # The write body, including generation bump, succeeds. COMMIT itself must fail.
    with store._mutex:
        db = store._connection
        db.execute("""CREATE TEMP TABLE fault(
            id INTEGER REFERENCES missing_parent(id) DEFERRABLE INITIALLY DEFERRED)""")
        db.execute("CREATE TEMP TABLE missing_parent(id INTEGER PRIMARY KEY)")
        db.execute("""CREATE TEMP TRIGGER fail_commit AFTER INSERT ON relation_evidence
                      BEGIN INSERT INTO fault VALUES (42); END""")
    before = store.stats()
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        MemoryEngine(store).remember("a", TEXT)
    assert store.stats() == before and not store.resolutions("a")
    with store._mutex:
        assert not db.in_transaction
        db.execute("DROP TRIGGER fail_commit")
    assert MemoryEngine(store).remember("a", TEXT).generation == 1
