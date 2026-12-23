import math
import sqlite3

import pytest

from mnemograph import (
    ChunkInput,
    DatabaseClosedError,
    DatabaseConfig,
    DatabaseLockError,
    DocumentNotFoundError,
    EmbeddingRecord,
    SQLiteMemoryStore,
    StorageError,
    ValidationError,
)


def chunks_for(text: str) -> tuple[ChunkInput, ...]:
    return (
        ChunkInput(0, text[:5], 0, 5),
        ChunkInput(1, text[5:], 5, len(text)),
    )


def test_creates_schema_with_foreign_keys_and_expected_indexes(store):
    assert store._connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert store._connection.execute("PRAGMA user_version").fetchone()[0] == 4
    tables = {
        row[0]
        for row in store._connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert {
        "meta",
        "documents",
        "chunks",
        "entities",
        "aliases",
        "mentions",
        "relations",
        "relation_evidence",
        "embeddings",
    } <= tables
    indexes = {
        row[0]
        for row in store._connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    assert {
        "idx_chunks_document",
        "idx_alias_exact",
        "idx_entity_block",
        "idx_alias_chunk",
        "idx_mentions_entity",
        "idx_mentions_chunk",
        "idx_relations_source",
        "idx_relations_target",
        "idx_relation_evidence_chunk",
    } <= indexes


def test_remember_is_idempotent_and_assigns_monotonic_chunk_ids(store):
    first = store.remember("decision-1", "alpha beta", chunks_for("alpha beta"))
    second = store.remember("decision-1", "alpha beta", chunks_for("alpha beta"))
    assert first.changed is True
    assert second.changed is False
    assert second.document.id == first.document.id
    assert [chunk.id for chunk in second.document.chunks] == [
        chunk.id for chunk in first.document.chunks
    ]
    assert second.generation == first.generation == 1

    replacement = store.remember("decision-1", "gamma", (ChunkInput(0, "gamma", 0, 5),))
    assert replacement.document.id == first.document.id
    assert replacement.document.revision == 2
    assert replacement.document.chunks[0].id > first.document.chunks[-1].id
    assert replacement.generation == 2


def test_distinct_sources_keep_provenance_and_same_name_entities_can_be_ambiguous(store):
    store.remember("a", "same", (ChunkInput(0, "same", 0, 4),))
    store.remember("b", "same", (ChunkInput(0, "same", 0, 4),))
    one = store.create_entity("person", "Alex", "alex")
    two = store.create_entity("person", "Alex", "alex")
    assert one.id != two.id
    assert store.stats().documents == 2


def test_replacement_rolls_back_if_chunk_write_fails(store, monkeypatch):
    original = store.remember("source", "old text", (ChunkInput(0, "old text", 0, 8),))

    def fail_after_delete(_store, connection, document_id, chunks):
        raise RuntimeError("simulated chunk writer failure")

    monkeypatch.setattr(type(store), "_insert_chunks", fail_after_delete)
    with pytest.raises(RuntimeError, match="simulated"):
        store.remember("source", "new text", (ChunkInput(0, "new text", 0, 8),))

    restored = store.get_document("source")
    assert restored.raw_text == "old text"
    assert restored.revision == 1
    assert restored.chunks[0].id == original.document.chunks[0].id
    assert store.stats().generation == 1


def test_validation_happens_before_any_transaction(store):
    with pytest.raises(ValidationError):
        store.remember("bad", "abc", (ChunkInput(1, "abc", 0, 3),))
    assert store.stats().documents == 0
    assert store.stats().generation == 0


def test_foreign_keys_prevent_orphans(store):
    with pytest.raises(sqlite3.IntegrityError):
        store._connection.execute(
            "INSERT INTO mentions(entity_id, chunk_id, surface, confidence) "
            "VALUES (99, 99, 'x', 1.0)"
        )
    with pytest.raises(DocumentNotFoundError):
        store.put_embedding(EmbeddingRecord(99, "test", 2, (1 / math.sqrt(2),) * 2))


def test_relation_and_mention_constraints_are_parameterized_and_typed(store):
    store.remember("source", "Alex uses SQLite", (ChunkInput(0, "Alex uses SQLite", 0, 16),))
    chunk_id = store.get_document("source").chunks[0].id
    alex = store.create_entity("person", "Alex", "alex")
    sqlite_entity = store.create_entity("technology", "SQLite", "sqlite")
    relation_id = store.create_relation(alex.id, "uses", sqlite_entity.id)
    mention_id = store.add_mention(alex.id, chunk_id, "Alex", 0.95)
    assert relation_id > 0 and mention_id > 0
    with pytest.raises(ValidationError):
        store.add_mention(alex.id, chunk_id, "Alex", 0)
    with pytest.raises(ValidationError):
        store.create_relation(alex.id, "uses", 999)


def test_embedding_is_finite_normalized_float32_and_round_trips(store):
    store.remember("source", "text", (ChunkInput(0, "text", 0, 4),))
    chunk_id = store.get_document("source").chunks[0].id
    value = 1 / math.sqrt(2)
    expected = EmbeddingRecord(chunk_id, "offline-test-provider:v1", 2, (value, value))
    store.put_embedding(expected)
    actual = store.get_embedding(chunk_id)
    assert actual.model_identity == expected.model_identity
    assert actual.dimension == 2
    assert actual.values == pytest.approx(expected.values, abs=1e-6)
    with pytest.raises(ValidationError):
        store.put_embedding(EmbeddingRecord(chunk_id, "bad", 2, (float("nan"), 0.0)))
    with pytest.raises(ValidationError):
        store.put_embedding(EmbeddingRecord(chunk_id, "bad", 2, (1.0, 1.0)))


def test_delete_cascades_chunks_and_advances_generation(store):
    store.remember("source", "text", (ChunkInput(0, "text", 0, 4),))
    assert store.delete_document("source") == 2
    assert store.stats().documents == 0
    assert store.stats().chunks == 0
    with pytest.raises(DocumentNotFoundError):
        store.get_document("source")


def test_close_is_terminal(store):
    store.close()
    store.close()
    with pytest.raises(DatabaseClosedError):
        store.stats()


def test_newer_schema_is_rejected(tmp_path):
    path = tmp_path / "future.db"
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 99")
    connection.commit()
    connection.close()
    with pytest.raises(StorageError):
        SQLiteMemoryStore(DatabaseConfig(path))


def test_symlink_and_target_share_owner_even_before_creation(tmp_path):
    path = tmp_path / "actual.db"
    alias = tmp_path / "alias.db"
    config = DatabaseConfig(alias)
    alias.symlink_to(path)
    with SQLiteMemoryStore(config) as first:
        assert first.config.path == path.resolve()
        assert not (tmp_path / "alias.db.lock").exists()
        with pytest.raises(DatabaseLockError):
            SQLiteMemoryStore(DatabaseConfig(path))
    with SQLiteMemoryStore(DatabaseConfig(path)), pytest.raises(DatabaseLockError):
        SQLiteMemoryStore(DatabaseConfig(alias))


def test_hard_linked_database_rejected_under_both_names(tmp_path):
    path = tmp_path / "original.db"
    alias = tmp_path / "linked.db"
    with SQLiteMemoryStore(DatabaseConfig(path)):
        pass
    alias.hardlink_to(path)
    for name in (path, alias):
        with pytest.raises(DatabaseLockError, match="hard-linked"):
            SQLiteMemoryStore(DatabaseConfig(name))


@pytest.mark.parametrize(
    "stage", ["PRAGMA foreign_keys = ON", "PRAGMA journal_mode = WAL", "PRAGMA user_version"]
)
def test_failed_open_closes_connection_and_releases_owner(tmp_path, monkeypatch, stage):
    config = DatabaseConfig(tmp_path / "broken.db")
    connect = sqlite3.connect
    opened = []

    class FailingConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == stage:
                raise sqlite3.OperationalError("injected initialization failure")
            return super().execute(sql, *args)

    def failing_connect(*args, **kwargs):
        conn = connect(*args, **kwargs, factory=FailingConnection)
        opened.append(conn)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.OperationalError, match="injected"):
            SQLiteMemoryStore(config)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")
    with SQLiteMemoryStore(config) as reopened:
        assert reopened.stats().generation == 0


@pytest.mark.parametrize(
    "invalid",
    [
        ChunkInput(0, "not in source", 0, 3),
        ChunkInput(0, "ab", 1, 3),
        ChunkInput(0, "abc", 0, 4),
        ChunkInput(0, "abc", 0.0, 3),
        ChunkInput(0, "abc", False, 3),
    ],
)
def test_bad_chunk_never_passes_duplicate_check(store, invalid):
    original = store.remember("key", "abc", (ChunkInput(0, "abc", 0, 3),))
    with pytest.raises(ValidationError):
        store.remember("key", "abc", (invalid,))
    assert store.get_document("key") == original.document
    assert store.stats().generation == original.generation


def test_low_level_retry_compares_chunk_layout_and_offsets(store):
    text = "猫x猫"
    first = store.remember("key", text, (ChunkInput(0, "猫", 0, 1),))
    moved = (ChunkInput(0, "猫", 2, 3),)
    second = store.remember("key", text, moved)
    assert second.changed and second.document.id == first.document.id
    assert second.document.chunks[0].id != first.document.chunks[0].id
    assert second.generation == second.document.revision == 2
    retry = store.remember("key", text, moved)
    assert not retry.changed and retry.document == second.document
    split = store.remember("key", text, (ChunkInput(0, "猫", 0, 1), ChunkInput(1, "x猫", 1, 3)))
    assert split.changed and split.generation == 3 and len(split.document.chunks) == 2
