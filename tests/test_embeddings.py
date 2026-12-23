"""Offline doubles only. These tests never import model packages or fetch weights."""

import sqlite3
import struct
from dataclasses import replace

import numpy as np
import pytest

from mnemograph import (
    ChunkConfig,
    EmbeddingRecord,
    MemoryEngine,
    SQLiteMemoryStore,
    StorageError,
    ValidationError,
)
from mnemograph.embeddings import MiniLM, ModelIdentity, encode
from mnemograph.vector import LSHConfig


class OfflineTestProvider:
    identity = ModelIdentity("offline-test-only", "v1", "counts", 3)

    def __init__(self):
        self.calls = []

    def encode_batch(self, texts):
        self.calls.append(tuple(texts))
        return [[text.count("cache"), text.count("queue"), 1] for text in texts]


def test_batching_identity_and_normalization():
    provider = OfflineTestProvider()
    matrix = encode(provider, ["cache cache queue"] * 65)
    assert matrix.shape == (65, 3) and matrix.dtype == np.float32
    assert list(map(len, provider.calls)) == [32, 32, 1]
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)
    assert encode(provider, []).shape == (0, 3)
    for texts in ([" "], ["a" * 4097], ["x"] * 10001, "query"):
        with pytest.raises(ValidationError):
            encode(provider, texts)
    with pytest.raises(ValidationError):
        replace(provider.identity, revision="")


def test_token_limit_counts_specials_without_truncation(store):
    class TokenizerDouble:
        max_seq_length = 4
        calls = 0

        def tokenizer(self, texts, **kwargs):
            assert kwargs == {"add_special_tokens": True, "truncation": False, "padding": False}
            return {"input_ids": [[0, *text, 1] for text in texts]}

        def encode(self, texts, **kwargs):
            self.calls += 1
            return np.ones((len(texts), 384))

    provider = MiniLM()
    provider._model = TokenizerDouble()
    engine = MemoryEngine(store, provider=provider)
    old = engine.remember("a", "ab")
    for action in (engine.search_dense, lambda q: engine.remember("a", q)):
        with pytest.raises(ValidationError, match="5 tokens exceed 4"):
            action("abc")
    assert provider._model.calls == 1
    assert store.get_document("a") == old.document
    assert store.stats().generation == old.generation


@pytest.mark.parametrize("bad", [[], [[1, 0]], [[0, 0, 0]], [[np.nan, 1, 0]], [[np.inf, 0, 0]]])
def test_invalid_provider_output_never_replaces_memory(store, bad):
    provider = OfflineTestProvider()
    engine = MemoryEngine(store, provider=provider)
    old = engine.remember("a", "cache")

    def broken(texts):
        assert not store._require_connection().in_transaction
        return bad

    provider.encode_batch = broken
    with pytest.raises(ValidationError):
        engine.remember("a", "queue")
    assert store.get_document("a") == old.document
    assert store.stats().generation == old.generation


def test_atomic_rollback_after_embedding_failure(store):
    engine = MemoryEngine(store, provider=OfflineTestProvider())
    old = engine.remember("a", "Relay uses Cache.")
    db = store._require_connection()
    db.execute("""CREATE TRIGGER fail BEFORE INSERT ON embeddings
                  BEGIN SELECT RAISE(ABORT, 'embedding failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="embedding failure"):
        engine.remember("a", "Relay uses Queue.")
    assert store.get_document("a") == old.document
    assert store.stats().generation == old.generation
    assert engine.search_dense("cache").hits[0].chunk_id == old.document.chunks[0].id
    assert store.resolutions("a")[1].surface == "Cache"


def test_reconstruction_retry_and_committed_generation(store):
    provider = OfflineTestProvider()
    cfg = LSHConfig(bits=2, tables=3)
    engine = MemoryEngine(store, provider=provider, chunking=ChunkConfig(1, 0), lsh=cfg)
    result = engine.remember("one", "cache queue cache")
    assert not engine.remember("one", "cache queue cache").changed
    assert provider.calls == [("cache", "queue", "cache")]
    ids = [c.id for c in result.document.chunks]
    assert store.get_embedding(ids[0]).model_identity == provider.identity.key
    exact = engine.search_dense("cache")
    assert [hit.chunk_id for hit in exact.hits] == [ids[0], ids[2], ids[1]]
    ann = engine.search_dense("queue", use_ann=True)
    assert ann.hits[0].chunk_id == ids[1]
    assert ann.generation == exact.generation == 1
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        new = OfflineTestProvider()
        engine = MemoryEngine(reopened, provider=new, lsh=cfg)
        assert not new.calls
        assert exact == engine.search_dense("cache")
        assert ann == engine.search_dense("queue", use_ann=True)
        second = engine.remember("one", "queue")
        assert engine.search_dense("queue").generation == 2
        assert engine.search_dense("queue").hits[0].chunk_id == second.document.chunks[0].id
        reopened.delete_document("one")
        assert not engine.search_dense("cache", use_ann=True).hits


@pytest.mark.parametrize(
    "change",
    [{"model_id": "other"}, {"revision": "v2"}, {"preprocessing": "other"}, {"dimension": 2}],
)
def test_model_binding_survives_delete_and_prevents_mixing(store, change):
    provider = OfflineTestProvider()
    engine = MemoryEngine(store, provider=provider)
    chunk = engine.remember("a", "cache").document.chunks[0]
    provider.identity = replace(provider.identity, **change)
    with pytest.raises(ValidationError, match="identity"):
        engine.search_dense("query")
    with pytest.raises(ValidationError, match="mismatch"):
        MemoryEngine(store, provider=provider)
    with pytest.raises(ValidationError, match="mismatch"):
        store.put_embedding(EmbeddingRecord(chunk.id, "other", 2, (1, 0)))
    with pytest.raises(ValidationError, match="provider"):
        MemoryEngine(store).remember("b", "queue")
    store.delete_document("a")
    with pytest.raises(ValidationError, match="mismatch"):
        MemoryEngine(store, provider=provider)


def test_no_implicit_mock_or_partial_coverage(store):
    engine = MemoryEngine(store)
    engine.remember("a", "cache")
    with pytest.raises(ValidationError, match="provider"):
        engine.search_dense("cache")
    with pytest.raises(StorageError, match="missing embedding"):
        MemoryEngine(store, provider=OfflineTestProvider())


@pytest.mark.parametrize(
    "column,value",
    [
        ("vector_blob", b"short"),
        ("vector_blob", struct.pack("<3f", 0, 0, 0)),
        ("vector_blob", struct.pack("<3f", 1, np.nan, 0)),
        ("model_identity", "wrong"),
        ("dimension", 4),
    ],
)
def test_corrupt_rows_refuse_rebuild(store, column, value):
    provider = OfflineTestProvider()
    engine = MemoryEngine(store, provider=provider)
    engine.remember("a", "cache")
    db = store._require_connection()
    with store._transaction():
        with pytest.raises(StorageError, match="uncommitted"):
            engine.search_dense("cache")
        db.execute(f"UPDATE embeddings SET {column}=?", (value,))
    with pytest.raises(StorageError):
        engine.search_dense("cache")
    with pytest.raises(StorageError):
        MemoryEngine(store, provider=provider)


def test_graph_only_write_after_dense_open_cannot_bind_partial_collection(store):
    engine = MemoryEngine(store, provider=OfflineTestProvider())
    MemoryEngine(store).remember("a", "cache")
    with pytest.raises(StorageError, match="missing embedding"):
        engine.remember("b", "queue")
    assert store.stats().documents == 1
    with pytest.raises(StorageError, match="missing embedding"):
        engine.search_dense("cache")


def test_manual_vectors_keep_one_identity_without_blocking_manual_ingest(store):
    provider = OfflineTestProvider()
    for key, invalid, reason in (
        ("a", "", "invalid embedding identity"),
        ("b", "other", "mismatch"),
    ):
        chunk = MemoryEngine(store).remember(key, "cache").document.chunks[0]
        with pytest.raises(ValidationError, match=reason):
            store.put_embedding(EmbeddingRecord(chunk.id, invalid, 3, (1, 0, 0)))
        store.put_embedding(EmbeddingRecord(chunk.id, provider.identity.key, 3, (1, 0, 0)))
    assert len(MemoryEngine(store, provider=provider).search_dense("cache").hits) == 2
