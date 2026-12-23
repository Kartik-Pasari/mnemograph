"""M6: synthetic sources and offline doubles only, including restart and fault tests."""

import random
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from mnemograph import (
    ChunkConfig,
    CommittedIndexError,
    DocumentNotFoundError,
    MemoryEngine,
    RuleExtractor,
    SQLiteMemoryStore,
    StorageError,
    ValidationError,
)
from mnemograph.embeddings import ModelIdentity
from mnemograph.vector import LSHConfig, VectorIndex


class OfflineCounts:
    identity = ModelIdentity("offline-lifecycle-test-only", "v1", "counts", 3)

    def encode_batch(self, texts):
        return [[1, text.count("Relay"), text.count("Cache")] for text in texts]


class OfflineLengths:
    identity = ModelIdentity("offline-lifecycle-test-only", "v2", "length", 2)

    def encode_batch(self, texts):
        return [[1, len(text)] for text in texts]


def test_random_mutations_match_fresh_sql_reconstruction(store):
    rng = random.Random(6401)
    config = LSHConfig(tables=3, bits=2, max_scans=7, max_candidates=3)
    engine = MemoryEngine(store, provider=OfflineCounts(), chunking=ChunkConfig(6, 3), lsh=config)
    lexical, dense = engine._lexical, engine._index
    texts = [
        "first three words. Relay uses Cache. more words",
        "Relay uses Queue.",
        "Queue uses Cache.",
        "# Relay",
        "Cache depends on Relay.",
        "one two three four five six seven eight nine ten",
        "?!",
        "",
    ]
    active = {}
    generation = 0
    for _ in range(100):
        key = str(rng.randrange(9))
        if key in active and rng.random() < 0.35:
            generation += 1
            assert engine.forget(key) == generation
            del active[key]
        else:
            text = rng.choice(texts)
            changed = active.get(key) != text
            generation += changed
            result = engine.remember(key, text)
            assert (result.changed, result.generation) == (changed, generation)
            active[key] = text

        # A new engine reads only authoritative rows; no delta or prior cache is reused.
        fresh = MemoryEngine(store, provider=OfflineCounts(), lsh=config)
        assert engine._lexical is lexical and engine._index is dense
        assert lexical.generation == dense.generation == generation
        assert vars(lexical) == vars(fresh._lexical)
        assert dense._tables == fresh._index._tables
        assert dense._vectors.keys() == fresh._index._vectors.keys()
        for chunk, vector in dense._vectors.items():
            np.testing.assert_array_equal(vector, fresh._index._vectors[chunk])
        for mode, ann in (("lexical", False), ("hybrid", False), ("hybrid", True)):
            query = rng.choice(("Relay", "Cache", "Queue uses", "one two"))
            assert engine.recall(query, mode=mode, use_ann=ann) == fresh.recall(
                query, mode=mode, use_ann=ann
            )


@pytest.mark.parametrize("replace_source", [True, False])
def test_losing_strongest_support_changes_path_not_surviving_edge(store, replace_source):
    engine = MemoryEngine(store, provider=OfflineCounts())
    text = "Relay uses Cache."
    facts = RuleExtractor().extract(text)
    weak = replace(facts, relations=(replace(facts.relations[0], confidence=0.3),))
    a = engine.remember("a", text)
    b = engine.remember("b", text, weak)
    left, right = store.resolutions("b")

    def step():
        engine.recall("Relay")
        walk = engine._graph.bfs(left.entity_id)
        return walk.path((right.entity_id, 1))[0]

    before = step()
    assert before.chunk_id == a.document.chunks[0].id
    if replace_source:
        new = engine.remember("a", "unrelated")
        assert new.document.id == a.document.id and new.document.revision == 2
    else:
        assert engine.forget("a") == 3
    assert engine._graph is None
    after = step()
    assert after.relation_id == before.relation_id
    assert (after.chunk_id, after.weight) == (b.document.chunks[0].id, 0.3)
    with pytest.raises(DocumentNotFoundError):
        store.get_embedding(before.chunk_id)
    assert not store.resolutions("a")
    assert engine.forget("b") == 4
    assert store.stats().entities == store.stats().relations == 0
    with pytest.raises(DocumentNotFoundError):
        engine.forget("b")
    assert store.stats().generation == 4


def test_rollback_never_touches_live_indexes(store):
    engine = MemoryEngine(store, provider=OfflineCounts())
    old = engine.remember("a", "Relay uses Cache.")
    hits = engine.recall("Relay")
    graph = engine._graph
    db = store._require_connection()
    db.execute("""CREATE TRIGGER reject_generation BEFORE UPDATE ON meta
                  BEGIN SELECT RAISE(ABORT, 'generation failure'); END""")
    for operation in (lambda: engine.remember("a", "Queue"), lambda: engine.forget("a")):
        with pytest.raises(sqlite3.IntegrityError, match="generation failure"):
            operation()
        assert not engine.indexes_dirty and not db.in_transaction
        assert store.get_document("a") == old.document
        assert engine.recall("Relay") == hits and engine._graph is graph


@pytest.mark.parametrize("delete", [False, True])
def test_partial_refresh_fails_closed_until_successful_rebuild(store, monkeypatch, delete):
    engine = MemoryEngine(store, provider=OfflineCounts())
    engine.remember("a", "Relay uses Cache.")
    engine.recall("Relay")
    peer = MemoryEngine(store, provider=OfflineCounts())

    def fail(*args):
        assert not store._require_connection().in_transaction
        assert store.stats().generation == 2
        with pytest.raises(StorageError, match="dirty"):
            engine.recall("Relay", mode="lexical")
        raise RuntimeError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(engine._index, "delete" if delete else "insert", fail)
        with pytest.raises(CommittedIndexError) as error:
            if delete:
                engine.forget("a")
            else:
                engine.remember("a", "Queue")
        assert error.value.generation == 2 and isinstance(error.value.__cause__, RuntimeError)
        assert engine.indexes_dirty
        assert not peer.recall("Relay", mode="lexical").hits
        patch.setattr(store, "graph_snapshot", fail)
        with pytest.raises(RuntimeError, match="injected"):
            engine.rebuild_indexes()
    for operation in (engine.search_dense, engine.recall, engine.forget):
        with pytest.raises(StorageError, match="dirty"):
            operation("a")
    assert engine.rebuild_indexes() == 2 and not engine.indexes_dirty
    assert engine.recall("Queue") == peer.recall("Queue")
    if not delete:
        retry = engine.remember("a", "Queue")
        assert not retry.changed and retry.generation == retry.document.revision == 2


def test_graph_only_backfill_model_switch_peers_and_restart(store):
    engine = MemoryEngine(store)
    first = engine.remember("a", "Relay uses Cache.")
    engine.remember("b", "# Relay")
    assert engine.reindex_embeddings(OfflineCounts()) == 3
    peer = MemoryEngine(store, provider=OfflineCounts())
    assert peer.recall("Relay") == engine.recall("Relay")
    assert engine.reindex_embeddings(OfflineLengths()) == 4
    assert store.get_document("a") == first.document
    assert store.get_embedding(first.document.chunks[0].id).dimension == 2
    with pytest.raises(ValidationError, match="mismatch"):
        peer.search_dense("Relay")
    with pytest.raises(ValidationError, match="mismatch"):
        peer.remember("a", "old space")
    exact, ann = (engine.recall("Relay", use_ann=flag) for flag in (False, True))
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        fresh = MemoryEngine(reopened, provider=OfflineLengths())
        assert fresh.recall("Relay") == exact
        assert fresh.recall("Relay", use_ann=True) == ann
        assert fresh.forget("a") == 5


def test_reindex_bad_late_batch_and_sql_abort_preserve_old_space(store):
    engine = MemoryEngine(store, provider=OfflineCounts(), chunking=ChunkConfig(1, 0))
    engine.remember("a", "Cache " * 33)
    before = engine.recall("Cache")
    db = store._require_connection()

    class Broken(OfflineLengths):
        def encode_batch(self, texts):
            assert not db.in_transaction
            if len(texts) == 1:
                return [[0, 0]]
            return super().encode_batch(texts)

    with pytest.raises(ValidationError, match="nonzero"):
        engine.reindex_embeddings(Broken())
    db.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON embeddings
                  WHEN NEW.chunk_id=2 BEGIN SELECT RAISE(ABORT, 'failed swap'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="failed swap"):
        engine.reindex_embeddings(OfflineLengths())
    assert engine.recall("Cache") == before
    assert MemoryEngine(store, provider=OfflineCounts()).recall("Cache") == before


def test_reindex_commit_then_rebuild_failure_recovers_new_model(store, monkeypatch):
    engine = MemoryEngine(store)
    engine.remember("a", "Cache")

    def fail(*args):
        raise RuntimeError("index failed")

    with monkeypatch.context() as patch:
        patch.setattr(VectorIndex, "insert", fail)
        with pytest.raises(CommittedIndexError) as error:
            engine.reindex_embeddings(OfflineLengths())
    assert error.value.generation == 2 and engine.indexes_dirty
    assert engine.rebuild_indexes() == 2
    assert engine.recall("Cache") == MemoryEngine(store, provider=OfflineLengths()).recall("Cache")


@pytest.mark.parametrize("operation", ["query", "remember", "reindex"])
def test_reentrant_encoder_cannot_publish_from_obsolete_base(store, operation, monkeypatch):
    provider = OfflineCounts()
    engine = MemoryEngine(store, provider=provider)
    engine.remember("a", "Relay")
    encode = provider.encode_batch

    def mutate(texts):
        store.delete_document("a")
        return encode(texts)

    with monkeypatch.context() as patch:
        patch.setattr(provider, "encode_batch", mutate)
        with pytest.raises(StorageError, match="generation changed"):
            if operation == "query":
                engine.search_dense("Relay")
            elif operation == "remember":
                engine.remember("a", "Cache")
            else:
                engine.reindex_embeddings(provider)
    assert store.stats().generation == 2 and not engine.recall("Relay").hits


def test_concurrent_engines_observe_complete_revisions(store):
    engines = [MemoryEngine(store, provider=OfflineCounts()) for _ in range(2)]

    def write_read(i):
        engine = engines[i % 2]
        result = engine.remember("a", f"Relay revision {i}")
        read = engine.recall("Relay")
        assert read.generation >= result.generation
        assert len(read.hits) == 1
        hit = read.hits[0]
        assert read.generation == hit.revision == hit.chunk_id == read.dense_search.generation
        assert hit.lexical and hit.dense
        return result.generation, i, read.generation, hit.text

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(write_read, range(32)))
    writes = {generation: f"Relay revision {i}" for generation, i, _, _ in results}
    assert set(writes) == set(range(1, 33))
    assert all(writes[generation] == text for _, _, generation, text in results)
    assert engines[0].recall("Relay") == engines[1].recall("Relay")


def test_v2_upgrade_and_last_support_without_mentions(store):
    engine = MemoryEngine(store)
    engine.remember("a", "Relay uses Cache.")
    extra = engine.remember("b", "an independent citation")
    db = store._require_connection()
    relation = db.execute("SELECT id FROM relations").fetchone()[0]
    store.add_relation_evidence(relation, extra.document.chunks[0].id, 0.6)
    # Recreate v2 before removing the only source that mentions the endpoints.
    db.executescript("""DROP TRIGGER refresh_name;
                        DROP INDEX idx_alias_spelling;
                        DROP TRIGGER prune_endpoints;
                        UPDATE meta SET value='2' WHERE key='schema_version';
                        PRAGMA user_version=2;""")
    engine.forget("a")
    store.close()
    with SQLiteMemoryStore(store.config) as reopened:
        stats = reopened.stats()
        assert (stats.schema_version, stats.generation, stats.entities, stats.relations) == (
            4,
            5,  # migration repairs both unsupported names in one generation
            2,
            1,
        )
        view = MemoryEngine(reopened).get_graph()
        assert all(n.canonical_name == "[unnamed]" and not n.normalized_name for n in view.nodes)
        assert view.edges[0].relation_id == relation
        assert MemoryEngine(reopened).forget("b") == 6
        assert reopened.stats().relations == reopened.stats().entities == 0


def test_identical_reindex_is_noop_but_corruption_requires_explicit_repair(store):
    engine = MemoryEngine(store)
    assert engine.reindex_embeddings(OfflineCounts()) == 1
    assert engine.reindex_embeddings(OfflineCounts()) == 1
    engine.remember("a", "Relay")
    before = engine.recall("Relay")
    assert engine.reindex_embeddings(OfflineCounts()) == 2
    with store._mutex, store._transaction() as db:
        db.execute("UPDATE embeddings SET vector_blob=x'00'")
    with pytest.raises(StorageError, match="byte length"):
        engine.rebuild_indexes()
    assert engine.indexes_dirty
    assert engine.reindex_embeddings(OfflineCounts()) == 4
    assert engine.recall("Relay").hits == before.hits


def test_restart_after_process_exits_with_dirty_delta(store):
    config = store.config
    store.close()
    # Leave WAL and lock cleanup to SQLite and the OS rather than normal close().
    writer = """
import os
import sys
from pathlib import Path
from mnemograph import CommittedIndexError, DatabaseConfig, MemoryEngine, SQLiteMemoryStore

store = SQLiteMemoryStore(DatabaseConfig(Path(sys.argv[1])))
engine = MemoryEngine(store)
engine.remember("a", "Relay uses Cache.")

def fail(*args):
    raise RuntimeError("injected after commit")

engine._lexical.insert = fail
try:
    engine.remember("a", "Relay uses Queue.")
except CommittedIndexError as exc:
    if exc.generation == 2 and engine.indexes_dirty:
        os._exit(0)
raise AssertionError("expected a committed but dirty replacement")
"""
    subprocess.run([sys.executable, "-c", writer, str(config.path)], check=True, timeout=15)
    with SQLiteMemoryStore(config) as reopened:
        engine = MemoryEngine(reopened)
        result = engine.recall("Queue", mode="lexical")
        assert result.generation == result.hits[0].revision == 2
        assert not engine.recall("Cache", mode="lexical").hits
        assert engine.rebuild_indexes() == 2
        assert engine._graph.entities == {r.entity_id for r in reopened.resolutions("a")}
