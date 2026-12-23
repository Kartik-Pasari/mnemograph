"""Transactional SQLite authority and committed graph snapshot reads."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
import threading
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embeddings import EmbeddingProvider, ModelIdentity
    from .ingestion import PreparedFacts

from .config import DatabaseConfig
from .graph import GraphSnapshot
from .types import (
    ChunkInput,
    ChunkRecord,
    DocumentRecord,
    EmbeddingRecord,
    EntityRecord,
    RememberResult,
    Resolution,
    StoreStats,
)

SCHEMA_VERSION = 4


class StorageError(Exception):
    """Base error for storage failures."""


class ValidationError(StorageError, ValueError):
    """Input violates an explicit storage invariant or bound."""


class DatabaseLockError(StorageError):
    """Another cooperating process owns the database lock."""


class DatabaseBusyError(StorageError):
    """SQLite could not acquire a lock within the configured timeout."""


class DatabaseClosedError(StorageError):
    """An operation was attempted after close()."""


class SchemaVersionError(StorageError):
    """The database is newer than this package understands."""


class DocumentNotFoundError(StorageError):
    """A requested source key or document ID does not exist."""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL UNIQUE,
    raw_text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    extractor_identity TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 1)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL CHECK (start_offset >= 0),
    end_offset INTEGER NOT NULL CHECK (end_offset >= start_offset),
    UNIQUE(document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id, ordinal);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    normalized_alias TEXT NOT NULL,
    display_alias TEXT NOT NULL,
    source_chunk_id INTEGER REFERENCES chunks(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_aliases_normalized ON aliases(normalized_alias);
CREATE TABLE IF NOT EXISTS mentions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    surface TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence > 0 AND confidence <= 1),
    UNIQUE(entity_id, chunk_id, surface)
);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_mentions_chunk ON mentions(chunk_id);
CREATE TABLE IF NOT EXISTS relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    predicate TEXT NOT NULL,
    target_entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    UNIQUE(source_entity_id, predicate, target_entity_id)
);
CREATE INDEX IF NOT EXISTS idx_relations_source ON relations(source_entity_id);
CREATE INDEX IF NOT EXISTS idx_relations_target ON relations(target_entity_id);
CREATE TABLE IF NOT EXISTS relation_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    relation_id INTEGER NOT NULL REFERENCES relations(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    confidence REAL NOT NULL CHECK (confidence > 0 AND confidence <= 1),
    UNIQUE(relation_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_relation_evidence_chunk ON relation_evidence(chunk_id);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model_identity TEXT NOT NULL,
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    vector_blob BLOB NOT NULL
);
"""


# NULL context distinguishes manually created v1 entities from resolved ones.
# Keep manual graph nodes and unsupported manual triples legal as in M2.
INGESTION_SQL = """
ALTER TABLE entities ADD COLUMN context_key TEXT;
ALTER TABLE aliases ADD COLUMN kind TEXT;
ALTER TABLE aliases ADD COLUMN context_key TEXT;
ALTER TABLE aliases ADD COLUMN decision TEXT;
ALTER TABLE aliases ADD COLUMN start_offset INTEGER;
ALTER TABLE relations ADD COLUMN managed INTEGER NOT NULL DEFAULT 0;
ALTER TABLE relation_evidence ADD COLUMN start_offset INTEGER;
ALTER TABLE relation_evidence ADD COLUMN end_offset INTEGER;
CREATE INDEX idx_entity_block ON entities(kind, context_key, substr(normalized_name,1,3));
CREATE INDEX idx_alias_exact ON aliases(kind, context_key, normalized_alias, entity_id);
CREATE INDEX idx_alias_chunk ON aliases(source_chunk_id);
CREATE INDEX idx_alias_entity ON aliases(entity_id);

-- Remove source aliases before v1's SET NULL action. Drop support before
-- mentions so the last mention can see whether an edge still needs its node.
CREATE TRIGGER remove_chunk_facts BEFORE DELETE ON chunks BEGIN
    DELETE FROM aliases WHERE source_chunk_id=OLD.id;
    DELETE FROM relation_evidence WHERE chunk_id=OLD.id;
    DELETE FROM mentions WHERE chunk_id=OLD.id;
END;
CREATE TRIGGER prune_relation AFTER DELETE ON relation_evidence BEGIN
    DELETE FROM relations WHERE id=OLD.relation_id AND managed=1
        AND NOT EXISTS (SELECT 1 FROM relation_evidence WHERE relation_id=OLD.relation_id);
END;
CREATE TRIGGER prune_entity AFTER DELETE ON mentions BEGIN
    DELETE FROM entities WHERE id=OLD.entity_id AND context_key IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM mentions WHERE entity_id=OLD.entity_id)
        AND NOT EXISTS (SELECT 1 FROM aliases WHERE entity_id=OLD.entity_id)
        AND NOT EXISTS (SELECT 1 FROM relations WHERE source_entity_id=OLD.entity_id)
        AND NOT EXISTS (SELECT 1 FROM relations WHERE target_entity_id=OLD.entity_id);
END;
"""


# A low-level evidence row need not mention either endpoint. Its deletion can
# remove the last reference long after the last mention trigger has fired.
LIFECYCLE_SQL = """
CREATE TRIGGER prune_endpoints AFTER DELETE ON relations WHEN OLD.managed=1 BEGIN
    DELETE FROM entities
        WHERE id IN (OLD.source_entity_id, OLD.target_entity_id) AND context_key IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM mentions WHERE entity_id=entities.id)
        AND NOT EXISTS (SELECT 1 FROM aliases WHERE entity_id=entities.id)
        AND NOT EXISTS (SELECT 1 FROM relations WHERE source_entity_id=entities.id)
        AND NOT EXISTS (SELECT 1 FROM relations WHERE target_entity_id=entities.id);
END;
"""


# Keep a supported literal spelling, not just a matching normalized key.
# Manual evidence can keep endpoints alive after *all* aliases disappear.
REFRESH_NAME_SQL = """
UPDATE entities SET
    canonical_name = COALESCE((SELECT display_alias FROM aliases
        WHERE entity_id=entities.id ORDER BY id LIMIT 1), '[unnamed]'),
    normalized_name = COALESCE((SELECT normalized_alias FROM aliases
        WHERE entity_id=entities.id ORDER BY id LIMIT 1), '')
WHERE context_key IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM aliases WHERE entity_id=entities.id AND display_alias=entities.canonical_name
)
"""

NAME_SUPPORT_SQL = f"""
CREATE INDEX idx_alias_spelling ON aliases(entity_id, display_alias);
CREATE TRIGGER refresh_name AFTER DELETE ON aliases BEGIN
    {REFRESH_NAME_SQL} AND id=OLD.entity_id AND canonical_name=OLD.display_alias;
END;
"""


class SQLiteMemoryStore(AbstractContextManager["SQLiteMemoryStore"]):
    """One cooperating process's synchronous owner for a local SQLite file."""

    def __init__(self, config: DatabaseConfig):
        # Resolve at open, not when the caller first constructs the configuration.
        # SQLite sidecars and the cooperating lock must share one pathname.
        self.config = (
            config
            if config.path == Path(":memory:")
            else replace(config, path=config.path.resolve())
        )
        self._mutex = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._lock_file = None
        self._closed = False
        self._acquire_process_lock()
        try:
            self._open()
        except BaseException:
            self._release_process_lock()
            raise

    def _acquire_process_lock(self) -> None:
        if self.config.path == Path(":memory:"):
            return
        self.config.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            links = self.config.path.stat().st_nlink
        except FileNotFoundError:
            pass  # SQLite will create the file under the adjacent lock.
        else:
            if links > 1:
                raise DatabaseLockError("hard-linked databases are unsupported")
        lock_path = Path(str(self.config.path) + ".lock")
        self._lock_file = lock_path.open("a+")
        try:
            import fcntl

            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, BlockingIOError, OSError) as exc:
            self._lock_file.close()
            self._lock_file = None
            raise DatabaseLockError(f"could not acquire cooperating lock: {lock_path}") from exc

    def _release_process_lock(self) -> None:
        if self._lock_file is not None:
            try:
                import fcntl

                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_file.close()
                self._lock_file = None

    def _open(self) -> None:
        path = ":memory:" if self.config.path == Path(":memory:") else str(self.config.path)
        connection = sqlite3.connect(
            path,
            timeout=self.config.busy_timeout_ms / 1000,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection = connection
        try:
            self._configure(connection)
            self._migrate()
        except BaseException:
            self._connection = None
            connection.close()
            raise

    def _configure(self, connection: sqlite3.Connection) -> None:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise StorageError("SQLite foreign_keys could not be enabled")
        if self.config.path != Path(":memory:"):
            mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode not in {"wal", "memory"}:
                raise StorageError(f"unsupported SQLite journal mode: {mode}")
        connection.execute(f"PRAGMA busy_timeout = {self.config.busy_timeout_ms}")

    def _migrate(self) -> None:
        connection = self._require_connection()
        current = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema {current} is newer than supported {SCHEMA_VERSION}"
            )
        if current == SCHEMA_VERSION:
            return
        # executescript commits any prior transaction, so BEGIN inside the script.
        migrations = (SCHEMA_SQL, INGESTION_SQL, LIFECYCLE_SQL, NAME_SUPPORT_SQL)
        try:
            connection.executescript("BEGIN IMMEDIATE;\n" + "".join(migrations[current:]))
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            connection.execute("INSERT OR IGNORE INTO meta VALUES ('data_generation', '0')")
            # A v2/v3 store can already have stale names from earlier deletes.
            if current in (2, 3) and connection.execute(REFRESH_NAME_SQL).rowcount:
                self._bump_generation(connection)
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def _require_connection(self) -> sqlite3.Connection:
        if self._closed or self._connection is None:
            raise DatabaseClosedError("store is closed")
        return self._connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._require_connection()
        if connection.in_transaction:
            raise StorageError("cannot nest a write transaction")
        before = connection.total_changes
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            # One stamp for all changes, including trigger and low-level writes.
            if connection.total_changes != before:
                self._bump_generation(connection)
            connection.execute("COMMIT")
        except sqlite3.OperationalError as exc:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise DatabaseBusyError(str(exc)) from exc
            raise
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="microseconds")

    def _validate_source(self, source_key: str, raw_text: str) -> None:
        if (
            not isinstance(source_key, str)
            or not source_key
            or len(source_key.encode()) > self.config.max_source_key_bytes
        ):
            raise ValidationError("source_key must be non-empty and within its byte limit")
        if not isinstance(raw_text, str) or len(raw_text.encode()) > self.config.max_text_bytes:
            raise ValidationError("raw_text must be text and within its byte limit")

    def _validate_document(
        self, source_key: str, raw_text: str, chunks: Sequence[ChunkInput], extractor: str
    ) -> None:
        self._validate_source(source_key, raw_text)
        if not extractor:
            raise ValidationError("extractor_identity must be non-empty")
        if len(chunks) > self.config.max_chunks_per_document:
            raise ValidationError("too many chunks")
        for ordinal, chunk in enumerate(chunks):
            if type(chunk.ordinal) is not int or chunk.ordinal != ordinal:
                raise ValidationError("chunks must have contiguous ordinals starting at zero")
            if (
                not isinstance(chunk.text, str)
                or type(chunk.start_offset) is not int
                or type(chunk.end_offset) is not int
                or chunk.start_offset < 0
                or chunk.end_offset < chunk.start_offset
                or chunk.end_offset > len(raw_text)
                or chunk.text != raw_text[chunk.start_offset : chunk.end_offset]
            ):
                raise ValidationError("chunk must match its source span")

    def _generation(self, connection: sqlite3.Connection) -> int:
        row = connection.execute("SELECT value FROM meta WHERE key = 'data_generation'").fetchone()
        return int(row[0])

    def _bump_generation(self, connection: sqlite3.Connection) -> int:
        generation = self._generation(connection) + 1
        connection.execute(
            "UPDATE meta SET value = ? WHERE key = 'data_generation'", (str(generation),)
        )
        return generation

    def remember(
        self,
        source_key: str,
        raw_text: str,
        chunks: Sequence[ChunkInput],
        extractor_identity: str = "manual:v1",
    ) -> RememberResult:
        """Insert or atomically replace one document; exact repeats are no-ops."""
        return self._remember(source_key, raw_text, tuple(chunks), extractor_identity)

    def _remember(
        self,
        source_key: str,
        raw_text: str,
        chunks: tuple[ChunkInput, ...],
        extractor_identity: str,
        facts: PreparedFacts | None = None,
        provider: EmbeddingProvider | None = None,
    ) -> RememberResult:
        self._validate_document(source_key, raw_text, chunks, extractor_identity)
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        with self._mutex:
            connection = self._require_connection()
            if provider is not None:
                self._check_model(
                    provider.identity.key, provider.identity.dimension, require_complete=True
                )
            existing = connection.execute(
                "SELECT * FROM documents WHERE source_key = ?", (source_key,)
            ).fetchone()
            if (
                existing
                and existing["content_sha256"] == digest
                and existing["extractor_identity"] == extractor_identity
            ):
                saved = self._document_from_row(connection, existing)
                layout = tuple(
                    ChunkInput(c.ordinal, c.text, c.start_offset, c.end_offset)
                    for c in saved.chunks
                )
                if layout == chunks:
                    return RememberResult(saved, False, self._generation(connection))

            # The owner lock keeps the duplicate check valid while encoding outside SQL.
            if provider is not None:
                from .embeddings import encode

                model = provider.identity
                baseline = self._generation(connection)
                rows = encode(provider, [chunk.text for chunk in chunks])
                if self._generation(connection) != baseline:
                    raise StorageError("generation changed during encoding")
                blobs = [row.astype("<f4", copy=False).tobytes() for row in rows]
            elif connection.execute("SELECT 1 FROM meta WHERE key='embedding_identity'").fetchone():
                raise ValidationError("this store requires its embedding provider")

            with self._transaction():
                now = self._now()
                if existing is None:
                    cursor = connection.execute(
                        """INSERT INTO documents
                        (source_key, raw_text, content_sha256, extractor_identity,
                         created_at, updated_at, revision)
                        VALUES (?, ?, ?, ?, ?, ?, 1)""",
                        (source_key, raw_text, digest, extractor_identity, now, now),
                    )
                    document_id = int(cursor.lastrowid)
                    revision = 1
                else:
                    document_id = int(existing["id"])
                    revision = int(existing["revision"]) + 1
                    connection.execute(
                        """UPDATE documents SET raw_text=?, content_sha256=?, extractor_identity=?,
                        updated_at=?, revision=? WHERE id=?""",
                        (raw_text, digest, extractor_identity, now, revision, document_id),
                    )
                    connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
                self._insert_chunks(connection, document_id, chunks)
                document = self._document_by_id(connection, document_id)
                if facts is not None:
                    facts.write(connection, document.chunks)
                if provider is not None:
                    self._bind_model(model.key, model.dimension)
                    connection.executemany(
                        """INSERT INTO embeddings(chunk_id, model_identity, dimension, vector_blob)
                           VALUES (?, ?, ?, ?)""",
                        (
                            (chunk.id, model.key, model.dimension, blob)
                            for chunk, blob in zip(document.chunks, blobs, strict=True)
                        ),
                    )
            return RememberResult(document, True, self._generation(connection))

    def _insert_chunks(
        self, connection: sqlite3.Connection, document_id: int, chunks: Sequence[ChunkInput]
    ) -> None:
        connection.executemany(
            "INSERT INTO chunks(document_id, ordinal, text, start_offset, end_offset) "
            "VALUES (?, ?, ?, ?, ?)",
            [(document_id, c.ordinal, c.text, c.start_offset, c.end_offset) for c in chunks],
        )

    def _document_from_row(
        self, connection: sqlite3.Connection, row: sqlite3.Row
    ) -> DocumentRecord:
        chunks = tuple(
            self._chunk_from_row(item)
            for item in connection.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal", (row["id"],)
            )
        )
        return DocumentRecord(
            row["id"],
            row["source_key"],
            row["raw_text"],
            row["content_sha256"],
            row["extractor_identity"],
            row["revision"],
            row["created_at"],
            row["updated_at"],
            chunks,
        )

    def _document_by_id(self, connection: sqlite3.Connection, document_id: int) -> DocumentRecord:
        row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            raise DocumentNotFoundError(str(document_id))
        return self._document_from_row(connection, row)

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            row["id"],
            row["document_id"],
            row["ordinal"],
            row["text"],
            row["start_offset"],
            row["end_offset"],
        )

    def get_document(self, source_key: str) -> DocumentRecord:
        with self._mutex:
            connection = self._require_connection()
            row = connection.execute(
                "SELECT * FROM documents WHERE source_key = ?", (source_key,)
            ).fetchone()
            if row is None:
                raise DocumentNotFoundError(source_key)
            return self._document_from_row(connection, row)

    def resolutions(self, source_key: str) -> tuple[Resolution, ...]:
        """Return source-backed decisions in chunk and mention order."""
        with self._mutex:
            rows = self._require_connection().execute(
                """SELECT a.entity_id, c.id, a.display_alias, a.start_offset, a.decision
                   FROM documents d JOIN chunks c ON c.document_id=d.id
                   JOIN aliases a ON a.source_chunk_id=c.id
                   WHERE d.source_key=? AND a.decision IS NOT NULL
                   ORDER BY c.ordinal, a.start_offset, a.id""",
                (source_key,),
            )
            return tuple(Resolution(*row) for row in rows)

    def delete_document(self, source_key: str) -> int:
        with self._mutex:
            connection = self._require_connection()
            with self._transaction():
                cursor = connection.execute(
                    "DELETE FROM documents WHERE source_key = ?", (source_key,)
                )
                if cursor.rowcount == 0:
                    raise DocumentNotFoundError(source_key)
            return self._generation(connection)

    def create_entity(self, kind: str, canonical_name: str, normalized_name: str) -> EntityRecord:
        if not kind or not canonical_name or not normalized_name:
            raise ValidationError("entity fields must be non-empty")
        with self._mutex:
            connection = self._require_connection()
            with self._transaction():
                cursor = connection.execute(
                    "INSERT INTO entities(kind, canonical_name, normalized_name) VALUES (?, ?, ?)",
                    (kind, canonical_name, normalized_name),
                )
                return EntityRecord(int(cursor.lastrowid), kind, canonical_name, normalized_name)

    def create_relation(self, source_entity_id: int, predicate: str, target_entity_id: int) -> int:
        """Persist a directed relation; it is traversable only with evidence."""
        if not predicate:
            raise ValidationError("predicate must be non-empty")
        with self._mutex:
            connection = self._require_connection()
            with self._transaction():
                try:
                    cursor = connection.execute(
                        "INSERT INTO relations(source_entity_id, predicate, target_entity_id) "
                        "VALUES (?, ?, ?)",
                        (source_entity_id, predicate, target_entity_id),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValidationError(
                        "relation violates foreign key or uniqueness constraint"
                    ) from exc
                return int(cursor.lastrowid)

    def add_relation_evidence(self, relation_id: int, chunk_id: int, confidence: float) -> int:
        """Attach one distinct supporting chunk to a relation."""
        if not 0 < confidence <= 1:
            raise ValidationError("relation confidence must be in (0, 1]")
        with self._mutex, self._transaction() as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO relation_evidence(relation_id, chunk_id, confidence) "
                    "VALUES (?, ?, ?)",
                    (relation_id, chunk_id, confidence),
                )
            except sqlite3.IntegrityError as exc:
                raise ValidationError("duplicate or missing relation/chunk") from exc
            return int(cursor.lastrowid)

    def graph_snapshot(self) -> GraphSnapshot:
        """Materialize one generation under the owner lock; never cache a partial build."""
        with self._mutex:
            connection = self._require_connection()
            if connection.in_transaction:
                raise StorageError("cannot snapshot uncommitted graph data")
            return GraphSnapshot(
                self._generation(connection),
                (row[0] for row in connection.execute("SELECT id FROM entities")),
                connection.execute(
                    """SELECT r.id, r.source_entity_id, r.predicate, r.target_entity_id,
                              e.chunk_id, e.confidence
                       FROM relations r JOIN relation_evidence e ON r.id = e.relation_id"""
                ),
                connection.execute(
                    """SELECT entity_id, chunk_id, MAX(confidence)
                       FROM mentions GROUP BY entity_id, chunk_id"""
                ),
            )

    def add_mention(self, entity_id: int, chunk_id: int, surface: str, confidence: float) -> int:
        if not surface or not 0 < confidence <= 1:
            raise ValidationError("mention surface and confidence are invalid")
        with self._mutex:
            connection = self._require_connection()
            with self._transaction():
                try:
                    cursor = connection.execute(
                        "INSERT INTO mentions(entity_id, chunk_id, surface, confidence) "
                        "VALUES (?, ?, ?, ?)",
                        (entity_id, chunk_id, surface, confidence),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValidationError(
                        "mention violates foreign key or uniqueness constraint"
                    ) from exc
                return int(cursor.lastrowid)

    def _check_model(self, key: str, dimension: int, *, require_complete: bool = False) -> None:
        """Called under the owner lock; v1/v2 manual rows may predate the meta binding."""
        if (
            not isinstance(key, str)
            or not key.strip()
            or type(dimension) is not int
            or dimension <= 0
        ):
            raise ValidationError("invalid embedding identity or dimension")
        db = self._require_connection()
        bound = db.execute("SELECT value FROM meta WHERE key='embedding_identity'").fetchone()
        if bound:
            mismatch = bound[0] != f"{dimension}:{key}"
        else:
            # Before the first dense write, a graph-only writer may have added chunks
            # since the engine opened. Never bind an incomplete legacy collection.
            if (
                require_complete
                and db.execute(
                    """SELECT 1 FROM chunks c LEFT JOIN embeddings e ON c.id=e.chunk_id
                   WHERE e.chunk_id IS NULL LIMIT 1"""
                ).fetchone()
            ):
                raise StorageError("missing embedding; full reindex required")
            mismatch = (
                db.execute(
                    "SELECT 1 FROM embeddings WHERE model_identity != ? OR dimension != ? LIMIT 1",
                    (key, dimension),
                ).fetchone()
                is not None
            )
        if mismatch:
            raise ValidationError("embedding model mismatch; full reindex required")

    def _bind_model(self, key: str, dimension: int) -> None:
        self._check_model(key, dimension)
        self._require_connection().execute(
            "INSERT OR IGNORE INTO meta VALUES ('embedding_identity', ?)", (f"{dimension}:{key}",)
        )

    def _reindex_embeddings(self, provider: EmbeddingProvider, model: ModelIdentity) -> int:
        """Caller holds the lock. Stage every blob before replacing any persisted row."""
        from .embeddings import encode

        db = self._require_connection()
        baseline = self._generation(db)
        bound = db.execute("SELECT value FROM meta WHERE key='embedding_identity'").fetchone()
        changed = not bound or bound[0] != f"{model.dimension}:{model.key}"
        chunks = db.execute(
            """SELECT c.id, c.text, e.model_identity, e.dimension, e.vector_blob
               FROM chunks c LEFT JOIN embeddings e ON e.chunk_id=c.id ORDER BY c.id"""
        )
        staged: list[tuple[int, bytes]] = []
        while batch := chunks.fetchmany(32):
            vectors = encode(provider, [row["text"] for row in batch])
            if provider.identity != model or self._generation(db) != baseline:
                raise StorageError("model or generation changed during reindex")
            for row, vector in zip(batch, vectors, strict=True):
                blob = vector.astype("<f4", copy=False).tobytes()
                staged.append((row["id"], blob))
                if (row["model_identity"], row["dimension"], row["vector_blob"]) != (
                    model.key,
                    model.dimension,
                    blob,
                ):
                    changed = True
        if not changed:
            return baseline

        with self._transaction():
            db.execute("DELETE FROM embeddings")
            db.execute("DELETE FROM meta WHERE key='embedding_identity'")
            self._bind_model(model.key, model.dimension)
            db.executemany(
                """INSERT INTO embeddings(chunk_id, vector_blob, model_identity, dimension)
                   VALUES (?, ?, ?, ?)""",
                ((chunk, blob, model.key, model.dimension) for chunk, blob in staged),
            )
        return self._generation(db)

    def put_embedding(self, embedding: EmbeddingRecord) -> None:
        values = tuple(float(value) for value in embedding.values)
        if embedding.dimension != len(values) or embedding.dimension <= 0:
            raise ValidationError("embedding dimension does not match values")
        if any(not math.isfinite(value) for value in values):
            raise ValidationError("embedding contains non-finite values")
        norm = math.sqrt(sum(value * value for value in values))
        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValidationError("embedding must be L2-normalized")
        try:
            blob = struct.pack(f"<{embedding.dimension}f", *values)
        except (OverflowError, struct.error) as exc:
            raise ValidationError("embedding values cannot be represented as float32") from exc
        with self._mutex:
            connection = self._require_connection()
            with self._transaction():
                if (
                    connection.execute(
                        "SELECT 1 FROM chunks WHERE id = ?", (embedding.chunk_id,)
                    ).fetchone()
                    is None
                ):
                    raise DocumentNotFoundError(f"chunk {embedding.chunk_id}")
                self._check_model(embedding.model_identity, embedding.dimension)
                connection.execute(
                    "INSERT OR REPLACE INTO embeddings "
                    "(chunk_id, model_identity, dimension, vector_blob) VALUES (?, ?, ?, ?)",
                    (embedding.chunk_id, embedding.model_identity, embedding.dimension, blob),
                )

    def get_embedding(self, chunk_id: int) -> EmbeddingRecord:
        with self._mutex:
            connection = self._require_connection()
            row = connection.execute(
                "SELECT * FROM embeddings WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                raise DocumentNotFoundError(f"embedding for chunk {chunk_id}")
            return self._decode_embedding(row)

    @staticmethod
    def _decode_embedding(row: sqlite3.Row) -> EmbeddingRecord:
        if type(row["dimension"]) is not int or row["dimension"] <= 0:
            raise StorageError("invalid stored embedding dimension")
        expected_bytes = row["dimension"] * 4
        blob = row["vector_blob"]
        if not isinstance(blob, bytes) or len(blob) != expected_bytes:
            raise StorageError("stored embedding has an invalid byte length")
        values = struct.unpack(f"<{row['dimension']}f", blob)
        if any(not math.isfinite(value) for value in values):
            raise StorageError("stored embedding contains non-finite values")
        if not math.isclose(
            math.sqrt(sum(value * value for value in values)), 1.0, rel_tol=1e-4, abs_tol=1e-4
        ):
            raise StorageError("stored embedding is not L2-normalized")
        return EmbeddingRecord(row["chunk_id"], row["model_identity"], row["dimension"], values)

    def _embedding_rows(self, key: str, dimension: int) -> Iterator[EmbeddingRecord]:
        """Stream a complete snapshot. Caller holds the owner lock throughout."""
        db = self._require_connection()
        self._check_model(key, dimension)
        rows = db.execute(
            """SELECT e.* FROM chunks c LEFT JOIN embeddings e ON e.chunk_id=c.id
               ORDER BY c.id"""
        )
        for row in rows:
            if row["chunk_id"] is None:
                raise StorageError("missing embedding; full reindex required")
            if row["model_identity"] != key or row["dimension"] != dimension:
                raise StorageError("stored embedding model mismatch")
            yield self._decode_embedding(row)

    def stats(self) -> StoreStats:
        with self._mutex:
            connection = self._require_connection()
            counts = {
                table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("documents", "chunks", "entities", "relations")
            }
            return StoreStats(
                SCHEMA_VERSION,
                self._generation(connection),
                counts["documents"],
                counts["chunks"],
                counts["entities"],
                counts["relations"],
            )

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._closed = True
            self._release_process_lock()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        # Best effort only: construction may have failed partway through.
        with suppress(Exception):
            self.close()
