"""Prepare bounded source-backed assertions, then persist them with their document."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embeddings import EmbeddingProvider
    from .vector import LSHConfig, SearchResult, VectorIndex

from .entities import normalize, resolve
from .extraction import (
    MAX_MENTIONS,
    MAX_RELATIONS,
    PREDICATES,
    Assertions,
    Extractor,
    Mention,
    Relation,
    RuleExtractor,
)
from .graph import GraphSnapshot, Limits, Step
from .lexical import LexicalIndex
from .retrieval import Mode, RecallResult, Source, assemble, validate_request
from .storage import SQLiteMemoryStore, StorageError, ValidationError
from .types import ChunkInput, ChunkRecord, DocumentRecord, EntityRecord, RememberResult, StoreStats


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    size: int = 150
    overlap: int = 20

    def __post_init__(self) -> None:
        if type(self.size) is not int or not 1 <= self.size <= 180:
            raise ValidationError("chunk size must be 1..180")
        if type(self.overlap) is not int or not 0 <= self.overlap <= self.size // 2:
            raise ValidationError("overlap must be at most half the window")


def chunk_text(
    text: str, config: ChunkConfig = ChunkConfig(), *, limit: int = 10_000
) -> tuple[ChunkInput, ...]:
    """Bound the pending window, even on unbroken input or enormous whitespace gaps."""
    chunks = []
    window: list[tuple[int, int]] = []

    def emit(count: int) -> None:
        if len(chunks) >= limit:
            raise ValidationError("too many chunks")
        start, end = window[0][0], window[count - 1][1]
        chunks.append(ChunkInput(len(chunks), text[start:end], start, end))

    for token in re.finditer(r"\S{1,128}", text):
        if window and token.end() - window[0][0] > 4096:
            emit(len(window))
            window.clear()
        if len(window) == config.size:
            # Prefer a late paragraph break, then a sentence end, then a hard cut.
            cut = config.size
            sentence = None
            for i in range(config.size, config.size // 2, -1):
                end = window[i - 1][1]
                following = window[i][0] if i < config.size else token.start()
                if text.count("\n", end, following) >= 2:
                    cut = i
                    break
                if sentence is None and text[end - 1] in ".!?":
                    sentence = i
            else:
                cut = sentence or config.size
            emit(cut)
            del window[: cut - config.overlap]
        window.append(token.span())
    if window:
        emit(len(window))
    return tuple(chunks)


def _label(value: str, limit: int = 128) -> None:
    if not isinstance(value, str) or len(value) > limit or not normalize(value) or "\x00" in value:
        raise ValidationError("invalid or oversized label")


def _span(text: str, start: int, quote: str, confidence: float) -> int:
    if type(confidence) not in (int, float) or not 0 < confidence <= 1:
        raise ValidationError("confidence must be in (0, 1]")
    if type(start) is not int or start < 0 or not text.startswith(quote, start):
        raise ValidationError("evidence does not match the source")
    return start + len(quote)


@dataclass(frozen=True, slots=True)
class PreparedFacts:
    mentions: tuple[tuple[Mention, range], ...]
    relations: tuple[tuple[Relation, range], ...]

    def write(self, db: sqlite3.Connection, chunks: tuple[ChunkRecord, ...]) -> None:
        ids: dict[str, int] = {}
        primary = {m.key: m for m, _ in self.mentions if m.alias_of is None}
        names = {normalize(m.surface) for m, _ in self.mentions}
        for mention, ordinals in self.mentions:
            if mention.alias_of is not None:
                entity, decision = ids[mention.alias_of], "asserted"
            else:
                entity, decision = resolve(db, mention, names)
            ids[mention.key] = entity
            for ordinal in ordinals:
                chunk = chunks[ordinal].id
                db.execute(
                    """INSERT INTO aliases(entity_id, normalized_alias, display_alias,
                       source_chunk_id, kind, context_key, decision, start_offset)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        entity,
                        normalize(mention.surface),
                        mention.surface,
                        chunk,
                        normalize(mention.kind),
                        mention.context,
                        decision,
                        mention.start,
                    ),
                )
                db.execute(
                    """INSERT INTO mentions(entity_id, chunk_id, surface, confidence)
                       VALUES (?, ?, ?, ?) ON CONFLICT(entity_id, chunk_id, surface)
                       DO UPDATE SET confidence=max(confidence, excluded.confidence)""",
                    (entity, chunk, mention.surface, mention.confidence),
                )
        for relation, ordinals in self.relations:
            triple = ids[relation.source], relation.predicate, ids[relation.target]
            if triple[0] == triple[2] and relation.source in primary and relation.target in primary:
                left, right = primary[relation.source], primary[relation.target]
                if normalize(left.surface) != normalize(right.surface):
                    raise ValidationError(
                        "distinct endpoints resolved to one ID; supply context or alias_of"
                    )
            db.execute(
                """INSERT INTO relations(source_entity_id, predicate, target_entity_id, managed)
                   VALUES (?, ?, ?, 1) ON CONFLICT DO NOTHING""",
                triple,
            )
            relation_id = db.execute(
                """SELECT id FROM relations WHERE source_entity_id=? AND predicate=?
                   AND target_entity_id=?""",
                triple,
            ).fetchone()[0]
            for ordinal in ordinals:
                db.execute(
                    """INSERT INTO relation_evidence
                       (relation_id, chunk_id, confidence, start_offset, end_offset)
                       VALUES (?, ?, ?, ?, ?) ON CONFLICT(relation_id, chunk_id)
                       DO UPDATE SET confidence=excluded.confidence,
                       start_offset=excluded.start_offset, end_offset=excluded.end_offset
                       WHERE excluded.confidence > confidence""",
                    (
                        relation_id,
                        chunks[ordinal].id,
                        relation.confidence,
                        relation.start,
                        relation.start + len(relation.quote),
                    ),
                )


def prepare(
    text: str, chunks: tuple[ChunkInput, ...], facts: Assertions, *, structured: bool
) -> PreparedFacts:
    if (
        not isinstance(facts, Assertions)
        or not isinstance(facts.mentions, tuple)
        or not isinstance(facts.relations, tuple)
        or len(facts.mentions) > MAX_MENTIONS
        or len(facts.relations) > MAX_RELATIONS
    ):
        raise ValidationError("malformed or oversized assertions")
    starts = [c.start_offset for c in chunks]
    ends = [c.end_offset for c in chunks]

    def containing(start: int, end: int) -> range:
        ordinals = range(bisect_left(ends, end), bisect_right(starts, start))
        if not ordinals:
            raise ValidationError("evidence must fit inside a chunk")
        return ordinals

    by_key: dict[str, Mention] = {}
    mentions = []
    for m in facts.mentions:
        if not isinstance(m, Mention):
            raise ValidationError("invalid mention")
        _label(m.key)
        _label(m.kind, 48)
        _label(m.surface)
        if m.context != "":
            _label(m.context)
        if m.alias_of is not None:
            if not structured:
                raise ValidationError("only structured inputs can assert aliases")
            _label(m.alias_of)
        if m.key in by_key or len(normalize(m.surface)) > 128:
            raise ValidationError("duplicate mention key or oversized normalized name")
        end = _span(text, m.start, m.surface, m.confidence)
        by_key[m.key] = m
        mentions.append((m, containing(m.start, end)))
    for m in by_key.values():
        if m.alias_of is not None:
            primary = by_key.get(m.alias_of)
            if (
                not primary
                or primary.alias_of is not None
                or primary.context != m.context
                or normalize(primary.kind) != normalize(m.kind)
            ):
                raise ValidationError("invalid alias reference or incompatible identity")

    relations = []
    for r in facts.relations:
        if not isinstance(r, Relation):
            raise ValidationError("invalid relation")
        _label(r.source)
        _label(r.target)
        _label(r.predicate)
        _label(r.quote, 4096)
        if r.predicate not in PREDICATES:
            raise ValidationError("unsupported predicate")
        end = _span(text, r.start, r.quote, r.confidence)
        for key in (r.source, r.target):
            endpoint = by_key.get(key)
            if (
                not endpoint
                or endpoint.start < r.start
                or endpoint.start + len(endpoint.surface) > end
            ):
                raise ValidationError("quote must contain both referenced endpoints")
        relations.append((r, containing(r.start, end)))

    mentions.sort(key=lambda pair: (pair[0].alias_of is not None, pair[0].start, pair[0].key))
    relations.sort(
        key=lambda pair: (
            pair[0].start,
            pair[0].source,
            pair[0].predicate,
            pair[0].target,
            pair[0].quote,
            pair[0].confidence,
        )
    )
    return PreparedFacts(tuple(mentions), tuple(relations))


DEFAULT_LIMITS = Limits()


class CommittedIndexError(StorageError):
    """SQLite committed; the engine cannot serve reads until rebuilt."""

    def __init__(self, generation: int):
        self.generation = generation
        super().__init__(
            f"generation {generation} committed; indexes dirty, call rebuild_indexes()"
        )


class DirtyIndexError(StorageError):
    """Rebuild before attempting another indexed operation."""


@dataclass(frozen=True, slots=True)
class GraphView:
    generation: int
    nodes: tuple[EntityRecord, ...]
    edges: tuple[Step, ...]
    truncated: bool


class MemoryEngine:
    """Ingest and retrieve through a caller-owned store."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        *,
        chunking: ChunkConfig = ChunkConfig(),
        extractor: Extractor | None = None,
        provider: EmbeddingProvider | None = None,
        lsh: LSHConfig | None = None,
    ):
        self.store = store
        self._provider = provider
        self._lsh = lsh
        self._model = provider.identity if provider is not None else None
        self._index: VectorIndex | None = None
        self._lexical: LexicalIndex
        self._graph: GraphSnapshot | None = None
        with store._mutex:
            self._rebuild(self._committed_generation())
        self.chunking = chunking
        self.extractor = RuleExtractor() if extractor is None else extractor

    def remember(
        self, source_key: str, text: str, assertions: Assertions | None = None
    ) -> RememberResult:
        mode = "structured:v1" if assertions is not None else self.extractor.identity
        _label(mode)
        self.store._validate_source(source_key, text)
        chunks = chunk_text(text, self.chunking, limit=self.store.config.max_chunks_per_document)
        structured = assertions is not None
        if assertions is None:
            assertions = self.extractor.extract(text)
        prepared = prepare(text, chunks, assertions, structured=structured)

        def canonical_fact(fact: Mention | Relation) -> dict:
            return {**asdict(fact), "confidence": float(fact.confidence)}

        payload = {
            "chunking": asdict(self.chunking),
            "mentions": [canonical_fact(m) for m, _ in prepared.mentions],
            "relations": [canonical_fact(r) for r, _ in prepared.relations],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        identity = f"{mode}:ingest-v1:" + hashlib.sha256(canonical.encode()).hexdigest()
        with self.store._mutex:
            self._sync()
            removed = self._chunk_ids(source_key)
            result = self.store._remember(
                source_key, text, chunks, identity, prepared, self._provider
            )
            if result.changed:
                self._apply_delta(result.generation, removed, result.document.chunks)
            return result

    def forget(self, source_key: str) -> int:
        """Delete one source and return the committed generation; missing keys raise."""
        self.store._validate_source(source_key, "")
        with self.store._mutex:
            self._sync()
            removed = self._chunk_ids(source_key)
            generation = self.store.delete_document(source_key)
            self._apply_delta(generation, removed, ())
            return generation

    @property
    def dense_enabled(self) -> bool:
        with self.store._mutex:
            return self._provider is not None

    def stats(self) -> StoreStats:
        return self.store.stats()

    def get_document(self, source_key: str) -> DocumentRecord:
        self.store._validate_source(source_key, "")
        return self.store.get_document(source_key)

    def document_by_id(self, document_id: int) -> DocumentRecord:
        with self.store._mutex:
            return self.store._document_by_id(self.store._require_connection(), document_id)

    def forget_by_id(self, document_id: int) -> int:
        # Don't let another thread delete and recreate this key between lookup and delete.
        with self.store._mutex:
            return self.forget(self.document_by_id(document_id).source_key)

    def get_graph(self, limit: int = 40) -> GraphView:
        """First entity IDs and supported edges within them, not a ranked subgraph."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValidationError("graph limit must be 1..100")
        with self.store._mutex:
            generation = self._sync()
            db = self.store._require_connection()
            rows = db.execute(
                "SELECT id, kind, canonical_name, normalized_name FROM entities ORDER BY id LIMIT ?",
                (limit + 1,),
            ).fetchall()
            nodes = tuple(EntityRecord(*row) for row in rows[:limit])
            graph = self._current_graph(generation)
            edges = graph.sample_edges([node.id for node in nodes], limit + 1)
            return GraphView(generation, nodes, edges[:limit], max(len(rows), len(edges)) > limit)

    def _current_graph(self, generation: int) -> GraphSnapshot:
        if self._graph is None or self._graph.generation != generation:
            self._graph = self.store.graph_snapshot()
        if self._graph.generation != generation:
            raise StorageError("graph generation mismatch")
        return self._graph

    def _chunk_ids(self, source_key: str) -> list[int]:
        rows = self.store._require_connection().execute(
            """SELECT c.id FROM documents d JOIN chunks c ON c.document_id=d.id
               WHERE d.source_key=?""",
            (source_key,),
        )
        return [row[0] for row in rows]

    def _committed_generation(self) -> int:
        db = self.store._require_connection()
        if db.in_transaction:
            raise StorageError("cannot index or search uncommitted data")
        return self.store._generation(db)

    @property
    def indexes_dirty(self) -> bool:
        with self.store._mutex:
            return self._dirty

    def _sync(self) -> int:
        """Under the shared lock, catch up on commits made outside this engine."""
        generation = self._committed_generation()
        if self._dirty:
            raise DirtyIndexError("indexes dirty; call rebuild_indexes()")
        if self._provider is not None and self._provider.identity != self._model:
            raise ValidationError("embedding identity changed")
        if self._lexical.generation != generation or (
            self._index is not None and self._index.generation != generation
        ):
            self._rebuild(generation)
        return generation

    def _rebuild(self, generation: int, *, include_graph: bool = False) -> None:
        """Construct independent replacements from SQLite, never from existing caches."""
        db = self.store._require_connection()
        lexical = LexicalIndex()
        for chunk_id, text in db.execute("SELECT id, text FROM chunks ORDER BY id"):
            lexical.insert(chunk_id, text)
        lexical.generation = generation
        index = None
        if self._model is not None:
            from .vector import LSHConfig, VectorIndex

            index = VectorIndex(self._model.dimension, self._lsh or LSHConfig())
            for record in self.store._embedding_rows(self._model.key, self._model.dimension):
                index.insert(record.chunk_id, record.values)
            index.generation = generation
        graph = self.store.graph_snapshot() if include_graph else None
        if graph is not None and graph.generation != generation:
            raise StorageError("graph generation mismatch")
        if self._committed_generation() != generation:
            raise StorageError("generation changed during rebuild")
        self._lexical, self._index, self._graph = lexical, index, graph
        self._dirty = False

    def rebuild_indexes(self) -> int:
        """Repair derived state without changing persisted data or invoking inference."""
        with self.store._mutex:
            generation = self._committed_generation()
            self._dirty = True
            self._rebuild(generation, include_graph=True)
            return generation

    def _apply_delta(
        self, generation: int, removed: list[int], added: tuple[ChunkRecord, ...]
    ) -> None:
        # The lock excludes other threads; the dirty gate excludes reentrant reads.
        self._dirty = True
        self._graph = None
        try:
            if self._lexical.generation != generation - 1 or (
                self._index is not None and self._index.generation != generation - 1
            ):
                raise StorageError("delta does not follow the indexed generation")
            for chunk_id in removed:
                self._lexical.delete(chunk_id)
                if self._index is not None:
                    self._index.delete(chunk_id)
            for chunk in added:
                self._lexical.insert(chunk.id, chunk.text)
                if self._index is not None:
                    record = self.store.get_embedding(chunk.id)
                    if self._model is None or record.model_identity != self._model.key:
                        raise StorageError("stored embedding model mismatch")
                    self._index.insert(chunk.id, record.values)
            if self._committed_generation() != generation:
                raise StorageError("generation changed during refresh")
            self._lexical.generation = generation
            if self._index is not None:
                self._index.generation = generation
            self._dirty = False
        except Exception as exc:
            raise CommittedIndexError(generation) from exc

    def reindex_embeddings(self, provider: EmbeddingProvider) -> int:
        """Explicitly replace the entire vector space, including the store binding."""
        with self.store._mutex:
            baseline = self._committed_generation()
            model = provider.identity
            generation = self.store._reindex_embeddings(provider, model)
            self._dirty = True
            self._provider, self._model = provider, model
            try:
                self._rebuild(generation)
            except Exception as exc:
                if generation == baseline:  # identical rows, no SQL commit
                    raise
                raise CommittedIndexError(generation) from exc
            return generation

    def search_dense(
        self, query: str, k: int = 5, *, use_ann: bool = False, exact_fallback: bool = False
    ) -> SearchResult:
        with self.store._mutex:
            generation = self._sync()
            if self._provider is None or self._index is None:
                raise ValidationError("dense search requires an explicit embedding provider")
            from .embeddings import encode

            vector = encode(self._provider, [query])[0]
            if self._committed_generation() != generation:
                raise StorageError("generation changed during encoding")
            return self._index.search(vector, k, use_ann=use_ann, exact_fallback=exact_fallback)

    def recall(
        self,
        query: str,
        k: int = 5,
        mode: Mode = "hybrid",
        *,
        use_ann: bool = False,
        exact_fallback: bool = False,
        window: int = 30,
        limits: Limits = DEFAULT_LIMITS,
        context_chars: int = 4096,
    ) -> RecallResult:
        """Rank chunks and resolve every citation under the SQLite owner's lock."""
        validate_request(query, k, mode, window, context_chars, use_ann, exact_fallback)
        if not isinstance(limits, Limits) or limits.max_hops > 16 or limits.max_seeds > 1024:
            raise ValidationError("recall allows at most 16 hops and 1024 seeds")
        with self.store._mutex:
            db = self.store._require_connection()
            generation = self._sync()
            dense = None
            if mode != "lexical":
                dense = self.search_dense(
                    query, window, use_ann=use_ann, exact_fallback=exact_fallback
                )

                if self.store._generation(db) != generation:
                    raise StorageError("generation changed during encoding")

            lexical = ()
            if mode in ("lexical", "dense_lexical", "hybrid"):
                lexical = self._lexical.search(query, window)

            graph = None
            if mode in ("dense_graph", "hybrid"):
                graph = self._current_graph(generation)

            @cache
            def source(chunk_id: int) -> Source:
                row = db.execute(
                    """SELECT c.id, d.source_key, d.revision, c.text
                       FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id=?""",
                    (chunk_id,),
                ).fetchone()
                if row is None:
                    raise StorageError("missing evidence chunk")
                return Source(*row)

            result = assemble(
                generation, mode, k, window, context_chars, lexical, dense, graph, limits, source
            )
            if self.store._generation(db) != generation:
                raise StorageError("generation changed during recall")
            return result
