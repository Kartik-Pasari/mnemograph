"""Stable, dependency-free storage data contracts."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkInput:
    ordinal: int
    text: str
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    id: int
    document_id: int
    ordinal: int
    text: str
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: int
    source_key: str
    raw_text: str
    content_sha256: str
    extractor_identity: str
    revision: int
    created_at: str
    updated_at: str
    chunks: tuple[ChunkRecord, ...]


@dataclass(frozen=True, slots=True)
class RememberResult:
    document: DocumentRecord
    changed: bool
    generation: int


@dataclass(frozen=True, slots=True)
class EntityRecord:
    id: int
    kind: str
    canonical_name: str
    normalized_name: str


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    chunk_id: int
    model_identity: str
    dimension: int
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StoreStats:
    schema_version: int
    generation: int
    documents: int
    chunks: int
    entities: int
    relations: int


@dataclass(frozen=True, slots=True)
class Resolution:
    entity_id: int
    chunk_id: int
    surface: str
    start_offset: int
    decision: str


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: int
    score: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: tuple[Hit, ...]
    generation: int | None
    method: str
    candidate_count: int
    unique_seen: int
    probes: int = 0
    scanned: int = 0
    truncated: tuple[str, ...] = ()
    fallback: bool = False
    shortfall: int = 0
