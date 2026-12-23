"""Dependency-free wire receipts and safe errors shared by local transports."""

from dataclasses import dataclass

from . import (
    CommittedIndexError,
    DatabaseBusyError,
    DatabaseLockError,
    DocumentNotFoundError,
    MemoryEngine,
    StorageError,
    ValidationError,
)
from .ingestion import DirtyIndexError


@dataclass(frozen=True)
class Receipt:
    generation: int
    id: int
    revision: int
    changed: bool


def remember(engine: MemoryEngine, source_key: str, text: str) -> Receipt:
    if not source_key.strip() or not text.strip():
        raise ValidationError("blank input")
    result = engine.remember(source_key, text)
    return Receipt(result.generation, result.document.id, result.document.revision, result.changed)


@dataclass(frozen=True)
class Generation:
    generation: int


@dataclass(frozen=True)
class Failure:
    code: str
    message: str
    generation: int | None = None


def failure(exc: Exception) -> tuple[int, Failure]:
    # Never serialize arbitrary exception messages, paths, provider details or inputs.
    if isinstance(exc, CommittedIndexError):
        return 503, Failure(
            "committed_index_failed",
            "Write committed. Reopen or rebuild; do not replay.",
            exc.generation,
        )
    if isinstance(exc, DirtyIndexError):
        return 503, Failure("indexes_dirty", "Reopen or rebuild before continuing.")
    if isinstance(exc, (DatabaseLockError, DatabaseBusyError)):
        return 409, Failure("database_busy", "Stop the other owner or use its HTTP interface.")
    if isinstance(exc, DocumentNotFoundError):
        return 404, Failure("not_found", "No such memory.")
    if isinstance(exc, (ValidationError, UnicodeError)):
        return 422, Failure(
            "invalid_input", "Check input limits, mode and embedding configuration."
        )
    if isinstance(exc, (ImportError, OSError, StorageError)):
        return 503, Failure("unavailable", "Check local files, installed extras and model cache.")
    return 500, Failure("internal_error", "Operation failed; inspect local state before retrying.")
