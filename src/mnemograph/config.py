"""Configuration for the synchronous local SQLite owner."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    """Validated limits and connection settings for one store instance."""

    path: Path
    busy_timeout_ms: int = 2_000
    max_source_key_bytes: int = 4_096
    max_text_bytes: int = 2_000_000
    max_chunks_per_document: int = 10_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be non-negative")
        if self.max_source_key_bytes <= 0 or self.max_text_bytes <= 0:
            raise ValueError("input limits must be positive")
        if self.max_chunks_per_document <= 0:
            raise ValueError("max_chunks_per_document must be positive")

