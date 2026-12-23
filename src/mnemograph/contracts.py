"""Strict inputs for both JSON transports. Engine also enforces UTF-8 byte limits."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from . import MemoryEngine, RecallResult
from .interfaces import Generation, Receipt, remember
from .retrieval import Mode

Key = Annotated[str, Field(min_length=1, max_length=4096)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Remember(Request):
    source_key: Key
    text: str = Field(min_length=1, max_length=2_000_000)

    def apply(self, engine: MemoryEngine) -> Receipt:
        return remember(engine, self.source_key, self.text)


class Recall(Request):
    query: str = Field(min_length=1, max_length=4096)
    k: int = Field(default=5, ge=1, le=30)
    mode: Mode = "lexical"
    use_ann: bool = False
    exact_fallback: bool = False

    def apply(self, engine: MemoryEngine) -> RecallResult:
        return engine.recall(**self.model_dump())


class Forget(Request):
    source_key: Key

    def apply(self, engine: MemoryEngine) -> Generation:
        return Generation(engine.forget(self.source_key))
