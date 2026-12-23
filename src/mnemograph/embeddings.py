"""Optional local encoder. Model installation is separate from inference."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .storage import ValidationError

Vector = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    model_id: str
    revision: str
    preprocessing: str
    dimension: int

    def __post_init__(self) -> None:
        for value in (self.model_id, self.revision, self.preprocessing):
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValidationError("invalid embedding identity")
        if type(self.dimension) is not int or not 1 <= self.dimension <= 4096:
            raise ValidationError("invalid embedding dimension")

    @property
    def key(self) -> str:
        return json.dumps(astuple(self), separators=(",", ":"))


class EmbeddingProvider(Protocol):
    identity: ModelIdentity

    def encode_batch(self, texts: Sequence[str]) -> ArrayLike: ...


def normalize(values: ArrayLike, shape: tuple[int, ...]) -> Vector:
    """Normalize along the final axis, retaining one contiguous float32 row per input."""
    raw = np.asarray(values)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise ValidationError(f"expected real vectors with shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        rows = raw.astype(np.float32, order="C", copy=True)
    norms = np.linalg.norm(rows.astype(np.float64), axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValidationError("vectors must be finite and nonzero in float32")
    rows /= norms
    return rows


def encode(provider: EmbeddingProvider, texts: Sequence[str]) -> Vector:
    """Shared validation for document chunks and queries, including custom providers."""
    identity = provider.identity
    if isinstance(texts, str) or len(texts) > 10_000:
        raise ValidationError("expected at most 10000 texts")
    result = np.empty((len(texts), identity.dimension), dtype=np.float32)
    for start in range(0, len(texts), 32):
        batch = texts[start : start + 32]
        if any(not isinstance(t, str) or not t.strip() or len(t) > 4096 for t in batch):
            raise ValidationError("expected nonblank texts of at most 4096 characters")
        values = provider.encode_batch(batch)
        if provider.identity != identity:
            raise ValidationError("embedding identity changed during encoding")
        result[start : start + len(batch)] = normalize(values, (len(batch), identity.dimension))
    return result


class MiniLM:
    identity = ModelIdentity(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "sentence-transformers:5.1.2/transformers:4.57.3/strip/256/l2-f32:v1",
        384,
    )

    @cached_property
    def _model(self):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        if version("sentence-transformers") != "5.1.2" or version("transformers") != "4.57.3":
            raise ValidationError("unexpected encoder version; install the pinned model extra")
        path = snapshot_download(
            self.identity.model_id, revision=self.identity.revision, local_files_only=True
        )
        required = (
            "modules.json",
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
        )
        if not all((Path(path) / name).is_file() for name in required):
            raise ValidationError("incomplete MiniLM snapshot; download the pinned model")
        model = SentenceTransformer(
            path, device="cpu", local_files_only=True, trust_remote_code=False
        )
        if (
            model.get_sentence_embedding_dimension() != self.identity.dimension
            or model.max_seq_length != 256
        ):
            raise ValidationError("unexpected MiniLM dimension or token limit")
        return model

    def encode_batch(self, texts: Sequence[str]) -> Vector:
        model = self._model
        inputs = [text.strip() for text in texts]
        tokens = model.tokenizer(inputs, add_special_tokens=True, truncation=False, padding=False)
        for i, ids in enumerate(tokens["input_ids"]):
            if len(ids) > model.max_seq_length:
                raise ValidationError(
                    f"batch item {i}: {len(ids)} tokens exceed {model.max_seq_length} "
                    "including special tokens; shorten the query or reduce chunk size"
                )
        return model.encode(
            inputs,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
