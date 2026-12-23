"""Chunk vectors, exact cosine ranking and bounded angular LSH."""

from __future__ import annotations

import heapq
from bisect import insort
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

import numpy as np
from numpy.typing import ArrayLike

from .embeddings import Vector, normalize
from .storage import ValidationError


def _bound(name: str, value: int, maximum: int, minimum: int = 1) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValidationError(f"{name} must be in [{minimum}, {maximum}]")


@dataclass(frozen=True, slots=True)
class LSHConfig:
    tables: int = 8
    bits: int = 12
    seed: int = 42
    radius: int = 1
    max_probes: int = 104
    max_scans: int = 8192
    max_candidates: int = 512

    def __post_init__(self) -> None:
        _bound("tables", self.tables, 64)
        _bound("bits", self.bits, 32)
        _bound("seed", self.seed, 2**64 - 1, 0)
        _bound("radius", self.radius, 1, 0)
        _bound("max_probes", self.max_probes, 4096)
        _bound("max_scans", self.max_scans, 1_000_000)
        _bound("max_candidates", self.max_candidates, 1_000_000)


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


def _offer(heap: list[tuple[float, int]], limit: int, score: float, chunk_id: int) -> None:
    """The root is always the worst retained entry; prefer lower IDs on ties."""
    entry = (score, -chunk_id)
    if len(heap) < limit:
        heapq.heappush(heap, entry)
    elif entry > heap[0]:
        heapq.heapreplace(heap, entry)


class VectorIndex:
    """Single-owner index. Mutations invalidate the optional SQLite generation stamp."""

    def __init__(self, dimension: int, config: LSHConfig = LSHConfig()):
        _bound("dimension", dimension, 4096)
        self.dimension = dimension
        self.config = config
        self.generation: int | None = None
        self._vectors: dict[int, Vector] = {}
        rng = np.random.default_rng(config.seed)
        self._planes = rng.standard_normal(
            (config.tables, config.bits, dimension), dtype=np.float32
        )
        self._tables: list[dict[int, list[int]]] = [{} for _ in range(config.tables)]

    def stats(self) -> dict[str, int]:
        n = len(self._vectors)
        return {
            "vectors": n,
            "vector_bytes": n * self.dimension * 4,
            "plane_bytes": self._planes.nbytes,
            "memberships": n * self.config.tables,
            "buckets": sum(map(len, self._tables)),
        }

    def _hashes(self, row: Vector) -> list[int]:
        signs = np.einsum("tbd,d->tb", self._planes, row) >= 0
        packed = np.packbits(signs, axis=1, bitorder="little")
        return [int.from_bytes(code, "little") for code in packed]

    def insert(self, chunk_id: int, values: ArrayLike) -> None:
        _bound("chunk_id", chunk_id, 2**63 - 1)
        if chunk_id in self._vectors:
            raise ValidationError("duplicate chunk ID")
        row = normalize(values, (self.dimension,))
        hashes = self._hashes(row)
        self.generation = None
        self._vectors[chunk_id] = row
        for table, code in zip(self._tables, hashes, strict=True):
            # Ordered membership lets even a partial scan ignore insertion order.
            bucket = table.setdefault(code, [])
            if not bucket or chunk_id > bucket[-1]:
                bucket.append(chunk_id)  # linear membership build for SQLite's ID order
            else:
                insort(bucket, chunk_id)

    def delete(self, chunk_id: int) -> None:
        _bound("chunk_id", chunk_id, 2**63 - 1)
        hashes = self._hashes(self._vectors[chunk_id])
        self.generation = None
        for table, code in zip(self._tables, hashes, strict=True):
            bucket = table[code]
            bucket.remove(chunk_id)
            if not bucket:
                del table[code]
        del self._vectors[chunk_id]

    def _rank(self, query: Vector, ids: Iterable[int], k: int) -> tuple[Hit, ...]:
        heap: list[tuple[float, int]] = []
        iterator = iter(ids)
        while block := list(islice(iterator, 256)):
            rows = np.stack([self._vectors[i] for i in block])
            scores = np.einsum("ij,j->i", rows, query)
            for chunk_id, score in zip(block, scores, strict=True):
                _offer(heap, k, float(score), chunk_id)
        return tuple(Hit(-key, score) for score, key in sorted(heap, reverse=True))

    def search(
        self, query: ArrayLike, k: int = 5, *, use_ann: bool = False, exact_fallback: bool = False
    ) -> SearchResult:
        _bound("k", k, 10_000)
        if type(use_ann) is not bool or type(exact_fallback) is not bool:
            raise ValidationError("use_ann and exact_fallback must be booleans")
        row = normalize(query, (self.dimension,))
        n = len(self._vectors)
        if not use_ann:
            return SearchResult(self._rank(row, self._vectors, k), self.generation, "exact", n, n)

        cfg = self.config
        codes = self._hashes(row)
        masks = [0]
        if cfg.radius:
            masks.extend(1 << bit for bit in range(cfg.bits))
        # Visit all exact buckets before any single-bit neighbors.
        lookups = (
            (table, code ^ mask)
            for mask in masks
            for table, code in zip(self._tables, codes, strict=True)
        )
        counts: Counter[int] = Counter()
        probes = scanned = 0
        truncated = []
        for table, code in lookups:
            if probes == cfg.max_probes:
                truncated.append("max_probes")
                break
            probes += 1
            bucket = table.get(code, ())
            take = min(len(bucket), cfg.max_scans - scanned)
            counts.update(islice(bucket, take))
            scanned += take
            if take < len(bucket):
                truncated.append("max_scans")
                break

        if len(counts) > cfg.max_candidates:
            truncated.append("max_candidates")
            strongest: list[tuple[float, int]] = []
            for chunk_id, collisions in counts.items():
                _offer(strongest, cfg.max_candidates, collisions, chunk_id)
            candidates = [-key for _, key in strongest]
        else:
            candidates = list(counts)
        shortfall = max(0, min(n, k) - len(candidates))
        fallback = exact_fallback and shortfall > 0
        hits = self._rank(row, self._vectors if fallback else candidates, k)
        return SearchResult(
            hits,
            self.generation,
            "lsh",
            len(candidates),
            len(counts),
            probes,
            scanned,
            tuple(truncated),
            fallback,
            shortfall,
        )
