"""Rank independent chunk channels and attach evidence from one committed generation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import fsum
from typing import TYPE_CHECKING, Literal

from .graph import Candidate, GraphSnapshot, Limits, Step, Traversal
from .storage import StorageError, ValidationError
from .types import Hit

if TYPE_CHECKING:
    from .vector import SearchResult

Mode = Literal["lexical", "dense", "dense_lexical", "dense_graph", "hybrid"]


@dataclass(frozen=True, slots=True)
class Source:
    chunk_id: int
    source_key: str
    revision: int
    text: str


@dataclass(frozen=True, slots=True)
class Channel:
    rank: int
    score: float


@dataclass(frozen=True, slots=True)
class GraphTrace:
    seed: Source
    endpoint: int
    via: str
    confidence: float
    path: tuple[Step, ...]
    support: tuple[Source, ...]


@dataclass(frozen=True, slots=True)
class Evidence:
    rank: int
    chunk_id: int
    source_key: str
    revision: int
    text: str
    fused_score: float
    lexical: Channel | None
    dense: Channel | None
    graph: Channel | None
    trace: GraphTrace | None


@dataclass(frozen=True, slots=True)
class RecallResult:
    generation: int
    mode: Mode
    window: int
    hits: tuple[Evidence, ...]
    seeds: tuple[Hit, ...]
    dense_search: SearchResult | None
    graph_truncated: tuple[str, ...]
    context: str
    omitted_chunk_ids: tuple[int, ...]


def validate_request(
    query: str,
    k: int,
    mode: Mode,
    window: int,
    context_chars: int,
    use_ann: bool,
    exact_fallback: bool,
) -> None:
    if mode not in ("lexical", "dense", "dense_lexical", "dense_graph", "hybrid"):
        raise ValidationError("unknown retrieval mode")
    if not isinstance(query, str) or not query.strip() or len(query) > 4096:
        raise ValidationError("query must be nonblank and at most 4096 characters")
    if type(k) is not int or type(window) is not int or not 1 <= k <= window <= 1024:
        raise ValidationError("require 1 <= k <= window <= 1024")
    if type(context_chars) is not int or not 0 <= context_chars <= 1_000_000:
        raise ValidationError("invalid context character budget")
    if type(use_ann) is not bool or type(exact_fallback) is not bool:
        raise ValidationError("ANN options must be booleans")
    if (mode == "lexical" and use_ann) or (exact_fallback and not use_ann):
        raise ValidationError("ANN options require an approximate dense channel")


def ranks(hits: Sequence[Hit]) -> dict[int, Channel]:
    return {hit.chunk_id: Channel(i, hit.score) for i, hit in enumerate(hits, 1)}


def rrf(*channels: dict[int, Channel]) -> list[Hit]:
    """Equal votes per independent list; a missing rank contributes nothing."""
    ids = {i for channel in channels for i in channel}
    fused = [
        Hit(i, fsum(1 / (60 + channel[i].rank) for channel in channels if i in channel))
        for i in ids
    ]
    return sorted(fused, key=lambda hit: (-hit.score, hit.chunk_id))


def _context(hits: list[Evidence], budget: int) -> tuple[str, tuple[int, ...]]:
    parts = []
    omitted = []
    for hit in hits:
        line = f"[{hit.chunk_id}] {hit.text}"
        cost = len(line) + int(bool(parts))
        if cost > budget:
            omitted.append(hit.chunk_id)
        else:
            parts.append(line)
            budget -= cost
    return "\n".join(parts), tuple(omitted)


def assemble(
    generation: int,
    mode: Mode,
    k: int,
    window: int,
    context_chars: int,
    lexical_hits: tuple[Hit, ...],
    dense: SearchResult | None,
    graph: GraphSnapshot | None,
    limits: Limits,
    source: Callable[[int], Source],
) -> RecallResult:
    if dense is not None and dense.generation != generation:
        raise StorageError("dense generation mismatch")
    lexical = ranks(lexical_hits)
    semantic = ranks(dense.hits if dense is not None else ())
    base = rrf(lexical, semantic)
    seeds: tuple[Hit, ...] = ()
    walk: Traversal | None = None
    candidates: dict[int, Candidate] = {}
    graph_ranks: dict[int, Channel] = {}
    reasons: set[str] = set()
    if graph is not None:
        if graph.generation != generation:
            raise StorageError("graph generation mismatch")
        seeds = tuple(Hit(h.chunk_id, h.score / base[0].score) for h in base[: limits.max_seeds])
        if len(base) > len(seeds):
            reasons.add("max_seeds")
        walk = graph.expand({h.chunk_id: h.score for h in seeds}, limits=limits)
        reasons.update(walk.truncated)
        if len(walk.candidates) > window:
            reasons.add("window")
        candidates = {c.chunk_id: c for c in walk.candidates[:window]}
        graph_ranks = {
            c.chunk_id: Channel(i, c.score) for i, c in enumerate(candidates.values(), 1)
        }

    # The seed fusion is not a fourth vote. Preserve the baseline if expansion found nothing.
    final = rrf(lexical, semantic, graph_ranks) if graph_ranks else base
    hits = []
    for rank, hit in enumerate(final[:k], 1):
        i = hit.chunk_id
        chunk = source(i)
        trace = None
        if walk is not None and i in graph_ranks:
            candidate = candidates[i]
            path = walk.path(candidate.state)
            trace = GraphTrace(
                source(walk.seed_chunk(candidate.state)),
                candidate.state[0],
                candidate.via,
                candidate.confidence,
                path,
                tuple(source(step.chunk_id) for step in path),
            )
        hits.append(
            Evidence(
                rank,
                i,
                chunk.source_key,
                chunk.revision,
                chunk.text,
                hit.score,
                lexical.get(i),
                semantic.get(i),
                graph_ranks.get(i),
                trace,
            )
        )
    context, omitted = _context(hits, context_chars)
    return RecallResult(
        generation,
        mode,
        window,
        tuple(hits),
        seeds,
        dense,
        tuple(sorted(reasons)),
        context,
        omitted,
    )
