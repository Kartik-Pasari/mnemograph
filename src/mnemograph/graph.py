"""Point-in-time graph indexes and bounded, source-backed walks."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush, nsmallest
from itertools import islice
from sys import maxsize
from typing import Literal

State = tuple[int, int]  # entity ID, hops
Direction = Literal["outgoing", "incoming", "both"]
Link = tuple[int, float]  # related ID, confidence


@dataclass(frozen=True, slots=True)
class Limits:
    max_hops: int = 2
    max_degree: int = 64
    max_edges: int = 4096
    max_nodes: int = 1024
    max_pops: int = 2048
    max_seeds: int = 8
    max_mentions: int = 32
    max_evidence: int = 16
    max_candidates: int = 256
    min_score: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "max_hops",
            "max_degree",
            "max_edges",
            "max_nodes",
            "max_pops",
            "max_seeds",
            "max_mentions",
            "max_evidence",
            "max_candidates",
        ):
            value = getattr(self, name)
            minimum = 1 if name == "max_nodes" else 0
            if type(value) is not int or not minimum <= value <= maxsize:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maxsize}]")
        if not 0 <= self.min_score <= 1:
            raise ValueError("min_score must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Step:
    """Stored triple stays in its original direction even when walked backwards."""

    relation_id: int
    source: int
    predicate: str
    target: int
    reverse: bool
    chunk_id: int  # strongest support, lowest chunk ID on ties
    weight: float

    @property
    def neighbor(self) -> int:
        return self.source if self.reverse else self.target


@dataclass(frozen=True, slots=True)
class Candidate:
    chunk_id: int
    score: float
    state: State
    via: Literal["mention", "edge"]
    confidence: float


class _CandidatePool:
    """Top distinct chunks by score descending, then chunk ID ascending."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.truncated = False
        self._best: dict[int, Candidate] = {}
        self._heap: list[tuple[float, int]] = []  # weakest score, largest ID first

    def offer(self, hit: Candidate) -> None:
        chunk = hit.chunk_id
        key = (hit.score, -chunk)
        old = self._best.get(chunk)
        if old is not None:
            if hit.score == old.score:
                if hit.state[1] < old.state[1]:
                    self._best[chunk] = hit  # better explanation, unchanged heap key
                return
            if hit.score < old.score:
                return
        elif len(self._best) == self.capacity:
            self.truncated = True
            if not self.capacity:
                return
            # Improving a retained chunk leaves its old, lower key in the heap.
            while True:
                score, neg_id = self._heap[0]
                if self._best[-neg_id].score == score:
                    break
                heappop(self._heap)
            if key <= self._heap[0]:
                return
            heappop(self._heap)
            del self._best[-neg_id]

        self._best[chunk] = hit
        heappush(self._heap, key)
        # Bound stale entries even if one ID improves on every visit.
        if len(self._heap) > 2 * self.capacity:
            self._heap = [(c.score, -c.chunk_id) for c in self._best.values()]
            heapify(self._heap)

    def ranked(self) -> tuple[Candidate, ...]:
        return tuple(sorted(self._best.values(), key=lambda c: (-c.score, c.chunk_id)))


@dataclass(slots=True)
class Traversal:
    generation: int
    best: dict[int, State] = field(default_factory=dict)
    parents: dict[State, tuple[State, Step]] = field(default_factory=dict)
    # Only weighted traversal has scores, seed chunks and ranked candidates.
    scores: dict[State, float] = field(default_factory=dict)
    seeds: dict[int, int] = field(default_factory=dict)
    candidates: tuple[Candidate, ...] = ()
    truncated: set[str] = field(default_factory=set)
    edges_scanned: int = 0
    pops: int = 0
    stale_pops: int = 0

    def path(self, state: State) -> tuple[Step, ...]:
        """Follow decreasing hop counts; use a candidate's state for its exact path."""
        if state != self.best.get(state[0]) and state not in self.scores:
            raise KeyError(state)
        steps = []
        while state[1]:
            state, step = self.parents[state]
            steps.append(step)
        return tuple(reversed(steps))

    def seed_chunk(self, state: State) -> int:
        """Resolve the originating weighted seed, not the best path to its endpoint."""
        if state not in self.scores:
            raise KeyError(state)
        while state[1]:
            state, _ = self.parents[state]
        return self.seeds[state[0]]


def _link_order(link: Link) -> tuple[float, int]:
    return -link[1], link[0]


def _step_order(step: Step) -> tuple[float, int, int, bool]:
    return -step.weight, step.neighbor, step.relation_id, step.reverse


class GraphSnapshot:
    """Build once from a store generation. No SQL or index mutations during a walk."""

    def __init__(
        self,
        generation: int,
        entities: Iterable[int],
        evidence: Iterable[tuple[int, int, str, int, int, float]],
        mentions: Iterable[tuple[int, int, float]],
    ):
        self.generation = generation
        self.entities = frozenset(entities)
        self._support: dict[int, list[Link]] = defaultdict(list)
        triples = {}
        for relation, source, predicate, target, chunk, confidence in evidence:
            if (
                source not in self.entities
                or target not in self.entities
                or not 0 < confidence <= 1
            ):
                raise ValueError("invalid relation endpoint or confidence")
            triple = (source, predicate, target)
            if triples.setdefault(relation, triple) != triple:
                raise ValueError("conflicting triples for one relation ID")
            self._support[relation].append((chunk, confidence))

        self._out: dict[int, list[Step]] = defaultdict(list)
        self._in: dict[int, list[Step]] = defaultdict(list)
        self._both: dict[int, list[Step]] = defaultdict(list)
        for relation, (source, predicate, target) in triples.items():
            support = self._support[relation]
            support.sort(key=_link_order)
            chunk, weight = support[0]
            forward = Step(relation, source, predicate, target, False, chunk, weight)
            backward = Step(relation, source, predicate, target, True, chunk, weight)
            self._out[source].append(forward)
            self._in[target].append(backward)
            self._both[source].append(forward)
            if source != target:  # a self-loop consumes just one slot in both mode
                self._both[target].append(backward)
        for index in (self._out, self._in, self._both):
            for steps in index.values():
                steps.sort(key=_step_order)

        self._by_chunk: dict[int, list[Link]] = defaultdict(list)
        self._by_entity: dict[int, list[Link]] = defaultdict(list)
        for entity, chunk, confidence in mentions:
            if entity not in self.entities or not 0 < confidence <= 1:
                raise ValueError("invalid mention entity or confidence")
            self._by_chunk[chunk].append((entity, confidence))
            self._by_entity[entity].append((chunk, confidence))
        for links in (self._by_entity, self._by_chunk):
            for group in links.values():
                group.sort(key=_link_order)

    def sample_edges(self, nodes: list[int], limit: int) -> tuple[Step, ...]:
        """Return only supported forward edges with both endpoints in the view."""
        visible = set(nodes)
        edges = (
            e
            for node in nodes
            for e in islice(self._out.get(node, ()), limit)
            if e.target in visible
        )
        return tuple(islice(edges, limit))

    def _index(self, direction: Direction) -> dict[int, list[Step]]:
        if direction == "outgoing":
            return self._out
        if direction == "incoming":
            return self._in
        if direction == "both":
            return self._both
        raise ValueError("invalid traversal direction")

    @staticmethod
    def _neighbors(
        steps: list[Step], hops: int, limits: Limits, result: Traversal
    ) -> Iterator[Step]:
        if hops == limits.max_hops:
            if steps:
                result.truncated.add("max_hops")
            return
        if len(steps) > limits.max_degree:
            result.truncated.add("max_degree")
        count = min(len(steps), limits.max_degree)
        remaining = limits.max_edges - result.edges_scanned
        if count > remaining:
            result.truncated.add("max_edges")
        for step in islice(steps, min(count, remaining)):
            result.edges_scanned += 1
            yield step

    def bfs(
        self, start: int, *, direction: Direction = "outgoing", limits: Limits = Limits()
    ) -> Traversal:
        """Shortest hop paths in the selected, degree-limited adjacency lists."""
        index = self._index(direction)
        if start not in self.entities:
            raise KeyError(start)
        result = Traversal(self.generation, best={start: (start, 0)})
        queue = deque([(start, 0)])
        while queue:
            state = queue.popleft()
            node, hops = state
            for step in self._neighbors(index.get(node, []), hops, limits, result):
                if step.neighbor in result.best:
                    continue
                if len(result.best) == limits.max_nodes:
                    result.truncated.add("max_nodes")
                    return result
                child = (step.neighbor, hops + 1)
                result.best[step.neighbor] = child
                result.parents[child] = (state, step)
                queue.append(child)
        return result

    def _seed_scores(
        self, chunks: Mapping[int, float], limits: Limits, result: Traversal
    ) -> dict[State, float]:
        if len(chunks) > 1024:
            raise ValueError("supply at most 1024 normalized seed chunks")
        if any(not 0 <= score <= 1 for score in chunks.values()):
            raise ValueError("seed scores must be in [0, 1]")
        if len(chunks) > limits.max_seeds:
            result.truncated.add("max_seeds")
        scores = {}
        for chunk, score in nsmallest(limits.max_seeds, chunks.items(), key=_link_order):
            mentions = self._by_chunk.get(chunk, [])
            if len(mentions) > limits.max_mentions:
                result.truncated.add("max_mentions")
            for entity, confidence in islice(mentions, limits.max_mentions):
                initial = score * confidence
                if initial < limits.min_score:
                    result.truncated.add("min_score")
                elif initial > scores.get((entity, 0), 0):
                    scores[entity, 0] = initial
                    result.seeds[entity] = chunk
        return scores

    def expand(
        self,
        chunks: Mapping[int, float],
        *,
        direction: Direction = "both",
        limits: Limits = Limits(),
        decay: float = 0.70,
        reverse_penalty: float = 0.85,
    ) -> Traversal:
        """Propagate normalized chunk seeds, settling the strongest walk per (node, hops)."""
        if not 0 < decay <= 1 or not 0 < reverse_penalty <= 1:
            raise ValueError("decay and reverse_penalty must be in (0, 1]")
        index = self._index(direction)
        result = Traversal(self.generation)
        tentative = self._seed_scores(chunks, limits, result)
        heap = []
        for (node, hops), score in tentative.items():
            heappush(heap, (-score, hops, node))
        parents: dict[State, tuple[State, Step]] = {}
        candidates = _CandidatePool(limits.max_candidates)
        while heap:
            if result.pops == limits.max_pops:
                result.truncated.add("max_pops")
                break
            negative, hops, node = heappop(heap)
            result.pops += 1
            score = -negative
            state = (node, hops)
            if score != tentative[state]:
                result.stale_pops += 1
                continue
            if node not in result.best and len(result.best) == limits.max_nodes:
                result.truncated.add("max_nodes")
                break

            # No future prefix can improve this pop: every multiplier is <= 1.
            result.best.setdefault(node, state)
            result.scores[state] = score
            if hops:
                result.parents[state] = parents[state]
            self._collect(state, chunks, candidates, limits, result)

            for step in self._neighbors(index.get(node, []), hops, limits, result):
                child = (step.neighbor, hops + 1)
                candidate = score * decay * step.weight
                if step.reverse:
                    candidate *= reverse_penalty
                if candidate < limits.min_score:
                    result.truncated.add("min_score")
                elif candidate > tentative.get(child, 0):
                    tentative[child] = candidate
                    parents[child] = (state, step)
                    heappush(heap, (-candidate, hops + 1, step.neighbor))

        result.candidates = candidates.ranked()
        if candidates.truncated:
            result.truncated.add("max_candidates")
        return result

    def _collect(
        self,
        state: State,
        seeds: Mapping[int, float],
        candidates: _CandidatePool,
        limits: Limits,
        result: Traversal,
    ) -> None:
        node, hops = state

        def offer(link: Link, via: Literal["mention", "edge"]) -> None:
            chunk, confidence = link
            if not hops and chunk in seeds:
                return
            score = result.scores[state] * confidence
            candidates.offer(Candidate(chunk, score, state, via, confidence))

        mentions = self._by_entity.get(node, [])
        if len(mentions) > limits.max_mentions:
            result.truncated.add("max_mentions")
        for link in islice(mentions, limits.max_mentions):
            offer(link, "mention")
        if hops:
            # Earlier edges were offered by their own prefixes at >= this score.
            support = self._support[result.parents[state][1].relation_id]
            if len(support) > limits.max_evidence:
                result.truncated.add("max_evidence")
            for link in islice(support, limits.max_evidence):
                offer(link, "edge")
