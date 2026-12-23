"""Sparse BM25 over chunk IDs. No model or numeric package required."""

import heapq
import math
import re
from collections import Counter, defaultdict

from .storage import ValidationError
from .types import Hit


def tokenize(text: str) -> list[str]:
    """Unicode words (including digits and underscores); retain stopwords."""
    return re.findall(r"\w+", text.casefold())


class LexicalIndex:
    def __init__(self) -> None:
        self.generation: int | None = None
        self.postings: dict[str, dict[int, int]] = {}
        self.lengths: dict[int, int] = {}
        self._terms: dict[int, tuple[str, ...]] = {}
        self.total_length = 0

    @property
    def avgdl(self) -> float:
        return self.total_length / len(self.lengths) if self.lengths else 0.0

    def insert(self, chunk_id: int, text: str) -> None:
        if type(chunk_id) is not int or chunk_id <= 0 or chunk_id in self.lengths:
            raise ValidationError("expected a new positive chunk ID")
        tokens = tokenize(text)
        frequencies = Counter(tokens)
        self.generation = None
        self.lengths[chunk_id] = len(tokens)
        self.total_length += len(tokens)
        self._terms[chunk_id] = tuple(frequencies)
        for term, tf in frequencies.items():
            self.postings.setdefault(term, {})[chunk_id] = tf

    def delete(self, chunk_id: int) -> None:
        if type(chunk_id) is not int or chunk_id not in self.lengths:
            raise KeyError(chunk_id)
        self.generation = None
        self.total_length -= self.lengths.pop(chunk_id)
        for term in self._terms.pop(chunk_id):
            posting = self.postings[term]
            del posting[chunk_id]
            if not posting:
                del self.postings[term]

    def search(self, query: str, k: int = 5) -> tuple[Hit, ...]:
        if type(k) is not int or not 1 <= k <= 10_000:
            raise ValidationError("k must be in [1, 10000]")
        n, avgdl = len(self.lengths), self.avgdl
        if not avgdl:
            return ()
        k1, b = 1.2, 0.75
        scores: dict[int, float] = defaultdict(float)
        # Canonical order also fixes floating-point addition order across query permutations.
        for term in sorted(set(tokenize(query))):
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            for chunk_id, tf in posting.items():
                penalty = k1 * (1 - b + b * self.lengths[chunk_id] / avgdl)
                scores[chunk_id] += idf * tf * (k1 + 1) / (tf + penalty)

        heap: list[tuple[float, int]] = []
        for chunk_id, score in scores.items():
            key = (score, -chunk_id)
            if len(heap) < k:
                heapq.heappush(heap, key)
            elif key > heap[0]:
                heapq.heapreplace(heap, key)
        return tuple(Hit(-key, score) for score, key in sorted(heap, reverse=True))
