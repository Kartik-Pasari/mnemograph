"""Independent full-corpus scoring and sparse index invariants."""

import math
import random

import pytest

from mnemograph import ValidationError
from mnemograph.lexical import LexicalIndex, tokenize


def test_unicode_punctuation_and_stopwords():
    assert tokenize("Straße, STRASSE! Αθήνα 中文 FOO_bar-42 C++ the") == [
        "strasse",
        "strasse",
        "αθήνα",
        "中文",
        "foo_bar",
        "42",
        "c",
        "the",
    ]


def test_hand_score_and_posting_statistics():
    index = LexicalIndex()
    assert index.avgdl == 0 and not index.search("cache")
    index.insert(9, "...")
    assert not index.search("cache")
    index.insert(2, "cache Cache queue")
    index.insert(5, "queue")
    assert index.lengths == {9: 0, 2: 3, 5: 1}
    assert index.postings == {"cache": {2: 2}, "queue": {2: 1, 5: 1}}
    assert index.avgdl == 4 / 3
    (hit,) = index.search("CACHE cache missing")
    # N=3, df=1, tf=2, dl/avgdl=2.25.
    assert hit.score == pytest.approx(math.log(4 / 1.5) * 4.4 / (2 + 2.325))
    assert index.search("cache queue") == index.search("queue CACHE queue")
    assert not index.search("missing !!!")
    with pytest.raises(ValidationError):
        index.insert(2, "bad")
    index.delete(2)
    assert index.postings == {"queue": {5: 1}} and index.avgdl == 0.5
    index.delete(5)
    index.delete(9)
    assert index.avgdl == index.total_length == 0 and not index.postings
    with pytest.raises(KeyError):
        index.delete(9)


def oracle(corpus, query, k):
    # Fixtures are lowercase space-separated words; no production tokenization,
    # statistics, posting lists or heap.
    rows = {i: text.split() for i, text in corpus.items()}
    n = len(rows)
    avg = sum(map(len, rows.values())) / n
    scores = {}
    for i, words in rows.items():
        parts = []
        for word in set(query.split()):
            frequency = words.count(word)
            if frequency:
                df = sum(word in row for row in rows.values())
                parts.append(
                    math.log((n + 1) / (df + 0.5))
                    * 2.2
                    / (1 + (0.3 + 0.9 * len(words) / avg) / frequency)
                )
        if parts:
            scores[i] = math.fsum(parts)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def test_full_scan_oracle_and_heap_tie_evictions():
    rng = random.Random(413)
    vocab = ["relay", "cache", "queue", "shard", "replica", "slow", "retry", "index"]
    corpus = {i: " ".join(rng.choices(vocab, k=rng.randrange(25))) for i in range(180, 0, -1)}
    index = LexicalIndex()
    for i, text in corpus.items():
        index.insert(i, text)
    for query in ("queue", "replica retry slow", "index missing shard cache cache", "other"):
        for k in (1, 5, 17, 256):
            expected = oracle(corpus, query, k)
            actual = index.search(query, k)
            assert [h.chunk_id for h in actual] == [i for i, _ in expected]
            assert [h.score for h in actual] == pytest.approx([v for _, v in expected])
    for i in (303, 302, 301):
        index.insert(i, "rare")
    assert [h.chunk_id for h in index.search("rare", 2)] == [301, 302]


@pytest.mark.parametrize("k", [False, 0, 10001, 2.5])
def test_invalid_heap_size(k):
    with pytest.raises(ValidationError):
        LexicalIndex().search("test", k)
