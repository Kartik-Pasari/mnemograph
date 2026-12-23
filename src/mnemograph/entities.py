"""Conservative source-backed resolution within a single SQLite transaction."""

import sqlite3
import unicodedata
from fractions import Fraction

from .extraction import Mention

MAX_CANDIDATES = 64
MIN_SIMILARITY = Fraction(92, 100)
MIN_MARGIN = Fraction(8, 100)


def normalize(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def levenshtein(left: str, right: str) -> int:
    """Unit insert/delete/substitute costs; the shorter string spans the columns."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _nonletters(name: str) -> str:
    return "".join(c for c in name if not c.isalpha())


def _exact(db: sqlite3.Connection, kind: str, context: str, name: str) -> tuple[int | None, str]:
    # Two index seeks avoid walking every occurrence of a popular alias.
    key = (kind, context, name)
    first = db.execute(
        """SELECT entity_id FROM aliases WHERE kind=? AND context_key=?
           AND normalized_alias=? ORDER BY entity_id LIMIT 1""",
        key,
    ).fetchone()
    if first:
        other = db.execute(
            """SELECT 1 FROM aliases WHERE kind=? AND context_key=?
               AND normalized_alias=? AND entity_id>? LIMIT 1""",
            (*key, first[0]),
        ).fetchone()
        if other:
            return None, "ambiguous"
        return first[0], "exact"
    return None, "new"


def _match(
    db: sqlite3.Connection, mention: Mention, name: str, document_names: set[str]
) -> tuple[int | None, str]:
    kind = normalize(mention.kind)
    if kind in {"person", "people", "human"} and not mention.context:
        return None, "needs_context"

    exact, decision = _exact(db, kind, mention.context, name)
    if decision != "new":
        return exact, decision

    # Fuzzy aliases must not become new fuzzy anchors (transitive typo drift).
    if kind not in {"component", "project", "service", "technology"} or len(name) < 12:
        return None, "new"
    rows = db.execute(
        """SELECT id, normalized_name FROM entities
           WHERE kind=? AND context_key=? AND substr(normalized_name,1,3)=?
           LIMIT ?""",
        (kind, mention.context, name[:3], MAX_CANDIDATES + 1),
    ).fetchall()
    if len(rows) > MAX_CANDIDATES:
        return None, "overflow"  # never infer uniqueness from a partial bucket

    signature = _nonletters(name)
    best_id = None
    best_name = ""
    best = runner_up = Fraction(0)
    for entity_id, candidate in rows:
        # Version numbers and separators can distinguish otherwise identical services.
        if signature != _nonletters(candidate):
            continue
        # A canonical spelling can lose its last source or become ambiguous.
        anchor, _ = _exact(db, kind, mention.context, candidate)
        if anchor != entity_id:
            continue
        length = max(len(name), len(candidate))
        score = Fraction(length - levenshtein(name, candidate), length)
        if score > best:
            runner_up, best, best_id = best, score, entity_id
            best_name = candidate
        else:
            runner_up = max(runner_up, score)
    if best < MIN_SIMILARITY:
        return None, "new"
    if best - runner_up < MIN_MARGIN or best_name in document_names:
        return None, "ambiguous"
    return best_id, "fuzzy"


def resolve(db: sqlite3.Connection, mention: Mention, document_names: set[str]) -> tuple[int, str]:
    name = normalize(mention.surface)
    entity_id, decision = _match(db, mention, name, document_names)
    if entity_id is None:
        cursor = db.execute(
            """INSERT INTO entities(kind, canonical_name, normalized_name, context_key)
               VALUES (?, ?, ?, ?)""",
            (normalize(mention.kind), mention.surface, name, mention.context),
        )
        entity_id = int(cursor.lastrowid)
    return entity_id, decision
