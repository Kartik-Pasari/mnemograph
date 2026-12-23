"""Document-local assertions. Offsets count Python characters, not UTF-8 bytes."""

import re
from dataclasses import dataclass
from typing import Protocol

from .storage import ValidationError

MAX_MENTIONS = 512
MAX_RELATIONS = 256
PREDICATES = frozenset({"uses", "works_on", "depends_on", "authored_by", "located_in"})


@dataclass(frozen=True, slots=True)
class Mention:
    key: str
    surface: str
    start: int
    kind: str = "component"
    context: str = ""
    confidence: float = 1.0
    alias_of: str | None = None  # primary mention key; explicit assertions only


@dataclass(frozen=True, slots=True)
class Relation:
    source: str
    predicate: str
    target: str
    quote: str
    start: int
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class Assertions:
    mentions: tuple[Mention, ...] = ()
    relations: tuple[Relation, ...] = ()


class Extractor(Protocol):
    identity: str

    def extract(self, text: str) -> Assertions: ...


# Match whole statements rather than searching arbitrary prose for verb substrings.
_NAME = r"\w[\w+#-]{0,63}(?:[ \t]+\w[\w+#-]{0,63}){0,3}"
_TITLE = re.compile(rf"(?:#|Title:)[ \t]+(?P<title>{_NAME})")
_STATEMENT = re.compile(
    rf"(?P<left>{_NAME})[ \t]+"
    r"(?P<verb>uses|works on|depends on|authored by|located in)"
    rf"[ \t]+(?P<right>{_NAME})"
)


class RuleExtractor:
    identity = "rules:v1"

    def extract(self, text: str) -> Assertions:
        mentions = []
        relations = []
        for part in re.finditer(r"[^.!?\r\n]+[.!?]?", text):
            raw = part[0]
            statement = raw.strip()
            if statement.endswith(("?", "!")) or len(statement) > 512:
                continue
            title = _TITLE.fullmatch(statement)
            match = title or _STATEMENT.fullmatch(statement.removesuffix("."))
            if not match:
                continue
            sides = ("title",) if title else ("left", "right")
            if any(len(match[side]) > 128 for side in sides):
                continue
            if not all(word[0].isupper() for side in sides for word in match[side].split()):
                continue
            if len(mentions) + len(sides) > MAX_MENTIONS:
                raise ValidationError("too many extracted mentions")
            start = part.start() + len(raw) - len(raw.lstrip())
            for side in sides:
                offset = start + match.start(side)
                mentions.append(Mention(str(offset), match[side], offset, confidence=0.8))
            if title:
                continue
            if len(relations) >= MAX_RELATIONS:
                raise ValidationError("too many extracted relationships")
            relations.append(
                Relation(
                    mentions[-2].key,
                    match["verb"].replace(" ", "_"),
                    mentions[-1].key,
                    statement,
                    start,
                    0.8,
                )
            )
        return Assertions(tuple(mentions), tuple(relations))
