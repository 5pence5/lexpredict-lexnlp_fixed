# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Linking every use of a defined term to the definition that governs it."""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .model import Clause, Definition, Range
from .outline import Outline

_TOKEN = re.compile(r"[^\W_][\w\xad]*(?:[’'\-\u2010\u2011\xad&.](?=\w)[\w\xad]+)*|&")
_FOLD = str.maketrans({"’": "'", "‘": "'", "\u2010": "-", "\u2011": "-", "\xad": None})
_MOST = 40  # definitions of one term that are kept apart; more is not a contract
_SMALL = {
    "of",
    "and",
    "or",
    "for",
    "the",
    "to",
    "in",
    "on",
    "by",
    "with",
    "&",
    "a",
    "an",
    "from",
    "at",
}


@dataclass(slots=True)
class Token:
    """A word and where it stands."""

    start: int
    end: int
    word: str


def tokens(text: str) -> list[Token]:
    """Return the words, with typographic variants folded and any possessive ending cut off."""
    out = []
    plain = text.isascii()
    for m in _TOKEN.finditer(text):
        word = m[0] if plain else m[0].translate(_FOLD)
        end = m.end()
        if word.endswith(("'s", "'S")) and len(word) > 2:
            word, end = word[:-2], end - 2
        out.append(Token(m.start(), end, word))
    return out


def singular(word: str) -> str:
    """Return the singular of an English noun, by its ending."""
    low = word.lower()
    if len(word) < 4 or low.endswith(("ss", "us", "is")):
        return word
    if low.endswith("ies") and len(word) > 4:
        return word[:-3] + ("Y" if word[-1] == "S" else "y")
    if low.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    return word[:-1] if low.endswith("s") else word


def plural(word: str) -> str:
    """Return the plural of an English noun, by its ending."""
    low = word.lower()
    upper = word.isupper() and len(word) > 1
    if low.endswith("y") and low[-2:-1] not in "aeiou":
        out = word[:-1] + "ies"
    elif low.endswith(("s", "sh", "ch", "x", "z")):
        out = word + "es"
    else:
        out = word + "s"
    return out.upper() if upper and len(word) > 4 else out


@lru_cache(maxsize=8192)
def key(term: str) -> tuple[str, ...]:
    """Return the words of a term, ready for comparison. Case is kept."""
    term = re.sub(r"\((?:s|es|ies)\)", "", term)
    return tuple(t.word for t in tokens(term))


@lru_cache(maxsize=4096)
def variants(term: str) -> frozenset[tuple[str, ...]]:
    """Return the term as written, and its singular and plural.

    "Process/Processing" and "Intellectual Property Rights or IPR" are two
    names in one, so each part counts as well.
    """
    parts = re.split(r"\s*/\s*|\s+or\s+(?=[A-Z]{2,}$)", term)
    if len(parts) > 1 and all(len(p) > 1 and p[0].isupper() for p in parts):
        return frozenset(form for part in parts for form in variants(part))
    words = key(term)
    if not words:
        return frozenset()
    heads = {len(words) - 1}
    for i, word in enumerate(words[1:], 1):
        if word in {"of", "for", "to", "in", "on"}:
            heads.add(i - 1)  # Event of Default, Events of Default
            break
    out = {words}
    for i in heads:
        for form in (singular(words[i]), plural(words[i])):
            out.add((*words[:i], form, *words[i + 1 :]))
    return frozenset(out)


def _shouting(text: str, start: int, end: int) -> bool:
    """Whether the words around are set in capitals, as in many disclaimers."""
    near = re.sub(r"[^A-Za-z]", "", text[max(0, start - 60) : start] + text[end : end + 60])
    return len(near) > 20 and sum(c.isupper() for c in near) > 0.85 * len(near)


@dataclass(frozen=True, slots=True)
class Hit:
    """A use of a term before it has an id."""

    start: int
    end: int
    definition: Definition
    embedded: bool


class Governing:
    """Chooses among several definitions of one term."""

    def __init__(self, outline: Outline) -> None:
        self.outline = outline

    def pick(self, options: Sequence[Definition], pos: int) -> Definition:
        """Return the definition that holds at ``pos``: its own clause first, then its schedule."""
        if len(options) == 1:
            return options[0]
        chain = {c.id for c in self.outline.chain(self.outline.at(pos))}
        scoped = [d for d in options if d.scope is not None and d.scope in chain]
        if scoped:
            return max(scoped, key=lambda d: d.start)
        if all(d.scope for d in options):
            # "In this clause 3" where nothing is numbered 3, only 3.1 and 3.2.
            top = self._top(pos)
            alike = [d for d in options if top and self._top(d.start) == top]
            options = alike or options
        box = self._box(pos)
        general = [d for d in options if d.scope is None] or list(options)
        local = [d for d in general if self._box(d.start) == box] or general
        full = [d for d in local if d.kind != "pointer"] or local
        before = [d for d in full if d.start <= pos]
        return before[0] if before else full[0]

    def _top(self, pos: int) -> tuple[str | None, int] | None:
        chain = self.outline.chain(self.outline.at(pos))
        first = next((c.number[0] for c in chain if c.number), None)
        return None if first is None else (self._box(pos), first)

    def _box(self, pos: int) -> str | None:
        box = self.outline.container(self.outline.at(pos))
        return box.id if box else None


def find_uses(
    text: str, words: Sequence[Token], definitions: Sequence[Definition], outline: Outline
) -> list[Hit]:
    """Every use of every term, longest term first, outside the definitions' own marks."""
    table: dict[tuple[str, ...], dict[str, list[Definition]]] = {}

    def put(form: tuple[str, ...], d: Definition) -> None:
        group = table.setdefault(form, {}).setdefault(d.term, [])
        if len(group) < _MOST and d not in group:
            group.append(d)

    exact = {key(d.term) for d in definitions}
    longest = 1
    for d in definitions:
        own = key(d.term)
        put(own, d)
        for form in variants(d.term):
            if form != own and form in exact:
                continue  # "Service" and "Services" are separate terms here
            put(form, d)
            if d.term[:1].isupper():
                put(tuple(w.upper() for w in form), d)
            if (
                d.term.isupper() and len(d.term) > 4
            ):  # defined in capitals, used as "Confidential Information"
                put(
                    tuple(w.capitalize() if w.lower() not in _SMALL else w.lower() for w in form), d
                )
            longest = max(longest, len(form))
    first = {form[0] for form in table if form}  # "$" has no words
    taken = {d.start for d in definitions}
    governing = Governing(outline)
    out: list[Hit] = []
    i = 0
    while i < len(words):
        token = words[i]
        if token.word not in first:
            i += 1
            continue
        for size in range(min(longest, len(words) - i), 0, -1):
            form = tuple(t.word for t in words[i : i + size])
            group = table.get(form)
            if group is None:
                continue
            start, end = token.start, words[i + size - 1].end
            if end - start > 40 + sum(len(w) + 3 for w in form) or re.search(
                r"[.;:!?()\"“”]\s", text[start:end].replace("Inc.", "").replace("Co.", "")
            ):
                continue
            term = next(iter(group))
            options = [d for ds in group.values() for d in ds]
            literal = not token.word.isupper() or form in {
                f for d in options for f in variants(d.term)
            }
            if (
                not literal
                and not _shouting(text, start, end)
                and not (len(form) > 1 and form[0].isupper())
            ):
                continue
            if start in taken:
                i += size
                break
            if not literal and term.isupper():
                continue
            embedded = _embedded(text, words, i, size)
            out.append(Hit(start, end, governing.pick(options, start), embedded))
            i += size
            break
        else:
            i += 1
    return out


def _embedded(text: str, words: Sequence[Token], i: int, size: int) -> bool:
    """Whether the match is only part of a longer capitalised name, like Party in Third Party."""
    start, end = words[i].start, words[i + size - 1].end
    if words[i].word.isupper() and len(words[i].word) > 1:
        return False
    if i > 0:
        before = words[i - 1]
        joined = text[before.end : start]
        if (
            joined
            and not joined.strip(" \xa0")
            and _name_like(before.word)
            and before.word not in _OPENERS
        ):
            sentence = i < 2 or re.search(
                r"[.;:\n]\s*$", text[max(0, before.start - 4) : before.start]
            )
            if not sentence:
                return True
    if i + size < len(words):
        after = words[i + size]
        joined = text[end : after.start]
        if (
            joined
            and not joined.strip(" \xa0")
            and _name_like(after.word)
            and not re.match(r"\s*[’']s", text[end : end + 3])
        ):
            return True
    return False


_OPENERS = {
    "The",
    "Each",
    "Any",
    "All",
    "No",
    "Such",
    "This",
    "That",
    "If",
    "A",
    "An",
    "Every",
    "Either",
    "Neither",
    "Both",
    "When",
    "Upon",
    "In",
    "As",
    "To",
    "By",
    "For",
    "Unless",
    "Where",
    "And",
    "Or",
    "Whereas",
    "Section",
    "Article",
    "Clause",
}


def _name_like(word: str) -> bool:
    return word[:1].isupper() and word.lower() not in _SMALL


def in_ranges(ranges: Sequence[Range], pos: int) -> bool:
    """Whether ``pos`` is inside one of these sorted, separate ranges."""
    i = bisect.bisect_right(ranges, (pos, 1 << 60)) - 1
    return i >= 0 and ranges[i][0] <= pos < ranges[i][1]


def headings(clauses: Iterable[Clause]) -> list[Range]:
    """Return where the headings are, in order."""
    return sorted({c.heading for c in clauses if c.heading})
