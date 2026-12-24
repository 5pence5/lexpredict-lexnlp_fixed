r"""Patterns that look only where they can match.

``re`` tries a pattern at every place of a text, which takes about 10 microseconds for each
thousand characters and pattern. Most patterns hold a word that few texts have, such as "Listing" in
``\b(?:UK\s)?Listing\sRules``, and ``str.find`` looks for a word some twenty times faster. A
:class:`Scanner` works out such words from the pattern, looks for them first, and tries the
pattern only near them. It finds what the pattern alone would find, in the same order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import inf
from re import _parser  # type: ignore[attr-defined]  # no public way to read a pattern
from typing import Any, Final

__all__ = ["AnyPattern", "Scanner"]

_SHORT: Final = 600
"""Texts below this length are searched in the plain way."""
_WARM: Final = 60_000
"""Characters to search before the pattern is taken apart, which costs about as much."""
_ATTEMPT: Final = 14
"""How many characters ``re`` passes over in the time of one try at a given place."""
_MOST: Final = 48
"""The largest number of words to look for."""
_LONGEST: Final = 24
# These count as ASCII letters when case does not matter, but do not become them in lower case.
_ODD_LETTERS: Final = ("\u0130", "\u0131", "\u017f", "\u212a")
_ZERO_WIDTH: Final = frozenset({"AT", "ASSERT", "ASSERT_NOT"})
_REPEATS: Final = frozenset({"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"})


def has_words(text: str, words: Iterable[str]) -> bool:
    """Return whether every one of these words, or parts of words, is somewhere in a text.

    A pattern with a word that the text lacks need not be compiled, let alone tried.
    """
    return all(word in text for word in words)


def may_have_words(text: str, words: Iterable[str], start: int = 0, end: int | None = None) -> bool:
    """Like :func:`has_words`, for a pattern that ignores case and for a part of a text.

    When in doubt, return ``True``.
    """
    lowered = _lower(text)
    return lowered is None or all(
        lowered.find(word.lower(), start, end) >= 0 for word in words if word.isascii()
    )


@dataclass(frozen=True, slots=True)
class _Words:
    """Words of which every match holds one, and how far into the match it begins."""

    words: frozenset[str]
    any_case: bool
    """Whether to look in the text in lower case."""
    least: int
    most: float

    @classmethod
    def of(cls, words: Iterable[str], any_case: bool, least: int = 0, most: float = 0) -> _Words:
        """Leave out words that begin with another one, because that one finds them.

        When there are too many, only their first letters are looked for.
        """
        length = _LONGEST
        while True:
            kept: list[str] = []
            for word in sorted({word[:length] for word in words}):
                if not kept or not word.startswith(kept[-1]):
                    kept.append(word)
            if len(kept) <= _MOST or length == 1:
                return cls(frozenset(kept), any_case, least, most)
            length = min(length, max(map(len, kept))) - 1

    def moved(self, least: int, most: float) -> _Words:
        return _Words(self.words, self.any_case, self.least + least, self.most + most)


@dataclass(frozen=True, slots=True)
class _Piece:
    """What is known about a part of a pattern."""

    least: int
    most: float
    exact: frozenset[str] | None = None
    """Everything that it can match, when that is a short list."""
    any_case: bool = False
    best: _Words | None = None


_NOTHING: Final = _Piece(0, 0, frozenset({""}))


def _characters(items: Iterable[Any]) -> frozenset[str] | None:
    """Return the characters of a class, when they are few."""
    found: set[str] = set()
    for sign, value in items:
        name = str(sign)
        if name == "LITERAL":
            found.add(chr(value))
        elif name == "RANGE" and value[1] - value[0] < _MOST:
            found.update(map(chr, range(value[0], value[1] + 1)))
        else:
            return None
    return frozenset(found) if len(found) <= _MOST else None


class _Reader:
    """Takes patterns apart, and prefers words that are rare in a sample text."""

    def __init__(self, sample: str) -> None:
        self._sample = sample
        self._lower = sample.lower()
        # Python looks for a word faster in a text with curly quotes than in plain ASCII.
        self._look = 0.045 if sample.isascii() else 0.017
        self._counts: dict[tuple[str, bool], int] = {}

    def cost(self, words: _Words) -> float:
        """Estimate the time to look for the words, where ``re`` takes 1."""
        hits = 0.0
        for word in words.words:
            count = self._counts.get((word, words.any_case))
            if count is None:
                count = (self._lower if words.any_case else self._sample).count(word)
                self._counts[(word, words.any_case)] = count
            hits += count + 1 / (4 + len(word))
        look = self._look * len(words.words)
        if words.most == inf:
            return look + min(hits, 1)  # one word is enough to need the whole search
        return look + hits * (words.most - words.least + 2) * _ATTEMPT / len(self._sample)

    def better(self, one: _Words | None, other: _Words | None) -> _Words | None:
        """Return the words that take less time."""
        if one is None or other is None:
            return one or other
        return min(one, other, key=self.cost)

    def as_words(self, piece: _Piece) -> _Words | None:
        """Return the words of a piece, at the place where the piece begins."""
        if piece.exact and "" not in piece.exact:
            return self.better(piece.best, _Words.of(piece.exact, piece.any_case))
        return piece.best

    def join(self, one: _Piece, other: _Piece) -> _Piece | None:
        """Return two pieces in a row as one list of words, or ``None`` if that cannot be."""
        if one.exact is None or other.exact is None:
            return None
        if len(one.exact) * len(other.exact) > _MOST:
            return None
        any_case = one.any_case or other.any_case
        exact = {a + b for a in one.exact for b in other.exact}
        if any(len(word) > _LONGEST for word in exact):
            return None
        if any_case:
            if not all(word.isascii() for word in exact):
                return None
            exact = {word.lower() for word in exact}
        return _Piece(one.least + other.least, one.most + other.most, frozenset(exact), any_case)

    def sequence(self, items: Iterable[Any], flags: int) -> _Piece:
        """Return what is known about items that follow each other."""
        least, most = 0, 0.0
        best: _Words | None = None
        run, run_least, run_most = _NOTHING, 0, 0.0
        whole = True
        for sign, value in items:
            piece = self.read(str(sign), value, flags)
            joined = self.join(run, piece)
            if joined is None:
                whole = False
                words = self.as_words(run)
                if words is not None:
                    best = self.better(best, words.moved(run_least, run_most))
                if piece.best is not None:
                    best = self.better(best, piece.best.moved(least, most))
                run, run_least, run_most = piece, least, most
                if piece.exact is None:
                    run, run_least, run_most = _NOTHING, least + piece.least, most + piece.most
            else:
                run = joined
            least += piece.least
            most += piece.most
        words = self.as_words(run)
        if words is not None:
            best = self.better(best, words.moved(run_least, run_most))
        exact = run.exact if whole else None
        return _Piece(least, most, exact, whole and run.any_case, best)

    def read(self, name: str, value: Any, flags: int) -> _Piece:
        """Return what is known about one item of a pattern that was taken apart."""
        if name in _ZERO_WIDTH:
            return _NOTHING
        if name in {"LITERAL", "IN"}:
            chars = frozenset({chr(value)}) if name == "LITERAL" else _characters(value)
            any_case = bool(flags & re.IGNORECASE)
            if chars is None or (any_case and not all(char.isascii() for char in chars)):
                return _Piece(1, 1)
            if any_case:
                chars = frozenset(char.lower() for char in chars)
                any_case = any(char.isalpha() for char in chars)
            return _Piece(1, 1, chars, any_case)
        if name in {"NOT_LITERAL", "ANY"}:
            return _Piece(1, 1)
        if name == "SUBPATTERN":
            _, more, less, inner = value
            return self.sequence(inner, (flags | more) & ~less)
        if name == "ATOMIC_GROUP":
            return self.sequence(value, flags)
        if name == "BRANCH":
            return self.choice([self.sequence(choice, flags) for choice in value[1]])
        if name in _REPEATS:
            least, most, inner = value
            piece = self.sequence(inner, flags)
            if least == most == 1:
                return piece
            if least == 0 and most == 1:
                return self.choice([piece, _NOTHING])
            longest: float = piece.most * int(most) if most != _parser.MAXREPEAT else inf
            if piece.most == 0:
                longest = 0
            words = self.as_words(piece) if least else None
            return _Piece(piece.least * least, longest, best=words)
        return _Piece(0, inf)  # a reference to a group, or something new

    def choice(self, pieces: list[_Piece]) -> _Piece:
        """Return what is known about a place where one of several pieces stands."""
        least, most = min(p.least for p in pieces), max(p.most for p in pieces)
        any_case = any(p.any_case for p in pieces)
        exact = frozenset[str]().union(*(p.exact or () for p in pieces))
        if all(p.exact is not None for p in pieces) and len(exact) <= _MOST:
            if not any_case:
                return _Piece(least, most, exact)
            if all(word.isascii() for word in exact):
                return _Piece(least, most, frozenset(word.lower() for word in exact), True)
        found = [self.as_words(p) for p in pieces]
        words = [w for w in found if w is not None]
        if len(words) < len(found):
            return _Piece(least, most)
        any_case = any(w.any_case for w in words)
        together = frozenset[str]().union(*(w.words for w in words))
        if any_case:
            if not all(word.isascii() for word in together):
                return _Piece(least, most)
            together = frozenset(word.lower() for word in together)
        first, last = min(w.least for w in words), max(w.most for w in words)
        return _Piece(least, most, best=_Words.of(together, any_case, first, last))


@lru_cache(maxsize=4)
def _lower(text: str) -> str | None:
    """Return the text in lower case, or ``None`` if letters would not stay comparable."""
    if not text.isascii() and any(letter in text for letter in _ODD_LETTERS):
        return None
    return text.lower()


class Scanner:
    """A compiled pattern with the methods of :class:`re.Pattern`.

    Use it for a pattern that is searched for in whole documents. For short texts it does
    the same as ``re``.
    """

    __slots__ = (
        "_outline",
        "_seen",
        "_useless",
        "_words",
        "compiled",
        "findall",
        "flags",
        "fullmatch",
        "groupindex",
        "groups",
        "match",
        "pattern",
        "split",
        "sub",
    )

    def __init__(
        self, pattern: str | re.Pattern[str], flags: int = 0, *, outline: str | None = None
    ) -> None:
        """Compile a pattern, or take one.

        For a very long pattern, ``outline`` can be a short one that matches at every place
        where the long one does. It is taken apart instead, which is faster.
        """
        self.compiled: Final = re.compile(pattern, flags)
        self.pattern: Final[str] = self.compiled.pattern
        self._outline: Final = outline or self.pattern
        self.flags: Final = self.compiled.flags
        self.groups: Final = self.compiled.groups
        self.groupindex: Final = self.compiled.groupindex
        self.match: Final = self.compiled.match
        self.fullmatch: Final = self.compiled.fullmatch
        self.sub: Final = self.compiled.sub
        self.split: Final = self.compiled.split
        self.findall: Final = self.compiled.findall
        self._words: _Words | None = None
        self._seen = 0
        self._useless = 0

    def finditer(
        self, text: str, start: int = 0, end: int | None = None
    ) -> Iterator[re.Match[str]]:
        """Yield what ``re.Pattern.finditer`` yields."""
        if end is not None:
            return self.compiled.finditer(text, start, end)
        places = self.places(text, start)
        if places is None:
            return self.compiled.finditer(text, start)
        return self._try(text, places)

    def search(self, text: str, start: int = 0, end: int | None = None) -> re.Match[str] | None:
        """Return what ``re.Pattern.search`` returns."""
        if end is not None:
            return self.compiled.search(text, start, end)
        # A search from further on is one of a series, each of which stops at its first match.
        # Listing every place to the end of the text each time would take the square of its length.
        places = None if start else self.places(text)
        if places is None:
            return self.compiled.search(text, start)
        return next(self._try(text, places), None) if places else None

    def _try(self, text: str, places: list[int]) -> Iterator[re.Match[str]]:
        match_at, end = self.match, 0
        for place in places:
            if place >= end and (match := match_at(text, place)):
                yield match
                end = match.end()

    def places(self, text: str, start: int = 0) -> list[int] | None:
        """List where a match may begin, or return ``None`` when ``re`` alone is as fast."""
        length = len(text) - start
        if length < _SHORT or self._useless > 8:
            return None
        if self._seen < _WARM:
            self._seen += length
            if self._seen >= _WARM:
                self._words = self._plan(text)
                if self._words is None:
                    self._useless = 9
            return None
        words = self._words
        if words is None:
            return None  # another thread is working it out
        where = _lower(text) if words.any_case else text
        if where is None:
            return None
        least, most = words.least, words.most
        allowed: float = length // _ATTEMPT
        each = most - least + 1
        found: set[int] = set()
        for word in words.words:
            at = where.find(word, start)
            while at >= 0:
                allowed -= each
                if allowed < 0:
                    self._useless += 1
                    return None
                if each > 1:
                    found.update(range(max(start, int(at - most)), at - least + 1))
                elif at - least >= start:
                    found.add(at - least)
                at = where.find(word, at + 1)
        self._useless = max(self._useless - 1, 0)
        return sorted(found)

    def _plan(self, sample: str) -> _Words | None:
        """Return the words to look for, or ``None`` when that would not be faster."""
        reader = _Reader(sample)
        whole = reader.sequence(_parser.parse(self._outline, self.flags), self.flags)
        words = reader.as_words(whole)
        if whole.least == 0 or words is None or reader.cost(words) > 0.7:
            return None
        return words


type AnyPattern = re.Pattern[str] | Scanner
