"""Find the places where a pattern may match, so that most of a text is never tried.

A pattern that starts at the beginning of a word costs little at one place, but a language has a
hundred of them and a text a million places. Here the words are listed once by their first
character, and each pattern is tried only at those that it can start with. Nothing is found that the
pattern alone would not find, and nothing is lost: a pattern whose first character cannot be told is
searched for in the plain way.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache, cached_property
from itertools import chain
from re import _parser  # type: ignore[attr-defined]  # no public way to read a pattern
from typing import Any, Final

from lexnext.scanning import AnyPattern, Scanner

_FLAGS_IN_FRONT: Final = re.compile(r"\(\?[a-zA-Z]+\)")
_WORD_START: Final = re.compile(r"(?<!\w)\S")
_LETTERS_UP_TO: Final = 0x3000
_DEPTH: Final = 5
_BLANKS: Final = "".join(chr(code) for code in range(_LETTERS_UP_TO + 1) if chr(code).isspace())
_KINDS: Final[dict[str, Callable[[str], bool]]] = {
    "CATEGORY_DIGIT": str.isdecimal,
    "CATEGORY_NOT_DIGIT": lambda char: not char.isdecimal(),
    "CATEGORY_SPACE": str.isspace,
    "CATEGORY_NOT_SPACE": lambda char: not char.isspace(),
    "CATEGORY_WORD": lambda char: char.isalnum() or char == "_",
    "CATEGORY_NOT_WORD": lambda char: not (char.isalnum() or char == "_"),
}
_MOST_REACH: Final = 2_000
_BEYOND: Final = 200
_MOST_REPEATS: Final = 1_000_000
_SHORT: Final = 1_000
_SIGNS: Final = "/"
_ANY_FORM: Final = "'\u2019\u02bc-\u2011\u2010\u2013 "
_ZERO_WIDTH: Final = frozenset({"AT", "ASSERT", "ASSERT_NOT"})
_REPEATS: Final = frozenset({"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"})


@cache
def _cases() -> dict[str, frozenset[str]]:
    """Map each letter to those that count as the same when case does not matter."""
    same: dict[str, set[str]] = defaultdict(set)
    for code in range(_LETTERS_UP_TO):
        char = chr(code)
        for key in {char.lower(), char.casefold(), char.upper().lower()}:
            same[key[0]].add(char)  # a few letters, such as "İ", grow in lower case
    out: dict[str, frozenset[str]] = {}
    for key, chars in same.items():
        every = frozenset(chars | {key})
        for char in every:
            out[char] = out.get(char, frozenset()) | every
    return out


def either_case(char: str) -> frozenset[str]:
    """Return a letter in every case it has."""
    same = _cases().get(char)
    return same or frozenset(c for c in (char, char.lower(), char.upper()) if len(c) == 1)


@dataclass(frozen=True)
class First:
    """The characters that a match can start with: some by name, some by a class of digits."""

    letters: frozenset[str] = frozenset()
    classes: tuple[Callable[[str], bool], ...] = ()

    def __contains__(self, char: str) -> bool:
        return char in self.letters or any(test(char) for test in self.classes)

    def __or__(self, other: First) -> First:
        return First(self.letters | other.letters, self.classes + other.classes)


def _class(items: Iterable[Any], flags: int) -> Callable[[str], bool] | None:
    """Return the test of a class of characters, or ``None`` for a class not known here."""
    letters: set[str] = set()
    ranges: list[tuple[int, int]] = []
    kinds: list[Callable[[str], bool]] = []
    negated = False
    for sign, value in items:
        name = str(sign)
        if name == "NEGATE":
            negated = True
        elif name == "LITERAL":
            letters.add(chr(value))
        elif name == "RANGE":
            ranges.append(value)
        elif name == "CATEGORY" and str(value) in _KINDS:
            kinds.append(_KINDS[str(value)])
        else:
            return None

    def holds(char: str) -> bool:
        return (
            char in letters
            or any(low <= ord(char) <= high for low, high in ranges)
            or any(kind(char) for kind in kinds)
        )

    if not flags & re.IGNORECASE:
        return (lambda char: not holds(char)) if negated else holds
    # When case does not matter, a class holds a letter if it holds it in any case. For the opposite
    # of a class that says too much, never too little.
    if negated:
        return lambda char: not all(holds(other) for other in either_case(char))
    return lambda char: any(holds(other) for other in either_case(char))


def _first(items: Iterable[Any], flags: int) -> tuple[First | None, bool]:
    """Return the characters that a pattern can start with, and whether it can be empty."""
    out = First()
    for sign, value in items:
        name = str(sign)
        found: First | None
        empty = False
        if name in _ZERO_WIDTH:
            continue
        if name == "LITERAL":
            char = chr(value)
            found = First(either_case(char) if flags & re.IGNORECASE else frozenset({char}))
        elif name == "IN":
            test = _class(value, flags)
            found = None if test is None else First(classes=(test,))
        elif name == "BRANCH":
            found = First()
            for choice in value[1]:
                part, nothing = _first(choice, flags)
                if part is None:
                    return None, False
                found |= part
                empty = empty or nothing
        elif name == "SUBPATTERN":
            _, more, less, inner = value
            found, empty = _first(inner, (flags | more) & ~less)
        elif name in _REPEATS:
            least, _, inner = value
            found, empty = _first(inner, flags)
            empty = empty or least == 0
        elif name == "ATOMIC_GROUP":
            found, empty = _first(value, flags)
        elif name == "FAILURE":  # "(?!)" matches nowhere
            return out, False
        else:
            return None, False
        if found is None:
            return None, False
        out |= found
        if not empty:
            return out, False
    return out, True


def _needs(items: Iterable[Any]) -> frozenset[str] | None:
    """Return the signs that every match holds, or ``None`` for what never matches."""
    out: frozenset[str] = frozenset()
    for sign, value in items:
        name = str(sign)
        part: frozenset[str] | None = frozenset()
        if name == "LITERAL" and chr(value) in _SIGNS:
            part = frozenset({chr(value)})
        elif name == "BRANCH":
            choices = [found for choice in value[1] if (found := _needs(choice)) is not None]
            part = frozenset.intersection(*choices) if choices else None
        elif name == "SUBPATTERN":
            part = _needs(value[3])
        elif name in _REPEATS and value[0] > 0:
            part = _needs(value[2])
        elif name == "FAILURE":
            part = None
        if part is None:
            return None
        out |= part
    return out


def _starts_a_word(tree: Any) -> bool:
    """Say whether a match cannot start inside a word, as when no word sign may stand before it."""
    if not len(tree) or str(tree[0][0]) != "ASSERT_NOT" or tree[0][1][0] != -1:
        return False
    behind = tree[0][1][1]
    return (
        len(behind) == 1
        and str(behind[0][0]) == "IN"
        and str(behind[0][1][0][0]) != "NEGATE"
        and any(str(value) == "CATEGORY_WORD" for _, value in behind[0][1])
    )


@dataclass(frozen=True)
class _Plan:
    """What the pattern itself says about where it can match."""

    first: First | None
    """The characters it can start with, or ``None`` when they cannot be told."""
    sign: str | None
    """A sign that every match holds."""
    reach: int
    """The length of the longest match."""

    @classmethod
    def of(cls, pattern: str, flags: int) -> _Plan:
        tree = _parser.parse(pattern, flags)
        first, empty = _first(tree, flags) if _starts_a_word(tree) else (None, False)
        if empty or first is None or any(char in first for char in _BLANKS):
            return cls(None, None, 0)
        return cls(first, min(_needs(tree) or (), default=None), int(tree.getwidth()[1]))


class Places:
    """The words of one text, by their first character."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._at: dict[str, list[int]] = {}
        self._of: dict[frozenset[str], list[int]] = {}
        self._signs: dict[str, list[int]] = {}

    @property
    def by_character(self) -> dict[str, list[int]]:
        """The places of the words that start with each character."""
        if not self._at:
            at: dict[str, list[int]] = defaultdict(list)
            for match in _WORD_START.finditer(self.text):
                at[match[0]].append(match.start())
            self._at = dict(at)
        return self._at

    def before(self, sign: str, reach: int, found: list[int]) -> list[int]:
        """Keep the places that have a sign after them, not farther than ``reach``."""
        signs = self._signs.get(sign)
        if signs is None:
            signs = self._signs[sign] = [i for i, char in enumerate(self.text) if char == sign]
        out: list[int] = []
        i = 0
        for at in signs:
            low = bisect_left(found, at - reach, i)
            i = bisect_right(found, at, low)
            out += found[low:i]
        return out

    def of(self, chars: frozenset[str]) -> list[int]:
        """List the places of words that start with one of these, in order."""
        if (known := self._of.get(chars)) is None:
            known = sorted(chain.from_iterable(self._at[char] for char in chars))
            self._of[chars] = known
        return known


class Finder:
    """A pattern that is tried only where it can match."""

    def __init__(self, pattern: AnyPattern, outline: str | None = None) -> None:
        """Take a pattern, and if it is very long a short one that matches wherever it does."""
        self.pattern = pattern if isinstance(pattern, re.Pattern) else pattern.compiled
        self._scanner = Scanner(self.pattern, outline=outline)
        self._outline = outline or pattern.pattern
        self._starts: dict[str, bool] = {}

    @cached_property
    def _plan(self) -> _Plan:
        # Made for the first long text: to take a pattern apart costs as much as to compile it.
        return _Plan.of(self._outline, self.pattern.flags)

    @cached_property
    def _with_first(self) -> re.Pattern[str]:
        """The pattern with its first characters in front, which are looked at much faster.

        This is for a pattern that may start inside a word.
        """
        first, empty = _first(_parser.parse(self._outline, self.pattern.flags), self.pattern.flags)
        if first is None or empty or _FLAGS_IN_FRONT.match(self.pattern.pattern):
            return self.pattern
        chars = "".join(re.escape(c) for c in map(chr, range(_LETTERS_UP_TO)) if c in first)
        ahead = rf"(?=[{chars}\u3000-\U0010ffff])"  # rare letters are let through untested
        return re.compile(f"{ahead}(?:{self.pattern.pattern})", self.pattern.flags)

    def finditer(self, places: Places) -> Iterator[re.Match[str]]:
        """Yield what ``pattern.finditer`` yields."""
        text = places.text
        # An index of a short text costs more than it saves.
        if len(text) < _SHORT:
            yield from self.pattern.finditer(text)
            return
        near = self._scanner.places(text)
        if near is not None:
            yield from self._try(text, near)
            return
        if (first := self._plan.first) is None:
            yield from self._with_first.finditer(text)
            return
        starts, at_all = self._starts, places.by_character
        for char in [c for c in at_all if c not in starts]:
            starts[char] = char in first
        found = places.of(frozenset([char for char in at_all if starts[char]]))
        if self._plan.sign is not None:
            found = places.before(self._plan.sign, self._plan.reach, found)
        yield from self._try(text, found)

    def _try(self, text: str, places: list[int]) -> Iterator[re.Match[str]]:
        match_at, end = self.pattern.match, 0
        for at in places:
            if at >= end and (match := match_at(text, at)):
                yield match
                end = match.end()


class Anchored:
    """A pattern that costs much at every place, and holds a piece that is cheap to find."""

    def __init__(self, pattern: AnyPattern, anchor: str) -> None:
        self.pattern = pattern
        self._anchor = re.compile(anchor)
        self._reach = int(_parser.parse(pattern.pattern, pattern.flags).getwidth()[1])
        if self._reach > _MOST_REACH:
            raise ValueError(f"a match can be {self._reach} characters long")

    def finditer(self, text: str) -> Iterator[re.Match[str]]:
        """Yield what ``pattern.finditer`` yields, given that each match holds the anchor."""
        # A pattern may look at what follows it, so a stretch ends some way after the longest match.
        before, after = self._reach, self._reach + _BEYOND
        begin = end = -1
        for anchor in self._anchor.finditer(text):
            at = anchor.start()
            if at - before > end:
                if end >= 0:
                    yield from self.pattern.finditer(text, begin, end)
                begin = max(0, at - before)
            end = at + after
        if end >= 0:
            yield from self.pattern.finditer(text, begin, end)


def outline(words: Iterable[str], pattern: str = "") -> str:
    """Return a short pattern that matches wherever a long one that starts with these words does."""
    longest = _parser.parse(pattern).getwidth()[1] if pattern else _MOST_REPEATS
    more = f"{{0,{longest}}}" if longest < _MOST_REPEATS else "*"
    return rf"(?:{starts_with(words)}[\s\S]{more})"


def starts_with(words: Iterable[str]) -> str:
    """Return a pattern for the first letters of the words, in any case.

    It matches at every place where one of the words stands, and at some others.
    """
    tree: dict[str, Any] = {}
    for word in words:
        node = tree
        if word[:1] in _ANY_FORM:
            return ""  # quotes and dashes have several forms
        for i, char in enumerate(word[:_DEPTH]):
            if i and not char.isalnum():
                break
            node = node.setdefault("".join(sorted(either_case(char))), {})
        node[""] = {}
    return _write(tree)


def _write(tree: dict[str, Any]) -> str:
    if "" in tree:
        return ""
    parts = [f"[{re.escape(chars)}]{_write(rest)}" for chars, rest in tree.items()]
    return "(?:" + "|".join(parts) + ")"
