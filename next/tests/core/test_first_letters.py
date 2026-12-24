"""Patterns that begin with the letters they can start with, such as ``(?=[A-Z])``, to save time.

Such a list must name every letter with which the rest of the pattern can start,
also after somebody adds an alternative. This works that out from the pattern.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
import sys
from collections.abc import Iterator
from re import _constants as code  # type: ignore[attr-defined]
from re import _parser as parser  # type: ignore[attr-defined]
from typing import Any

import pytest

import lexnext
from lexnext.scanning import Scanner

_CHARS = [chr(i) for i in range(0x3000)]
_CLASSES = {
    code.CATEGORY_DIGIT: r"\d",
    code.CATEGORY_NOT_DIGIT: r"\D",
    code.CATEGORY_SPACE: r"\s",
    code.CATEGORY_NOT_SPACE: r"\S",
    code.CATEGORY_WORD: r"\w",
    code.CATEGORY_NOT_WORD: r"\W",
}


def _matching(pattern: str, flags: int) -> set[str]:
    return set(filter(re.compile(pattern, flags & re.IGNORECASE).fullmatch, _CHARS))


def _of_set(items: Any, flags: int) -> set[str]:
    found: set[str] = set()
    negated = False
    for kind, value in items:
        if kind is code.NEGATE:
            negated = True
        elif kind is code.LITERAL:
            found |= _matching(re.escape(chr(value)), flags)
        elif kind is code.RANGE:
            low, high = (re.escape(chr(v)) for v in value)
            found |= _matching(f"[{low}-{high}]", flags)
        else:
            found |= _matching(_CLASSES[value], 0)
    return set(_CHARS) - found if negated else found


def _first(tree: Any, flags: int) -> tuple[set[str], bool]:
    """Return the first characters possible, and whether nothing at all matches too."""
    found: set[str] = set()
    for kind, value in tree:
        chars, empty = _one(kind, value, flags)
        found |= chars
        if not empty:
            return found, False
    return found, True


def _one(kind: Any, value: Any, flags: int) -> tuple[set[str], bool]:
    if kind is code.LITERAL:
        return _matching(re.escape(chr(value)), flags), False
    if kind is code.IN:
        return _of_set(value, flags), False
    if kind is code.BRANCH:
        parts = [_first(part, flags) for part in value[1]]
        return set().union(*(chars for chars, _ in parts)), any(empty for _, empty in parts)
    if kind is code.SUBPATTERN:
        _, added, removed, inner = value
        return _first(inner, (flags | added) & ~removed)
    if kind in {code.MAX_REPEAT, code.MIN_REPEAT, code.POSSESSIVE_REPEAT}:
        chars, empty = _first(value[2], flags)
        return chars, empty or value[0] == 0
    if kind in {code.AT, code.ASSERT, code.ASSERT_NOT}:
        return set(), True
    return set(_CHARS), True


def _patterns() -> Iterator[tuple[str, re.Pattern[str]]]:
    for info in pkgutil.walk_packages(lexnext.__path__, "lexnext."):
        if ".tools" in info.name or info.name.endswith("__main__"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue  # it needs an extra that is not installed
        for name, value in vars(sys.modules[module.__name__]).items():
            if isinstance(value, Scanner):
                value = value.compiled  # noqa: PLW2901
            if isinstance(value, re.Pattern) and isinstance(value.pattern, str):
                yield f"{info.name}.{name}", value


def _too_few(pattern: re.Pattern[str]) -> set[str] | None:
    """Return the characters missing in the list, or None for a pattern with no such list."""
    tree = parser.parse(pattern.pattern, pattern.flags)
    if not len(tree) or tree[0][0] is not code.ASSERT:
        return None
    direction, ahead = tree[0][1]
    if direction != 1 or len(ahead) != 1 or ahead[0][0] is not code.IN:
        return None
    chars, empty = _first(tree[1:], pattern.flags)
    if empty:
        return None  # the list is there to refuse an empty match, not to save time
    return chars - _of_set(ahead[0][1], pattern.flags)


@pytest.fixture(scope="module")
def guarded() -> dict[str, set[str]]:
    found = {name: _too_few(p) for name, p in _patterns() if p.pattern.startswith("(?=[")}
    return {name: missing for name, missing in found.items() if missing is not None}


def test_no_first_letter_is_missing(guarded):
    assert {name: "".join(sorted(m)) for name, m in guarded.items() if m} == {}
    assert len(guarded) > 5


def test_a_missing_letter_is_found():
    assert _too_few(re.compile(r"(?=[ab])(?:apple|bean|(?i:corn)|\d+)")) == {
        "c",
        "C",
        *_matching(r"\d", 0),
    }
    assert _too_few(re.compile(r"(?=[ab])(?:a|b)")) == set()
    assert _too_few(re.compile(r"(?=[ab])a*")) is None
    assert _too_few(re.compile("apple")) is None
