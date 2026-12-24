# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - quotation marks and dashes are matched on purpose
"""Find a clause in the text itself, when the outline of the contract does not have it.

An outline leaves out numbers that it cannot be sure of: one that stands in the
middle of a sentence, or one that breaks the order. An amendment that names such
a clause says which number to look for, and that is much easier. A place counts
only if the number is there once and what follows it shows where it ends.
"""

from __future__ import annotations

import re

from .facts import Range

_ONES = ("", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix")
_ROMANS = [ten + one for ten in ("", "x", "xx") for one in _ONES][1:]
_LETTERS = [c * n for n in (1, 2, 3) for c in "abcdefghijklmnopqrstuvwxyz"]
_DIGITS = [str(n) for n in range(1, 60)]
_SERIES = (
    _LETTERS,
    _ROMANS,
    _DIGITS,
    [v.upper() for v in _LETTERS],
    [v.upper() for v in _ROMANS],
)
_ITEM = re.compile(r"(?<![\w)§])\(\s?(\w{1,6})\s?\)")
_CITED = re.compile(
    r"(?:clause|section|paragraph|item|part|article|exhibit|schedule|rule|§)s?"
    r"(?:\s+[\d.]+)?\s*(?:\(\w{1,6}\)\s*(?:,|and|or|through|to|,\s*and|,\s*or|-|–)?\s*)*$",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[.?!][\"”’')]{0,2}\s+(?=[\"“(]?[A-Z])")
_LEADERS = re.compile(r"(?:\.\s?){4,}|(?:…\s?){2,}")
_PAGE_AT_END = re.compile(r"[A-Za-z).]\s*\s(?:\d{1,3}|[ivx]{1,5}|[A-Z]-\d{1,2})[ \t]*$")
_LONG_LINE = 14
_NEAR = 4000


def in_contents(text: str, start: int, end: int) -> bool:
    """Tell whether a recorded clause is only a line of a table of contents."""
    first = text[start : min(end, start + 300)].strip().split("\n", 1)[0]
    if _LEADERS.search(first):
        return True
    if any(len(line.split()) >= _LONG_LINE for line in text[start:end].split("\n")):
        return False
    around = text[max(0, start - _NEAR) : min(len(text), start + _NEAR // 4)].split("\n")
    entries = [bool(_LEADERS.search(x) or _PAGE_AT_END.search(x)) for x in around if x.strip()]
    return sum(entries) >= max(4, len(entries) // 4)


def part(text: str, start: int, end: int, value: str) -> Range | None:
    """Find item ``value``, such as ``iii`` or ``b``, in the text of the clause that holds it."""
    items = [
        (m.start(), m.end(), m[1])
        for m in _ITEM.finditer(text, start, end)
        if not _CITED.search(text, max(start, m.start() - 60), m.start())
    ]
    at_line = [m for m in items if text[text.rfind("\n", 0, m[0]) + 1 : m[0]].strip() == ""]
    if sum(m[2] == value for m in at_line) == 1:
        found = _in_series(text, end, at_line, value)
        if found:
            return found
    return _in_series(text, end, items, value)


def _in_series(text: str, end: int, items: list[tuple[int, int, str]], value: str) -> Range | None:
    """Find the item among its neighbours, each of which may be there only once."""
    own = [m for m in items if m[2] == value]
    if len(own) != 1:
        return None
    at = own[0]
    ends: set[int] = set()
    for series in _SERIES:
        if value not in series:
            continue
        n = series.index(value)
        before = [m for m in items if n and m[2] == series[n - 1]]
        after = [m for m in items if n + 1 < len(series) and m[2] == series[n + 1]]
        if n and (len(before) != 1 or before[0][0] > at[0]):
            continue
        if not n and (len(after) != 1 or after[0][0] < at[0]):
            continue
        if len(after) > 1 or (after and after[0][0] < at[0]):
            continue
        ends.add(after[0][0] if after else _last_end(text, at[1], end))
    if len(ends) != 1:
        return None
    stop = ends.pop()
    while stop > at[1] and text[stop - 1].isspace():
        stop -= 1
    return (at[0], stop) if stop > at[1] else None


def _last_end(text: str, start: int, end: int) -> int:
    """Where the last item of a list ends: with its sentence or its paragraph."""
    line = text.find("\n", start, end)
    line = end if line < 0 else line
    sentence = _SENTENCE.search(text, start, line)
    return sentence.start() + 1 if sentence else line


_NUMBER = re.compile(
    r"(?m)^[ \t\"“]*(?:(?P<word>section|article|clause|§)\s*)?"
    r"(?P<number>\d{1,3}(?:\.\d{1,3})*)(?:[.):]+|(?=\s|[A-Z“\"(]))[ \t]*(?=\S)",
    re.IGNORECASE,
)


def numbered(text: str, label: str) -> Range | None:
    """Find clause ``7.10`` by its number at the start of a line."""
    if not re.fullmatch(r"\d{1,3}(?:\.\d{1,3})+", label):
        return None
    wanted = tuple(int(x) for x in label.split("."))
    lines = [
        (m, tuple(int(x) for x in m["number"].split(".")))
        for m in _NUMBER.finditer(text)
        if not _PAGE_AT_END.search(text[m.end() - 1 : _line_end(text, m.end())])
        and not _LEADERS.search(text, m.end(), _line_end(text, m.end()))
    ]
    own = [n for n, (_, value) in enumerate(lines) if value == wanted]
    if len(own) != 1:
        return None
    start = lines[own[0]][0].start()
    for m, value in lines[own[0] + 1 :]:
        if value[: len(wanted)] == wanted:
            continue  # a part of it
        same = len(value) == len(wanted) and value[:-1] == wanted[:-1]
        if same and value[-1] == wanted[-1] + 1:
            return start, _article(text, start, m.start())
        if value[0] == wanted[0] + 1 and (len(value) == 1 or value[1:] in {(0,), (1,)}):
            return start, _article(text, start, m.start())
        if len(value) > 1:
            return None  # the numbers go on in another way
    return None


_ARTICLE = re.compile(r"\n\s*(?:ARTICLE|Article)\s+[\dIVXLC]{1,6}\b")


def _article(text: str, start: int, end: int) -> int:
    """Leave the heading of the next article out."""
    found = _ARTICLE.search(text, start, end)
    end = found.start() if found else end
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _line_end(text: str, at: int) -> int:
    stop = text.find("\n", at)
    return len(text) if stop < 0 else stop
