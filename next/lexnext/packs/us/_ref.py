# ruff: noqa: E501, RUF001
"""The working record of one reference while a text is being read."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True, eq=False)
class Ref:
    """One mention. Turned into a ``ReferenceValue`` at the end."""

    start: int
    end: int
    kind: str  # last part of the extraction kind: case, legislation, rule, court, other
    rule_id: str
    form: str = "full"
    jurisdiction: str = "us"
    id: str | None = None
    work_id: str | None = None
    pinpoint: tuple[tuple[str, str], ...] = ()
    status: str = "resolved"
    candidates: tuple[str, ...] = ()
    antecedent: Ref | None = None
    title: str | None = None
    court: str | None = None
    date: str | None = None
    url: str | None = None
    raw_score: float = 1.0
    fields: dict[str, str] = field(default_factory=dict)
    reach: int = 0  # where the whole citation ends, pin cites and court included
    nested: bool = False  # inside a "(citing ...)" parenthesis of another citation
    history: bool = False  # "cert. denied, 116 S. Ct. 211" after another citation


#: Levels of the United States Code and most state codes, outermost first.
_LEVELS = ("subsection", "paragraph", "subparagraph", "clause", "subclause", "item", "subitem")


def section_pinpoint(section: str, subs: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """``("78j", ("b", "1"))`` as pairs of unit and value."""
    levels = (*_LEVELS, *("level",) * len(subs))
    return (("section", section), *zip(levels, subs, strict=False))


_SUB = r"\((?:[A-Za-z]{1,2}|[ivxlIVXL]{1,6}|\d{1,3})(?:-\d)?\)"
#: ``(b)(1)(A)``
SUBS = rf"(?:\s?{_SUB}(?!\s?(?:the|to|any|a|an)\b))*"
#: The number of a section, with the letters, dots and hyphens that belong to it.
NUMBER = r"\d{1,5}(?:[A-Za-z]{1,3}(?:\d{1,2}(?=-\d))?(?![A-Za-z]))?(?:[-–‑.:](?:\s(?=\d[a-z]?\())?\d{1,5}(?:[A-Za-z]{1,3}(?![A-Za-z]))?)*"

_ITEM = re.compile(rf"(?P<num>{NUMBER})(?P<subs>{SUBS})(?![\w$%])")
_SUB_ITEM = re.compile(rf"(?P<subs>{_SUB}{SUBS})")
_MARK = r"(?:§§?\s*|[Ss]ec(?:tion|tions|s)?\b\.?\s*|[Rr]ules?\s+|[Ii]tems?\s+)?"
_NEXT = re.compile(
    rf"(?P<sep>\s*(?:,\s*(?:and/or|and|or|&)?|;\s*(?:and|or)?|and/or\b|and\b|or\b|AND\b|OR\b|&|through\b|thru\b|to\b|[-–—])\s*){_MARK}"
)
#: What follows a number that is not a section after all, such as the start of a case citation.
_NOT_SECTION = re.compile(
    r"\s+(?:U\.?\s?S\b|[A-Z][A-Za-z]{0,4}\.|[A-Z]\.|(?:days?|years?|months?|percent|shares)\b)|/\d"
)
_PARTS = re.compile(r"\(([^()]*)\)")
_DASHES = str.maketrans("–‑", "--")


@dataclass(frozen=True, slots=True)
class Item:
    """One section of a list."""

    start: int
    end: int
    number: str
    subs: tuple[str, ...]
    joined: str  # what stands before it in the list: "", "," or "through"
    relative: bool = False  # only "(b)", after "78j(a)"


def read_sections(text: str, pos: int, limit: int = 60) -> list[Item]:
    """Read ``78j(b), 78t(a) and 78u-4`` starting at ``pos``."""
    first = _ITEM.match(text, pos)
    if not first:
        return []
    items = [_item(first, "")]
    while len(items) < limit:
        sep = _NEXT.match(text, items[-1].end)
        if not sep:
            break
        word = sep["sep"].strip()
        found = _ITEM.match(text, sep.end())
        if found:
            number = found["num"]
            if (
                word in ("—", "–")
                and number.isdigit()
                and items[-1].number.isdigit()
                and not items[-1].subs
                and int(number) < int(items[-1].number)
            ):  # "sec. 1087 — 15" is one number
                items[-1] = Item(
                    items[-1].start,
                    found.end(),
                    f"{items[-1].number}-{number}",
                    tuple(_PARTS.findall(found["subs"])),
                    items[-1].joined,
                )
                continue
            after = _NOT_SECTION.match(text, found.end())
            is_year = (
                len(number) == 4
                and number[:2] in ("18", "19", "20")
                and "," in word
                and not found["subs"]
            )
            if after or is_year:
                break
            items.append(_item(found, word))
            continue
        sub = _SUB_ITEM.match(text, sep.end())
        if not sub or not items[-1].subs:
            break
        items.append(_relative(items[-1], sub, word))
    return items


def _item(m: re.Match[str], joined: str) -> Item:
    number = re.sub(r"\s", "", m["num"]).translate(_DASHES)
    return Item(m.start(), m.end(), number, tuple(_PARTS.findall(m["subs"])), joined)


def _relative(before: Item, m: re.Match[str], joined: str) -> Item:
    subs = tuple(_PARTS.findall(m["subs"]))
    level = _shape(subs[0])
    depth = next(
        (i for i in range(len(before.subs) - 1, -1, -1) if _shape(before.subs[i]) == level),
        len(before.subs) - 1,
    )
    return Item(
        m.start(), m.end(), before.number, before.subs[:depth] + subs, joined, relative=True
    )


def _shape(label: str) -> str:
    return "1" if label.isdigit() else "a" if label.islower() else "A"
