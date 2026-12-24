"""Reads provisions such as "sections 171 to 177" and "paragraph 3(2) of Schedule 4"."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

type Pairs = tuple[tuple[str, str], ...]

_UNITS = {
    "section": r"(?i:sections?)|[Ss]ect\.|ss?\.?(?=[\s0-9])|SS?\.?(?=\s)|§§?",
    "regulation": r"(?i:regulations?)|[Rr]egs?\.?",
    "article": r"(?i:articles?)|[Aa]rts?\.?",
    "order": r"(?:Orders?|ORDER|Ord\.?|O\.)(?=\s{0,3}[0-9]{1,3}[A-Z]?(?![0-9A-Za-z/]))",
    "rule": r"(?i:rules?)|rr?\.?(?=[\s0-9])",
    "schedule": r"(?i:schedules?)|[Ss]ch(?:ed)?s?\.?",
    "part": r"(?i:parts?)|[Pp]t\.?",
    "chapter": r"(?i:chapters?)|[Cc]h\.?",
    "subsection": r"(?i:sub[- ]?sections?)|[Ss]ub-?ss?\.?",
    "paragraph": r"(?:[Ss]ub-?)?[Pp]aragraphs?|[Pp]aras?\.?",
    "annex": r"[Aa]nnex(?:es)?",
}
TOP = frozenset({"section", "regulation", "article", "rule"})
"""Units that are numbered through the whole instrument, whatever Part they are in."""

_NUMBER = (
    r"(?:[A-Z]{0,2}[0-9]{1,4}[A-Z]{0,3}(?:\.[0-9]{1,3}[A-Z]{0,2}){0,2}|[IVXL]{1,6}[A-Z]?)"
    r"(?![A-Za-z0-9])"
)
_GROUPS = r"(?:[ ]?\([0-9A-Za-z]{1,6}\)){1,6}"
_ITEM = rf"(?:{_NUMBER}(?:{_GROUPS})?|{_GROUPS})"
_JOIN = r"\s{0,3}(?:,\s{0,3}(?i:and|or|to)?|(?i:and|or|to)|&|-|\u2013|\u2014)\s{0,3}"
_UNIT = "|".join(f"(?P<{name}>{pattern})" for name, pattern in _UNITS.items())
_PROVISION = re.compile(
    rf"(?=[ACOPRSacprs§\u017f])(?<![A-Za-z0-9.])(?:(?:{_UNIT})\s{{0,3}}(?P<items>{_ITEM}(?:{_JOIN}{_ITEM}){{0,30}})"
    r"|(?P<single>Schedule|Annex)\b)"
)
_ITEMS = re.compile(rf"(?:(?P<join>{_JOIN}))?(?P<number>{_NUMBER})?(?P<groups>{_GROUPS})?")
_GROUP = re.compile(r"\(([0-9A-Za-z]{1,6})\)")
_NEST = re.compile(
    r"(?:\s{0,3}\(?inclusive\)?)?,?\s{1,3}(?i:of|to|in|under)\s{1,3}(?i:(?:the\s{1,3})?(?:said\s{1,3})?)"
)
_SIBLING = re.compile(
    r"(?:\s{0,3},)?\s{0,3}(?:and|or|and/or|,)"
    r"(?:,?\s{1,3}where\s{1,3}(?:relevant|applicable|appropriate|necessary),?)?"
    r"\s{1,3}(?:the\s{1,3}|to\s{1,3}|in\s{1,3}|under\s{1,3})?"
)
_BOTH = re.compile(r"\s{1,3}(?:of|to|in|under),?\s{1,3}(?:and|or)\s{1,3}(?:the\s{1,3})?")
BEFORE_WORK = re.compile(
    r"(?:\s{0,3}\(?inclusive\)?)?(?:,?\s{1,3}(?i:of|to|in|under|from|by),?\s{1,3}"
    r"(?i:the\s{1,3}|that\s{1,3}|those\s{1,3})?"
    r"(?:(?:UK|British|English|said|same|amended|current|new|old)\s{1,3})?"
    r"|,?[ \t\u00a0]{1,3}|,\s{1,3})"
)
_LEADS_ON = re.compile(r"\s{1,3}(?:of|to)\s")
_DOWN = re.compile(r"\s{0,3},?\s{1,3}")
_DEPTH = {
    "annex": 0,
    "schedule": 0,
    "part": 1,
    "order": 1,
    "chapter": 2,
    "section": 3,
    "regulation": 3,
    "article": 3,
    "rule": 3,
    "subsection": 4,
    "paragraph": 4,
}
_ROMAN = re.compile(r"[ivxl]{1,6}")

_LEVELS = {
    "section": ("subsection", "paragraph", "subparagraph", "point"),
    "regulation": ("paragraph", "subparagraph", "point", "indent"),
    "article": ("paragraph", "subparagraph", "point", "indent"),
    "rule": ("paragraph", "subparagraph", "point", "indent"),
    "paragraph": ("subparagraph", "point", "indent", "indent"),
}


@dataclass(frozen=True, slots=True)
class Item:
    """One provision in the text."""

    start: int
    end: int
    path: Pairs
    """Units and values, outermost first."""
    range_with: str | None = None
    """The other end, when the text gives a range such as "171 to 177"."""


@dataclass(frozen=True, slots=True)
class Provision:
    """A unit word and its list of numbers, such as "sections 5, 6(1) and 7"."""

    unit: str
    start: int
    end: int
    items: tuple[tuple[int, int, str, tuple[str, ...], bool], ...] = field(default=())
    """Start, end, number, bracketed parts, and whether a range leads to it."""


def _kind(value: str) -> str:
    if value[0].isdigit():
        return "digit"
    return "upper" if value.isupper() else "lower"


def _continue(previous: tuple[str, ...], groups: tuple[str, ...]) -> tuple[str, ...]:
    """Work out "(2)" in "5(1)(a) and (2)" from the item before it."""
    first = groups[0]
    for level in range(len(previous) - 1, -1, -1):
        same = _kind(previous[level]) == _kind(first)
        # In "(1)(a)(i) and (ii)" both levels are letters, so prefer the numeral.
        if same and _kind(first) == "lower" and level > 0 and _ROMAN.fullmatch(previous[level]):
            same = bool(_ROMAN.fullmatch(first)) or _kind(previous[level - 1]) != "lower"
        if same:
            return (*previous[:level], *groups)
    return (*previous, *groups)


def find_provisions(text: str) -> list[Provision]:
    """Return every unit word with a number, plus "the Schedule" without one."""
    found = []
    for match in _PROVISION.finditer(text):
        if match["single"]:
            found.append(Provision(match["single"].lower(), match.start(), match.end()))
            continue
        unit = next(name for name in _UNITS if match[name] is not None)
        items: list[tuple[int, int, str, tuple[str, ...], bool]] = []
        number = ""
        groups: tuple[str, ...] = ()
        position, end = match.span("items")
        while position < end:
            part = _ITEMS.match(text, position, end)
            if part is None or part.end() == position:
                break
            position = part.end()
            brackets = tuple(_GROUP.findall(part["groups"] or ""))
            if part["number"]:
                number, groups = part["number"], brackets
            elif brackets:
                groups = _continue(groups, brackets) if items else brackets
            else:
                break
            start = part.start("number") if part["number"] else part.start("groups")
            join = (part["join"] or "").strip(" ,\n\t\r")
            items.append(
                (start, part.end(), number, groups, join in {"to", "-", "\u2013", "\u2014"})
            )
        if items:
            found.append(Provision(unit, match.start(), items[-1][1], tuple(items)))
    return found


def _path(unit: str, number: str, groups: tuple[str, ...], parent: Pairs) -> Pairs:
    inside_schedule = any(name == "schedule" for name, _ in parent)
    if unit == "subsection" and parent and not number and parent[-1][0] in _LEVELS:
        levels = _LEVELS[parent[0][0]] if parent[0][0] in _LEVELS else _LEVELS["section"]
        return (*parent, *zip(levels[len(parent) - 1 :], groups, strict=False))
    if unit == "paragraph" and not number and parent and parent[-1][0] in {*TOP, "subsection"}:
        top = parent[0][0]
        levels = _LEVELS.get(top, _LEVELS["section"])
        # "paragraph (a) of section 5(1)" continues after the levels already given.
        return (*parent, *zip(levels[len(parent) - 1 :], groups, strict=False))
    in_order = bool(parent) and parent[-1][0] == "order"
    if unit in TOP and not inside_schedule and not in_order:
        parent = ()
    own: Pairs = ((unit, number),) if number else ()
    return (*parent, *own, *zip(_LEVELS.get(unit, _LEVELS["section"]), groups, strict=False))


def _items(provision: Provision, parent: Pairs) -> list[Item]:
    if not provision.items:
        return [Item(provision.start, provision.end, (*parent, (provision.unit, "")))]
    made: list[Item] = []
    for index, (start, end, number, groups, ranged) in enumerate(provision.items):
        path = _path(provision.unit, number, groups, parent)
        item = Item(start if index else provision.start, end, path)
        if ranged and made:
            made[-1] = replace(made[-1], range_with=path[-1][1] if path else None)
            item = replace(item, range_with=made[-1].path[-1][1] if made[-1].path else None)
        made.append(item)
    return made


def chain_before(text: str, provisions: list[Provision], last: int, stop: int) -> list[Item]:
    """Return the provisions that lead up to a title.

    ``last`` is the index of the provision right before the title. Earlier ones join while
    the words between them allow it and they start at or after ``stop``.
    """
    items = _items(provisions[last], ())
    parent: Pairs = ()
    own = items[0].path
    current = provisions[last]
    for index in range(last - 1, max(-1, last - 12), -1):
        earlier = provisions[index]
        if earlier.start < stop or earlier.end > current.start:
            break
        gap = text[earlier.end : current.start]
        nested = False
        down = _DOWN.fullmatch(gap) and _DEPTH[earlier.unit] < _DEPTH[current.unit]
        up = (
            _DOWN.fullmatch(gap) and _DEPTH[earlier.unit] > _DEPTH[current.unit] and "\n" not in gap
        )
        if down and len(earlier.items) == 1:
            # "Part I, section 1 of the Act" is one reference, written from the outside in.
            keep = current.unit not in TOP or earlier.unit == "order"
            outer = _items(earlier, ())[0].path if keep else ()
            items = [
                replace(item, path=(*outer, *item.path)) if item.start < current.end else item
                for item in items
            ]
            items[0] = replace(items[0], start=earlier.start)
            own = items[0].path
            current = earlier
            continue
        if _BOTH.fullmatch(gap):
            parent = ()
        elif _NEST.fullmatch(gap) or up:
            parent = own
            nested = True
        elif not _SIBLING.fullmatch(gap):
            break
        elif earlier.unit in TOP or earlier.unit in {"schedule", "part"}:
            parent = ()
        made = _items(earlier, parent)
        own = made[0].path
        if nested and len(items) > 1 and items[0].end == current.end:
            # "paragraph 3 of Schedule 4" is one reference, not one for each level.
            made[-1] = replace(made[-1], end=items[0].end)
            items = made + items[1:]
        elif nested and len(items) == 1:
            made[-1] = replace(made[-1], end=items[0].end)
            items = made
        else:
            items = made + items
        current = earlier
    return items


def after_work(provision: Provision, parent: Pairs = ()) -> list[Item]:
    """Return the items of one provision, inside ``parent`` when given."""
    return _items(provision, parent)


def chain_after(text: str, provisions: list[Provision], first: int, stop: int) -> list[Item]:
    """Return the provisions in "the Insolvency Act 1986, Sch B1, para 14 and s 8"."""
    items = _items(provisions[first], ())
    current = provisions[first]
    path = items[-1].path
    for provision in provisions[first + 1 : first + 12]:
        if provision.start < current.end or provision.end > stop:
            break
        gap = text[current.end : provision.start]
        if _DOWN.fullmatch(gap) and _DEPTH[provision.unit] > _DEPTH[current.unit]:
            drop = provision.unit in TOP and current.unit != "order"
            made = _items(provision, () if drop else path)
            made[0] = replace(made[0], start=items[-1].start)
            items[-1:] = made
        elif _SIBLING.fullmatch(gap) and _DEPTH[provision.unit] <= _DEPTH[current.unit]:
            if _LEADS_ON.match(text, provision.end):
                break  # "HRA section 6, section 98 of the 1996 Act"
            items += _items(provision, ())
        else:
            break
        current = provision
        path = items[-1].path
    return items


def url_path(path: Pairs) -> str:
    """Return the legislation.gov.uk path for a provision, without a leading slash."""
    steps: list[str] = []
    for index, (unit, value) in enumerate(path):
        named = unit in {*TOP, "schedule", "part", "order", "chapter", "annex"} or (
            unit == "paragraph" and (index == 0 or path[index - 1][0] in {"schedule", "part"})
        )
        if named:
            steps.append(unit)
        if value:
            steps.append(value)
    return "/".join(steps)
