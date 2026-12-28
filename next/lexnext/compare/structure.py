"""Splits a contract into clause paragraphs, each with its full number and heading.

A reader's blocks are used when the document has them. Plain text is split by
layout and numbering.
"""

# ruff: noqa: SIM905 - word lists read better as text

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median

from lexnext import Block, Document
from lexnext.compare.layout import page_numbers

ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
SCHEDULE_WORDS = frozenset({"schedule", "exhibit", "annex", "appendix", "attachment", "part"})

_LABEL = re.compile(
    r"""
    (?P<word>ARTICLE|Article|SECTION|Section|CLAUSE|Clause|SCHEDULE|Schedule|EXHIBIT|Exhibit
        |ANNEX|Annex|APPENDIX|Appendix|ATTACHMENT|Attachment|PART|Part)
        [ \t]+(?P<wnum>\d{1,3}(?:\.\d{1,3})*|[IVXLC]{1,7}|[A-Z])(?=[\s.:)\-\u2013\u2014]|$)[.:)]?
  | (?P<num>\d{1,3}(?:\.\d{1,3}){0,5})(?P<nsuffix>[.)]?)(?=\s|$)
  | \((?P<paren>[a-z]{1,5}|[A-Z]|[IVX]{1,5}|\d{1,3})\)
  | (?P<bare>[a-zA-Z]|[ivx]{2,5}|[IVX]{2,5})[.)](?=\s)
  | (?P<bullet>[\u2022\u25aa\u25cf*\-\u2013o])(?=\s)
    """,
    re.VERBOSE,
)
_TITLE_END = re.compile(r"[.:](?=\s|$)|\s[\u2013\u2014-]\s|\n")
_SMALL = frozenset("a an and at by for from in of on or the to with & / not no".split())
_DEFINED_HEAD = re.compile(
    r"(?:[\"\u201c](?P<quoted>[^\"\u201c\u201d]{2,60})[\"\u201d]"
    r"|(?P<plain>[A-Z][\w'\u2019\-]*(?: (?:[A-Z][\w'\u2019\-]*|of|and|the|for)){0,5}))"
    r"(?:\s*:\s+(?=[a-z\[(])|\s+(?:shall\s+|will\s+)?(?:means?|mean|has the meaning"
    r"|have the meaning|includes?|refers? to)\b)"
)


_DEFINED_LINE = re.compile(
    r"(?P<quoted>(?!))?(?P<plain>[A-Z][\w'\u2019\-]*(?: [\w'\u2019\-]+){0,5}):\s+(?=\S)"
)


@dataclass(slots=True, eq=False)
class Unit:
    """One clause paragraph."""

    index: int
    start: int
    end: int
    body: int
    """Where the text after the number starts."""
    label: str | None = None
    full: str | None = None
    family: str = ""
    """``schedule`` for schedules and exhibits, otherwise empty."""
    heading: tuple[int, int] | None = None
    title_only: bool = False
    defines: str | None = None
    parent: Unit | None = None
    children: list[Unit] = field(default_factory=list)


def roman(text: str) -> int | None:
    """Return the value of a Roman numeral, or ``None``."""
    total = 0
    values = [ROMAN.get(c, 0) for c in text.lower()]
    if not values or 0 in values:
        return None
    for i, value in enumerate(values):
        total += -value if i + 1 < len(values) and values[i + 1] > value else value
    return total


def _wrapping(lines: list[tuple[int, int]], table_rows: set[int]) -> tuple[float, int, bool]:
    """Infer the width of wrapped prose without counting the lengths of price rows."""
    lengths = sorted(b - a for a, b in lines if b - a > 40 and a not in table_rows)
    width = median(lengths) if lengths else 0.0
    # Lines wrapped at a greater width all end just short of the same length.
    limit = lengths[len(lengths) * 95 // 100] if lengths else 0
    full = [n for n in lengths if 0.85 * limit <= n <= 1.05 * limit]
    wide = not 0 < width <= 110 and limit <= _WIDEST and len(full) >= 0.3 * len(lengths)
    return width, limit, wide


def _paragraphs(text: str, table_rows: set[int]) -> list[tuple[int, int]]:
    """Return paragraph spans, joining hard-wrapped lines and dropping page numbers."""
    pages = page_numbers(text)
    lines: list[tuple[int, int]] = []
    position = 0
    for line in text.split("\n"):
        lines.append((position, position + len(line)))
        position += len(line) + 1
    width, limit, wide = _wrapping(lines, table_rows)
    wrapped = 0 < width <= 110
    found: list[tuple[int, int]] = []
    fresh = True
    resume = False
    for first, last in lines:
        a, b = first, last
        line = text[a:b]
        if first in table_rows:
            # A price sign can change the apparent wrapping width. Neither version's
            # price should join its heading or a different row.
            a += len(line) - len(line.lstrip())
            found.append((a, a + len(line.strip())))
            fresh, resume = True, False
            continue
        if not line.strip():
            fresh = True
            continue
        if (first, last) in pages:
            # A page number may fall in the middle of a sentence.
            resume = bool(found) and text[found[-1][0] : found[-1][1]].rstrip()[-1:] not in ".;:"
            fresh = True
            continue
        a += len(line) - len(line.lstrip())
        b = a + len(line.strip())
        if found and resume and text[a].islower():
            fresh = False
        resume = False
        if not fresh and found and not wrapped:
            before = text[slice(*found[-1])]
            last_line = before.rsplit("\n", 1)[-1]
            filled = wide and len(last_line) + len(text[a:b].split(maxsplit=1)[0]) >= 0.97 * limit
            if _runs_on(before, text[a:b]) or (filled and not _LABEL.match(text[a:b])):
                found[-1] = (found[-1][0], b)
                continue
        if not fresh and wrapped and found:
            before = text[found[-1][0] : found[-1][1]]
            last_line = before.rsplit("\n", 1)[-1]
            ended = before.rstrip()[-1:] in ".;:" or before.rstrip().endswith((" and", " or"))
            label = _LABEL.match(text, a)
            starts = label is not None and ended and not label["bullet"]
            starts = starts or bool(label and label["bullet"] and ended)
            short = len(last_line) < 0.6 * width and (ended or last_line.isupper())
            if not starts and not short:
                found[-1] = (found[-1][0], b)
                continue
        found.append((a, b))
        fresh = False
    return [part for whole in found for part in _parts(text, *whole)]


_LONG = 3000
_INSIDE = re.compile(
    r"(?<=[.;:])\s*(?=(?:(?:ARTICLE|SECTION|Section)\s+)?"
    r"(?:\d{1,2}(?:\.\d{1,2}){0,9}\.?|\([a-z]{1,4}\)|[a-z]\.)\s*[\"\u201c]?[A-Z][a-z]+)"
)


def _parts(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a very long paragraph at the numbers inside it.

    Some files have lost all their line breaks, and then a whole contract is one line.
    """
    if end - start < _LONG:
        return [(start, end)]
    cuts = [m.end() for m in _INSIDE.finditer(text, start, end) if m.end() > start]
    edges = [start, *cuts, end]
    return [(a, a + len(text[a:b].rstrip())) for a, b in pairwise(edges) if text[a:b].strip()]


_WIDEST = 250
_HANGING = re.compile(
    r"(?:,|\b(?:the|a|an|this|that|such|any|of|to|in|by|for|with|and|or|is|are|be|shall|may|its))$"
)


def _runs_on(before: str, line: str) -> bool:
    """Return whether a line break falls in the middle of a sentence."""
    if _LABEL.match(line):
        return False
    # The end is enough, and a paragraph of many lines would be searched again for each.
    return bool(_HANGING.search(before[-10:])) or (line[0].islower() and before[-1] not in ".;:")


def _is_title(text: str) -> bool:
    words = re.findall(r"[^\W\d_][\w'\u2019\-]*|&|/", text)
    if not 0 < len(words) <= 14 or {w.lower() for w in words} <= {"and", "or", "either", "&", "/"}:
        return False
    if re.search(r"(?i)\b(?:shall|will|may not|must|agrees?)\b", text):
        return False
    if text.isupper():
        return True
    if re.search(r"\b(?:may|is|are|means)\b", text):
        return False
    big = sum(1 for w in words if w[0].isupper() or w.lower() in _SMALL)
    return words[0][0].isupper() and (big == len(words) or (len(words) <= 5 and big > 0))


def _in_list_of_terms(text: str, units: list[Unit]) -> bool:
    if not units:
        return False
    last = units[-1]
    return last.defines is not None or bool(
        last.label and text[last.end - 1] == ":" and not last.title_only
    )


def _is_short_line(text: str) -> bool:
    return "\n" not in text and text[-1:].isalpha() and 0 < len(text.split()) <= 10


def _heading(
    text: str, start: int, end: int, labelled: bool
) -> tuple[tuple[int, int] | None, bool]:
    """Return the heading span and whether the paragraph is nothing but a heading."""
    whole = text[start:end].rstrip(" .:")
    if "\n" not in whole and text[end - 1 : end] not in ";," and _is_title(whole):
        return (start, start + len(whole)), True
    stop = _TITLE_END.search(text, start, min(end, start + 120))
    if stop and stop.start() > start:
        head = text[start : stop.start()]
        if _is_title(head) and (labelled or head.isupper() or text[stop.start()] == "."):
            rest = text[stop.end() : end].strip()
            if rest and not (text[stop.start()] == ":" and rest[0].islower()):
                return (start, stop.start()), False
    return None, False


def _style(match: re.Match[str], previous: dict[str, int]) -> tuple[str, int, str]:
    """Return the numbering style, value and printed form of a label."""
    if match["word"]:
        word, number = match["word"].lower(), match["wnum"]
        value = roman(number) if not number[0].isdigit() else int(number.split(".")[0])
        if value is None or (word in SCHEDULE_WORDS and len(number) == 1 and number.isalpha()):
            value = ord(number[0]) - 64
        shown = number if number[0].isdigit() or word in SCHEDULE_WORDS else str(value)
        if word in SCHEDULE_WORDS:
            return "part" if word == "part" else "schedule", value, shown
        return ("article" if word == "article" else f"num{number.count('.')}"), value, shown
    if match["num"]:
        number = match["num"]
        return f"num{number.count('.')}", int(number.split(".")[-1]), number
    if match["bullet"]:
        return "bullet", 0, match["bullet"]
    inner = match["paren"] or match["bare"]
    shown = f"({inner})" if match["paren"] else inner
    wrap = "p" if match["paren"] else "b"
    if inner.isdigit():
        return f"{wrap}1", int(inner), shown
    case = "a" if inner.islower() else "A"
    letters = ord(inner[0].lower()) - 96
    if len(inner) == 2 and inner[0] == inner[1]:
        letters += 26
    as_roman = roman(inner)
    is_letter = len(inner) == 1 or (len(inner) == 2 and inner[0] == inner[1])
    if as_roman is not None:
        follows = previous.get(f"{wrap}{case}") == letters - 1 and is_letter
        roman_follows = previous.get(f"{wrap}r{case}") == as_roman - 1
        if not is_letter or roman_follows or (as_roman == 1 and not follows):
            return f"{wrap}r{case}", as_roman, shown
    return f"{wrap}{case}", letters, shown


def split_text(text: str, *, figures: frozenset[int] = frozenset()) -> list[Unit]:  # noqa: PLR0915
    """Split plain text into clause paragraphs."""
    units: list[Unit] = []
    stack: list[tuple[str, int, Unit]] = []
    last_num = 0
    table_rows = {text.rfind("\n", 0, start) + 1 for start in figures}
    for start, end in _paragraphs(text, table_rows):
        # A loss such as "(50)" in the first column can look like a clause label.
        match = None if start in figures else _LABEL.match(text, start)
        if match and match["bullet"]:
            # "- 3.3.1. Fees": the number counts, not the bullet in front of it.
            inner = re.compile(r"\s+").match(text, match.end())
            numbered = _LABEL.match(text, inner.end()) if inner else None
            if numbered and not numbered["bullet"]:
                match = numbered
        unit = Unit(len(units), start, end, start)
        style = ""
        if match:
            previous = {s: v for s, v, _ in stack}
            style, value, shown = _style(match, previous)
            tail = text[match.end() : end].lstrip()
            plain_number = style == "num0" and not match["word"] and not match["nsuffix"]
            wrong_number = plain_number and not (tail[:1].isupper() and value <= last_num + 3)
            running_text = match["word"] and tail[:1].islower()
            if wrong_number or running_text:
                match = None
        if match:
            unit.body = min(end, match.end() + len(text[match.end() : end]) - len(tail))
            unit.label = shown
            if style.startswith("num"):
                depth = int(style[3:])
                last_num = value if depth == 0 else last_num
                while stack and not (
                    stack[-1][0] in {"schedule", "part"}
                    or (stack[-1][0] == "article" and depth >= 0)
                    or (stack[-1][0].startswith("num") and int(stack[-1][0][3:]) < depth)
                ):
                    stack.pop()
            elif style in {"schedule", "article"}:
                stack.clear()
                last_num = 0 if style == "schedule" else last_num
            elif style == "part":
                while stack and stack[-1][0] != "schedule":
                    stack.pop()
            elif any(s == style for s, _, _ in stack):
                while stack[-1][0] != style:
                    stack.pop()
                stack.pop()
            unit.parent = stack[-1][2] if stack else None
            if unit.parent is None and re.fullmatch(r"num[1-9]", style):
                # A side heading interrupted the numbering. Pick it up again.
                prefix = shown.rsplit(".", 1)[0]
                unit.parent = next((u for u in reversed(units) if u.full == prefix), None)
            unit.full = _full_label(style, shown, stack)
            unit.family = "schedule" if stack and stack[0][0] == "schedule" else ""
            if style == "schedule":
                unit.family = "schedule"
            if style != "bullet":
                stack.append((style, value, unit))
        else:
            unit.parent = stack[-1][2] if stack else None
            unit.family = unit.parent.family if unit.parent else ""
        unit.heading, unit.title_only = _heading(text, unit.body, end, match is not None)
        if style == "num0" and not unit.heading and _is_short_line(text[unit.body : end]):
            unit.heading, unit.title_only = (unit.body, end), True
        if table_rows and text.rfind("\n", 0, start) + 1 in table_rows:
            unit.heading, unit.title_only = None, False  # a short price row can look like a title
        if unit.title_only and not match:
            # An unnumbered heading starts a section of its own.
            stack = [entry for entry in stack[:1] if entry[0] == "schedule"]
            unit.parent = stack[-1][2] if stack else None
            stack.append(("title", 0, unit))
        defined = _DEFINED_HEAD.match(text, unit.body)
        if not defined and not match and _in_list_of_terms(text, units):
            defined = _DEFINED_LINE.match(text, unit.body, end)
        if defined:
            unit.defines = defined["quoted"] or defined["plain"]
            unit.heading = None
            unit.title_only = False
        above = units[-1] if units else None
        if above and _carries_on(above, unit, match is not None):
            # "3. Grant." on its own line and the clause below it are one clause.
            above.end, above.title_only = end, False
            continue
        if unit.parent:
            unit.parent.children.append(unit)
        units.append(unit)
    return units


def _carries_on(above: Unit, unit: Unit, labelled: bool) -> bool:
    return (
        above.title_only
        and above.label is not None
        and above.family == ""
        and unit.parent is above
        and not labelled
        and not unit.title_only
        and unit.defines is None
    )


def _full_label(style: str, shown: str, stack: list[tuple[str, int, Unit]]) -> str | None:
    if style == "bullet":
        return None
    if style.startswith("num") or style in {"article", "schedule", "part"}:
        return shown
    for parent_style, _, parent in reversed(stack):
        if parent_style == "title" or parent.full is None:
            break
        if parent_style in {"schedule", "part", "article"}:
            break
        return parent.full + (shown if shown.startswith("(") else f"({shown})")
    return shown


def from_blocks(document: Document) -> list[Unit]:  # noqa: PLR0915
    """Use the clauses, headings and paragraphs that a reader found."""
    text = document.text
    usable = [b for b in document.blocks if b.end > b.start and not b.kind.startswith("page")]
    usable.sort(key=lambda b: (b.start, -b.end))
    units: list[Unit] = []
    by_id: dict[str, Unit] = {}
    empty: list[Block] = []
    for position, block in enumerate(usable):
        # A block's own text stops where its first child starts.
        end = block.end
        if position + 1 < len(usable) and usable[position + 1].start < end:
            end = usable[position + 1].start
        start = block.start
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        parent_id = block.parent
        parent = None
        while parent_id is not None and parent is None:
            parent = by_id.get(parent_id)
            parent_id = document.block(parent_id).parent
        if start == end:
            # The words are all in the blocks below. The first of them stands for this one.
            empty.append(block)
            continue
        unit = Unit(len(units), start, end, start, parent=parent)
        label = block.label
        for above in empty:
            if above.start <= start and end <= above.end:
                by_id[above.id] = unit
                if above.label and label is None:
                    unit.label = above.label.text
                    unit.full = (above.label.full or above.label.text).rstrip(".")
        empty.clear()
        if label and text.startswith(label.text, start):
            unit.body = start + len(label.text)
            while unit.body < end and text[unit.body] in " \t\n.":
                unit.body += 1
        if label:
            unit.label = label.text
            unit.full = (label.full or label.text).rstrip(".")
        unit.heading, unit.title_only = _heading(text, unit.body, end, label is not None)
        if block.kind.startswith("heading"):
            unit.heading, unit.title_only = (unit.body, end), True
        defined = _DEFINED_HEAD.match(text, unit.body)
        if defined:
            unit.defines = defined["quoted"] or defined["plain"]
        word = re.match(r"\s*(\w+)", text[start:end])
        top = parent
        while top and top.parent:
            top = top.parent
        if (word and word[1].lower() in SCHEDULE_WORDS and label) or (top and top.family):
            unit.family = "schedule"
        if parent:
            parent.children.append(unit)
        by_id[block.id] = unit
        units.append(unit)
    return units


def split(document: Document, *, figures: frozenset[int] = frozenset()) -> list[Unit]:
    """Return the clause paragraphs of a document, in order."""
    if any(b.kind.startswith(("clause", "paragraph")) for b in document.blocks):
        return from_blocks(document)
    return split_text(document.text, figures=figures)
