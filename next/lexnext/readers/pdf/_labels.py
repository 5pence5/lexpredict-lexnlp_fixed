"""Works out clause numbers: which lines start with one, and what sits under what.

A label such as ``(i)`` can be a roman one or the letter after ``(h)``, and a
line that starts with ``2.1`` can be clause 2.1 or the rest of "as set out in
clause 2.1". No line can be decided alone. So every possible reading of every
line is scored against the numbering so far, and the cheapest reading of the
whole document wins. The search keeps the best few dozen readings at each step.

This module knows nothing about PDF. It takes lines and hints about their looks.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

_BEAM: Final = 48
_ROMAN: Final = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_NUMBER_WORDS: Final = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty"
)
_WORDS: Final = {word: value for value, word in enumerate(_NUMBER_WORDS.split(), 1)}
_ATTACHMENTS: Final = "schedule|exhibit|annexure|annex|appendix|attachment"
_NUMBER: Final = (
    r"(?:[A-Z]\.?\d{1,2}(?:\.\d{1,2}){0,4}|"
    r"\d{1,3}(?:\s?\.\s?\d{1,3}){0,5}|[ivxlcIVXLC]{1,7}|[A-Za-z]|[A-Za-z]+)"
)
_NAMED: Final = re.compile(
    rf"(?P<word>article|section|clause|part|chapter|paragraph|{_ATTACHMENTS})\s+"
    rf"(?P<number>{_NUMBER}(?:\s?[-.]\s?\d{{1,2}})?)(?P<close>\s*[.:)]|\s*(?=[-\u2013\u2014])|(?=\s|$))",
    re.IGNORECASE,
)
_BARE_ATTACHMENT: Final = re.compile(
    rf"(?P<word>{_ATTACHMENTS})(?=\s*[-:\u2013\u2014]|\s*$)", re.IGNORECASE
)
_SIGN: Final = re.compile(r"\u00a7\s*(?P<number>\d{1,3}(?:\.\d{1,3}){0,4})(?P<close>\.?)(?=\s|$)")
_DECIMAL: Final = re.compile(
    r"(?P<number>\d{1,3}(?:\s?\.\s?\d{1,3}){1,5})(?P<close>[.:)\u00b7]?)(?=\s|$|[A-Za-z(\"\u201c\u2018])"
)
_LETTER_DECIMAL: Final = re.compile(
    r"(?P<letter>[A-Z])\.?(?P<number>\d{1,2}(?:\.\d{1,3}){0,4})(?P<close>[.:]?)(?=\s|$)"
)
_ROMAN_DASH: Final = re.compile(r"(?P<number>[IVXL]{1,7})\s+[-\u2013\u2014]+(?=\s+[A-Z]{2})")
_MIXED: Final = re.compile(
    r"(?P<number>\d{1,3}(?:\.\d{1,3}){0,4})(?P<tail>(?:\([A-Za-z0-9]{1,5}\))+)(?=\s|$|[A-Z])"
)
_ROMAN_LETTER: Final = re.compile(r"(?P<first>[IVX]{1,4}|l|\d{1,2})\.(?P<second>[a-z])[.)]?(?=\s)")
_NUMBER_LETTER: Final = re.compile(
    r"(?P<first>\d{1,2})\.(?P<second>[A-Z]|([A-Z])\3)(?P<more>(?:\.\d{1,2})*)[.)]?(?=\s|$)"
)
_WHOLE: Final = re.compile(r"(?P<number>\d{1,3})(?P<close>[.:)]|(?=\s|$))(?!\d)")
_BRACKET: Final = re.compile(
    r"\(\s?(?P<number>\d{1,2}[a-zA-Z]?|[A-Za-z]{1,2}|[ivxlcIVXLC]{1,7})\s?\)(?P<close>\.?)"
)
_LETTER: Final = re.compile(
    r"(?P<number>[A-Za-z]{1,2}|[ivxlcIVXLC]{1,7})(?P<close>\)\.|[.)])(?=\s|$|[A-Z])"
)
_CONTINUES: Final = re.compile(
    r"[,;)\]]|(?:above|below|of|and|or|to|shall|hereof|herein|hereto|thereof|will|is|are|"
    r"in|for|per|percent|days?|months?|years?|by|with|which|has|have|may|must|does|"
    r"sets?|applies|apply|hereunder|inclusive)\b"
)
_LETTERED: Final = 1000
"""Added to the first number of ``B.1``, to keep it apart from ``2.1``."""
_DATE: Final = re.compile(
    r"(?:st|nd|rd|th)?\s*(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)(?:,?\s+\d{4}\b|\s*$)"
)
_ADDRESS: Final = re.compile(
    r"(?:[A-Z][\w'\u2019]+\s+){1,3}"
    r"(?:Street|Road|Avenue|Lane|Square|Place|Row|House|Drive|Court|Gardens|Terrace|Close|Crescent|Way|Boulevard)\b(?!.*[.;:]$)"
)
_POSTCODE: Final = re.compile(r"[A-Z]{1,2}\d[A-Z\d]? \d[A-Z]{2}\b")
_OPENING: Final = re.compile(
    r"\W*(?:this (?:[a-z]+ )?(?:deed|agreement|contract|lease)\b.{0,60}|(?:is )?(?:made )?between|"
    r"(?:the )?parties|dated?\b.{0,30}|background|(?:the )?recitals|whereas|"
    r"(?:it is |now it is )?(?:hereby )?agreed\b.{0,30}|agreed terms|operative provisions)\W*",
    re.IGNORECASE,
)
"""A line that opens the contract, or its next part, so that the numbers start again."""
_IN_A_ROW: Final = re.compile(
    r"\(1\)(?:\s+[^\s(]+){1,6}\s+(?<!paragraph )(?<!clause )(?<!section )\(2\)", re.IGNORECASE
)
"""``(1) the Authority (2) the Contractor`` in one line is not a list of clauses."""
_CAPS_ROMAN: Final = re.compile(r"[IVXLC]+$")


@dataclass(frozen=True, slots=True)
class Reading:
    """One way to read the start of a line as a label."""

    style: str
    """What labels of the same series look like, such as ``(a)`` or ``1.1``."""
    value: tuple[int, ...]
    text: str
    """As printed, without a closing full stop."""
    end: int
    """Where the label ends in the line, closing marks included."""
    shown: str
    """The part to use in a full label, such as ``(a)`` or ``2.1``."""
    cost: float = 0.0
    repaired: bool = False
    """Whether the label only makes sense if a letter was misread."""


@dataclass(slots=True)
class Hint:
    """How a line looks. The defaults suit plain text, where little is known."""

    text: str
    starts: float = 0.5
    """How likely it is that a paragraph starts here, from 0 to 1."""
    x: float = 0.0
    """Distance from the left edge of the column, in font heights."""
    heading: bool = False
    """Whether the line looks like a heading."""
    scanned: bool = False
    """Whether letters may have been misread, such as ``1`` for ``I``."""
    introduced: bool = False
    """Whether the line before ends with a colon, so that a list is likely to start inside it."""
    fenced: bool = False
    """Whether the line cannot carry a label, as on a contents page."""
    alternative: Reading | None = None
    """A second OCR reading supported by the numbering around this line."""


@dataclass(slots=True)
class Found:
    """A label that was accepted."""

    line: int
    offset: int
    """Where the label starts in the line. Not 0 for the second label of a line."""
    reading: Reading
    parent: int | None
    """Position of the enclosing label in the list of results."""
    full: str
    certainty: float
    children: list[int] = field(default_factory=list)


def roman(text: str) -> int | None:
    """Read a roman number below 90, or return ``None`` if it is not a proper one."""
    total = 0
    low = text.casefold()
    if not low or any(c not in _ROMAN for c in low):
        return None
    for here, after in zip(low, [*low[1:], ""], strict=True):
        value = _ROMAN[here]
        total += -value if after and _ROMAN[after] > value else value
    return total if low == _to_roman(total) else None


def _to_roman(value: int) -> str:
    out = ""
    for amount, letters in (
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ):  # fmt: skip
        while value >= amount:
            out += letters
            value -= amount
    return out


def _letter(text: str) -> int | None:
    low = text.casefold()
    if len(low) == 1 and low.isalpha():
        return ord(low) - 96
    if len(low) == 2 and low[0] == low[1]:  # (aa) follows (z)
        return 26 + ord(low[0]) - 96
    return None


def _digits(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text))


def readings(text: str, *, heading: bool = False) -> list[Reading]:  # noqa: PLR0915
    """Return every way to read the start of a line as a label."""
    found: list[Reading] = []
    if m := _NAMED.match(text):
        found += _named(m, text, heading=heading)
    elif m := _BARE_ATTACHMENT.match(text):
        word = m["word"]
        if word[0].isupper():
            found.append(Reading("attachment", (), word, m.end(), word.capitalize(), 0.4))
    if m := _SIGN.match(text):
        number = re.sub(r"\s", "", m["number"])
        value = _digits(number)
        style = "1" if len(value) == 1 else "1.1"
        found.append(
            Reading(
                "section" if len(value) == 1 else style,
                value,
                text[: m.end("number")],
                m.end(),
                number,
            )
        )
    if m := _ROMAN_LETTER.match(text):  # "I.a", where a scan may show "l.a"
        first = "I" if m["first"] == "l" else m["first"]
        above = int(first) if first.isdigit() else roman(first)
        if above:
            shown = f"{first}.{m['second']}"
            found.append(
                Reading("1.1", (above, _letter(m["second"]) or 0), shown, m.end(), shown, 0.3)
            )
    if m := _NUMBER_LETTER.match(text):  # "2.A", "2.A.1", and "2.AA" after "2.Z"
        shown = text[: m.end("more")]
        value = (int(m["first"]), _letter(m["second"]) or 0, *_digits(m["more"]))
        cost = 0.3 + _continues(text[m.end() :].lstrip())
        found.append(Reading("1.1", value, shown, m.end(), shown, cost))
    if (m := _LETTER_DECIMAL.match(text)) and not _POSTCODE.match(
        text
    ):  # "B.1.2" or "C1.4", below "Part C" if there is one
        shown = text[: m.end("number")]
        value = (_LETTERED + ord(m["letter"]) - 64, *_digits(m["number"]))
        cost = (0.2 if len(value) > 2 or m["close"] else 0.8) + _continues(text[m.end() :].lstrip())
        found.append(Reading("1.1", value, shown, m.end(), shown, cost))
    if m := _ROMAN_DASH.match(text):
        found += _lettered(m["number"], m["number"], m.end(), "{}.", 0.2)
    if m := _MIXED.match(text):
        shown = m[0]
        inner = [_value(p) for p in re.findall(r"\(([^)]+)\)", m["tail"])]
        value = (*_digits(m["number"]), *inner)
        cost = 0.6 + _continues(text[m.end() :].lstrip())
        found.append(Reading("1.1", value, shown, m.end(), shown, cost))
    elif m := _DECIMAL.match(text):
        number = re.sub(r"\s", "", m["number"])
        rest = text[m.end() :].lstrip()
        cost = _continues(rest)
        if number.endswith(".0"):  # "2.0 Term" is a way to write "2. Term"
            found.append(
                Reading("1", _digits(number)[:-1], m["number"], m.end(), number, cost + 0.2)
            )
        else:
            end = m.end() - (m["close"] == ":")
            found.append(Reading("1.1", _digits(number), m["number"], end, number, cost))
    elif m := _WHOLE.match(text):
        rest = text[m.end() :].lstrip()
        close = m["close"]
        cost = _continues(rest) + (1.0 if _NUMBER_LETTER.match(text) else 0.0)
        if not close:
            cost += 9.0 if _DATE.match(rest) or _ADDRESS.match(rest) else 0.3 if heading else 0.9
        if close == ")":
            found.append(Reading("1)", _digits(m["number"]), m[0], m.end(), m["number"], cost))
        else:
            found.append(
                Reading("1", _digits(m["number"]), m["number"], m.end(), m["number"], cost)
            )
    if m := _BRACKET.match(text):
        cost = 3.0 if _IN_A_ROW.match(text) else 0.0
        found += _lettered(m["number"], m[0].rstrip("."), m.end(), "({})", cost)
    elif m := _LETTER.match(text):
        close = m["close"]
        number = m["number"]
        initials = re.match(r"[A-Z]\.\s?(?:[A-Z]\.|[A-Z][a-z]+\s+(?:Inc|Ltd|LLC|Corp))", text)
        cost = 0.3 if len(number) == 1 or roman(number) else 1.0
        cost += 2.0 if initials else 0.0
        printed = number + close.rstrip(".")
        pattern = "{}." if close == "." else "{})"
        found += _lettered(number, printed, m.end(), pattern, cost)
    elif m := re.match(r"([B-HJ-Z](?=\s+\[?[A-Z][a-z])|A(?=\s+\[?(?:The|This|It|By)\s))", text):
        # The full stop was forgotten.
        found += _lettered(m[1], m[1], m.end(), "{}.", 2.4)
    if (m := re.match(r"([IVX]{1,6})(?=\s+\S|$)", text)) and heading and roman(m[1]):
        found += _lettered(m[1], m[1], m.end(), "{}.", 1.0)
    return found


_MISREAD: Final = (
    ("1", "I"),
    ("1", "l"),
    ("l", "1"),
    ("I", "1"),
    ("l", "i"),
    ("0", "o"),
    ("5", "s"),
    ("i", "l"),
)


_MISREAD_DECIMAL: Final = re.compile(r"[\dlIOoS]{1,3}(?:\.[\dlIOoS]{1,3})+(?=[.:)\s])")
_GLUED_PART: Final = re.compile(r"(?P<word>PART|ARTICLE|SECTION)(?P<number>[IVXl]{1,5}|\d{1,2}|S)")
_DIGIT_FOR: Final = str.maketrans("lIOoS", "11005")


def scanned_readings(text: str, *, heading: bool = False) -> list[Reading]:
    """Return the readings of a line from a scan, where letters may be wrong."""
    found = readings(text, heading=heading)
    if (m := _MISREAD_DECIMAL.match(text)) and re.search(r"\d", m[0]) and not m[0].isdigit():
        fixed = m[0].translate(_DIGIT_FOR) + text[m.end() :]
        found += [
            replace(r, text=text[: len(r.text)], cost=r.cost + 0.35, repaired=True)
            for r in readings(fixed, heading=heading)
            if fixed != text and r.style == "1.1" and r.end >= m.end()
        ]
    if m := _GLUED_PART.fullmatch(text):
        number = m["number"].replace("S", "3").replace("l", "I")
        fixed = f"{m['word']} {number}"
        found += [
            replace(r, text=text, end=len(text), cost=r.cost + 0.4, repaired=True)
            for r in readings(fixed, heading=True)
        ]
    m = re.match(r"\(?([A-Za-z0-9]{1,4})[).]", text)
    if m is None:
        return found
    # "1)" is more likely to be a new list than a misread "I)".
    doubt = 0.8 if any(r.value == (1,) for r in found) else 0.35
    known = {(r.style, r.value) for r in found}
    for wrong, right in _MISREAD:
        if wrong in m[1]:
            fixed = text[: m.start(1)] + m[1].replace(wrong, right) + text[m.end(1) :]
            for r in readings(fixed, heading=heading):
                if (r.style, r.value) not in known and r.end == m.end():
                    known.add((r.style, r.value))
                    found.append(
                        replace(r, text=text[: len(r.text)], cost=r.cost + doubt, repaired=True)
                    )
    return found


def _continues(rest: str) -> float:
    if rest.startswith("%"):
        return 9.0
    if _CONTINUES.match(rest):
        return 2.0
    return 0.0


def _value(text: str) -> int:
    if text.isdigit():
        return int(text)
    return roman(text) or _letter(text) or 0


def _named(m: re.Match[str], text: str, *, heading: bool) -> Iterator[Reading]:
    word, number = m["word"], re.sub(r"\s", "", m["number"])
    kind = word.casefold()
    if not word[0].isupper():
        return
    rest = text[m.end() :].lstrip()
    cost = _continues(rest) if not m["close"] else 0.0
    if rest and not heading and not m["close"] and rest[:1].islower():
        cost += 2.0
    printed = text[: m.end("number")]
    spelled = _WORDS.get(number.casefold())
    if re.fullmatch(_ATTACHMENTS, kind):
        if kind == "exhibit" and re.fullmatch(r"\d+\.\d+", number):
            return  # a stamp from the public filing of the contract
        joined = re.fullmatch(r"([A-Za-z]|\d+|[IVXLC]+)[-.](\d+)", number)
        value: tuple[int, ...]
        if spelled:
            value = (spelled,)
        elif joined:
            value = (_value(joined[1]), int(joined[2]))
        elif number.isdigit() or len(number) == 1 or roman(number):
            value = (int(number),) if number.isdigit() else (_letter(number) or roman(number) or 0,)
        else:
            return
        if not heading:
            cost += 1.5 if rest else 2.0 * m["close"].strip().startswith(".")
        yield Reading("attachment", value, printed, m.end(), f"{kind.capitalize()} {number}", cost)
        return
    if kind in {"article", "part", "chapter"}:
        options = {spelled or (int(number) if number.isdigit() else 0), roman(number) or 0}
        if kind == "part":
            options.add(_letter(number) or 0)
        for option in sorted(options - {0}):
            style = (
                kind
                if kind != "part" or not number.isalpha()
                else "part " + ("I" if roman(number) == option else "A")
            )
            yield Reading(style, (option,), printed, m.end(), printed, cost)
        return
    if number[0].isdigit():
        if rest and not heading and not m["close"]:
            cost += 0.4
        value = _digits(number)
        shown = number
        yield Reading("section" if len(value) == 1 else "1.1", value, printed, m.end(), shown, cost)
    elif number.isupper() and roman(number):
        value = (roman(number) or 0,)
        yield Reading("section A", value, printed, m.end(), printed, cost)
    elif spelled:
        yield Reading("section", (spelled,), printed, m.end(), number, cost)
    if kind == "section" and len(number) == 1 and number in string.ascii_uppercase:
        value = (ord(number) - 64,)
        yield Reading("section A", value, printed, m.end(), printed, cost + 0.1)


def _lettered(number: str, printed: str, end: int, pattern: str, cost: float) -> Iterator[Reading]:
    shown = f"({number})" if ")" in pattern else number
    if number.isdigit():
        yield Reading(pattern.format("1"), (int(number),), printed, end, shown, cost)
        return
    if number[0].isdigit():
        value = (int(number[:-1]), _letter(number[-1]) or 0)
        yield Reading(pattern.format("1a"), value, printed, end, shown, cost)
        return
    if not (number.isupper() or number.islower()):
        return
    upper = number.isupper()
    value1 = _letter(number)
    if value1:
        extra = 0.5 if len(number) == 2 else 0.0
        yield Reading(
            pattern.format("A" if upper else "a"), (value1,), printed, end, shown, cost + extra
        )
    value2 = roman(number)
    if value2:
        yield Reading(
            pattern.format("I" if upper else "i"), (value2,), printed, end, shown, cost + 0.05
        )


# The search


@dataclass(frozen=True, slots=True)
class _Open:
    """A label that later lines can continue or go inside."""

    style: str
    value: tuple[int, ...]
    x: float
    node: int


@dataclass(frozen=True, slots=True)
class _Step:
    line: int
    offset: int
    reading: Reading
    parent: int | None
    cost: float
    before: _Step | None
    count: int


type _Stack = tuple[_Open, ...]
_TOP: Final = frozenset(
    {"1", "section", "section A", "article", "I.", "A.", "part I", "part A", "part", "chapter"}
)
_LISTS: Final = frozenset({"(1)", "(A)", "(a)", "(i)", "(I)", "1)", "a)", "a.", "A.", "(1a)"})


def decode(lines: Sequence[Hint]) -> list[Found]:
    """Return the labels of a document, in order, with their parents."""
    beam: dict[_Stack, tuple[float, _Step | None]] = {(): (0.0, None)}
    margins: dict[int, float] = {}
    for number, line in enumerate(lines):
        if line.fenced or not line.text:
            continue
        options = [
            r
            for r in (scanned_readings if line.scanned else readings)(
                line.text, heading=line.heading
            )
            if r.cost < 6 and any(r.value or (1,))
        ]
        if line.alternative is not None:
            options.append(line.alternative)
        if not options:
            if line.starts > 0.4 and _OPENING.fullmatch(line.text):
                beam = _after_opening(beam)
            elif line.heading and line.starts > 0.4:
                beam = _after_heading(beam)
            elif line.starts >= 0.6:
                beam = _after_text(beam, line.x)
            continue
        after: dict[_Stack, tuple[float, _Step | None]] = {}
        refuse = 0.8 + 4.5 * line.starts
        best_yes, best_no = 99.0, 99.0
        for stack, (cost, last) in beam.items():
            _offer(after, stack, cost + refuse, last)
            best_no = min(best_no, cost + refuse)
            for reading in options:
                accept = cost + reading.cost + 2.6 * (1 - line.starts)
                for new, step in _moves(stack, last, number, 0, reading, line, accept):
                    _offer(after, new, step.cost, step)
                    best_yes = min(best_yes, step.cost)
                    _second(after, new, step, number, line)
        margins[number] = best_no - best_yes
        beam = dict(sorted(after.items(), key=lambda kv: kv[1][0])[:_BEAM])
    _, last = min(beam.values(), key=lambda v: v[0])
    return _collect(last, margins)


def _offer(
    beam: dict[_Stack, tuple[float, _Step | None]], stack: _Stack, cost: float, step: _Step | None
) -> None:
    known = beam.get(stack)
    if known is None or cost < known[0]:
        beam[stack] = (cost, step)


def _after_heading(
    beam: dict[_Stack, tuple[float, _Step | None]],
) -> dict[_Stack, tuple[float, _Step | None]]:
    """End lists of parties and recitals at an unnumbered heading."""
    out: dict[_Stack, tuple[float, _Step | None]] = {}
    for stack, (cost, step) in beam.items():
        ended = () if all(e.style in _LISTS for e in stack) else stack
        _offer(out, ended, cost, step)
        if ended != stack:
            _offer(out, stack, cost + 0.1, step)
    return out


def _after_opening(
    beam: dict[_Stack, tuple[float, _Step | None]],
) -> dict[_Stack, tuple[float, _Step | None]]:
    """Start again after notes on the cover, or after the parties and the recitals."""
    out: dict[_Stack, tuple[float, _Step | None]] = {}
    for stack, (cost, step) in beam.items():
        kept = tuple(e for e in stack if e.style == "attachment")
        _offer(out, kept, cost, step)
        if kept != stack:
            _offer(out, stack, cost + 0.5, step)
    return out


def _after_text(
    beam: dict[_Stack, tuple[float, _Step | None]], x: float
) -> dict[_Stack, tuple[float, _Step | None]]:
    """End a list, as a rule, at a paragraph further out than its items."""
    out: dict[_Stack, tuple[float, _Step | None]] = {}
    for stack, (cost, step) in beam.items():
        if len(stack) > 1 and stack[-1].style in _LISTS and x < stack[-1].x - 1.0:
            _offer(out, stack[:-1], cost, step)
            _offer(out, stack, cost + 0.35, step)
        else:
            _offer(out, stack, cost, step)
    return out


def _second(
    beam: dict[_Stack, tuple[float, _Step | None]],
    stack: _Stack,
    step: _Step,
    number: int,
    line: Hint,
) -> None:
    """Look for a second label straight after the first, as in ``3.4 (i) the``."""
    if step.reading.style == "attachment":
        return
    rest = line.text[step.reading.end :]
    skip = len(rest) - len(rest.lstrip())
    for reading in readings(rest.lstrip()):
        if reading.style not in _LISTS or reading.value not in {(1,), (1, 1)}:
            continue
        offset = step.reading.end + skip
        for new, more in _moves(stack, step, number, offset, reading, line, step.cost - 0.4):
            if more.parent is not None:
                _offer(beam, new, more.cost, more)


def _moves(  # noqa: PLR0915
    stack: _Stack,
    last: _Step | None,
    number: int,
    offset: int,
    reading: Reading,
    line: Hint,
    cost: float,
) -> Iterator[tuple[_Stack, _Step]]:
    count = last.count if last else 0

    def go(kept: _Stack, extra: float) -> tuple[_Stack, _Step]:
        parent = kept[-1].node if kept else None
        step = _Step(number, offset, reading, parent, cost + extra, last, count + 1)
        return (*kept, _Open(reading.style, reading.value, line.x, count)), step

    style, value = reading.style, reading.value
    if style == "attachment":
        siblings = [e for e in stack if e.style == style]
        smooth = not value or (value == _next(siblings[0].value) if siblings else value[-1] == 1)
        yield go((), 0.0 if smooth else 0.8)
        return
    if style == "1.1":
        yield from _decimal_moves(stack, value, go)
        return
    # The next one in a list that is still open
    for depth in range(len(stack) - 1, -1, -1):
        entry = stack[depth]
        if entry.style == style and len(entry.value) == len(value):
            step_up = _distance(entry.value, value)
            if step_up <= 0:
                continue
            extra = 0.0 if step_up == 1 else min(4.0, 1.5 + 0.5 * step_up)
            extra += 0.3 if abs(entry.x - line.x) > 1.5 else 0.0
            yield go(stack[:depth], extra)
        elif {entry.style, style} == {"(1)", "(1a)"} and value[0] == entry.value[0] + 1:
            yield go(stack[:depth], 0.3)  # (3b) is followed by (4), or (2) by (3a)
        elif entry.style == "attachment":
            break
    # A new list, inside whatever is open
    first = value[-1] == 1 or value == (1,)
    start = 0.4 if first else (3.0 if stack or last else 0.9)
    # The same signs can be used inside each other, if the inner list is set in: 9, then 1 to 4.
    holders = [
        d
        for d in range(len(stack), 0, -1)
        if stack[d - 1].style != style
        or (value == (1,) and stack[d - 1].value != (1,) and line.x > stack[d - 1].x + 1.5)
    ]
    for rank, depth in enumerate(holders):
        holder = stack[depth - 1]
        extra = start + 0.6 * rank
        if style in {"article", "chapter"} or style.startswith("part"):
            pair = {style[:4], holder.style[:4]}
            if holder.style != "attachment" and pair != {"arti", "part"}:
                continue
        elif (
            style in {"section", "section A"}
            and holder.style not in {"attachment", "article", "chapter"}
            and not holder.style.startswith("part")
        ):
            continue
        centred = holder.style in {"article", "attachment", "chapter"} or holder.style[:4] == "part"
        if line.x < holder.x - 1.0 and not centred:
            extra += 1.0
        elif style in _LISTS and holder.style in _LISTS and line.x < holder.x + 0.8:
            extra += 0.3
        if style == "1" and all(e.style in _LISTS for e in stack[:depth]):
            extra += 1.2  # clause 1 follows the parties and recitals, and is not inside them
        if style == "1" and holder.style in {"1.1", "1"}:
            # Possible, but rare in contracts unless the numbers are set in.
            extra += 0.3 if line.introduced and line.x > holder.x + 1.5 else 1.5
        yield go(stack[:depth], extra)
    # 5 after 4.2.3, when clause 4 itself was not seen
    decimal = next((e for e in stack if e.style == "1.1"), None)
    if style in _TOP and decimal and value == (decimal.value[0] + 1,):
        kept = tuple(e for e in stack if e.style == "attachment")
        if not any(e.style == style for e in stack):
            yield go(kept, 0.1)
    # A new list at the top
    floor = 1 if stack and stack[0].style == "attachment" else 0
    lists_only = all(e.style in _LISTS for e in stack[floor:])
    if len(stack) == floor:
        if floor == 0:
            yield go((), start - 0.05)
    elif style in _TOP and lists_only:
        yield go(stack[:floor], start - 0.1)
    elif lists_only and line.x < stack[floor].x + 1.0:
        yield go(stack[:floor], start + (1.0 if line.introduced else 0.0))
    else:
        yield go(stack[:floor], start + (2.2 if style in _TOP else 3.0))


def _decimal_moves(
    stack: _Stack, value: tuple[int, ...], go: Callable[[_Stack, float], tuple[_Stack, _Step]]
) -> Iterator[tuple[_Stack, _Step]]:
    holder = sibling = None
    for depth, entry in enumerate(stack):
        whole = entry.style in {
            "1",
            "section",
            "article",
            "1.1",
            "I.",
            "1)",
            "chapter",
        } or entry.style.startswith("part")
        if whole and entry.value == value[:-1]:
            holder = depth
        lettered = len(value) == 2 and value[0] > _LETTERED
        above = entry.style in {"section A", "part A", "A."}
        if lettered and above and entry.value == (value[0] - _LETTERED,):
            holder = depth
        if (
            entry.style == "1.1"
            and len(entry.value) == len(value)
            and entry.value[:-1] == value[:-1]
        ):
            sibling = depth
    floor = 0
    for depth, entry in enumerate(stack):
        if entry.style in {"attachment", "article", "section A"} or entry.style.startswith("part"):
            floor = depth + 1
    if sibling is not None:
        jump = value[-1] - stack[sibling].value[-1]
        extra = 0.0 if jump == 1 else (1.2 + 0.4 * jump if jump > 0 else 6.0)
        if jump <= 0 and (jump == 0 or value[-1] == 1):
            extra = 3.5  # a second version of a clause, to choose from
        yield go(stack[:sibling], min(extra, 6.0))
    elif holder is not None:
        extra = 0.0 if value[-1] == 1 else min(4.0, 0.8 + 0.4 * value[-1])
        yield go(stack[: holder + 1], extra)
    else:
        previous = next((e for e in reversed(stack) if e.style == "1.1"), None)
        if previous is None:
            extra = 0.6 if len(stack) <= floor else 2.0
        elif value[-1] == 1 and value[0] in {previous.value[0] + 1, _LETTERED + 1}:
            extra = 0.5
        elif value > previous.value:
            extra = 1.6 if value[0] <= previous.value[0] + 1 else 3.5
        else:
            extra = 6.0
        # Keep the ancestors that still fit, such as 2 for 2.3.1 when 2.3 is missing.
        keep = floor
        for depth, entry in enumerate(stack):
            if (
                entry.value
                and entry.style in {"1", "1.1", "section"}
                and value[: len(entry.value)] == entry.value
            ):
                keep = depth + 1
        yield go(stack[:keep], extra)


def _next(value: tuple[int, ...]) -> tuple[int, ...]:
    return (*value[:-1], value[-1] + 1) if value else (1,)


def _distance(old: tuple[int, ...], new: tuple[int, ...]) -> int:
    if old[:-1] == new[:-1]:
        return new[-1] - old[-1]
    if new[0] == old[0] + 1 and new[-1] == 1:  # (3b) is followed by (4a)
        return 1
    return 5 if new > old else 0


def _collect(last: _Step | None, margins: dict[int, float]) -> list[Found]:
    steps: list[_Step] = []
    while last:
        steps.append(last)
        last = last.before
    steps.reverse()
    found: list[Found] = []
    # When 1.1 is inside 1, then 1 is the full number, even below "IV."
    whole = {step.parent for step in steps if step.reading.style == "1.1"}
    # A section with many clauses is a division, as a part is. With few, it is a clause itself.
    sections = [i for i, step in enumerate(steps) if step.reading.style == "section"]
    inside = Counter(step.parent for step in steps if step.reading.style == "1")
    divided = any(inside[i] >= max(2, len(sections)) for i in sections)
    for index, step in enumerate(steps):
        parent = step.parent
        margin = max(0.0, margins.get(step.line, 0.0))
        found.append(
            Found(
                step.line,
                step.offset,
                step.reading,
                parent,
                _full(
                    step.reading,
                    found[parent] if parent is not None else None,
                    whole=step.reading.style == "1"
                    and (index in whole or (divided and parent in sections)),
                ),
                round(min(0.99, 0.55 + 0.1 * margin), 2),
            )
        )
        if parent is not None:
            found[parent].children.append(index)
    return found


def _full(reading: Reading, parent: Found | None, *, whole: bool = False) -> str:
    shown = reading.shown
    if (
        whole
        or parent is None
        or reading.style
        in {
            "1.1",
            "section",
            "section A",
            "attachment",
            "article",
            "chapter",
        }
    ):
        return shown
    if parent.reading.style in {
        "attachment",
        "section A",
        "article",
        "chapter",
    } or parent.reading.style.startswith("part"):
        return shown
    if shown.startswith("("):
        return parent.full + shown
    return f"{parent.full}.{shown}"
