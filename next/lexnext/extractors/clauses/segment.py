"""Splits plain text into clauses when no reader has found the structure already.

A clause is a numbered provision such as ``12.3 Assignment. ...`` with its
lettered sub-paragraphs, or, where nothing is numbered, a paragraph. Contents
pages are left out, as are headings whose clause is only its sub-clauses.
Everything else in the text belongs to some clause.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Final

_NUMBER: Final = re.compile(
    r"""
    (?: (?P<line> (?:^|(?<=\n)) [ \t]{0,80} [*_\#\[]{0,3} )
      | (?<=[.;:!?)"\u201d*][ ]) | (?<=[ ]{2}) | (?<=\t) )
    (?P<label>
        (?P<word>ARTICLE|Article|SECTION|Section|CLAUSE|Clause|\u00a7)[ ]{0,2}
            (?: [0-9]{1,3}(?:\.[0-9]{1,3}){0,3} | [IVXL]{1,7} ) (?![\w])
      | [0-9]{1,3}(?:\.[0-9]{1,3}){1,3} (?=[ \t\n.):]|[A-Z])
      | [0-9]{1,2}\.[A-Z] (?=[ \t\n.):])
      | [0-9]{1,2} (?=[.)][^0-9]|[ \t]+\S)
      | [IVXL]{1,7} (?=[.)][ \t\n])
    )
    (?P<stop>[.):]{0,2}) [*_]{0,3} [ \t]{0,40} \n?[ \t]{0,40}
    (?= (?P<next>["\u201c'(\[*_]{0,3}\w) )
    """,
    re.VERBOSE,
)
_LETTER: Final = re.compile(
    r"(?:^|(?<=\n))(?P<line>[ \t]{0,80})(?P<label>\([a-z]\))(?P<stop>)[ \t]{0,40}(?=\S)"
)
_BLANK: Final = re.compile(r"\n[ \t]{0,200}\n\s{0,200}")
_PART: Final = re.compile(
    r"(?:^|(?<=\n))[ \t]{0,80}(?:"
    r"(?P<name>(?i:schedule|annex|annexure|appendix|exhibit|attachment)[ ]{1,3}[A-Z0-9][\w.-]{0,8})"
    r"[ \t]*(?:[:.\u2013\u2014-][^\n]{0,80})?(?=\n|$)"
    r"|IN[ ]WITNESS[ ]WHEREOF|(?:SIGNED|Signed|EXECUTED|Executed)[ ](?:by|as|for|BY|AS|FOR)\b)"
)
# The rows of dots are taken whole ("++"). A split at each dot would take minutes on a long row.
_CONTENTS: Final = re.compile(
    r"[^\n]{3,160}?(?:[ \t]*\.{2,}+[ \t.]*+|\t[ \t]*|[ ]{1,60})[0-9]{1,3}[ \t]*"
)
_CONTENTS_RUN: Final = re.compile(
    r"(?:[a-z)][ ]+[0-9]{1,3}[ ]+(?:Section|SECTION|Article|ARTICLE)[ ][0-9IVX]+[^\n]{3,120}?){2}"
)
_NAME: Final = r"[\w'\u2019&/()-]+"
# "Governing Law." may run over a line end. "Governing Law" on its own line may not.
_CLOSED: Final = re.compile(
    r"(?P<caption>[A-Z][\w'\u2019&/-]*"
    rf"(?:(?:[,;]?[ ]{{1,3}}|[,;]?[ ]{{0,3}}\n[ ]{{0,3}}){_NAME}){{0,11}})"
    r"[ ]?(?:[.:][*_]{0,3}(?=\s|$)|[*_]{2,3}|[\u2013\u2014-]{1,2}[ ])[ \t]*"
)
_LINE: Final = re.compile(
    rf"(?P<caption>[A-Z][\w'\u2019&/-]*(?:[,;]?[ ]{{1,3}}{_NAME}){{0,11}})"
    r"[ \t]*(?:$|\n(?P<gap>\s*)(?P<next>\S*))"
)
# fmt: off
_SMALL: Final = frozenset(
    {
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "no", "not", "of",
        "on", "or", "other", "per", "the", "to", "under", "upon", "with", "without",
    }
)
_NOT_ALONE: Final = _SMALL | {
        "all", "any", "both", "each", "either", "if", "it", "neither", "nor", "such", "that",
        "there", "these", "they", "this", "those", "we", "when", "where", "which", "you",
}
# fmt: on
_ENDS: Final = frozenset('.;:!?)]"\u201d*')
_JOINERS: Final = re.compile(r"[.;:!?)\]\"\u201d*,][ ]?(?:and|or|and/or)?$|^[ \t]*$")
_LONG: Final = 4000
_ROMAN: Final = {"I": 1, "V": 5, "X": 10, "L": 50}


@dataclass(frozen=True, slots=True)
class Clause:
    """One clause: where it is, and where its own words start."""

    start: int
    end: int
    body: int
    """Where the text after the number and caption starts."""
    label: str | None = None
    caption: str | None = None
    """Its own heading, or else that of the clause it belongs to."""


@dataclass(frozen=True, slots=True)
class _Mark:
    start: int
    words: int
    label: str
    number: tuple[int, ...]
    line: bool


def plain(text: str) -> str:
    """Return the text with simple spaces and line ends, and every position unchanged."""
    if "\r" in text:
        text = text.replace("\r\n", " \n").replace("\r", "\n")
    return text.translate(
        {0xA0: " ", 0x2007: " ", 0x202F: " ", 0x0B: "\n", 0x0C: "\n", 0x2028: "\n"}
    )


def _reads_as_caption(caption: str) -> bool:
    words = re.findall(r"[^\W\d_][\w'\u2019-]*", caption)
    return (
        len(caption) > 1
        and bool(words)
        and words[-1].lower() not in _NOT_ALONE
        and all(w[0].isupper() or w.lower() in _SMALL for w in words)
    )


def find_caption(text: str, start: int, end: int) -> tuple[str | None, int]:
    """Return the caption at a position, if any, and where the text after it starts."""
    stop = min(end, start + 160)
    while start < stop and text[start] in "*_":
        start += 1
    match = _CLOSED.match(text, start, stop)
    if match is not None and _reads_as_caption(match["caption"]):
        return " ".join(match["caption"].split()), match.end()
    match = _LINE.match(text, start, stop)
    if match is None or (match["next"] is None and match.end() != end):
        return None, start
    caption, following = match["caption"], match["next"] or ""
    # A sentence that merely wraps goes on in lower case, or in capitals after capitals.
    wraps = following[:1].islower() or (
        "\n" not in (match["gap"] or "")
        and caption.isupper()
        and len(following) > 1
        and following.isupper()
    )
    short = 1 < len(caption.split()) <= 6
    if wraps or not (_reads_as_caption(caption) or (short and following[:1].isupper())):
        return None, start
    if caption.split()[-1].lower() in _NOT_ALONE:
        return None, start
    return " ".join(caption.split()), match.start("next") if following else end


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] == "["):
        end -= 1
    return start, end


def _number(label: str) -> tuple[int, ...]:
    digits = re.findall(r"[0-9]+|(?<=[0-9]\.)[A-Z]$", label)
    if digits:
        return tuple(int(d) if d.isdigit() else ord(d) - ord("A") + 1 for d in digits)
    if label.startswith("("):
        return (ord(label[1]) - ord("a") + 1,)
    values = [_ROMAN[c] for c in re.findall(r"[IVXL]+$", label)[0]]
    ahead = [*values[1:], 0]
    return (sum(-v if v < n else v for v, n in zip(values, ahead, strict=True)),)


def _follows(number: tuple[int, ...], last: tuple[int, ...] | None) -> bool:
    """Return whether a number can come soon after another, as 4.2 or 5 after 4.1."""
    if last is None:
        return max(number) <= 2
    for place, (new, old) in enumerate(zip(number, last, strict=False)):
        if new != old:
            return old < new <= old + 3 and max(number[place + 1 :], default=1) <= 2
    return len(number) > len(last) and max(number[len(last) :]) <= 2


def _line_before(text: str, position: int) -> tuple[str, bool]:
    """Return the line above a position, and whether a blank line comes between."""
    end = position
    while end > 0 and text[end - 1].isspace():
        end -= 1
    blank = text.count("\n", end, position) > 1
    start = text.rfind("\n", max(0, end - 400), end) + 1
    return text[start:end], blank or end == 0


class _Sequence:
    """The numbers seen so far. Exhibits and lists start sequences of their own."""

    def __init__(self) -> None:
        self._last: list[tuple[int, ...]] = []

    def fits(self, number: tuple[int, ...]) -> bool:
        """Return whether a number continues one of the latest sequences."""
        if not self._last:
            return _follows(number, None)
        return any(_follows(number, last) for last in self._last)

    def add(self, number: tuple[int, ...]) -> None:
        """Continue the latest sequence that fits, or start one."""
        for place, last in enumerate(self._last):
            if _follows(number, last):
                del self._last[place]
                break
        self._last = [number, *self._last[:3]]

    @property
    def empty(self) -> bool:
        """Whether no number has been seen."""
        return not self._last


def _starts_clause(text: str, match: re.Match[str], seen: _Sequence) -> bool:
    """Tell the number of a clause from one that is only mentioned."""
    label, following = match["label"], match["next"]
    number, line = _number(label), match["line"] is not None
    roman = label[0] in "IVXL"
    capital = following.lstrip("\"\u201c'([*_")[:1].isupper()
    if match["word"] and "(" in following:
        return False  # "Section 5 (Confidentiality)" is a reference
    caption, _ = find_caption(text, match.end(), min(len(text), match.end() + 160))
    if not match["stop"] and not match["word"] and len(number) == 1:
        # "8 ENTIRE AGREEMENT" is a heading. "31 December" and "10 Downing Street" are not.
        alone = text[match.end() : match.end() + 160].partition("\n")[0].strip()
        return line and alone == caption and (seen.empty or seen.fits(number))
    if not line:
        again = max(number) == 1 and caption is not None
        return capital and not roman and (again or seen.fits(number))
    above, blank = _line_before(text, match.start("line"))
    bare = re.sub(r"^[ \t*_#]*(?:[A-Za-z]+ )?[0-9.IVXL]+[.)]*[ \t]*", "", above)
    whole = blank or bool(_JOINERS.search(above)) or _reads_as_caption(bare) or not bare
    fits = seen.fits(number) or (roman and number == (1,))
    return whole and (fits or (not roman and (capital or len(number) > 1)))


def _marks(text: str) -> list[_Mark]:
    """Return where numbered clauses start."""
    found: list[_Mark] = []
    seen = _Sequence()
    for match in _NUMBER.finditer(text):
        if _starts_clause(text, match, seen):
            number = _number(match["label"])
            seen.add(number)
            line = match["line"] is not None
            found.append(_Mark(match.start("label"), match.end(), match["label"], number, line))
    if len(found) >= 2 or (found and not text[: found[0].start].strip()):
        return found
    letters = [
        _Mark(m.start("label"), m.end(), m["label"], _number(m["label"]), line=True)
        for m in _LETTER.finditer(text)
    ]
    return letters if len(letters) >= 3 and not found else []


def _paragraphs(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Split at blank lines, but only after the end of a sentence."""
    low = start
    for gap in _BLANK.finditer(text, start, end):
        first, last = _trim(text, low, gap.start())
        if first == last:
            low = gap.end()
        elif text[last - 1] in _ENDS or (last - first < 100 and text[first:last].istitle()):
            yield first, last
            low = gap.end()
    first, last = _trim(text, low, end)
    if first < last:
        yield first, last


def _with_headings(text: str, found: list[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    """Join a heading that stands alone with the paragraph under it."""
    above: int | None = None
    for place, (first, last) in enumerate(found):
        alone = last - first < 100 and find_caption(text, first, last)[1] == last
        if alone and above is None and place + 1 < len(found):
            following = text[found[place + 1][0] : found[place + 1][1]]
            if len(following.split()) >= 8 and not following.isupper():
                above = first
                continue
        yield first if above is None else above, last
        above = None


def split_unnumbered(text: str, start: int, end: int, label: str | None = None) -> Iterator[Clause]:
    """Yield the clauses of a stretch without numbers. Its parts, such as schedules, stay apart."""
    parts = list(_PART.finditer(text, start, end))
    bounds = [(start, parts[0].start() if parts else end, label, start)]
    for i, part in enumerate(parts):
        stop = parts[i + 1].start() if i + 1 < len(parts) else end
        name = part["name"]
        bounds.append((part.start(), stop, name, part.end("name") if name else part.start()))
    for low, high, name, words in bounds:
        opening = True
        for first, last in _with_headings(text, list(_paragraphs(text, low, high))):
            begin = max(first, words) if opening else first
            while begin < last and (text[begin].isspace() or text[begin] in ".:\u2013\u2014-"):
                begin += 1
            opening = False
            yield _clause(text, first, last, name, begin)


def _clause(text: str, start: int, end: int, label: str | None, words: int) -> Clause:
    caption, body = find_caption(text, words, end)
    while body < end and text[body].isspace():
        body += 1
    return Clause(start, end, min(body, end), label, caption)


def _contents_end(text: str, marks: list[_Mark], index: int) -> int:
    """Return how many marks from this one on are lines of a contents page."""
    count = 0
    while index + count < len(marks):
        mark = marks[index + count]
        stop = text.find("\n", mark.words)
        line = text[mark.words : stop if stop != -1 else len(text)]
        if not mark.line or not _CONTENTS.fullmatch(line):
            break
        count += 1
    return count if count >= 3 else 0


def split_clauses(source: str) -> list[Clause]:
    """Return the clauses of a text in order. They do not overlap."""
    text = plain(source)
    marks = _marks(text)
    if not marks:
        return list(split_unnumbered(text, 0, len(text)))
    clauses = list(split_unnumbered(text, 0, marks[0].start))
    headings: dict[tuple[int, ...], str] = {}
    index = 0
    while index < len(marks):
        contents = _contents_end(text, marks, index)
        if contents:
            index += contents
            line_end = text.find("\n", marks[index - 1].words)
            stop = marks[index].start if index < len(marks) else len(text)
            if line_end != -1:
                clauses.extend(split_unnumbered(text, line_end, stop))
            continue
        mark = marks[index]
        index += 1
        stop = marks[index].start if index < len(marks) else len(text)
        part = _PART.search(text, mark.words, stop)
        start, end = _trim(text, mark.start, part.start() if part else stop)
        clause = _clause(text, start, end, mark.label, min(mark.words, end))
        if clause.caption is not None:
            headings[mark.number] = clause.caption
        else:
            headings.pop(mark.number, None)
        below = index < len(marks) and marks[index].number[: len(mark.number)] == mark.number
        if not (clause.body == end and below and len(marks[index].number) > len(mark.number)):
            if clause.caption is None and len(mark.number) > 1:
                inherited = headings.get(mark.number[:-1])
                clause = Clause(start, end, clause.body, mark.label, inherited)
            if end - start > _LONG:
                # Paragraphs without numbers often follow the last item of a list.
                pieces = [_clause(text, a, b, None, a) for a, b in _paragraphs(text, start, end)]
                pieces[0] = replace(clause, end=pieces[0].end, body=min(clause.body, pieces[0].end))
                clauses.extend(
                    replace(p, label=mark.label, caption=p.caption or clause.caption)
                    for p in pieces
                )
            else:
                clauses.append(clause)
        if part:
            clauses.extend(split_unnumbered(text, part.start(), stop))
    return [c for c in clauses if not _CONTENTS_RUN.search(text, c.start, c.end)]
