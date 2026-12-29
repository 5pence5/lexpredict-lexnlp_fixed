# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""The numbered structure of a contract, from plain text or from a reader's document.

Plain text says nothing about structure except the numbers themselves, and many
contracts arrive as a few very long lines with "2. Licence. (a) The" in the
middle of them. So a number is accepted only when it continues a sequence that
is already open, or starts one that is later continued. "Within 5 days" and
"under Section 3.1" do neither.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise, zip_longest
from typing import Any, Literal

from lexnext.scanning import Scanner
from lexnext.structure.counts import DECIMAL, looks_dated, starts_count

from .labels import ORDINALS, letters, number, readings
from .mentions import ATTACHMENTS, NOT_IDS, Mention, page_footers, split_label
from .model import Clause, ClauseKind, Range

_ATTACHMENT = Scanner(
    r"(?<![\w-])(?P<word>EXHIBIT|SCHEDULE|ANNEX(?:URE)?|APPENDIX|ATTACHMENT|ADDENDUM"
    r"|Exhibit|Schedule|Annex(?:ure)?|Appendix|Attachment|Addendum)"
    r"(?:[ \t\xa0]+(?:(?i:No\.?"
    r"|Number)[ \t]*)?[\"“'‘]?(?P<id>\d{1,3}(?:[.-]\d{1,3})*[A-Za-z]?(?:\([a-z0-9]{1,3}\))*"
    r"|[IVX]{1,5}(?!\w)"
    r"|[A-Z]{1,2}(?:[.-]?\d{1,3})*(?:-[A-Z])?|(?i:one|two|three|four|five|six|seven|eight|nine"
    r"|ten))[\"”'’]?(?![\w]))?"
)
# "The First Schedule to the Mortgage" and "THE SCHEDULE" as titles
_ORDINAL_TITLE = re.compile(
    rf"^[ \t\xa0]*(?:(?:the[ \t\xa0]+)?(?P<id>{'|'.join(ORDINALS)})|the)[ \t\xa0]+"
    r"(?P<word>schedule|appendix)\b",
    re.MULTILINE | re.IGNORECASE,
)
_PART = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<word>PART|Part)[ \t\xa0]+(?P<id>[A-Z]|\d{1,2}"
    r"|[IVX]{1,5})(?!\w)(?![.,;] ?[a-z])"
)
_NAMED = Scanner(
    r"(?<![\w-])(?P<word>ARTICLE|Article|SECTION|Section|SEC\.|Sec\.|CLAUSE|Clause"
    r"|ART\.|Art\.)[ \t\xa0]+"
    r"(?P<id>\d{1,4}(?:\.\d{1,4})*(?:st|nd|d|rd|th)?|[IVXL]{1,7}(?:\.\d{1,2})?(?!\w|\.\d)"
    r"|\(\d{1,2}\)(?=[ \t\xa0]*[-–—:])|(?i:one|two|three|four"
    r"|five|six|seven|eight|nine|ten|eleven|twelve|thirteen"
    r"|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty(?:-\w+)?"
    rf"|{'|'.join(ORDINALS)})(?!\w))[.:]?(?![\w(])"
)
# "FOURTH: The total number of shares", "Fourth.—Each party shall account"
_ORDINAL_HEAD = re.compile(
    rf"(?:^|(?<=\n))[ \t\xa0]*(?P<id>{'|'.join(f'{w.capitalize()}|{w.upper()}' for w in ORDINALS)})"
    r"(?=[.:][ \t\xa0]*[-–—]|:|\.[ \t\xa0]+[A-Z])"
)
# A numeral that is alone on its line, with empty lines around it
_ROMAN_ALONE = re.compile(
    r"(?:^|(?<=\n\n))[ \t\xa0]*(?P<id>[IVX]{1,6})\.?[ \t\xa0\r]*\n(?=[ \t\r]*\n)"
)
# "Section A - Obligations of the Secretary", as in forms of the US government
_LETTERED_SECTION = re.compile(
    r"^[ \t\xa0]*(?P<head>(?:SECTION|Section)[ \t\xa0]+(?P<id>[A-Z]))[.:]?"
    r"(?=[ \t\xa0]*(?:[-–—:][ \t\xa0]*|(?<=[.:])[ \t\xa0]*)[A-Z]|[ \t\xa0]*\r?$)",
    re.MULTILINE,
)
_ROMAN_TITLE = Scanner(
    r"(?:^|(?<=\n)|(?<=[ \xa0]{2}))(?P<id>[IVXL]{1,7})\.(?=[ \t\xa0]+[A-Z][^\n.]{2,120}?\s"
    r"(?P<next>\d{1,2})\.\d{1,2}\b)"
)
_BRACKET = Scanner(
    r"(?<![\w)(])\([ ]?(?P<id>[a-z]{1,2}|[ivxl]{3,6}|[A-Z]{1,2}|[IVXL]{3,6}|\d{1,2}"
    r"|([a-z])\2\2)\.?[ ]?\)(?!\()"
)
_LETTERED = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<id>[A-Za-z]|[IVXL]{1,6}|[ivxl]{1,6})(?P<close>[.)])"
    r"(?=[ \t\xa0]|\r?\n[ \t\r]*\n)"
)
# "...; and   C. In press releases": lettered items in the middle of a long line.
_INLINE_LETTER = re.compile(
    r"(?:(?<=[.:;]\s)|(?<=[ \xa0]{2})|(?<=; and )"
    r"|(?<=; or ))(?P<id>[A-Z])\.(?=[ \xa0]{1,4}[A-Z\"“][\w’']*[ ,.])"
)
# "2A." or "17b." or "5.1A" or "2A.1" at the start of a line, for a clause added later.
_INSERTED = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?:(?P<id>\d{1,3}(?:\.\d{1,3})*[A-Z](?:\.\d{1,3})*)[.)]?"
    r"|(?P<small>\d{1,3}[a-z])\.)"
    r"(?=[ \t\xa0]+[A-Z\"“(\[])"
)
# Where the recitals end
AGREED = re.compile(
    r"\bnow,?\s+therefore\b|\b(?:hereby|mutually)\s+(?:covenant\s+and\s+)?agree\s+as\s+follows",
    re.IGNORECASE,
)
_SPACED_DOT = Scanner(r"(?<=\s\s)(?P<id>\d{1,2})[ ]\.(?=[A-Z]{4})")  # "3 .SCHEDULED DOWNTIME"
_CITED = re.compile(
    r"(?:\b(?:sections?|articles?|clauses?|paragraphs?|paras?|items?|parts?|exhibits?"
    r"|schedules?|annex(?:es)?|appendix|rules?|form|no"
    r"|see|as|this|under|in|of|to|and|or|by|with|than|from|page|for|is|are|at|per|through)\.?"
    r"|[-–—&§$£€])\s*$",
    re.IGNORECASE,
)
# "on the terms set out at", then a page break, "Schedule 1"
_SENTENCE_GOES_ON = re.compile(
    r"\b(?:set out|specified|described|contained|listed|included|recorded)"
    r"\s+(?:at|in|under|on)\s+\Z"
)
_STAMP = re.compile(r"\s*\n\s*Source: [A-Z]")  # what a filing service prints under each page
_STOPS = frozenset('.;:!?)]"”’*_|')
_FILING = re.compile(r"\s*(?:\d+\s+)?(?:EX(?:HIBIT)?[-. ]*)", re.IGNORECASE)
_FAR = 40_000  # how far ahead a list may keep its next item

_RANKS = {
    "exhibit": 0,
    "schedule": 0,
    "attachment": 0,
    "addendum": 0,
    "annex": 1,
    "appendix": 1,
    "part": 2,
}


@dataclass(slots=True)
class _Mark:
    """A number that might open a clause."""

    start: int
    end: int
    kind: str  # attachment, part, article, decimal, inserted, bracket, letter
    text: str
    number: tuple[int, ...] = ()
    readings: list[tuple[str, int]] = field(default_factory=list)
    line: bool = False  # first thing on its line
    loud: bool = False  # followed by a title in capitals
    titled: bool = False  # followed by a short title and nothing else on the line
    word: str = ""
    own: bool = False  # starts a line after a finished sentence
    weak: bool = False  # nothing before it ends a sentence, as in "2. GRANT OF RIGHTS 2.1 The"


@dataclass(slots=True, eq=False)
class _Node:
    mark: _Mark
    kind: ClauseKind
    parent: _Node | None
    number: tuple[int, ...] = ()
    marks: tuple[str, ...] = ()
    end: int = 0
    style: str = ""
    value: int = 0
    confidence: float = 1.0
    children: list[_Node] = field(default_factory=list)


def _line_start(text: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and text[i] in " \t\xa0":
        i -= 1
    if i < 0 or text[i] in "\n\r\f":
        return True
    return i >= 7 and text[i] in "-_=*" and len(set(text[i - 7 : i + 1])) == 1  # a ruled line


def _after_lead(text: str, m: re.Match[str]) -> bool:
    """Whether a few words of the title stand before it, as in "THIS IS SCHEDULE A TO THE"."""
    if m["id"] is None:
        return False
    line = max(text.rfind("\n", max(0, m.start() - 60), m.start()) + 1, 0)
    lead = text[line : m.start()]
    if (
        not 3 < len(lead) < 50
        or (line == 0 and m.start() > 50)
        or not (line == 0 or _blank_line(text, line))
        or not re.match(r"[ \t]*(?:[A-Z(–—-]|\r?\n|$)", text[m.end() : m.end() + 6])
    ):
        return False
    return (
        re.fullmatch(r"\s*(?i:this\s+is)\s+", lead) is not None
        or (m["word"].isupper() and re.search(r"\b(?:19|20)\d\d\s+$", lead) is not None)
        or re.fullmatch(r"\s*[A-Z][^.;:]*[\s.]?[-–—]\s*", lead) is not None
        # "Acme Co., Schedule C—Depositories"
        or (
            re.fullmatch(r"\s*(?:[A-Z][\w&]*[.,]*\s+){1,4}", lead) is not None
            and re.match(r"\s?[–—]\s?[A-Z]", text[m.end() : m.end() + 4]) is not None
        )
        # "Call-Off Schedule 14 (Performance Levels)", the title of the whole document
        or (m.start() < 200 and re.fullmatch(r"\s*(?:[A-Z][\w-]*\s+){1,4}", lead) is not None)
    )


def _over_part(text: str, pos: int) -> bool:
    """Whether "PART I" is the next line, so that what stands here is a title."""
    return (
        re.match(r"[ \t]*\n\s*(?:PART|Part)[ \t]+(?:[A-Z]|[IVX]+|\d)\b", text[pos : pos + 40])
        is not None
    )


def _after_page_number(text: str, m: re.Match[str]) -> bool:
    """Whether only a page number stands before this on its line, and a title follows."""
    return bool(
        re.search(r"(?:^|\n)[ \t]*\d{1,3}[ \t]+$", text[max(0, m.start() - 12) : m.start()])
        and re.match(r"[ \t:.–—-]*(?:\n|[A-Z]{2})", text[m.end() : m.end() + 12])
    )


def _before(text: str, pos: int) -> str:
    i = pos - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    return text[i] if i >= 0 else ""


_TITLE_LINE = re.compile(
    r"\s*(?:(?:ARTICLE|Article)[ \t\xa0]+[\w-]+\b[^\n]{0,80}|[^a-z\n]{4,90})\s*"
)


def _under_title(text: str, pos: int) -> bool:
    """Whether the line above is an article heading or is all in capitals."""
    above = text[max(0, pos - 160) : pos].rstrip().rsplit("\n", 1)[-1]
    return bool(_TITLE_LINE.fullmatch(above)) and any(c.isalpha() for c in above)


def _opens_text(text: str, pos: int) -> bool:
    """Whether a sentence, a quote or a bracket starts here."""
    m = re.compile(r"[\s_*]*").match(text, pos)
    at = m.end() if m else pos
    return at >= len(text) or text[at].isupper() or text[at] in "\"“'‘([_*{"


def _after_quote(text: str, pos: int) -> bool:
    """Whether a quotation mark opens right before this position."""
    if text[pos - 1 : pos] not in {'"', "“"} or pos == 0:
        return False
    return pos == 1 or text[pos - 2].isspace() or text[pos - 2] in "([:"


class _Collector:
    """Finds every number that might open a clause."""

    def __init__(self, text: str, mentions: Sequence[Mention]) -> None:
        self.text = text
        self.marks: list[_Mark] = []
        self._spans = [(m.start, m.end) for m in mentions if m.items]
        self._starts = [start for start, _ in self._spans]

    def collect(self) -> list[_Mark]:
        """Return the candidates in order, without overlaps."""
        self._attachments()
        self._parts()
        self._named()
        self._romans()
        self._decimals()
        self._brackets()
        self._letters()
        self._inserted()
        # New wording that an amendment quotes is numbered for the other document.
        self.marks = [m for m in self.marks if not _after_quote(self.text, m.start)]
        self.marks.sort(key=lambda x: (x.start, -x.end))
        out: list[_Mark] = []
        for mark in self.marks:
            if not out or mark.start >= out[-1].end:
                out.append(mark)
        return out

    def _cited(self, pos: int, *, inside: bool = True) -> bool:
        """Whether a reference covers this position, so that it opens nothing."""
        i = bisect.bisect_right(self._starts, pos) - 1
        if i < 0:
            return False
        start, end = self._spans[i]
        return (start < pos if inside else start <= pos) and pos < end

    def _attachments(self) -> None:
        text = self.text
        footers = page_footers(text)
        lines: dict[str, list[int]] = {}
        for m in _ATTACHMENT.finditer(text):
            if m["id"] and _line_start(text, m.start()):
                title = re.findall(r"\w+", text[m.start() : m.start() + 120].split("\n", 1)[0])
                lines.setdefault(" ".join(title).lower(), []).append(m.start())
        # The same title on three pages or more is their header.
        again = {at for same in lines.values() if len(same) > 2 for at in same[1:]}
        for m in _ATTACHMENT.finditer(text):
            if m.start() in again:
                continue
            if (
                re.search(r"\b(?:hereto|attached) as\s*$", text[max(0, m.start() - 20) : m.start()])
                or m["id"] in NOT_IDS
            ):
                continue
            if m.start() in footers or _STAMP.match(text, m.end()):
                continue
            boxed = text[max(0, m.start() - 1) : m.start()] == "[" and _line_start(
                text, m.start() - 1
            )  # "[Appendix 1]" in a form
            sure = (
                boxed
                or _after_lead(text, m)
                or (
                    m["id"] is not None and _over_part(text, m.end()) and not self._cited(m.start())
                )
            )
            line = sure or _line_start(text, m.start()) or _after_page_number(text, m)
            upper = m["word"].isupper()
            rest = text[m.end() : m.end() + 60]
            if m["id"] is None:
                eol = re.match(r"[ \t\xa0]*(?:\r?\n|$|:[ \t]*[A-Z]{2})", rest)
                if not (line and eol and upper) or m["word"] not in {
                    "SCHEDULE",
                    "APPENDIX",
                    "ANNEX",
                    "ANNEXURE",
                    "ADDENDUM",
                }:
                    continue
            elif self._cited(m.start()) or (
                not upper and _SENTENCE_GOES_ON.search(text, max(0, m.start() - 24), m.start())
            ):
                continue
            elif line:
                if re.match(
                    r"[ \t]*(?:,|;|\)|\.?[ \t]+(?:hereto|attached|of|to|and|or|shall|is|are|sets?"
                    r"|for|in|as|which)\b)",
                    rest,
                ):
                    continue
                if (
                    not upper
                    and not sure
                    and _before(text, m.start()) not in _STOPS | {""}
                    and not _after_page_number(text, m)
                    and not _blank_line(text, m.start())
                ):
                    continue
            elif (
                not upper
                or _CITED.search(text[max(0, m.start() - 16) : m.start()])
                or re.match(
                    r"[ \t]*(?:[,;)]|\.?[ \t]+(?:hereto|attached|OF|TO|AND|OR|SHALL|IS|ARE|HERETO"
                    r"|ATTACHED)\b)",
                    rest,
                )
            ) or _before(text, m.start()) not in _STOPS | {""}:
                continue
            self.marks.append(
                _Mark(
                    m.start(),
                    m.end(),
                    "attachment",
                    m[0],
                    line=line,
                    word=m["word"].lower().removesuffix("ure"),
                )
            )

        # "Schedule 1 list of borrowers" is only a caption when "Schedule 1: ..." comes later.
        titled = {
            k.text.lower()
            for k in self.marks
            if re.match(r"[ \t\xa0]*(?:[:–—-]|\r?\n|$)", text[k.end : k.end + 8])
        }
        self.marks = [
            k
            for k in self.marks
            if k.text.lower() not in titled
            or not re.match(r"[ \t\xa0]+[a-z]{3}", text[k.end : k.end + 8])
        ]
        for m in _ORDINAL_TITLE.finditer(text):
            if not _titles_page(text, m):
                continue
            word = m["word"].lower().removesuffix("ure")
            ident = str(ORDINALS[m["id"].lower()]) if m["id"] else ""
            self.marks = [k for k in self.marks if not m.start() <= k.start < m.end()]
            label = f"{word.capitalize()} {ident}".strip()
            self.marks.append(
                _Mark(
                    m.start() + len(m[0]) - len(m[0].lstrip()),
                    m.end(),
                    "attachment",
                    label,
                    line=True,
                    word=word,
                )
            )

    def _parts(self) -> None:
        text = self.text
        for m in _PART.finditer(text):
            self.marks.append(
                _Mark(
                    m.start("word"),
                    m.end(),
                    "part",
                    text[m.start("word") : m.end()],
                    line=True,
                    word="part",
                )
            )

    def _named(self) -> None:
        text = self.text
        for m in _NAMED.finditer(text):
            line = _line_start(text, m.start())
            word = m["word"]
            value = number(m["id"].strip("()") if not m["id"].islower() else "")
            if value is None or self._cited(m.start()):
                continue
            alone = line and re.match(r"[ \t\xa0]*(?:\r?\n|$)", text[m.end() : m.end() + 20])
            if not (
                alone
                or _opens_text(text, m.end())
                or re.match(r"\s*[-–—:]", text[m.end() : m.end() + 4])
            ):
                continue
            prior = _before(text, m.start())
            if not (
                prior in _STOPS
                or prior == ""
                or word.isupper()
                or (
                    len(value) > 1
                    and re.search(r"[A-Z]{3}\s+$", text[max(0, m.start() - 6) : m.start()])
                )
                or (line and (_blank_line(text, m.start()) or _under_title(text, m.start())))
            ):
                continue
            if not line and _CITED.search(text[max(0, m.start() - 16) : m.start()]):
                continue
            kind = (
                "article" if word.lower() in {"article", "art."} and len(value) == 1 else "decimal"
            )
            self.marks.append(
                _Mark(
                    m.start(),
                    m.end(),
                    kind,
                    re.sub(r"\((\d+)\)$", r"\1", m[0].rstrip(".: ")),  # "Clause (4)"
                    value,
                    line=line,
                    word=word.lower(),
                )
            )

    def _romans(self) -> None:
        """Find "III. License   3.00 The Company", where 3.00 shows that this is Article III."""
        if any(m.kind == "article" for m in self.marks):
            return
        if lettered := self._lettered_sections():
            self.marks += lettered
            return
        found = []
        for m in _ROMAN_TITLE.finditer(self.text):
            value = number(m["id"])
            if value is not None and value[0] == int(m["next"]) and not self._cited(m.start("id")):
                found.append(
                    _Mark(
                        *(m.start("id"), m.end("id") + 1, "article", m["id"], value),
                        line=True,
                        word="article",
                    )
                )
        self.marks += found if len(found) >= 3 else self._roman_heads() or self._heads_in_words()

    def _heads_in_words(self) -> list[_Mark]:
        """Find "First:", "Second:" and "Third:", or "I", "II" and "III" alone on their lines."""
        for pattern in (_ORDINAL_HEAD, _ROMAN_ALONE):
            heads: list[_Mark] = []
            for m in pattern.finditer(self.text):
                value = number(m["id"])
                if value == (len(heads) + 1,):
                    span = m.span("id")
                    heads.append(_Mark(*span, "article", m["id"], value, line=True, word="article"))
            if len(heads) >= 3:
                return heads
        return []

    def _lettered_sections(self) -> list[_Mark]:
        found: list[_Mark] = []
        for m in _LETTERED_SECTION.finditer(self.text):
            value = ord(m["id"]) - 64
            if value == len(found) + 1 and not self._cited(m.start("head")):
                span = m.span("head")
                found.append(_Mark(*span, "article", m["head"], (value,), line=True, word="letter"))
        return found if len(found) > 1 else []

    def _roman_heads(self) -> list[_Mark]:
        """Find the "I.", "II.", "III." of an outline whose next level is "A.", "B."."""
        text = self.text
        lines = [m for m in _LETTERED.finditer(text) if m["close"] == "."]
        heads: list[re.Match[str]] = []
        for m in lines:
            if number(m["id"]) == (len(heads) + 1,) and m["id"].isupper():
                heads.append(m)
        firsts = [m.start() for m in lines if m["id"] == "A"]
        inside = sum(any(a.start() < at < b.start() for at in firsts) for a, b in pairwise(heads))
        # "I. SERVICE REQUIREMENT", with titles in capitals
        loud = all(
            re.match(r"[ \t\xa0]+[A-Z]{3}[A-Z ,&-]{3}", text[m.end() : m.end() + 9]) for m in heads
        )
        if len(heads) < 3 or not (inside >= 2 or loud):
            return []
        return [
            _Mark(m.start("id"), m.end(), "article", m["id"], number(m["id"]) or (), line=True)
            for m in heads
        ]

    def _decimals(self) -> None:
        text = self.text
        named = {m.end for m in self.marks if m.kind in {"article", "decimal"}} | {
            m.end - 1 for m in self.marks
        }
        for m in DECIMAL.finditer(text):
            if self._cited(m.start()) or m.end() in named or m.end("id") in named:
                continue
            line = _line_start(text, m.start())
            weak = False
            value = number(m["id"]) or (0,)
            if value[0] >= 1000 and not line:
                continue
            if line and re.match(r"[;,][ \t\r]*(?:\n|$)", text[m.end() : m.end() + 20]):
                continue  # the end of a citation split across lines
            if len(value) > 1 and m["close"] and not line:
                continue
            if not line:
                strength = _inline_decimal(text, m, value)
                if strength is None:
                    continue
                weak = strength == "weak"
            elif len(value) == 1 and not (m["dot"] or m["close"]):
                if not re.match(
                    r"[ \t\xa0]+(?!ARTICLE|SECTION|EXHIBIT|SCHEDULE|ANNEX)[A-Z\"“(\[]",
                    text[m.end() : m.end() + 40],
                ):
                    continue
            elif (
                not _opens_text(text, m.end())
                and _before(text, m.start()) not in _STOPS
                and not _blank_line(text, m.start())
            ):
                if len(value) == 1:
                    continue
                weak = True  # "...; or" on the line above, "31.1.5 where any" here
            self.marks.append(
                _Mark(m.start(), m.end(), "decimal", m[0], value, line=line, weak=weak)
            )
        numbers = {m.number for m in self.marks if m.kind == "decimal"}
        for mark in self.marks:  # "5.1 2 Part of", which is 5.12 after 5.11
            if mark.kind == "decimal" and mark.line and len(mark.number) > 1:
                tail = re.match(r"[ \t](\d)(?=[ \t]+[A-Z])", text[mark.end : mark.end + 5])
                if tail and mark.text[-1:].isdigit():
                    whole = (*mark.number[:-1], int(f"{mark.number[-1]}{tail[1]}"))
                    if (*whole[:-1], whole[-1] - 1) in numbers and whole not in numbers:
                        mark.number, mark.end = whole, mark.end + tail.end()
                        mark.text = ".".join(map(str, whole))
        for m in _SPACED_DOT.finditer(text):
            if not self._cited(m.start()):
                self.marks.append(
                    _Mark(
                        m.start(),
                        m.end(),
                        "decimal",
                        m[0],
                        (int(m["id"]),),
                        line=_line_start(text, m.start()),
                    )
                )
        for mark in self.marks:
            if mark.kind == "decimal":
                mark.loud = _is_loud(text, mark.end)
                mark.titled = mark.line and _TITLE_ALONE.match(text, mark.end) is not None

    def _brackets(self) -> None:
        text = self.text
        for m in _BRACKET.finditer(text):
            if self._cited(m.start(), inside=False):
                continue
            line = _line_start(text, m.start())
            if not line and re.search(
                r"\b(?:sections?|clauses?|paragraphs?|articles?|items?|\d)\s*$",
                text[max(0, m.start() - 12) : m.start()],
                re.I,
            ):
                continue
            if options := readings(m["id"]):
                self.marks.append(
                    _Mark(
                        m.start(),
                        m.end(),
                        "bracket",
                        m["id"],
                        readings=options,
                        line=line,
                        own=line and _own_line(text, m.start()),
                    )
                )

    def _inserted(self) -> None:
        """Find "2A." and "5.1A", clauses that were added between two others."""
        for m in _INSERTED.finditer(self.text):
            group = "id" if m["id"] else "small"
            if self._cited(m.start(group)):
                continue
            digits = tuple(int(x) for x in re.findall(r"\d+", m[group]))
            self.marks.append(
                _Mark(m.start(group), m.end(), "inserted", m[group], digits, line=True)
            )

    def _letters(self) -> None:
        text = self.text
        heads = {m.start for m in self.marks if m.kind == "article"}
        for m in _LETTERED.finditer(text):
            if self._cited(m.start("id")) or m.start("id") in heads:
                continue
            if options := readings(m["id"]):
                tag = [(style + m["close"], value) for style, value in options]
                self.marks.append(
                    _Mark(m.start("id"), m.end(), "letter", m["id"], readings=tag, line=True)
                )
        for m in _INLINE_LETTER.finditer(text):
            if not self._cited(m.start()) and not _line_start(text, m.start()):
                tag = [(style + ".", value) for style, value in readings(m["id"])]
                self.marks.append(_Mark(m.start(), m.end(), "letter", m["id"], readings=tag))


def _inline_decimal(
    text: str, m: re.Match[str], value: tuple[int, ...]
) -> Literal["firm", "weak"] | None:
    """Judge a number in the middle of a line, or return ``None`` when it opens no clause."""
    bare = m["dot"] and re.match(
        r"\s+\d{1,3}\.", text[m.end() : m.end() + 12]
    )  # numbers torn off their text
    if not (bare or _opens_text(text, m.end())):
        return None
    weak = (
        _before(text, m.start()) not in _STOPS
        and not text[max(0, m.start() - 2) : m.start()].isspace()
    )
    begins = value == (1,) and (
        re.match(r"[^.\n]{3,80}\s1\.1\b", text[m.end() : m.end() + 100])
        or (
            m["dot"] and re.search(r"[A-Z]{4}\s+$", text[max(0, m.start() - 8) : m.start()])
        )  # after a title
    )
    if (
        weak
        and len(value) == 1
        and not begins
        and not re.match(r"[ \t\xa0]*[A-Z]{4}", text[m.end() : m.end() + 12])
    ):
        return None
    if (
        weak
        and not re.search(r"[A-Z][\w’'&-]*\s*$|\d\s*$", text[max(0, m.start() - 30) : m.start()])
        and len(value) > 1
    ):
        return None
    if len(value) == 1 and not (m["dot"] or m["close"]):
        return None
    return "weak" if weak else "firm"


def _is_title_like(text: str, pos: int) -> bool:
    return (
        re.match(r"[ \t\xa0]+[A-Z][\w’'-]*(?:[ ,&]+[\w’'-]+){0,7}[.:\n]", text[pos : pos + 90])
        is not None
    )


_TITLE_ALONE = re.compile(r"[ \t\xa0]+[A-Z][^\n.;:,]{2,70}[ \t\r]*\n[ \t\r]*\n")


def _is_loud(text: str, pos: int) -> bool:
    """Whether a title in capitals starts here."""
    title = re.sub(
        r"[^A-Za-z]", "", re.split(r"[.:\n]", text[pos : pos + 40].lstrip(" .\t\n"), maxsplit=1)[0]
    )
    return len(title) > 3 and sum(c.isupper() for c in title) > 0.85 * len(title)


def _titles_page(text: str, m: re.Match[str]) -> bool:
    """Whether "The First Schedule" is a title and not the start of a line of a sentence."""
    if m["id"] is None and not m["word"].isupper():
        return False
    rest = text[m.end() : m.end() + 120].split("\n", 1)[0].strip(" \t\r\xa0")
    return (
        m["word"][0].isupper()
        and (_blank_line(text, m.start()) or (m["word"].isupper() and not rest))
        and (
            not rest
            or re.match(r"(?:[-–—:(\[]|[A-Z]|to the [A-Z]|(?:above|before) referred)", rest)
            is not None
        )
        and not rest.endswith((".", ";", ","))
    )


def _blank_line(text: str, pos: int) -> bool:
    return (
        bool(re.search(r"\n[ \t\xa0\r]*\n[\s]*$", text[max(0, pos - 60) : pos]))
        or not text[max(0, pos - 60) : pos].strip()
    )


def _own_line(text: str, pos: int) -> bool:
    """Whether a finished sentence or a title stands before this, not "; and" or "or"."""
    before = text[max(0, pos - 160) : pos].rstrip()
    return not re.search(r"(?:[;,]|\b(?:and|or))$", before)


class _Builder:
    def __init__(self, text: str, marks: list[_Mark]) -> None:
        self.text = text
        self.marks = marks
        self.root = _Node(_Mark(0, 0, "root", ""), "clause", None, style="root")
        self.stack: list[_Node] = [self.root]
        self.brackets: dict[tuple[str, int], list[int]] = {}
        self.decimals: dict[tuple[int, ...], list[int]] = {}
        for i, mark in enumerate(marks):
            for reading in mark.readings:
                self.brackets.setdefault(reading, []).append(i)
            if mark.kind == "decimal":
                self.decimals.setdefault(mark.number, []).append(i)
        self.names: set[str] = set()  # of the attachments at the top
        titled = [
            m for m in marks if m.kind == "part" and re.match(r":\s+[A-Z]", text[m.end :][:4])
        ]
        self.parted = len(titled) > 1 and _blank_line(text, titled[0].start)
        self.bounds = [i for i, m in enumerate(marks) if m.kind == "attachment"]

    def build(self) -> _Node:
        for i, mark in enumerate(self.marks):
            if mark.kind in {"attachment", "part"}:
                self._attachment(mark)
            elif mark.kind == "article":
                self._article(mark)
            elif mark.kind == "decimal":
                if (
                    not mark.word
                    and looks_dated(mark.number)
                    and not any(
                        _succeeds(run.number, mark.number) for run in self.stack if run.number
                    )
                ):
                    continue
                self._decimal(i, mark)
            elif mark.kind == "inserted":
                self._insert(mark)
            else:
                self._listed(i, mark)
        return self.root

    def _push(self, node: _Node) -> None:
        parent = node.parent or self.root
        parent.children.append(node)
        while self.stack[-1] is not parent:
            self.stack.pop()
        self.stack.append(node)

    def _container(self) -> _Node:
        return next(
            n for n in reversed(self.stack) if n.kind in {"attachment", "part"} or n is self.root
        )

    def _attachment(self, mark: _Mark) -> None:
        rank = _RANKS[mark.word]
        parent = self.root
        for node in self.stack[1:]:
            if node.kind in {"attachment", "part"} and _RANKS[node.mark.word] < rank:
                parent = node
        name = _attachment_name(mark)
        again = name in self.names
        if (
            again
            and self.stack[1:]
            and self.stack[1].kind == "attachment"
            and re.match(r"\s*(?i:to)\s", self.text[mark.end : mark.end + 6])
        ):
            parent = self.stack[1]  # "EXHIBIT A TO ASSIGNMENT AGREEMENT", itself Exhibit C
        if (
            mark.kind == "part"
            and parent is self.root
            and len(self.stack) > 1
            and self.stack[1].kind != "part"
            and not self.parted
        ):
            return
        if mark.kind == "attachment" and parent is self.root:
            self.names.add(name)
        self._push(_Node(mark, "part" if mark.kind == "part" else "attachment", parent))

    def _article(self, mark: _Mark) -> None:
        box = self._container()
        last = next((n for n in reversed(box.children) if n.kind == "article"), None)
        value = mark.number[0]
        if last is not None and not (value == 1 or last.number[0] < value <= last.number[0] + 3):
            return
        if last is None and value != 1 and not mark.line:
            return
        self._push(_Node(mark, "article", box, number=mark.number, style="article", value=value))

    def _follows(self, i: int, number_: tuple[int, ...]) -> bool:
        """Whether this number comes up again as a mark before the next attachment."""
        found = self.decimals.get(number_, [])
        j = bisect.bisect_right(found, i)
        if j == len(found):
            return False
        stop = bisect.bisect_right(self.bounds, i)
        return stop == len(self.bounds) or found[j] < self.bounds[stop]

    def _decimal(self, i: int, mark: _Mark) -> None:
        n = mark.number
        if mark.weak and n != (1,):
            last = next(
                (x for x in reversed(self.stack) if x.style in {"decimal", "article"}), None
            )
            if last is None or not _succeeds(last.number, n):
                return
        box = self._container()
        depth = self.stack.index(box)
        article = next((x for x in reversed(self.stack[depth:]) if x.kind == "article"), None)
        # "11e." is a part of 11, so 12 follows 11 and not 11e.
        runs = [
            x
            for x in self.stack[depth:]
            if x.style == "decimal"
            and not (x.mark.kind == "inserted" and x.mark.text[-1].islower())
        ]
        # An article resets the stack, but its sections may carry on the count.
        carried = self._last_decimal(box) if article is not None and not runs else None

        # A title in capitals carries on the count whose titles are in capitals.
        nearest = runs[::-1]
        if len(n) == 1:
            # So does a title alone on its line, when a list of sentences stands in between.
            nearest.sort(
                key=lambda x: (
                    mark.loud and not x.mark.loud,
                    mark.titled and not x.mark.titled,
                )
            )
        for fits in (_succeeds, lambda old, new: self._skips(i, mark, old, new)):
            for node in nearest:
                if fits(node.number, n):
                    self._add_decimal(mark, node)
                    return
        if (
            mark.line
            and not mark.weak
            and runs
            and _is_title_like(self.text, mark.end)
            and (len(n) > 1 or mark.loud or mark.text.endswith(".") or mark.word)
        ):
            twin = next((x for x in reversed(runs) if x.number == n), None)
            if twin is not None and mark.start - twin.mark.start < 8000:
                self._add_decimal(mark, twin)  # the drafter used one number twice
                return
        if article is not None and (n[0] == article.number[0] and len(n) > 1):
            if not runs or n > runs[-1].number:
                self._push(_Node(mark, "clause", article, number=n, style="decimal"))
            return
        if n == (1,) and mark.line and article is not None and not runs:
            letter = next((x for x in self.stack if x.parent is article), None)
            if letter is not None and letter.style == "A.":
                self._push(_Node(mark, "clause", letter, number=n, style="decimal"))
                return  # Article III, C., 1.
        if carried is not None and (_succeeds(carried.number, n) or n in {(1,), (1, 1)}):
            self._push(_Node(mark, "clause", article or box, number=n, style="decimal"))
            return
        if n in {(1,), (1, 1)}:
            after = (2,) if n == (1,) else (1, 2)
            if mark.line or self._follows(i, after):
                if runs and not (self._follows(i, after) or self._follows(i, (1, 1))):
                    return
                # The first count in a container is its main numbering, whatever list came before.
                parent = self.stack[-1] if runs or article is not None else box
                if AGREED.search(self.text, self.stack[-1].mark.start, mark.start):
                    parent = box  # "Whereas: 1. ... Now, therefore: 1. ..."
                elif n == (1,) and (list_ := _open_list(runs)) is not None:
                    parent = list_.parent or box  # the next of several lists in one place
                self._push(_Node(mark, "clause", parent, number=n, style="decimal"))
            return
        if (
            not runs
            and article is None
            and mark.line
            and starts_count(
                n,
                mark.text,
                named=bool(mark.word),
                followed=self._follows(i, (*n[:-1], n[-1] + 1)),
            )
        ):
            self._push(
                _Node(mark, "clause", self.stack[-1], number=n, style="decimal", confidence=0.6)
            )

    def _insert(self, mark: _Mark) -> None:
        """Place "2A" after 2, "2B" after 2A, "2A.1" inside 2A and "2a" inside 2."""
        depth = self.stack.index(self._container())
        runs = [x for x in reversed(self.stack[depth:]) if x.style == "decimal"]
        base, _, last = mark.text.rpartition(".")
        if base and not mark.text[-1].isalpha():
            above = next((x for x in runs if _printed(x.mark) == base), None)
            if above is None or int(last) != len(above.children) + 1:
                return
            parent: _Node | None = above
        else:
            letter = mark.text[-1]
            first = letter in "Aa"
            before = mark.text[:-1] + ("" if first else chr(ord(letter) - 1))
            twin = next((x for x in runs if _printed(x.mark) == before), None)
            if twin is None:
                return
            # "17a." belongs to 17, and "2A." stands beside 2.
            parent = twin if letter == "a" else twin.parent
        self._push(_Node(mark, "clause", parent or self.root, number=mark.number, style="decimal"))

    def _last_decimal(self, box: _Node) -> _Node | None:
        node = box
        best = None
        while node.children:
            node = node.children[-1]
            if node.kind == "article":
                inner = [c for c in node.children if c.style == "decimal"]
                if not inner and node.parent is not None and len(node.parent.children) > 1:
                    node = node.parent.children[-2]
            if node.style == "decimal":
                best = node
        return best

    def _skips(self, i: int, mark: _Mark, old: tuple[int, ...], new: tuple[int, ...]) -> bool:
        """Accept a small jump, as when a number was misread, if what was skipped never appears."""
        if new <= old or not (mark.line or mark.word or self._follows(i, (*new[:-1], new[-1] + 1))):
            return False
        depth = next(
            (k for k, (a, b) in enumerate(zip(old, new, strict=False)) if a != b),
            min(len(old), len(new)),
        )
        if depth == len(old):
            return len(new) == len(old) + 1 and (
                new[-1] <= 3 or (mark.line and self._follows(i, (*new[:-1], new[-1] + 1)))
            )
        jump = new[depth] - old[depth]
        if not 1 <= jump <= 4 or len(new) > depth + 2:
            return False
        if jump > 1:
            return not any(
                self._follows(i, (*new[:depth], k)) for k in range(old[depth] + 1, new[depth])
            )
        return len(new) == depth + 1 or new[-1] <= 3

    def _add_decimal(self, mark: _Mark, node: _Node) -> None:
        n = mark.number
        at: _Node | None = node
        while (
            at is not None
            and at.style == "decimal"
            and not (len(at.number) < len(n) and n[: len(at.number)] == at.number)
        ):
            previous = at
            at = at.parent
            # Numbers inside brackets belong to another list than numbers outside.
            while (
                at is not None
                and at.style not in {"decimal", "root", "article", ""}
                and at.kind == "clause"
            ):
                probe: _Node | None = at
                while (
                    probe is not None
                    and probe.style not in {"decimal", "root"}
                    and probe.kind == "clause"
                ):
                    probe = probe.parent
                if probe is None or probe.style != "decimal" or len(previous.number) == 1:
                    break
                at = probe
            if at is not None and at.style == "decimal" and len(previous.number) == 1:
                break  # the list started again at 1 inside another clause
        self._push(_Node(mark, "clause", at or self.root, number=n, style="decimal"))

    def _listed(self, i: int, mark: _Mark) -> None:
        depth = self.stack.index(self._container())
        open_ = [
            n
            for n in self.stack[depth:]
            if n.style and n.style[0] in "(1aAiI" and n.style != "article"
        ]
        fits: list[tuple[int, _Node | None, str, int]] = []
        for reading, value in mark.readings:
            style = f"({reading}" if mark.kind == "bracket" else reading
            for back, node in enumerate(reversed(open_)):
                if (
                    mark.own
                    and not node.mark.own
                    and any(
                        n.mark.own and n.style == style and n.value + 1 == value
                        for n in open_[: len(open_) - 1 - back]
                    )
                ):
                    continue  # "(b)" after "(a) ... either (a) this or (b) that."
                if node.mark.kind == mark.kind and node.style == style:
                    if value == node.value + 1:
                        fits.append((back, node, style, value))
                    elif (
                        node.value + 1 < value <= node.value + 3
                        and mark.line
                        and not self._ahead(i, style, node.value + 1, value)
                    ):
                        fits.append((back + 20, node, style, value))
                    break
            if value == 1 and (
                self._starts_list(i, style)
                or self._after_number(i)
                or (mark.line and (mark.kind == "bracket" or _is_loud(self.text, mark.end)))
            ):
                fits.append((10 if not self._starts_list(i, style) else 5, None, style, value))
        if all(node is None for _, node, _, _ in fits) and (closed := self._closed_letter(mark)):
            _, _, style, value = closed
            letter = self._next_at(i, style, value + 1)
            # "I. General" after "H. Taxes" is the letter, unless "II." comes before "J."
            if all(letter <= self._next_at(i, f[2], f[3] + 1) for f in fits):
                fits = [closed]
        if not fits:
            return
        if len(fits) > 1 and self._carries_on(mark, fits):
            fits = [f for f in fits if f[1] is not None and f[1].style[-1:] in "aA" and f[3] > 1]
        if len(fits) > 1:
            fits.sort(key=lambda f: (self._next_at(i, f[2], f[3] + 1), f[0]))
        back, sibling, style, value = fits[0]
        if sibling is None:
            same = next((n for n in open_ if n.style == style and n.mark.kind == mark.kind), None)
            if same is not None and same.mark.own and not mark.own and not mark.line:
                same = None  # a list inside the sentence, lettered like the clauses around it
            parent: _Node | None = same.parent if same is not None else self.stack[-1]
        else:
            parent = sibling.parent
        parent = parent or self.root
        base = parent if parent.kind == "clause" and parent.style != "root" else None
        node = _Node(
            mark,
            "clause",
            parent,
            number=base.number if base else (),
            marks=(*(base.marks if base else ()), mark.text),
            style=style,
            value=value,
            confidence=1.0 if back < 10 else 0.7,
        )
        self._push(node)

    def _closed_letter(self, mark: _Mark) -> tuple[int, _Node, str, int] | None:
        """Find the "A. Goods" that "B. Works" follows, past the list 1, 2, 3 under A."""
        if mark.kind != "letter" or not mark.line or not mark.text.isupper():
            return None
        for node in reversed(self._container().children[-40:]):
            for style, value in mark.readings:
                if node.style == style and style[0] == "A":
                    return (0, node, style, value) if value == node.value + 1 else None
        return None

    def _carries_on(self, mark: _Mark, fits: list[tuple[int, _Node | None, str, int]]) -> bool:
        """Whether "(i)" on a new line is the letter after "(h)", not the start of a list."""
        letter = any(
            node is not None and node.mark.line and style[-1:] in "aA" and value > 1
            for _, node, style, value in fits
        )
        return (
            letter
            and mark.line
            and mark.kind == "bracket"
            and _before(self.text, mark.start) == "."
        )

    def _after_number(self, i: int) -> bool:
        """Whether only a dash stands between a clause number and this: "4.—(1.) The"."""
        mark, before = self.marks[i], self.marks[i - 1] if i else None
        return (
            before is not None
            and before.kind == "decimal"
            and mark.kind == "bracket"
            and re.fullmatch(r"[ \t\xa0.]*[-–—]?[ \t\xa0]*", self.text[before.end : mark.start])
            is not None
        )

    def _next_at(self, i: int, style: str, value: int) -> int:
        """Index of the next mark with this reading, or a large number."""
        found = self.brackets.get((style.lstrip("("), value), [])
        want = "bracket" if style[0] == "(" else "letter"
        for k in range(bisect.bisect_right(found, i), len(found)):
            if self.marks[found[k]].start - self.marks[i].start > _FAR:
                break
            if self.marks[found[k]].kind == want:
                return found[k]
        return 1 << 30

    def _ahead(self, i: int, style: str, low: int, high: int) -> bool:
        here = self._next_at(i, style, high + 1)
        return any(self._next_at(i, style, v) < here for v in range(low, high))

    def _starts_list(self, i: int, style: str) -> bool:
        """Whether a second item follows before the list would have to start again."""
        second = self._next_at(i, style, 2)
        return second < 1 << 30 and second <= self._next_at(i, style, 1)


def _open_list(runs: Sequence[_Node]) -> _Node | None:
    """Return the item of a "1, 2, 3" list that is open inside another numbered clause."""
    for i in range(len(runs) - 1, 0, -1):
        if len(runs[i].number) == 1:
            return runs[i]
    return None


def _printed(mark: _Mark) -> str:
    """Return the number alone: "5.1" for "Section 5.1."."""
    return mark.text.strip(".) ").split()[-1]


def _succeeds(old: tuple[int, ...], new: tuple[int, ...]) -> bool:
    if new in {(*old, 1), (*old, 0)}:
        return True
    for k in range(len(old)):
        up = (*old[:k], old[k] + 1)
        if new in {up, (*up, 1), (*up, 0)}:
            return True
    return False


def _finish(node: _Node, end: int) -> None:
    stack = [(node, end)]
    while stack:
        here, stop = stack.pop()
        here.end = stop
        kids = here.children
        for kid, after in zip_longest(kids, kids[1:]):
            stack.append((kid, after.mark.start if after else stop))


def _attachment_name(mark: _Mark) -> str:
    word = mark.word
    m = _ATTACHMENT.match(mark.text) or _PART.match(mark.text)
    ident = m["id"] if m and m["id"] else ""
    return f"{word.capitalize()} {ident}".strip()


def _drop_filing_header(text: str, marks: list[_Mark]) -> list[_Mark]:
    """Drop the "Exhibit 10.1" an agreement was filed under, as it is not inside an exhibit."""
    for mark in marks[:3]:
        if mark.kind in {"article", "decimal"}:
            break  # the agreement has begun
        if mark.kind == "attachment" and mark.word == "exhibit":
            before = text[: mark.start].strip()
            if len(before) < 200 and re.search(r"\d{1,2}(?:\.|-|\(|$)|[A-Z]$", mark.text):
                name = _attachment_name(mark).lower()  # often printed again above the signatures
                own = re.search(
                    rf"\b(?:in|to|as|at|see|under)[ \t\xa0]+{re.escape(name)}(?![\w.-]*\w)",
                    text[mark.end :],
                    re.IGNORECASE,
                )  # the agreement has an exhibit with the same name
                return [
                    m
                    for m in marks
                    if m is not mark
                    and (own or m.kind != "attachment" or _attachment_name(m).lower() != name)
                ]
        if mark.start > 4000:
            break
    return marks


def _twin_key(mark: _Mark) -> tuple[str, object]:
    if mark.kind in {"attachment", "part"}:
        return mark.kind, _attachment_name(mark).lower()
    return "n", mark.number


def _gaps(text: str, marks: list[_Mark]) -> list[int]:
    ends = [m.start for m in marks[1:]] + [len(text)]
    return [end - m.start for m, end in zip(marks, ends, strict=False)]


def _contents_end(text: str, marks: list[_Mark], first: int) -> int:
    """Return where the table of contents that opens at ``first`` ends, or ``first`` if none does.

    Its entries come close together, and each has a twin later in the document.
    """
    gap = _gaps(text, marks)
    last = {_twin_key(m): i for i, m in enumerate(marks) if m.kind not in {"bracket", "letter"}}
    opening = _twin_key(marks[first])
    end = -1
    run = repeats = 0
    for i in range(first, len(marks)):
        mark = marks[i]
        if mark.kind in {"bracket", "letter", "part"}:
            continue
        if mark.start > max(12_000, len(text) // 4):
            break
        if run >= 3 and (_twin_key(mark) == opening or mark.number == (1,)):
            break  # the body begins
        again = last[_twin_key(mark)] > i and gap[i] < 220
        run += 1
        repeats += again
        if run >= 4 and repeats >= 0.8 * run and again:
            end = i
    if repeats < 4 or end < 0 or not _looks_like_contents(text, marks[first : end + 2]):
        return first
    # The body starts where the count starts again.
    starts = {opening, ("n", (1,)), ("n", (1, 1))}
    end += 1
    while (
        end + 1 < len(marks)
        and _twin_key(marks[end]) not in starts
        and gap[end] < 1500
        and last.get(_twin_key(marks[end]), end) > end
        and _twin_key(marks[end + 1]) in starts
    ):
        end += 1
    return end


def _new_page(text: str, mark: _Mark) -> bool:
    """Whether a page break stands just above, with at most a stamp or a header between."""
    return bool(
        re.search(
            r"\n[ \t\r]*\n[ \t\r]*\n[ \t\r]*\n\s*(?:[^\n]{1,60}\n\s*)?$",
            text[max(0, mark.start - 90) : mark.start],
        )
    )


_SHORT_TEXT = re.compile(r"\S[ \t\r]*\n[ \t\r]*\n[^\n]*\w[^\n]*\.\s*\Z")


def _drop_contents(text: str, marks: list[_Mark]) -> tuple[list[_Mark], list[_Mark]]:
    """Set aside a table of contents and any list of attachments."""
    listed: list[_Mark] = []
    first = 0
    tries = 0
    while first < len(marks) and marks[first].start < 20_000 and tries < 12:
        mark = marks[first]
        if mark.kind not in {"bracket", "letter", "part"} and (
            not tries or mark.number in {(1,), (1, 1)}
        ):
            tries += 1
            end = _contents_end(text, marks, first)
            listed += [m for m in marks[first:end] if m.kind == "attachment"]
            marks = marks[:first] + marks[end:]
            if end > first:
                continue
        first += 1
    gap = _gaps(text, marks)
    # A list of attachments: several names in a row with only a title each.
    drop: set[int] = set()
    i = 0
    where = [k for k, m in enumerate(marks) if m.kind == "attachment"]
    names = [_attachment_name(marks[k]).lower() for k in where]
    while i < len(where):
        j = i
        while j + 1 < len(where) and where[j + 1] == where[j] + 1 and gap[where[j]] < 260:
            j += 1
        if j > i and not (i > 0 and _carries_on(text, marks, where[i - 1], where[i])):
            later = set(names[j + 1 :])
            for k in range(i, j + 1):
                rest = text[marks[where[k]].end : marks[where[k]].start + gap[where[k]]].strip(
                    " \n\t.-–—:_*"
                )
                own_page = k < j and (
                    re.search(
                        r"\n\s*\n\s*\n\s*$",
                        text[max(0, marks[where[k]].start - 12) : marks[where[k]].start],
                    )
                    or (_new_page(text, marks[where[k]]) and _new_page(text, marks[where[k + 1]]))
                )
                here = marks[where[k]]
                if (
                    j == i + 1
                    and k == i
                    and names[k] not in later
                    and (marks[where[j + 1]].start if j + 1 < len(where) else len(text))
                    > marks[where[j]].start + 600
                    and re.search(
                        r"\S[^\n]*\n\s*\n\s*\S", text[here.end : here.start + gap[where[k]]]
                    )
                ):
                    continue  # a short one before a long one is no list
                if (
                    names[k] not in later
                    and here.start > len(text) // 2
                    and _blank_line(text, here.start)
                ):
                    continue  # a short one near the end, such as a form still to be filled in
                if names[k] not in later and _SHORT_TEXT.search(
                    text[here.end : here.start + gap[where[k]]]
                ):
                    continue  # a title, then a sentence of its own
                if (
                    names[k] in later
                    or (k < j and not own_page)
                    or not rest
                    or _restarts(marks, where[k])
                ):
                    drop.add(where[k])
        i = j + 1
    listed += [marks[k] for k in sorted(drop)]
    return [m for k, m in enumerate(marks) if k not in drop], listed


def _carries_on(text: str, marks: list[_Mark], a: int, b: int) -> bool:
    """Whether attachment B, a title alone, comes right after an attached Exhibit A."""
    one, two = (_attachment_name(marks[k]).rsplit(" ", 1) for k in (a, b))
    if one[0] != two[0] or len(one) != 2 or len(two) != 2:
        return False
    if len(one[1]) == len(two[1]) == 1 and one[1].isalpha():
        follows = ord(two[1]) - ord(one[1]) == 1
    else:
        x, y = number(one[1]), number(two[1])
        follows = x is not None and y is not None and x[:-1] == y[:-1] and y[-1] - x[-1] == 1
    body = marks[b].start - marks[a].end
    return follows and body > 400 and _blank_line(text, marks[b].start)


def _looks_like_contents(text: str, marks: list[_Mark]) -> bool:
    """Whether there is a "contents" title above, or page numbers behind the entries."""
    if re.search(
        r"\b(?:contents|index)\b|\b(?:schedules|exhibits|annexes|appendices)\s*:?\s*$",
        text[max(0, marks[0].start - 400) : marks[0].start],
        re.IGNORECASE,
    ):
        return True
    paged = sum(
        bool(re.search(r"(?:\s|\.)\d{1,3}\s*$", text[a.end : b.start])) for a, b in pairwise(marks)
    )
    return paged >= 0.5 * (len(marks) - 1)


def _restarts(marks: list[_Mark], i: int) -> bool:
    """Whether the main body, not this attachment, is what follows."""
    seen = any(m.kind in {"article", "decimal"} for m in marks[:i])
    return not seen and any(
        m.kind in {"article", "decimal"} and m.number[:1] == (1,) for m in marks[i + 1 : i + 4]
    )


_HEADING_END = re.compile(r"[.:]\s|[.:]?\s*(?:\n|$)|\s{3,}|\t|\s[-–—]\s")


def _heading(text: str, start: int, end: int) -> Range | None:
    """Find the run-in or stand-alone heading after a number, if there is one."""
    while start < end and (text[start].isspace() or text[start] in ".:-–—_*"):
        start += 1
    window = text[start : min(end, start + 130)]
    m = _HEADING_END.search(window)
    title = window[: m.start()] if m else (window if start + len(window) == end else "")
    title = title.rstrip(" .:_*")
    if not title or not title[0].isalpha() or len(title) > 110:
        return None
    words = re.findall(r"[A-Za-z][\w’'-]*", title)
    small = {
        "and",
        "or",
        "of",
        "the",
        "to",
        "in",
        "for",
        "by",
        "with",
        "on",
        "a",
        "an",
        "from",
        "as",
        "at",
        "not",
        "upon",
        "no",
    }
    big = [w for w in words if w.lower() not in small]
    if not big or not title[0].isupper() or len(words) > 14:
        return None
    if re.match(r"(?:In|For|As|The following)\b", title) and re.search(r"\bthis\b|follow", title):
        return None  # "In this Agreement:" leads into a list
    if words[-1].lower() in small - {"on", "in", "not"} | {
        "that",
        "if",
        "agree",
        "shall",
        "will",
    } or title.split()[0] in {"If", "Where", "When", "Subject"}:
        return None
    capital = sum(w[0].isupper() for w in big)
    alone = bool(m and "\n" in m[0]) or start + len(title) >= end - 2
    if capital >= 0.7 * len(big) or (
        alone and len(words) <= 8 and not re.search(r"\b(?:shall|will|may|is|are|means)\b", title)
    ):
        return start, start + len(title)
    return None


@dataclass(slots=True)
class Outline:
    """The clauses of a document, with quick lookup by position."""

    clauses: list[Clause]
    listed: list[tuple[str, Range]] = field(
        default_factory=list
    )  # attachments named in a list but maybe not included
    by_id: dict[str, Clause] = field(default_factory=dict)
    children: dict[str | None, list[Clause]] = field(default_factory=dict)
    titles: list[Range] = field(
        default_factory=list
    )  # places that look like citations but name the thing itself
    text: str = ""
    _starts: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.clauses.sort(key=lambda c: (c.start, -c.end))
        self.by_id = {c.id: c for c in self.clauses}
        for clause in self.clauses:
            self.children.setdefault(clause.parent, []).append(clause)
        self._starts = [c.start for c in self.clauses]

    def at(self, pos: int) -> Clause | None:
        """Return the innermost clause that contains this position."""
        i = bisect.bisect_right(self._starts, pos) - 1
        here = self.clauses[i] if i >= 0 else None
        while here is not None and pos >= here.end:
            here = self.by_id.get(here.parent or "")
        return here

    def chain(self, clause: Clause | None) -> list[Clause]:
        """Return the clause and everything that contains it, innermost first."""
        out = []
        while clause is not None:
            out.append(clause)
            clause = self.by_id.get(clause.parent or "")
        return out

    def container(self, clause: Clause | None) -> Clause | None:
        """Return the attachment that contains this clause, or ``None`` in the main body."""
        return next((c for c in self.chain(clause) if c.kind == "attachment"), None)


def _full(number_text: str, marks: Iterable[str]) -> str:
    return number_text + "".join(f"({m})" for m in marks)


# "Signed by the parties" on a line of its own: the last clause is over.
_SIGNED_LINE = Scanner(
    r"(?<=[.;:\n])[^\S\n]{0,40}\n[^\S\n]{0,40}(?:(?:Signed|SIGNED)\s(?:(?i:by|for|at|in|on\sbehalf|as\sa\sdeed)\b)"
    r"|(?:Executed|EXECUTED)\s(?i:by|as|on\sbehalf)\b|(?i:in\switness\swhereof)\b)"
)


_SIGNATURES = re.compile(
    r"\W*(?:signator(?:y|ies)|signatures?|signing|execution)\W*", re.IGNORECASE
)


def _before_signing(text: str, node: _Node, signed: list[int]) -> int:
    """Return where a clause ends, which is before the signatures under it."""
    if node.kind in {"attachment", "part"}:
        return node.end
    last = node.children[-1] if node.children else node
    i = bisect.bisect_right(signed, last.mark.end)
    if i == len(signed) or signed[i] >= node.end:
        return node.end
    if _SIGNATURES.fullmatch(text, last.mark.end, signed[i]):
        return node.end  # "22. Signatories" holds the signatures
    return signed[i]


def outline_text(text: str, mentions: Sequence[Mention]) -> Outline:
    """Work out the clauses of a plain text contract."""
    every = _Collector(text, mentions).collect()
    marks, listed = _drop_contents(text, _drop_filing_header(text, every))
    root = _Builder(text, marks).build()
    _finish(root, len(text))
    clauses: list[Clause] = []
    ids: dict[int, str] = {}
    printed: dict[int, str] = {}
    stack = list(reversed(root.children))
    signed = [m.start() for m in _SIGNED_LINE.finditer(text)]
    while stack:
        node = stack.pop()
        id_ = f"c{len(clauses) + 1}"
        ids[id(node)] = id_
        mark = node.mark
        if node.kind in {"attachment", "part"}:
            full = _attachment_name(mark)
            label = mark.text
        elif node.kind == "article":
            label = full = mark.text
            word = "Section" if mark.word == "letter" else "Article"
            full = f"{word} {mark.text.split()[-1]}"
        elif node.style == "decimal":
            label = mark.text.strip(".")
            full = label.split()[-1]
        else:
            label = f"({mark.text})" if mark.kind == "bracket" else text[mark.start : mark.end]
            base = node.parent
            while (
                base is not None and base.kind == "clause" and base.style not in {"decimal", "root"}
            ):
                base = base.parent
            stem = printed.get(id(base), "") if base is not None and base.style == "decimal" else ""
            full = _full(stem, node.marks)
        printed[id(node)] = full
        first = node.children[0].mark.start if node.children else node.end
        clauses.append(
            Clause(
                id=id_,
                kind=node.kind,
                label=label,
                full=full,
                start=mark.start,
                end=_trim(text, mark.end, _before_signing(text, node, signed)),
                label_end=mark.end,
                parent=ids.get(id(node.parent)),
                number=node.number,
                marks=node.marks,
                heading=_heading(text, mark.end, first),
                confidence=node.confidence if mark.line else min(node.confidence, 0.9),
            )
        )
        stack.extend(reversed(node.children))
    kept = {c.start for c in clauses}
    titles = [
        (m.start, m.end)
        for m in every
        if m.start in kept or m.kind == "attachment" or (m.kind == "article" and m.line)
    ]
    return Outline(
        clauses, [(_attachment_name(m), (m.start, m.end)) for m in listed], titles=titles, text=text
    )


def _trim(text: str, low: int, end: int) -> int:
    while end > low and text[end - 1].isspace():
        end -= 1
    return end


# --- documents from the Word and PDF readers ---------------------------------

_ATTACHMENT_LABEL = re.compile(
    r"\s*(" + "|".join(sorted(ATTACHMENTS)) + r"|annexure|part)\b\s*(.*)", re.IGNORECASE
)


def outline_document(document: Any) -> Outline | None:
    """Take the clauses a reader already worked out, or ``None`` if it found no numbers.

    ``document`` needs ``text`` and ``blocks``. Each block needs ``id``,
    ``start``, ``end``, ``parent`` and ``label``; ``title``, ``confidence`` and
    the place where the label ends are used when present. Contents entries are left out.
    """
    text: str = document.text
    blocks = [
        b
        for b in document.blocks
        if getattr(b, "kind", "") not in {"toc_entry", "header", "footer", "comment"}
    ]
    if not any(getattr(b, "label", None) for b in blocks):
        return None
    ends = {b.id: b.end for b in blocks}
    parents = {b.id: b.parent for b in blocks}
    for block in reversed(blocks):
        up, hops = block.parent, 0
        while up is not None and hops < 50:
            ends[up] = max(ends.get(up, 0), block.end)
            up, hops = parents.get(up), hops + 1
    labelled = {b.id for b in blocks if getattr(b, "label", None)}
    clauses = []
    for block in blocks:
        label = getattr(block, "label", None)
        if not label:
            continue
        up = block.parent
        while up is not None and up not in labelled:
            up = parents.get(up)
        label_end = getattr(label, "end", None) or block.start
        if label_end == block.start and text.startswith(label.text, block.start):
            label_end += len(label.text)
        kind: ClauseKind = "clause"
        full = getattr(label, "full", "") or label.text
        num: tuple[int, ...] = ()
        marks: tuple[str, ...] = ()
        if m := _ATTACHMENT_LABEL.fullmatch(label.text):
            word = m[1].lower().removesuffix("ure")
            kind = "part" if word == "part" else "attachment"
            full = f"{word.capitalize()} {m[2].strip()}".strip()
        else:
            bare = re.sub(r"^\s*(?:article|section|clause)\s+", "", full, flags=re.IGNORECASE)
            if re.match(r"\s*article\b", label.text, re.IGNORECASE):
                kind = "article"
            head, marks = split_label(bare)
            num = number(head) or ()
            if head and not num and letters(head) is not None:
                marks = (head, *marks)
        title = getattr(block, "title", None)
        if title is None and getattr(block, "kind", "") == "heading":
            title = (label_end, block.end)
        heading = _strip(text, *title) if title else _heading(text, label_end, block.end)
        clauses.append(
            Clause(
                id=str(block.id),
                kind=kind,
                label=label.text,
                full=full,
                start=block.start,
                end=_trim(text, label_end, ends[block.id]),
                label_end=label_end,
                parent=up,
                number=num,
                marks=marks,
                heading=heading,
                confidence=float(getattr(block, "confidence", None) or 1.0),
            )
        )
    titles = [(c.start, c.label_end) for c in clauses]
    entries = _entries(clauses)
    return Outline(
        [c for c in clauses if c.id not in entries],
        [(c.full, (c.start, c.label_end)) for c in clauses if c.id in entries],
        titles=titles,
        text=text,
    )


def _entries(clauses: Sequence[Clause]) -> set[str]:
    """Lines of a list of schedules: a title alone, and the same title comes again later."""
    parents = {c.parent for c in clauses}
    same: dict[str, list[Clause]] = {}
    for c in clauses:
        if c.kind == "attachment" and c.parent is None:
            same.setdefault(c.full.lower(), []).append(c)
    out: set[str] = set()
    for group in same.values():
        kept = max(group, key=lambda c: (c.end - c.start > 1000, c.start))
        for c in group:
            if c is not kept and c.id not in parents and c.end - c.start < 250:
                out.add(c.id)
    return out


def _strip(text: str, start: int, end: int) -> Range | None:
    while start < end and text[start].isspace():
        start += 1
    end = _trim(text, start, end)
    return (start, end) if start < end else None
