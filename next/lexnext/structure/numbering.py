# ruff: noqa: RUF001
# SPDX-License-Identifier: MIT
"""The numbered structure of a contract, worked out from its text.

Plain text says nothing about structure except the numbers themselves, and many
contracts arrive as a few very long lines with "2. Licence. (a) The" in the
middle of them. So a number is accepted only when it continues a sequence that
is already open, or starts one that is later continued. "Within 5 days" and
"under Section 3.1" do neither.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise, zip_longest
from typing import Literal

from .counts import DECIMAL, looks_dated, starts_count
from .labels import number, readings, repeats_a_word
from .mentions import NOT_IDS, Mention

type Range = tuple[int, int]
type ClauseKind = Literal["article", "clause", "attachment", "part", "recital"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Clause:
    """A numbered provision or an attachment. The range covers its sub-clauses."""

    id: str
    kind: ClauseKind
    label: str  # as printed: "(b)", "5.1", "ARTICLE IV", "Schedule 2"
    full: str  # as cited from the top of its container: "5.1(b)"
    start: int
    end: int
    label_end: int  # where the label stops and the text begins
    parent: str | None = None
    number: tuple[int, ...] = ()  # (5, 1) for "5.1", "5.01" and "Section 5.1"
    marks: tuple[str, ...] = ()  # ("b", "ii") for the bracketed part of "5.1(b)(ii)"
    heading: Range | None = None
    confidence: float = 1.0


_ATTACHMENT = re.compile(
    r"(?<![\w-])(?P<word>EXHIBIT|SCHEDULE|ANNEX(?:URE)?|APPENDIX|ATTACHMENT|ADDENDUM"
    r"|Exhibit|Schedule|Annex(?:ure)?|Appendix|Attachment|Addendum)"
    r"(?:[ \t\xa0]+(?:(?i:No\.?"
    r"|Number)[ \t]*)?[\"“'‘]?(?P<id>\d{1,3}(?:[.-]\d{1,3})*[A-Z]?(?:\([a-z0-9]{1,3}\))*"
    r"|[IVX]{1,5}(?!\w)"
    r"|[A-Z]{1,2}(?:[.-]?\d{1,3})*(?:-[A-Z])?|(?i:one|two|three|four|five|six|seven|eight|nine"
    r"|ten))[\"”'’]?(?![\w]))?"
)
_PART = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<word>PART|Part)[ \t\xa0]+(?P<id>[A-Z]|\d{1,2}"
    r"|[IVX]{1,5})(?!\w)(?![.,;] ?[a-z])"
)
_NAMED = re.compile(
    r"(?<![\w-])(?:(?P<word>ARTICLE|Article|SECTION|Section|CLAUSE|Clause)[ \t\xa0]+"
    r"|(?P<sign>§)[ \t\xa0]*(?=\d))"
    r"(?P<id>\d{1,4}(?:\.\d{1,4})*|[IVXL]{1,7}(?:\.\d{1,2})?(?!\w|\.\d)"
    r"|(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen"
    r"|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty(?:-\w+)?)(?!\w))"
    r"(?:\.(?=[A-Z][a-z]{2})|[.:]?(?![\w(]))"  # also "Section 4.Transfer"
)
_BRACKET = re.compile(
    r"(?<![\w)(])\((?P<id>[a-z]{1,2}|[ivxl]{3,6}|[A-Z]{1,2}|[IVXL]{3,6}|\d{1,2}"
    r"|([a-z])\2\2)\)(?!\()"
)
_LETTERED = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<id>[A-Za-z]|[IVXL]{1,6}|[ivxl]{1,6})(?P<close>[.)])(?=[ \t\xa0])"
)
# "...; and   C. In press releases": lettered items in the middle of a long line.
_INLINE_LETTER = re.compile(
    r"(?:(?<=[.:;]\s)|(?<=[ \xa0]{2})|(?<=; and )"
    r"|(?<=; or ))(?P<id>[A-Z])\.(?=[ \xa0]{1,4}[A-Z\"“][\w’']*[ ,.])"
)
# "Transfer. a) The Holder may ... b) The Company shall": the same with one bracket.
_INLINE_CLOSED = re.compile(
    r"(?:(?<=[.:;,]\s)|(?<=\w\s)(?=[b-z]\) (?:[A-Z][\w’'-]*[ ,]*){1,6}\.))"  # or after a footer
    r"(?P<id>[a-z])\)(?=[ \xa0]{1,4}[\w\"“])"
)
# "in the event that: a. the Term expires;" where "b." follows.
_INLINE_DOTTED = re.compile(
    r"(?:(?<=[.:;]\s)|(?<=; or )|(?<=; and ))(?P<id>[a-h])\.(?=[ \xa0]{1,4}[A-Za-z][\w’']*[ ,])"
)
_OF_A_LAW = 100  # "§ 457.139" is a regulation and no clause of a contract
_DOTTED_REACH = 4000  # characters from one such letter to the next
# "2A." or "5.1A" or "2A.1" at the start of a line, for a clause added later.
_INSERTED = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<id>\d{1,3}(?:\.\d{1,3})*[A-Z](?:\.\d{1,3})*)[.)]?"
    r"(?=[ \t\xa0]+[A-Z\"“(\[])"
)
# "6.A" at the start of a line, which counts like 6.1.
_LETTER_AFTER_DOT = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<id>(?P<main>\d{1,2})\.(?P<letter>[A-Z]))\.?"
    r"(?=[ \t\r\xa0]*\n|[ \t\xa0]+[A-Z\"“(\[])"
)
_RATIO = re.compile(r"[ \t\r\n]*to[ \t\r\n]+1(?:\.0+)?(?![\w.]*\d)")
_SPACED_DOT = re.compile(r"(?<=\s\s)(?P<id>\d{1,2})[ ]\.(?=[A-Z]{4})")  # "3 .SCHEDULED DOWNTIME"
_CITED = re.compile(
    r"(?:\b(?:sections?|articles?|clauses?|paragraphs?|paras?|items?|parts?|exhibits?"
    r"|schedules?|annex(?:es)?|appendix|rules?|form|no"
    r"|see|as|this|under|in|of|to|and|or|by|with|than|from|page|for|is|are|at|per|through)\.?"
    r"|[-–—&§$£€])\s*$",
    re.IGNORECASE,
)
_NOTE = re.compile(r"[^\n]*\u21a9\ufe0e?[ \t\xa0]*(?:\n|$)")
_STOPS = frozenset('.;:!?)]"”’*_|')
_FILING = re.compile(r"\s*(?:\d+\s+)?(?:EX(?:HIBIT)?[-. ]*)", re.IGNORECASE)
_STRAY = 3  # how many items may break a count that then goes on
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
    word: str = ""
    own: bool = False  # starts a paragraph after a finished sentence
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
    return i < 0 or text[i] in "\n\r\f"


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
        self._decimals()
        self._brackets()
        self._letters()
        self._inserted()
        # New wording that an amendment quotes is numbered for the other document.
        self.marks = [m for m in self.marks if not _after_quote(self.text, m.start)]
        # A web page's footnotes are numbered too, and end with a link back to the text.
        self.marks = [m for m in self.marks if not (m.line and _NOTE.match(self.text, m.end))]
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
        for m in _ATTACHMENT.finditer(text):
            if (
                re.search(r"\b(?:hereto|attached) as\s*$", text[max(0, m.start() - 20) : m.start()])
                or m["id"] in NOT_IDS
            ):
                continue
            named = _after_owner(text, m)
            line = (
                _line_start(text, m.start())
                or _after_page_number(text, m)
                or named
                or _in_square_brackets(text, m.start())
            )
            upper = m["word"].isupper()
            rest = text[m.end() : m.end() + 60]
            if m["id"] is None:
                eol = re.match(r"[ \t\xa0]*(?:\r?\n|$)", rest)
                if not (line and eol and upper) or m["word"] not in {
                    "SCHEDULE",
                    "APPENDIX",
                    "ANNEX",
                    "ANNEXURE",
                    "ADDENDUM",
                }:
                    continue
            elif self._cited(m.start()):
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
                    and _before(text, m.start()) not in _STOPS | {""}
                    and not _after_page_number(text, m)
                    and not named
                    and not _in_square_brackets(text, m.start())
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
        last = 0
        for m in _NAMED.finditer(text):
            line = _line_start(text, m.start())
            word = m["word"] or "section"
            value = number(m["id"] if not m["id"].islower() else "")
            if value is None or self._cited(m.start()):
                continue
            if m["sign"] and (
                not (line and _blank_line(text, m.start())) or max(value) >= _OF_A_LAW
            ):
                continue  # in a sentence, where a line break may put it first, or of a law
            alone = line and re.match(r"[ \t\xa0]*(?:\r?\n|$)", text[m.end() : m.end() + 20])
            if not (
                alone
                or _opens_text(text, m.end())
                or re.match(
                    r"\s*[-–—:]| \.[ \t]+[A-Z]|[ \t]+(?:19|20)\d\d [A-Z]",
                    text[m.end() : m.end() + 12],
                )
            ):
                continue
            prior = _before(text, m.start())
            if not (
                prior in _STOPS
                or prior == ""
                or word.isupper()
                or (line and (_blank_line(text, m.start()) or _under_title(text, m.start())))
                # "Appendix C2 Section 3.Transfer. a)": a page footer stands before it.
                or (value == (last + 1,) and m[0].endswith(".") and _is_run_in(text, m.end()))
            ):
                continue
            if not line and _CITED.search(text[max(0, m.start() - 16) : m.start()]):
                continue
            last = value[0]
            kind = "article" if word.lower() == "article" and len(value) == 1 else "decimal"
            self.marks.append(
                _Mark(
                    m.start(),
                    m.end(),
                    kind,
                    m[0].rstrip(".: "),
                    value,
                    line=line,
                    word=word.lower(),
                )
            )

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
            if len(value) > 1 and m["close"] and not (line and _blank_line(text, m.start())):
                continue
            if line and len(value) == 2 and _RATIO.match(text, m.end()):
                continue  # "a ratio of not more than\n7.60 to 1.00"
            if line and re.match(r"[;,][ \t\r]*(?:\n|$)", text[m.end() : m.end() + 20]):
                continue  # the end of "as set out in paragraph\n5.1;"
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
        for m in _LETTER_AFTER_DOT.finditer(text):
            if not self._cited(m.start("id")):
                value = (int(m["main"]), ord(m["letter"]) - ord("A") + 1)
                self.marks.append(
                    _Mark(m.start("id"), m.end(), "decimal", m["id"], value, line=True)
                )
        for mark in self.marks:
            if mark.kind == "decimal":
                mark.loud = _is_loud(text, mark.end)

    def _brackets(self) -> None:
        text = self.text
        for m in _BRACKET.finditer(text):
            if self._cited(m.start(), inside=False) or repeats_a_word(text, m.start()):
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
                        own=line and _own_paragraph(text, m.start()),
                    )
                )

    def _inserted(self) -> None:
        """Find "2A." and "5.1A", clauses that were added between two others."""
        for m in _INSERTED.finditer(self.text):
            if self._cited(m.start("id")):
                continue
            digits = tuple(int(x) for x in re.findall(r"\d+", m["id"]))
            self.marks.append(_Mark(m.start("id"), m.end(), "inserted", m["id"], digits, line=True))

    def _letters(self) -> None:
        text = self.text
        for m in _LETTERED.finditer(text):
            if self._cited(m.start("id")):
                continue
            if options := readings(m["id"]):
                tag = [(style + m["close"], value) for style, value in options]
                self.marks.append(
                    _Mark(m.start("id"), m.end(), "letter", m["id"], readings=tag, line=True)
                )
        for pattern, close in ((_INLINE_LETTER, "."), (_INLINE_CLOSED, ")")):
            for m in pattern.finditer(text):
                if not self._cited(m.start()) and not _line_start(text, m.start()):
                    tag = [(style + close, value) for style, value in readings(m["id"])]
                    self.marks.append(_Mark(m.start(), m.end(), "letter", m["id"], readings=tag))
        self._dotted_letters()

    def _dotted_letters(self) -> None:
        """Find "a." and what follows it inside a line, if at least "a." and "b." are there."""
        text = self.text
        places = [(m.start("id"), m["id"], True) for m in _INLINE_DOTTED.finditer(text)]
        inline = {at for at, _, _ in places if not _line_start(text, at)}
        if not inline:
            return
        for m in _LETTERED.finditer(text):
            if m["close"] == "." and m["id"] in "bcdefgh":
                places.append((m.start("id"), m["id"], False))
        places.sort()
        seen: dict[str, int] = {}  # where each letter stood last
        firsts: list[int] = []
        for at, letter, _ in places:
            if letter == "a":
                seen = {"a": at}
                continue
            before = seen.get(chr(ord(letter) - 1))
            if before is None or at - before > _DOTTED_REACH:
                continue
            seen[letter] = at
            if letter == "b":
                firsts.append(before)
            if at in inline:
                firsts.append(at)
        for at in firsts:
            if at in inline and not self._cited(at):
                tag = [(style + ".", value) for style, value in readings(text[at])]
                self.marks.append(_Mark(at, at + 2, "letter", text[at], readings=tag))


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


def _is_run_in(text: str, pos: int) -> bool:
    """Whether a short title in capitalised words follows, ended by a full stop."""
    return bool(
        re.match(
            r"[ \xa0]?[A-Z][\w’'-]*(?:,? (?:of|and|or|the|to|for|in|[A-Z][\w’'-]*)){0,8}\.",
            text[pos : pos + 100],
        )
    )


def _is_loud(text: str, pos: int) -> bool:
    """Whether a title in capitals starts here."""
    title = re.sub(
        r"[^A-Za-z]", "", re.split(r"[.:\n]", text[pos : pos + 40].lstrip(" .\t\n"), maxsplit=1)[0]
    )
    return len(title) > 3 and sum(c.isupper() for c in title) > 0.85 * len(title)


def _blank_line(text: str, pos: int) -> bool:
    return (
        bool(re.search(r"\n[ \t\xa0\r]*\n[\s]*$", text[max(0, pos - 60) : pos]))
        or not text[max(0, pos - 60) : pos].strip()
    )


def _own_paragraph(text: str, pos: int) -> bool:
    """Whether a blank line and a finished sentence stand before this, not "; and" or "or"."""
    before = text[max(0, pos - 160) : pos].rstrip()
    return _blank_line(text, pos) and not re.search(r"(?:[;,:]|\b(?:and|or))$", before)


_PROSE = re.compile(r"[\"“']?[A-Z][\w’'-]*(?:[ ,]+[(\w’')-]+){5}")
_UNFINISHED = re.compile(
    r"(?:,|\b(?:and|or|to|of|in|the|by|with|under|from|per|than|clauses?|sections?|articles?|"
    r"paragraphs?|items?|rules?|regulations?|schedules?|versions?))\s*$",
    re.IGNORECASE,
)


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
        self.sections: list[_Node] = []  # numbers such as 5.1, in the attachment that is open
        self.bounds = [i for i, m in enumerate(marks) if m.kind == "attachment"]

    def build(self) -> _Node:
        for i, mark in enumerate(self.marks):
            if mark.kind in {"attachment", "part"}:
                self._attachment(mark)
                self.sections.clear()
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
                before = self.stack[-1]
                self._decimal(i, mark)
                if self.stack[-1] is before:
                    self._resume(i, mark)
                if self.stack[-1] is not before and len(mark.number) > 1:
                    self.sections.append(self.stack[-1])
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
        marks = () if mark.word else (mark.text,)  # "II." has no word before it
        self._push(_Node(mark, "article", box, mark.number, marks, style="article", value=value))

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
        runs = [x for x in self.stack[depth:] if x.style == "decimal"]
        if article is None and self._opens_sections(i, mark, runs):
            self._push(_Node(mark, "clause", box, number=n, style="decimal"))
            return
        # An article resets the stack, but its sections may carry on the count.
        carried = self._last_decimal(box) if article is not None and not runs else None

        # A title in capitals carries on the count whose titles are in capitals.
        nearest = runs[::-1]
        if len(n) == 1:
            nearest.sort(
                key=lambda x: (
                    (bool(mark.word) and x.mark.word != mark.word)
                    or (mark.loud and not x.mark.loud)
                )
            )
        for fits in (_succeeds, lambda old, new: self._skips(i, mark, old, new)):
            for node in nearest:
                if len(n) == 1 and not mark.line and node.mark.word and len(node.number) > 1:
                    continue  # "Section 2.05. Notes. 3. The Loans": 3 is not the next section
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
                if n == (1,) and (list_ := _open_list(runs)) is not None:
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
                # Not inside the last lettered item, such as "(2)" in the list of parties.
                _Node(mark, "clause", box, number=n, style="decimal", confidence=0.6)
            )

    def _opens_sections(self, i: int, mark: _Mark, runs: list[_Node]) -> bool:
        """Whether "SECTION 1." starts the main count after a list such as "1." and "2."."""
        if not (mark.word and mark.line and mark.number == (1,) and runs):
            return False
        if any(x.mark.word for x in runs) or not _opens_text(self.text, mark.end):
            return False
        later = self.decimals.get((2,), [])
        return any(self.marks[k].word == mark.word and self.marks[k].line for k in later if k > i)

    def _resume(self, i: int, mark: _Mark) -> None:
        """Take up the count again after a gap, or after a stray number that broke it."""
        n = mark.number
        if len(n) == 1 and self._titles_a_count(i, mark):
            self.sections.clear()
            box = self._container()
            self._push(_Node(mark, "clause", box, number=n, style="decimal", confidence=0.6))
            return
        if (
            len(n) not in {2, 3}
            or not mark.line
            or mark.weak
            or not _opens_text(self.text, mark.end)
            or _UNFINISHED.search(self.text[max(0, mark.start - 40) : mark.start])
        ):
            return
        highest = max((node.number for node in self.sections), default=(0,))
        near = [m.number for m in self.marks[i + 1 : i + 60] if m.kind == "decimal" and m.line]
        if n <= highest or any(len(k) > 1 and highest < k < n for k in near):
            return
        same = n[0] == highest[0]
        alone = not {(*n[:-1], n[-1] + 1), (n[0] + 1, 1), (n[0] + 1,)} & set(near)
        if not same and alone and not self._opens_paragraph(mark):
            return  # more likely a citation or a figure
        sibling = next((x for x in reversed(self.sections) if x.number[:-1] == n[:-1]), None)
        above = next((x for x in reversed(self.sections) if x.number == n[:-1]), None)
        parent = above or (sibling and sibling.parent) or self._container()
        parent = self._reopen(parent)
        self._push(_Node(mark, "clause", parent, number=n, style="decimal", confidence=0.6))

    def _titles_a_count(self, i: int, mark: _Mark) -> bool:
        """Whether this is a title such as "2 Security" with 2.1 as the next number."""
        if not mark.line or not _blank_line(self.text, mark.start):
            return False
        for k in range(i + 1, len(self.marks)):
            after = self.marks[k]
            if after.kind == "decimal" and after.line:
                return after.number == (*mark.number, 1) and _is_title_like(self.text, mark.end)
        return False

    def _opens_paragraph(self, mark: _Mark) -> bool:
        """Whether a blank line stands before the number and prose, or the title of "5.0", after."""
        rest = self.text[mark.end : mark.end + 200].strip().split("\n", 1)[0]
        prose = mark.number[-1] == 0 or _PROSE.match(rest)
        return _blank_line(self.text, mark.start) and bool(prose)

    def _reopen(self, node: _Node) -> _Node:
        """Make a node the open one again, and return it, or what it is in if it is long closed.

        A few stray items that came after it move inside it, because it now goes on past them.
        """
        chain = [node]
        while chain[0].parent is not None:
            chain.insert(0, chain[0].parent)
        self.stack = [chain[0]]
        for above, here in pairwise(chain):
            place = above.children.index(here)
            later = above.children[place + 1 :]
            if len(later) > _STRAY or any(x.kind != "clause" for x in later):
                break
            del above.children[place + 1 :]
            for stray in later:
                stray.parent = here
            here.children.extend(later)
            self.stack.append(here)
        return self.stack[-1]

    def _insert(self, mark: _Mark) -> None:
        """Place "2A" after 2, "2B" after 2A, and "2A.1" inside 2A."""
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
            before = mark.text[:-1] + ("" if letter == "A" else chr(ord(letter) - 1))
            twin = next((x for x in runs if _printed(x.mark) == before), None)
            if twin is None:
                return
            parent = twin.parent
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
                or (mark.line and (mark.kind == "bracket" or _is_loud(self.text, mark.end)))
            ):
                fits.append((10 if not self._starts_list(i, style) else 5, None, style, value))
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
        base = (
            parent if parent.marks or (parent.kind == "clause" and parent.style != "root") else None
        )
        node = _Node(
            mark,
            "clause",
            parent,
            number=base.number if base and base.kind == "clause" else (),
            marks=(*(base.marks if base else ()), mark.text),
            style=style,
            value=value,
            confidence=1.0 if back < 10 else 0.7,
        )
        self._push(node)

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


def _roman_titles(text: str, marks: list[_Mark]) -> None:
    """Let the titles "I.", "II." and "III." with numbered clauses below them act as articles."""
    run: list[_Mark] = []
    seen: list[int] = []  # how many counts from 1 stood on a line of their own before each title
    counts = 0
    for mark in [*marks, _Mark(len(text), len(text), "attachment", "")]:
        value = next((v for style, v in mark.readings if style == "I."), 0)
        if mark.kind == "letter" and mark.line and value and _blank_line(text, mark.start):
            if value == len(run) + 1 and _opens_text(text, mark.end):
                run.append(mark)
                seen.append(counts)
        elif mark.kind == "decimal" and mark.line and mark.number == (1,):
            counts += 1
        elif mark.kind in {"attachment", "article"}:
            if mark.kind == "attachment" and len(run) > 1 and counts > seen[0]:
                for place, title in enumerate(run, 1):
                    title.kind = "article"
                    title.number = (place,)
            if mark.kind == "article":
                return
            run, seen, counts = [], [], 0


def _open_list(runs: Sequence[_Node]) -> _Node | None:
    """Return the item of a "1, 2, 3" list that is open inside another numbered clause."""
    for i in range(len(runs) - 1, 0, -1):
        if len(runs[i].number) == 1:
            return runs[i]
    return None


def _printed(mark: _Mark) -> str:
    """Return the number alone: "5.1" for "Section 5.1."."""
    return mark.text.strip(".) ").split()[-1].lstrip("§")


def _succeeds(old: tuple[int, ...], new: tuple[int, ...]) -> bool:
    if new == (*old, 1):
        return True
    for k in range(len(old)):
        up = (*old[:k], old[k] + 1)
        if new in {up, (*up, 1)}:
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


def _after_owner(text: str, m: re.Match[str]) -> bool:
    """Whether only a name stands before it: "Acme Co., Schedule C—Depositories"."""
    at = text.rfind("\n", 0, m.start()) + 1
    return (
        m.start() - at < 80
        and re.fullmatch(r"[ \t\xa0]*(?:[A-Z][\w&]*[.,]*[ \t\xa0]+){1,4}", text[at : m.start()])
        is not None
        and re.match(r"[ \xa0]?[–—][ \xa0]?[A-Z]", text[m.end() : m.end() + 4]) is not None
        and _blank_line(text, at)
    )


def _in_square_brackets(text: str, pos: int) -> bool:
    """Whether a paragraph such as "[Schedule 1: Variations]" starts here."""
    return (
        text[pos - 1 : pos] == "["
        and _line_start(text, pos - 1)
        and _blank_line(text, pos - 1)
        and re.match(r"[^\[\]\n]{1,120}\]?[ \t\r]*(?:\n|$)", text[pos : pos + 140]) is not None
    )


def _attachment_name(mark: _Mark) -> str:
    word = mark.word
    m = _ATTACHMENT.match(mark.text) or _PART.match(mark.text)
    ident = m["id"] if m and m["id"] else ""
    return f"{word.capitalize()} {ident}".strip()


def _drop_page_headers(text: str, marks: list[_Mark]) -> list[_Mark]:
    """Drop "Schedule 16: Invoicing" where it is printed again on a page and the count goes on."""
    lines: dict[int, str] = {}
    for i, mark in enumerate(marks):
        if mark.kind == "attachment" and mark.line:
            end = text.find("\n", mark.end)
            lines[i] = text[mark.start : end if end >= 0 else len(text)][:200].strip()
    often = {line for line, n in Counter(lines.values()).items() if n > 1 and len(line) > 14}
    if not often:
        return marks
    after: int | None = None  # the first part of the next number
    drop = set()
    for i in range(len(marks) - 1, -1, -1):
        if marks[i].kind == "decimal" and marks[i].line:
            after = marks[i].number[0]
        elif lines.get(i) in often and after is not None and after > 1:
            drop.add(i)
    return [mark for i, mark in enumerate(marks) if i not in drop]


def _drop_filing_header(text: str, marks: list[_Mark]) -> list[_Mark]:
    """Drop the "Exhibit 10.1" an agreement was filed under, as it is not inside an exhibit."""
    for mark in marks[:3]:
        if mark.kind == "attachment" and mark.word == "exhibit":
            before = text[: mark.start].strip()
            if len(before) < 200 and re.search(r"\d{1,2}(?:\.|-|\(|$)|[A-Z]$", mark.text):
                name = _attachment_name(mark).lower()  # often printed again above the signatures
                return [
                    m
                    for m in marks
                    if m.kind != "attachment" or _attachment_name(m).lower() != name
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
        if j > i:
            later = set(names[j + 1 :])
            for k in range(i, j + 1):
                rest = text[marks[where[k]].end : marks[where[k]].start + gap[where[k]]].strip(
                    " \n\t.-–—:_*"
                )
                own_page = k < j and re.search(
                    r"\n\s*\n\s*\n\s*$",
                    text[max(0, marks[where[k]].start - 12) : marks[where[k]].start],
                )
                here = marks[where[k]]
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


def outline_text(text: str, mentions: Sequence[Mention]) -> Outline:
    """Work out the clauses of a plain text contract."""
    every = _Collector(text, mentions).collect()
    marks, listed = _drop_contents(text, _drop_page_headers(text, _drop_filing_header(text, every)))
    _roman_titles(text, marks)
    root = _Builder(text, marks).build()
    _finish(root, len(text))
    clauses: list[Clause] = []
    ids: dict[int, str] = {}
    printed: dict[int, str] = {}
    stack = list(reversed(root.children))
    while stack:
        node = stack.pop()
        id_ = f"c{len(clauses) + 1}"
        ids[id(node)] = id_
        mark = node.mark
        if node.kind in {"attachment", "part"}:
            full = _attachment_name(mark)
            label = mark.text
        elif node.kind == "article" and not mark.word:
            label = text[mark.start : mark.end]
            full = _full("", node.marks)
        elif node.kind == "article":
            label = full = mark.text
            full = f"Article {mark.text.split()[-1]}"
        elif node.style == "decimal":
            label = mark.text.strip(".")
            full = label.split()[-1].lstrip("§")
        else:
            label = f"({mark.text})" if mark.kind == "bracket" else text[mark.start : mark.end]
            base = node.parent
            while (
                base is not None and base.kind == "clause" and base.style not in {"decimal", "root"}
            ):
                base = base.parent
            numbered = base is not None and (
                base.style == "decimal" or (base.kind == "article" and not base.marks)
            )
            stem = printed.get(id(base), "") if numbered else ""
            full = _full(stem, node.marks)
        printed[id(node)] = full
        first = node.children[0].mark.start if node.children else node.end
        clauses.append(
            Clause(
                id=id_,
                kind="clause" if node.kind == "article" and node.marks else node.kind,
                label=label,
                full=full,
                start=mark.start,
                end=_trim(text, mark.end, node.end),
                label_end=mark.end,
                parent=ids.get(id(node.parent)),
                number=() if node.kind == "article" and node.marks else node.number,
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
