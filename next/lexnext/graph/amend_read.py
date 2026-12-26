# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - quotation marks and dashes are matched on purpose
"""Read what an amendment says it changes.

``read_amendment`` walks an amendment sentence by sentence. A sentence that
changes the agreement becomes one ``Instruction`` for each clause it names, and
the wording that follows it ("... to read as follows:") is stepped over, so that
new contract text is never mistaken for more instructions.

Nothing here applies a change. An instruction whose effect is only described
("amended to allow ...") gets the op ``other``: a person has to read it.
Confidences rank the rules against each other. They are not measured
probabilities.
"""

from __future__ import annotations

import datetime
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

from .marked import Marks

type Range = tuple[int, int]
type Op = Literal[
    "replace_clause",
    "delete_clause",
    "insert_clause",
    "append_text",
    "replace_text",
    "delete_text",
    "insert_text",
    "add_definition",
    "replace_definition",
    "restate_agreement",
    "other",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Instruction:
    """One change to one target. Ranges are half-open code points in the amendment."""

    op: Op
    range: Range  # the instruction, up to where separate new wording starts
    target: str | None = None  # "5.1(b)", "Exhibit D", "Schedule 2 > 4.1"
    position: str | None = None  # "after 4.2", "in 6", "end", "after text"
    term: str | None = None  # the defined term that is added or changed
    old: Range | None = None
    new: Range | None = None
    anchor: Range | None = None  # the quoted words "after text" or "before text" means
    unit: str | None = None  # the part of the clause it names, such as "last sentence"
    attached: bool = False  # the new wording is in an attachment, not in the instruction
    everywhere: bool = False  # "each reference to", "wherever it appears"
    effective: str | None = None  # ISO 8601, when it gives a date of its own
    confidence: float = 1.0
    rule: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Amendment:
    """What one amendment says about itself and about the agreement it changes."""

    base_title: str | None = None
    base_date: str | None = None  # ISO 8601
    base_range: Range | None = None  # where it names the agreement it changes
    effective_date: str | None = None  # ISO 8601
    keeps_rest: Range | None = None  # "all other terms remain in full force"
    instructions: tuple[Instruction, ...] = ()
    parties: tuple[str, ...] = ()  # names and short names given in the opening
    range: Range = (0, 0)  # the part of the text this amendment takes up
    marks: Marks = field(default_factory=Marks)  # what is struck out or underlined in the text


# --------------------------------------------------------------------- dates

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            "january jan",
            "february feb",
            "march mar",
            "april apr",
            "may",
            "june jun",
            "july jul",
            "august aug",
            "september sept sep",
            "october oct",
            "november nov",
            "december dec",
        ),
        1,
    )
    for name in names.split()
}
_MONTH = r"(?P<{}>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b\.?"
_ORDINAL_END = r"(?:\s?(?:st|nd|rd|th|t\s?h))?"
_DATE = re.compile(
    r"\b(?:"
    + _MONTH.format("m1")
    + rf"\s{{0,3}}(?P<d1>\d{{1,2}}){_ORDINAL_END}\s{{0,3}},?\s{{0,3}}(?P<y1>\d{{4}})"
    + rf"|(?P<d2>\d{{1,2}}){_ORDINAL_END}\s{{0,3}}(?:day\s{{1,3}}of\s{{1,3}})?"
    + _MONTH.format("m2")
    + r"\s{0,3},?\s{0,3}(?P<y2>\d{4})"
    + r"|(?P<y3>\d{4})-(?P<m3>\d{2})-(?P<d3>\d{2})"
    + r"|(?P<a4>\d{1,2})[/-](?P<b4>\d{1,2})[/-](?P<y4>\d{4}|\d{2})"
    + r")\b",
    re.IGNORECASE,
)


def _iso(m: re.Match[str]) -> str | None:
    if m["y1"]:
        year, month, day = int(m["y1"]), _MONTHS[m["m1"].lower()], int(m["d1"])
    elif m["y2"]:
        year, month, day = int(m["y2"]), _MONTHS[m["m2"].lower()], int(m["d2"])
    elif m["y3"]:
        year, month, day = int(m["y3"]), int(m["m3"]), int(m["d3"])
    else:
        # Month first unless that is impossible. Only signature dates are written like this.
        month, day, year = int(m["a4"]), int(m["b4"]), int(m["y4"])
        if month > 12:
            month, day = day, month
        if year < 100:
            year += 1900 if year >= 70 else 2000
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


# -------------------------------------------------------------------- quotes

_HIDE = "\ue000"  # stands for one character of quoted wording in the masked text
_QUOTE = re.compile(r"[\"“”]|''|``|[‘']")
_BREAK = re.compile(r"\n[ \t]*\n")
_OPENS_AFTER = " \t\n\r([{-—–/\xa0"
_NOT_A_CLOSE = re.compile(r"\s+(?!shall|is|are|and|be|with|by|in|there|where|to|from|at|of)[a-z]")
_SINGLE_CLOSE = re.compile(r"(?<=[^\s(])['’](?!\w)")


def _direction(text: str, start: int, end: int, depth: int) -> int:
    """1 for a double quote mark that opens, -1 for one that closes."""
    mark = text[start:end]
    if mark in {"“", "``"}:
        return 1
    if mark == "”":
        return -1
    before = text[start - 1] if start else " "
    after = text[end] if end < len(text) else " "
    doubled = before in '"“' and (start < 2 or text[start - 2] in _OPENS_AFTER)
    can_open = (before in _OPENS_AFTER or doubled) and not after.isspace()
    can_close = not before.isspace() and before not in "([{" and not after.isalnum()
    if can_open != can_close:
        return 1 if can_open else -1
    return -1 if depth else 1


def _close_of(text: str, start: int, stop: int, limit: int = 200) -> int | None:
    """Start of the mark that closes the quote opening at ``start``."""
    first = _QUOTE.match(text, start)
    if first is None:
        return None
    if first[0] in "'‘":
        return _close_single(text, first.end(), stop)
    depth = 1
    for count, m in enumerate(_QUOTE.finditer(text, first.end(), stop)):
        if count > limit:
            return None
        if m[0] in "'‘":
            continue
        depth += _direction(text, m.start(), m.end(), depth)
        if depth == 0:
            return m.start()
    return None


def _close_single(text: str, start: int, stop: int) -> int | None:
    fallback = None
    stop = min(stop, start + 2000)
    broken = _BREAK.search(text, start, stop)
    for m in _SINGLE_CLOSE.finditer(text, start, broken.start() if broken else stop):
        if fallback is None:
            fallback = m.start()
        if not (text[m.start() - 1] == "s" and _NOT_A_CLOSE.match(text, m.end())):
            return m.start()
    return fallback


@dataclass(frozen=True, slots=True)
class _Quoted:
    start: int  # the opening mark
    end: int  # just past the closing mark
    inner: Range


def _quotes_in(text: str, start: int, stop: int) -> list[_Quoted]:
    """Outermost quotes that open and close inside one paragraph."""
    out: list[_Quoted] = []
    pos = start
    while m := _QUOTE.search(text, pos, stop):
        single = m[0] in "'‘"
        opens = (m.start() == 0 or text[m.start() - 1] in _OPENS_AFTER) and (
            m.end() < stop and not text[m.end()].isspace()
        )
        close = None
        if opens or (not single and _direction(text, m.start(), m.end(), 0) == 1):
            close = _close_of(text, m.start(), stop, 60)
        if close is None or close <= m.end():
            pos = m.end()
            continue
        mark = _QUOTE.match(text, close)
        end = mark.end() if mark else close + 1
        out.append(_Quoted(m.start(), end, (m.end(), close)))
        pos = end
    return out


# ------------------------------------------------------------------- targets

_NUM = r"\d{1,3}(?:\.\d{1,3}){0,5}(?:[A-Z]{0,2}|[a-z])(?![A-Za-z0-9])"
_ROMAN = r"[IVXLC]{1,6}(?![A-Za-z0-9])"
_IN = r"\(\s?(?:[ivxlc]{1,6}|[IVXLC]{1,6}|[A-Za-z]{1,2}|\d{1,3})\s?\)"
_SUB = (
    rf"(?:\s{{0,2}}\.?\s{{0,2}}{_IN}"
    r"|\.?\s{0,2}(?<![A-Za-z])[a-z]\)"
    r"|\.\s?[A-Z]\.(?=\s|,)"
    r"|(?<=\d)\s[a-z](?=\s?\([ivx]{1,5}\)|\s{4,}|\s+(?:of|to|is|shall)\b|$))"  # "Section 3 a (i)"
)
_NUMBERED = (
    r"(?:sub-?\s?)?(?:sections?|clauses?|articles?|paragraphs?|items?|parts?|recitals?)|§{1,2}"
)
_NAMED = r"exhibits?|schedules?|annex(?:es|ures?)?|appendi(?:x|ces)|attachments?|supplements?"
_NUM_LABEL = (
    r"[A-Z]\.\s\d{1,3}(?=\.?\s+(?:is|are|of|in|shall)\b)"  # "Section B. 10. is deleted"
    rf"|[IVXLC]{{1,6}}(?:\.(?:[A-Z]|[a-z]|\d{{1,3}})(?![A-Za-z0-9])){{1,5}}(?:{_IN}){{0,4}}"
    rf"|(?:{_NUM}|{_ROMAN}|[A-Z](?![A-Za-z0-9]))(?:{_SUB}){{0,6}}"
    rf"|(?:{_IN}){{1,6}}"
)
_NAME_LABEL = (
    rf"(?:\d{{1,3}}(?:\.\d{{1,3}}){{0,3}}|{_ROMAN}|(?!(?:TO|OF|IS|BY|IN|AS|AT|OR)\b)[A-Z]{{1,2}})"
    rf"(?:-[A-Zl0-9]{{1,3}}|\d{{1,2}}[A-Z]?|(?<=\d)[A-Z])?(?![A-Za-z0-9])(?:{_SUB}){{0,4}}"
)
_JOIN = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|through|to|thru|&)\s+|\s?[-–]\s?)"
_SECOND_LETTER = r"[A-Z]\.(?=\s|,)"
_NAME_ASIDE = r"(?:\s{1,3}\((?![ivxl]{1,5}\))[A-Z][^()\n]{3,60}\))"  # 5.1 (Price) and 5.2 (Tax)
_REF = re.compile(
    rf"\b(?P<nkind>(?i:{_NUMBERED}))\s{{0,30}}(?P<nlist>(?:{_NUM_LABEL})"
    rf"(?:{_NAME_ASIDE}?{_JOIN}(?:(?i:sections?|clauses?|articles?|§)\s+)?(?:{_NUM_LABEL}|{_SECOND_LETTER})"
    r"(?!\s*(?i:days|months|years))){0,20})"
    rf"|(?P<skind>§{{1,2}})\s{{0,2}}(?P<slist>{_NUM_LABEL})"
    rf"|\b(?P<xkind>(?i:{_NAMED}))\s{{1,30}}(?P<xlist>(?:{_NAME_LABEL})"
    rf"(?:{_JOIN}(?:{_NAME_LABEL})){{0,20}})"
    r"|\b(?P<akind>Amendment)\s+(?P<alist>(?:No\.?\s?|Number\s|#\s?)?\d{1,3})\b"
)
_BARE_REF = re.compile(
    rf"(?<=\s)(?P<label>\d{{1,2}}\.?\s?[a-z]\)|{_NUM}\.?\s?\([a-z]{{1,4}}\)(?:\([A-Za-z0-9]{{1,4}}\))*)"
)
_ARTICLE_THEN_SECTION = re.compile(r"(?i)[\dIVXLC]{1,6}\s*,\s*(?:sections?|clauses?|§)")
_LABEL_ONE = re.compile(rf"{_NUM_LABEL}|{_SECOND_LETTER}")
_NAME_ONE = re.compile(_NAME_LABEL)
_SINGULAR = {
    "exhibit": "Exhibit",
    "schedule": "Schedule",
    "annexure": "Annexure",
    "annex": "Annex",
    "append": "Appendix",
    "attachment": "Attachment",
    "supplement": "Supplement",
}
_MAX_SPREAD = 60
_NAMED_LABEL = re.compile(rf"(?:{'|'.join(_SINGULAR.values())})\b")


def normal_label(label: str) -> str:
    """Give a clause number one spelling: ``5.1 (b)`` and ``5.1. b)`` both give ``5.1(b)``."""
    if re.match(r"[IVXLC]+\.\w|[A-Z]\.\s\d", label.strip()):
        return re.sub(r"\s+", "", label).rstrip(".,")
    label = re.sub(r"(?<=\d)\s([a-z])(?=\s?\(|$)", r"(\1)", label.strip())
    label = re.sub(r"\.?\s*(?<![(A-Za-z])([a-z])\)", r"(\1)", label)
    label = re.sub(r"\.\s?([A-Z])\.?$", r"(\1)", label)
    label = re.sub(r"[\s.]+(?=\()|\s+", "", label)
    return label.rstrip(".,")


def _stem(word: str) -> str:
    return next(v for k, v in _SINGULAR.items() if word.lower().startswith(k))


@dataclass(frozen=True, slots=True)
class _Ref:
    start: int
    end: int
    kind: str  # "num", "named", "roman", "amendment", "article", "part" or "sub"
    labels: tuple[str, ...]


def _spread(first: str, last: str) -> list[str] | None:
    """``3.1`` to ``3.4`` as four labels."""
    a = re.fullmatch(r"(.*?)(\d+|[A-Za-z])(\)?)", first)
    b = re.fullmatch(r"(.*?)(\d+|[A-Za-z])(\)?)", last)
    if not a or not b or a[3] != b[3] or a[1] != b[1]:
        return None
    if a[2].isdigit() and b[2].isdigit():
        low, high = int(a[2]), int(b[2])
        if 0 < high - low <= _MAX_SPREAD:
            width = len(a[2]) if a[2].startswith("0") else 0  # 5.01 to 5.03
            return [f"{a[1]}{n:0{width}}{a[3]}" for n in range(low, high + 1)]
    elif a[2].isalpha() and b[2].isalpha() and 0 < ord(b[2]) - ord(a[2]) < 26:
        return [f"{a[1]}{chr(n)}{a[3]}" for n in range(ord(a[2]), ord(b[2]) + 1)]
    return None


def _labels(text: str, named: str = "") -> tuple[str, ...]:
    out: list[str] = []
    pos = 0
    text = re.sub(_NAME_ASIDE, "", text)
    one = _NAME_ONE if named else _LABEL_ONE
    while m := one.search(text, pos):
        joined = text[pos : m.start()]
        pos = m.end()
        raw = m[0]
        label = normal_label(raw)
        if out and not named and re.fullmatch(r"[A-Z]\.?", raw):
            # "Section 2. A. and B." means 2(A) and 2(B)
            stem = re.fullmatch(r"(.+)\([A-Z]\)", out[-1])
            label = f"{stem[1]}({raw[0]})" if stem else raw[0]
        elif out and not named and raw.startswith("("):
            stem = re.fullmatch(r"(.*)\([A-Za-z0-9]{1,5}\)", out[-1])
            label = (stem[1] if stem else "") + label
        if named:
            label = re.sub(r"-l$", "-1", label)  # a scanning error for the digit
        if out and re.search(r"through|thru|\bto\b|[-–]", joined):
            out.extend((_spread(out[-1], label) or [out[-1], label])[1:])
        else:
            out.append(label)
    return tuple(f"{named} {x}" if named else x for x in out)


_CALLED = r"(?:entitled|titled|captioned|headed|called|designated\s+as)"
_PLACE_NOUN = (
    r"(?:[Ss]ections?|[Cc]lauses?|[Aa]rticles?|[Pp]aragraphs?|[Pp]rovisions?|[Ss]ub-?sections?)"
)
_HEADING_REF = re.compile(
    rf"\b{_PLACE_NOUN}(?P<holder>\s+(?:of|in)\s+[^.;:{_HIDE}]{{1,80}}?)?\s*,?\s+{_CALLED}\s*,?\s+"
    rf"[\"“‘'](?P<quoted>{_HIDE}{{2,90}})"
    rf"|\b[Tt]he\s+[\"“‘'](?P<named>{_HIDE}{{2,60}})[\"”’']\s+(?:section|clause|provision|paragraph)\b"
    r"|\b[Tt]he\s+(?P<caps>[A-Z][A-Z&-]+(?:,?\s+[A-Z&]{2,}){0,6})\s+(?:section|clause|provision|paragraph)\b"
    r"|\b[Tt]he\s+(?P<name>[A-Z][a-z]+(?:\s+(?:(?:and|of|to|for|the)\s+)?[A-Z][a-z]+){0,5})\s+(?:section|clause|provision)\b"
)


_OWN_NUMBER = re.compile(
    r"\.?\s+(?:the\s+definition\b|definitions?\s+of\b|(?:Section|Clause|Article|Paragraph|Schedule|Exhibit)"
    r"\s+[\dA-Z])"
)


def _refs(masked: str, start: int, end: int, text: str | None = None) -> list[_Ref]:
    out: list[_Ref] = []
    if text is not None:
        for m in _HEADING_REF.finditer(masked, start, end):
            a, b = m.span(str(m.lastgroup))
            if m["holder"] and re.search(r"\b(?:is|are|be)\b", m["holder"]):
                continue
            begin = a if m["holder"] else m.start()
            out.append(_Ref(begin, m.end(), "heading", (" ".join(text[a:b].split()).strip(" ,."),)))
    for m in _REF.finditer(masked, start, end):
        if m["xkind"]:
            labels = _labels(m["xlist"], _stem(m["xkind"]))
            out.append(_Ref(m.start(), m.end(), "named", labels))
        elif m["akind"]:
            own = re.search(
                r"\b(?:this|sets\s+forth|constitutes)\s$",
                masked[max(0, m.start() - 12) : m.start()],
                re.IGNORECASE,
            )
            if not own and not re.match(
                r"\s+(?:\w+\s+)?[Dd](?:ate|ATE)\b", masked[m.end() : m.end() + 24]
            ):
                out.append(_Ref(m.start(), m.end(), "amendment", (" ".join(m[0].split()),)))
        else:
            if _OWN_NUMBER.match(masked, m.end()) and not masked[
                masked.rfind("\n", 0, m.start()) + 1 : m.start()
            ].strip(" \t"):
                continue  # "Section 2.1 Section 5.4 is amended": the amendment's own number
            word = (m["nkind"] or m["skind"]).lower()
            labels = _labels(m["nlist"] or m["slist"])
            if word.startswith("article") and _ARTICLE_THEN_SECTION.match(m["nlist"]):
                labels = labels[1:]  # "Article 2, Section 2.1" is one place
            if not labels or _TAX_CODE.match(labels[0]):
                continue
            kind = "num"
            if labels[0].startswith("("):
                kind = "sub"
            elif word.startswith("part"):
                kind = "part"
            elif word.startswith(("paragraph", "item")):
                kind = "para"
            elif word.startswith("recital"):
                labels = tuple(f"Recital {x}" for x in labels)
            elif word.startswith("article"):
                kind = "article"
            elif re.fullmatch(_ROMAN, labels[0]):
                kind = "roman"
            out.append(_Ref(m.start(), m.end(), kind, labels))
    taken = [(r.start, r.end) for r in out]
    for m in _BARE_REF.finditer(masked, start, end):
        lead = masked[max(start, m.start() - 12) : m.start()]
        if re.search(r"\b(?:in|of|from|delete|amend)\s+$", lead, re.IGNORECASE) and not any(
            a < m.end() and m.start() < b for a, b in taken
        ):
            out.append(_Ref(m.start(), m.end(), "num", (normal_label(m["label"]),)))
    headings = [(r.start, r.end) for r in out if r.kind == "heading"]
    out = [r for r in out if r.kind == "heading" or not any(a <= r.start < b for a, b in headings)]
    out.sort(key=lambda r: r.start)
    return out


# Sections of the United States tax code, which contracts cite without its name.
_TAX_CODE = re.compile(r"(?:409A|457A|280G|4999|162\(m\)|401\([ak]\)|83\(b\)|105\(h\))")
_RANK = {
    "amendment": 0,
    "named": 1,
    "roman": 2,
    "article": 2,
    "num": 3,
    "heading": 3,
    "para": 4,
    "part": 4,
    "sub": 5,
}
_UP = re.compile(r"[^;]{0,90}?\b(?:of|in|to|from|under|with)\s+(?:the\s+|an?\s+)?")
_NEXT_TO = re.compile(r"\s*,?\s*(?:the\s+)?")
_ASIDE = re.compile(rf"\([^()]{{0,80}}\)|[{_HIDE}\"“”]+")
_VERBISH = re.compile(
    r"\b(?:is|are|be|by|hereby|amend\w*|delet\w*|replac\w*|add\w*|insert\w*|and|or|after|before"
    r"|following|as|with)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Target:
    """A chain such as "paragraph 2 of Schedule 3", as its labels."""

    start: int
    end: int
    labels: tuple[str, ...]
    heading: bool = False  # named by its heading and not by a number
    kind: str = "num"  # of its innermost part


def _joins(masked: str, low: _Ref, high: _Ref) -> bool:
    gap = masked[low.end : high.start]
    if high.kind == "heading" and low.kind in {"named", "article"}:
        return len(gap) < 90 and not re.search(r"\b(?:is|are|be|by|and)\b|[.;:]", gap)
    plain = _ASIDE.sub(" ", gap)
    if len(gap) > 160 or _VERBISH.search(plain):
        return False
    rises = _RANK[high.kind] < _RANK[low.kind] or (low.kind == "para" and high.kind == "part")
    if _UP.fullmatch(plain) and (rises or (high.kind == low.kind and low.kind in {"named", "num"})):
        return True
    if low.kind == high.kind == "sub" and re.fullmatch(r"\s+of\s+(?:the\s+)?", gap):
        return True  # "clause (iii) of paragraph (f)"
    if rises and (not plain.strip() or ("," in plain and len(plain) < 60)):
        return True
    return bool(_NEXT_TO.fullmatch(plain)) and _RANK[high.kind] > _RANK[low.kind]


def _targets(masked: str, refs: Sequence[_Ref]) -> list[_Target]:
    """Join references that name one place: "Section 2 of Exhibit A", "Clause 5, paragraph (b)"."""
    chains: list[list[_Ref]] = []
    for ref in refs:
        if chains and _joins(masked, chains[-1][-1], ref):
            chains[-1].append(ref)
        else:
            chains.append([ref])
    return [_chain_target(c) for c in chains]


def _chain_target(chain: Sequence[_Ref]) -> _Target:
    order = sorted(range(len(chain)), key=lambda k: (_RANK[chain[k].kind], -k))
    labels: tuple[str, ...] = ("",)
    for k in order:
        ref = chain[k]
        if ref.kind == "article" and any(r.kind in {"num", "para"} for r in chain):
            continue
        names = ref.labels
        if ref.kind == "roman" and len(chain) > 1:
            names = tuple(f"Section {x}" for x in names)
        labels = tuple(join_label(a, b) for a in labels for b in names)
    return _Target(
        chain[0].start,
        chain[-1].end,
        labels,
        any(r.kind == "heading" for r in chain),
        max((r.kind for r in chain), key=lambda k: _RANK[k]),
    )


def join_label(parent: str, child: str) -> str:
    """Give the label of ``child`` inside ``parent``."""
    if not parent:
        return child
    if child.startswith("("):
        return parent + child
    if re.fullmatch(r"[A-Z]", child) and re.search(r"[0-9)]$", parent):
        return f"{parent}({child})"
    return f"{parent} > {child}"


# ----------------------------------------------------------- where it starts

_COUNT = (
    r"(?:(?:the\s+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
    r"|eleventh|twelfth|\d{1,2}(?:st|nd|rd|th))\s+)?"
)
_TITLE = re.compile(
    rf"(?im)^[ \t]*{_COUNT}(?:form\s+of\s+|deed\s+of\s+|letter\s+of\s+|global\s+)?"
    r"(?:amendment|addendum|variation|supplemental\s+(?:agreement|deed)|amending\s+agreement)s?\b"
    r"(?=[ \t]*(?:$|to\b|no\b|n°|#|\d|agreement|letter|and\b|number|-|–|in\b|of\b"
    r"|[ivx]{1,4}[ \t]*$|one\b|two\b|three\b))[^\n]{0,400}$"
    r"|^[ \t]*(?-i:ENDORSEMENT|RIDER|Endorsement|Rider)[ \t]*$"
    r"|^[ \t]*(?:re|subject|ref):[^\n]{0,60}\bamendment\b[^\n]{0,160}$"
    r"|^[^\n]{3,120}\b(?-i:AMENDMENT|ADDENDUM)\s+(?:NO\.?|#|N°|NUMBER)\s*\d[^\n]{0,60}$"
    r"|^[ \t]*(?!section|clause|article|each|any)[a-z][^\n.;:]{0,80}\b"
    r"(?-i:Agreement|AGREEMENT|Lease|LEASE|Contract|CONTRACT|Licen[cs]e|LICEN[CS]E|Note|NOTE|Plan|PLAN)[^\n.;:]{0,30}"
    r"\b(?-i:AMENDMENT|ADDENDUM|Amendment|Addendum)(?:[ \t]+(?:no\.?[ \t]*|#[ \t]*|number[ \t]*)?"
    r"(?:\d{1,2}|[ivx]{1,4}|one|two|three|four|five))?[ \t]*$"
    rf"|^[ \t]*{_COUNT}(?:(?:letter|lease|loan|note|contract|omnibus)[ \t]+)?"
    r"(?:modification|extension|amendment|supplement(?:al)?|variation)[ \t]+"
    r"(?:agreement|deed|letter|(?:and[ \t]+\w+[ \t]+agreement)|to[ \t]+(?:the[ \t]+)?[a-z]"
    r"|no\.?[ \t]*\d)"
    r"[^\n.;]{0,200}$"
)
_INTRO = re.compile(
    r"\bamends?\s+(?:and\s+(?:restates?|supplements?)\s+)?(?:that\s+certain|the|an?)\s+(?-i:[A-Z])"
    r"|purpose\s+of\s+this\s+(?:document|agreement|letter|deed)\s+is\s+to\s+(?:amend|vary)"
    r"|\bthis\s+(?:\w+\s+){0,3}(?:amendment|addendum)\b"
    r"|\bRe:\s{0,20}[^\n]{0,40}\bAmendment\b"
    r"|\bamend(?:ed)?\s+and\s+restated?\b"
    r"|\b(?:amend|vary)\s+(?:the|that)\s+(?:certain\s+)?(?:[\w-]+\s+){1,6}"
    r"(?:as\s+(?:follows|set)|on\s+the\s+terms)",
    re.IGNORECASE,
)
_STRONG_INTRO = re.compile(r"\bthis\s+(?:\w+\s+){0,2}(?:amendment|addendum)\b", re.IGNORECASE)
_SIGNED = re.compile(
    r"\bIN\s+WITNESS\s+(?:WHEREOF|HEREOF|OF|THEREOF)\b"
    r"|(?m:^[^\S\n]*(?:By|BY|Signed|SIGNED|EXECUTED|Executed)\s*(?::|\bby\b|as\s+a\s+deed))"
    r"|(?m:^[^\S\n]*(?:ACCEPTED|AGREED|Accepted|Agreed)\s+(?:AND|and|TO|to)\b)"
    r"|(?<=\s)By:?\s{0,4}/s/"
)
_AGREE = re.compile(
    r"\b(?:agrees?|agreed|acknowledges?)\b[^.:\n]{0,200}?(?:\bfollow(?:s|ing)?\b[^.:\n]{0,40}|:)"
    r"|\bchanges?\s*:|\bmutually\s+agree\b[^.:]{0,60}:",
    re.IGNORECASE,
)
_FIRST_ITEM = re.compile(
    r"(?m)^[^\S\n]*(?:(?:1(?:\.0)?|(?:Section|SECTION|Article|ARTICLE|Clause)\s+(?:1|I|One|ONE)|A|a)"
    r"(?:[.):]|\s+[-–—])|\(a\)|\(1\)|(?:Section|SECTION|Article|ARTICLE)\s+1(?=\s)|1\s{2,})\s*\S"
)
_CHANGES_IN_SCHEDULE = re.compile(
    r"(?m)^[^\S\n]*(?i:exhibit|schedule|annex|appendix)\s+\w{1,4}[^\n]{0,20}\s{0,60}[^\n]{0,40}"
    r"\b(?i:amendments?|variations?|changes)\b"
)


_WIDE_GAP = re.compile(r"(?<![^\S\n])[^\S\n]{3,}(?=\S)")


def _as_lines(text: str) -> str:
    """Turn wide gaps into line breaks, at the same offsets.

    Text taken from a page layout often keeps a line break only as a run of spaces.
    """
    return _WIDE_GAP.sub(lambda m: " " * (len(m[0]) - 1) + "\n", text)


_SAYS_SOMETHING = re.compile(
    r"(?i)\bthis\s+(?:\w+\s+){0,5}(?:amendment|addendum|agreement|deed|letter|variation|supplement)\b"
    r"|\bagree[ds]?\b|\bhereby\b(?!\s+accepted)|\b(?:is|are|be)\s+(?:amended|deleted|replaced)\b"
)


def _parts(text: str) -> list[Range]:
    """Each amendment in the file.

    A file may hold the agreement in front of its amendment, or several
    amendments in a row.
    """
    starts: list[int] = []
    signed = [m.span() for m in _SIGNED.finditer(text)]
    signed_at = [a for a, _ in signed]
    for title in _TITLE.finditer(_as_lines(text)):
        # A heading on a later page repeats the title, so a new part needs a signature first.
        after = bisect_left(signed_at, starts[-1]) if starts else 0
        if not starts or (after < len(signed) and signed[after][1] <= title.start()):
            starts.append(title.start())
    intro = _INTRO.search(text)
    if intro is not None and (not starts or intro.start() < starts[0]):
        para = text.rfind("\n\n", 0, intro.start())
        begin = 0 if para < 0 or intro.start() < 3000 else para
        # Words about amending in front of a signed agreement belong to that agreement.
        if not starts or not _SIGNED.search(text, intro.start(), starts[0]):
            starts[:1] = [begin]
        elif _STRONG_INTRO.match(text, intro.start()):
            starts.insert(0, begin)
    if not starts:
        return [(0, len(text))]
    edges = [*starts[1:], len(text)]
    starts = [
        s  # the title at the foot of a signature page does not start another amendment
        for n, (s, stop) in enumerate(zip(starts, edges, strict=True))
        if not n or _SAYS_SOMETHING.search(text, s, stop)
    ]
    starts = [_letter_date(text, s) for s in starts]
    if starts[0] < 3000 and not _SIGNED.search(text, 0, starts[0]):
        starts[0] = 0
    return list(zip(starts, [*starts[1:], len(text)], strict=True))


def _letter_date(text: str, start: int) -> int:
    """Find the date of a letter, above the line that says what it is about."""
    if not re.match(r"(?i)\s*(?:re|subject|ref):", text[start : start + 20]):
        return start
    floor = max(0, start - 600)
    lines = re.finditer(r"(?m)^[^\S\n]*(\S[^\n]{5,30}?)[^\S\n]*$", text[floor:start])
    dated = [m.start() for m in lines if _DATE.fullmatch(m[1])]
    return floor + dated[-1] if dated else start


# ------------------------------------------------------------------- markers

# "1.1deleting": a number that has lost the space behind it
_GLUED = (
    r"(?:by\s+)?(?:delet|add|insert|replac|amend|substitut|strik|remov|restat|modify|revis|chang"
    r"|renumber|correct|supplement)ing\b"
)
_MARK = re.compile(
    r"(?:(?P<sec>(?i:section|article|clause))\s{1,3}(?P<secnum>\d{1,3}(?:\.\d{1,2})?)"
    r"\s{0,2}[.:](?=\s{0,20}[A-Z\[])"
    r"|(?P<num>\d{1,3}(?:\.\d{1,3}){0,4})(?P<dot>[.)]?)(?:(?=\s)|(?<=[.)])(?=[A-Z][a-z]|A\s[a-z])"
    rf"|(?={_GLUED})|(?<=\.\d)(?=[A-Z][a-z]{{2}})|(?<=\.\d\d)(?=[A-Z][a-z]{{2}}))"
    r"|(?P<word>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH"
    r"|First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth)\s?[:.](?=\s)"
    r"|\((?P<in>[a-z]{1,4}|[A-Z]{1,2}|\d{1,2})\)"
    r"|(?P<let>[a-zA-Z]|[ivx]{2,4}|[IVX]{2,5})(?P<ldot>[.)])(?=\s)"
    r"|(?P<low>[a-z]|[ivx]{2,4})(?P<lowdot>[.)])(?=[A-Z][a-z])"
    rf"|(?P<low2>[a-z]|[ivx]{{2,4}})(?P<lowdot2>[.)])(?={_GLUED}))\s*"
)
_ROMANS = [
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
    "xvi",
    "xvii",
    "xviii",
    "xix",
    "xx",
]

_ORDINALS = [
    *("first", "second", "third", "fourth", "fifth"),
    *("sixth", "seventh", "eighth", "ninth", "tenth"),
]

type _Mark = tuple[str, str]  # style and value, such as ("()", "a")


def _mark(m: re.Match[str]) -> _Mark:
    if m["sec"]:
        return ("section", m["secnum"])
    if m["word"]:
        return ("word", str(_ORDINALS.index(m["word"].lower()) + 1))
    if m["num"]:
        return ("num)" if m["dot"] == ")" else "num", m["num"].removesuffix(".0"))
    if m["in"]:
        return ("()", m["in"])
    if m["low"]:
        return (m["lowdot"], m["low"])
    if m["low2"]:
        return (m["lowdot2"], m["low2"])
    return (m["ldot"], m["let"])


def _after(mark: _Mark) -> set[_Mark]:
    """Say what the next item at the same level could be called."""
    style, value = mark
    head, _, last = value.rpartition(".")
    if last.isdigit():
        return {(style, f"{head}.{int(last) + 1}" if head else str(int(last) + 1))}
    out: set[_Mark] = set()
    if value.lower() in _ROMANS[:-1]:
        following = _ROMANS[_ROMANS.index(value.lower()) + 1]
        out.add((style, following.upper() if value.isupper() else following))
    if len(value) == 1 and value not in "zZ":
        out.add((style, chr(ord(value) + 1)))
    return out


def _kind(mark: _Mark) -> tuple[str, str, int]:
    """Items at one level share the style, the kind of number and its depth."""
    style, value = mark
    if value[0].isdigit():
        return style, "1", value.count(".")
    kind = "i" if value.lower() in _ROMANS and (len(value) > 1 or value in "iI") else "a"
    return style, kind.upper() if value.isupper() else kind, 0


def _is_first(mark: _Mark) -> bool:
    return mark[1] in {"1", "a", "A", "i", "I"} or mark[1].endswith(".1")


# ------------------------------------------------------------------- wording

_CHANGE = (
    r"(?:(?:amend|modif|revis|delet|remov|cancel|omit|replac|substitut|supersed|restat|insert"
    r"|incorporat|chang|extend|supplement|correct)(?:y|e|ied|t?ed|l?ed|t?ing|l?ing|ion)?"
    r"|vary|varied|varying|str(?:ike|iking|uck|icken)|add(?:ed|ing|ition)?|append(?:ed|ing)?)\b"
)
_LOOKS = re.compile(
    rf"\b(?:(?:is|are|be|hereby|now)\b[^.;]{{0,60}}?|agree[sd]?\s+(?:that|to)\b[^.;:]{{0,90}}?)\b{_CHANGE}",
    re.IGNORECASE,
)
_PART_NAMED = re.compile(
    r"(?:The|A|An|Each|All|Any)\s+(?:[a-z]+\s+){0,3}?(?:definitions?|references?|words?|phrases?|sentences?|paragraphs?"
    r"|following|terms?|figures?|number|date|table)\b[^.;:]{0,120}?"
    r"\b(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:deleted|replaced|amended|added|inserted|changed|removed)"
)
_IMPERATIVE = re.compile(
    r"(?:Delete|Add|Insert|Replace|Amend|Substitute|Remove|Strike|Change(?!\s+(?:in|of)\s+Control)|Modify)\b"
)
_GERUND = re.compile(rf"(?i)(?:by\s+)?(?:the\s+)?(?!change\s+(?:in|of)\s+control\b){_CHANGE}")
_STOP = re.compile(
    r"(?:IN\s+WITNESS"
    r"|All\s+(?:of\s+)?(?:the\s+)?other\s+(?:terms|provisions|conditions|sections|clauses)"
    r"|(?:Except|Save|Other\s+than)\b[^.]{0,200}"
    r"\b(?:amend\w*|modif\w*|addendum|varied|this\s+letter)\b"
    r"|(?:Any|The)\s+(?:other|remaining)\s+provisions?\b|In\s+all\s+other\s+respects"
    r"|Subject\s+to\s+the\s+(?:above|foregoing)\b[^.]{0,20}\bmodif"
    r"|\[?(?:Signature|SIGNATURE|Remainder|REMAINDER|The\s+remainder)\b"
    r"|\[?Signatures\s+(?:on|follow)|DATED?\s{2,}|By:|BY:|(?:ACCEPTED|AGREED)\s+(?:AND|TO)|Note:"
    r"|Nothing\s+in\s+(?:this|these)\s+[Aa]mendment"
    r"|Upon\s+(?:the\s+)?(?:execution|effectiveness)\s+of\s+this\s+[Aa]mendment"
    r"|(?:This|THIS)\s+(?:\w+\s+){0,2}(?:Amendment|AMENDMENT|Addendum|ADDENDUM)\b"
    r"|The\s+[Pp]arties\s+have\s+executed)"
)
_NEXT_ACT = re.compile(
    r"(?:and\s+)?\([a-zA-Z0-9]{1,4}\)\s*(?:by\s+)?"
    r"(?:delet|insert|add|replac|amend|substitut|strik|remov)ing\b"
)
_CHANGE_INSIDE = re.compile(
    rf"[^.;:\n]{{0,60}}?\b(?i:{_NUMBERED}|{_NAMED})\s+(?:{_NUM_LABEL})(?:[^.;:\n]|\.(?=\d)){{0,80}}?"
    r"\b(?:(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:deleted|amended|replaced)\b[^.;:\n]{0,80}:"
    r"|(?:is|are)\s+(?:hereby\s+)?(?:deleted|amended)\b)"
    r"|The\s+following\s+[^.;:\n]{0,60}?(?:is|are)\s+(?:hereby\s+)?(?:added|inserted)\s+(?:to|at|in|after)\b"
)
# An instruction that cannot be contract text: "Section 9 of the Lease is hereby deleted".
_ACTED = (
    r"(?:amended|deleted|replaced|restated|added|inserted|supplemented|modified|revised|removed"
    r"|substituted|stricken|changed|renamed|renumbered|cancelled)\b"
)
_SURE_CHANGE = re.compile(
    r"(?P<subject>(?:[^.;:\n]|\n(?!\s*\n)|\.(?=\d)|(?<=\bNo)\.|(?<=\d):(?=\d)){1,240}?)"
    r"\b(?:(?:(?:is|are)\s+(?:each\s+|further\s+|also\s+)?hereby|hereby\s+(?:is|are)"
    rf"|(?:shall|will)\s+(?:be\s+hereby|hereby\s+be))\s+(?:further\s+|also\s+)?{_ACTED}"
    rf"|(?:is|are|shall\s+be)\s+(?:each\s+|further\s+|also\s+)?{_ACTED}"
    r"(?:[^.;:\n]|\n(?!\s*\n)|\.(?=\d)){0,160}?"
    r"(?:\bto\s+read\b|\bas\s+follows\b|\bthe\s+following\b|:"
    rf"|\b(?:is|are|and|restated)\s+in\s+(?:its|their)\s+entirety\b|\bby\s+{_GLUED}))",
    re.IGNORECASE,
)
_CHANGED_THING = re.compile(
    r"\b(?:definitions?|defined\s+terms?|following|new|words?|phrases?|sentences?|references?"
    r"|paragraphs?|Agreement|Plan|Lease|Contract|Indenture|Note)\b"
)
_SURE_ORDER = re.compile(
    r"(?:Delete|Replace|Insert|Add|Amend|Remove|Strike)\s+(?:the\s+)?(?:(?:new|existing)\s+)?"
    r"(?i:following|definitions?\s+of|words?\s+[\"“]|(?:sub-?)?sections?\s+\d|clauses?\s+\d"
    rf"|(?:{_NAMED})\s+(?:[A-Z]\b|\d))"
)
_CHANGE_HEADING = re.compile(
    r"(?:(?i:(?:sub)?part|section|article)\s+(?:\d{1,3}(?:\.\d{1,3}){0,3}|[IVX]{1,5})[.:]?\s*)?"
    r"(?:(?:Further|Additional|Specific)\s+)?(?:Amendments?|AMENDMENTS?|Deletions?|Replacements?)\s+"
    rf"(?i:to|of)\s+(?i:the\s+)?(?i:definitions?\b|(?:{_NUMBERED}|{_NAMED})\s*(?:{_NUM_LABEL}))"
    r"|(?:Further|Additional|Specific|General)\s+Amendments?\s+(?:to|of)\s+(?:the\s+)?[A-Z]"
)
_TITLE_SMALL = frozenset(
    [
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "under",
        "with",
    ]
)
# The amendment's own last parts, where its text says "this Amendment"
_OWN_PART = re.compile(
    r"(?:(?:ARTICLE|Article|SECTION|Section|PART|Part)\s+(?:[IVX]{1,5}\b|\d{1,2}(?:\.\d{1,2})?)[.:]?\s*)?"
    r"(?i:conditions?\s+(?:precedent|subsequent|to)|\[?reserved\b|(?:limited\s+)?effect(?:iveness)?\b|effective\s+date"
    r"|representations?\b|ratification|miscellaneous|counterparts?|reference\s+to|no\s+(?:other|waiver)"
    r"|governing\s+law|reaffirmation|acknowledge?ment|consents?\b|entire\s+agreement|expenses"
    r"|continuing\s+effect|successors|severability|headings|further\s+assurances)"
)
_OWN_NAME = re.compile(
    r"\b[Tt]his\s+(?:\w+\s+){0,3}(?:Amendment|AMENDMENT|Addendum|ADDENDUM)\b"
    r"|\b(?:as\s+)?amended\s+hereby\b"
)
_OWN_EFFECT = re.compile(
    r"(?:Upon|On\s+and\s+after|From\s+and\s+after|The)\s+(?:the\s+)?effectiveness\s+of\s+this\s+"
    r"(?:\w+\s+){0,2}(?:Amendment|Addendum)\b"
    r"|Except\s+as\s+(?:expressly\s+|specifically\s+|otherwise\s+)?(?:set\s+forth|provided|stated)\s+"
    r"(?:herein|in\s+this\s+(?:\w+\s+){0,2}(?:Amendment|Addendum|Letter))\b[^.]{0,200}"
    r"\b(?:unchanged|(?:full\s+)?force\s+and\s+effect)\b"
    r"|(?:[Aa]nd\s+)?[Tt]he\s+(?:remaining|subsequent|following|existing)\s+(?:\w+\s+){1,3}"
    r"(?:(?:shall|will)\s+be|are)\s+(?:hereby\s+)?re-?(?:numbered|lettered)\b"
)
_ENDED = re.compile(r"(?:[.;:!?][\"”’')\]]{0,3}|[\"”*]|[-_]{5}|;\s+and)\s*$")
_PLACE = re.compile(
    r"(?:(?<=\n)|(?<=[.;:\"”’)\]]\s)|(?<=\s\s))(?=\S)"
    r"|(?<=\w\s)(?=(?:\d{1,2}\.|\([a-z]\))\s{1,3}(?:Section|Clause|Article|Paragraph|Exhibit|Schedule)\s)"
    r"|(?<=[\w\])]\s)(?=(?:\d{1,2}|[IVX]{1,4})\.\s{1,3}[A-Z][a-z])"
)
_CITED = re.compile(
    r"(?i)\b(?:sections?|clauses?|articles?|exhibit|schedule|no|paragraphs?|item|part|and|or)\.?\s*$"
)
_BARE_HEADING = re.compile(rf"(?i:{_NAMED}|sections?|articles?|clauses?)\s+(?:{_NAME_LABEL})[.:]?")
_FURNITURE = re.compile(
    r"(?:\s*\n\s*(?:Source:[^\n]{0,200}|-?\s?\d{1,3}\s?-?"
    r"|(?i:page)\s+\d{1,3}(?:\s+of\s+\d{1,3})?[^\n]{0,40}"
    r"|(?i:exhibit)\s+\d{1,2}\.\d{1,3}(?:\.\d)?"
    r"|\[[^\]\n]{0,60}(?i:signature|remainder|blank)[^\]\n]{0,60}\]"
    r"|\d{4}-\d{4}-\d{4}[^\n]{0,20}"
    r"|\*\s?Confidential\s+treatment[^\n]{0,80}))+\s*$"
    r"|(?<=[\"”.\]])\s+\d{1,3}\s*$"
)
_SENTENCE_END = re.compile(
    r"[.?!](?=[\"”’')\]]{0,3}(?:\s|$))|[:;](?=\s|$)|\n[^\S\n]*\n"
    r"|(?<![^\S\n])[^\S\n]{3,}(?=(?:\([a-zA-Z0-9]{1,4}\)|\d{1,2}\.|[A-Za-z]\.)\s{1,9}[A-Z\"“])"
)
_PAGE_NUMBER = re.compile(r"\s*\n\s*-?\s?\d{1,3}\s?-?[^\S\n]*\n(?=\s*[\"“(A-Z])")
_PAGE_BREAK = re.compile(r"(?:\s*\n\s*(?:-?\s?\d{1,3}\s?-?|Source:[^\n]{0,200})(?=\s*\n)){0,4}\s*")
_ABBREVIATION = re.compile(
    r"(?:\b(?:No|Nos|Inc|Corp|Ltd|Co|St|Mr|Mrs|Ms|Dr|vs|Sec|Art|Cl|Para|Ref|Attn|approx|cf"
    r"|e\.g|i\.e|L\.P|U\.S|N\.A|S\.A|p|pp|Messrs|Jr|Sr|viz)|(?:^|\s)[A-Z])$",
    re.IGNORECASE,
)
_ENDS_WITH = re.compile(
    r"\s*,?\s*(?:(?:appearing|found|contained|located|set\s+forth)\s+)?at\s+the\s+(?:very\s+)?end\s+of\s+"
    rf"(?:the\s+)?(?:existing\s+|current\s+)?(?:{_NUMBERED}|definition|such|that)\b",
    re.IGNORECASE,
)
_TO_DEFINITION = re.compile(
    r"\b(?:end|beginning|start)\s+of\s+(?:the\s+)?(?:defined\s+term|definition)\b", re.IGNORECASE
)
_LETTER_LIST = re.compile(rf"\b(?i:{_NUMBERED})\s{{0,3}}\d[\d.]{{0,8}}(?:\s+[A-Z])?$")

# Phrases that hold a verb of change but change nothing here.
_VERB = (
    r"(?:amended|modified|supplemented|revised|varied|restated|replaced|extended|changed|deleted"
    r"|altered|waived|renewed|superseded|added|inserted|cancell?ed|amend|modify|supplement|vary"
    r"|restate|extend|change|delete|update|renew)"
)
_IDLE = re.compile(
    r"\b(?:as(?:\s+such\s+\w+)?(?:\s+(?:shall|will))?|if|until|when|unless|been|not|may|can|could|might|cannot|was|were|since|to\s+be)\s+"
    r"(?:(?:so|last|previously|heretofore|further|be|hereafter|otherwise|hereby|expressly"
    r"|specifically|from\s+time\s+to\s+time|only|to|is|are|same)\s+){0,4}"
    rf"{_VERB}(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|and/or)\s+)(?:further\s+)?{_VERB}){{0,5}}"
    r"(?:\s+(?:by|in|pursuant\s+to)\s+(?:(?:that\s+certain|the|item\s+\d+\s+of)\s+)?"
    r"(?:Amendment\s+\S{1,6}|[^,;:.()]{0,60}))?"
    r"|\b(?:desires?|desired|wish(?:es|ed)?|intends?|wants?|proposed?s?|seeks?|power|right|obligations?"
    r"|purpose\s+of\s+this\s+\w+\s+is|in\s+order)\s+to\s+(?:\w+\s+){0,3}?"
    rf"{_VERB}(?:\s+(?:and|or)\s+{_VERB})?",
    re.IGNORECASE,
)


# "Pursuant to Section 12, Section 5 is amended": the first clause does not change.
# "Article 3 / Article 9 of the JVA is cancelled": the amendment's own bare heading
_OWN_HEADING = re.compile(
    r"\b(?P<own>Article|ARTICLE|Section|SECTION|Clause|CLAUSE|Paragraph|§)\s{1,3}(?:\d{1,2}|[IVX]{1,5})[.:]?\s{1,6}"
    r"(?=(?:(?:In|After|Before|The|Under)\s{1,3})?(?i:(?P=own))s?\s{1,3}\d)"
)
_LEAD_IN = re.compile(
    r"(?:^|(?<=[.;:)]\s)|(?<=\n)|(?<=\s\s))"
    r"(?:Consistent\s+with|Pursuant\s+to|In\s+accordance\s+with|Notwithstanding|Subject\s+to|In\s+connection\s+with"
    r"|As\s+(?:permitted|contemplated|provided|required)\s+(?:by|in|under)|In\s+addition\s+to|Without\s+limiting)\s+"
    r"[^,;:\n]{3,200}?,(?=\s+(?!and\b|or\b)[A-Za-z(])(?!\s+(?i:sections?|clauses?|articles?)\s+\d[\w.()]{0,12}\s*(?:,|and\b|or\b))",
)

# ----------------------------------------------------------- sentence reading

_VERBS = re.compile(
    r"(?:\b|(?<=\d))(?:(?P<del>(?:delet(?:e|es|ed|ing|ion)|remov(?:e|ed|ing|al)"
    r"|str(?:ike(?!\s+pric)|ikes|iking|icken|uck)(?:\s+out)?|cancell?(?:ed|ing)?|omit(?:ted|ting)?(?!\s+to\b)"
    r"|revoked|rescinded|eliminat(?:e|ed|ing)))"
    r"|(?P<now>now\s+(?:be\s+)?(?:reads?|provides?|states?|referred\s+to\s+as|required\s+to)"
    r"|to\s+(?:now\s+)?read|(?:shall|should|will)\s+(?:now\s+|hereafter\s+)?read)"
    r"|(?P<rep>(?:replac(?:e|es|ed|ing|ement)|supersed(?:ed|ing)"
    r"|amend(?:ed|ing|s)?,?\s+and\s+(?:hereby\s+)?restat(?:ed|ing|es?)|restat(?:ed|ing|e)))"
    r"|(?P<sub>substitut(?:e|es|ed|ing|ion))"
    r"|(?P<ins>(?:add(?:ed|ing|ition|s)?|insert(?:ed|ing|ion|s)?|append(?:ed|ing)?"
    r"|includ(?:e|ed|es|ing)|incorporat(?:e|ed|ing)))"
    r"|(?P<am>(?:amend(?:ed|ing|s)?|modif(?:y|ied|ying|ies)|revis(?:e|ed|ing)|chang(?:e(?!\s+orders?\b)|ed|ing)"
    r"|var(?:y|ied|ying)|extend(?:ed|ing|s)?|supplement(?:ed|ing)|correct(?:ed|ing)"
    r"|updat(?:e|ed|ing)|re-?number(?:ed|ing)|re-?designat(?:ed|ing)|re-?letter(?:ed|ing)|reduced|increased|shortened)))\b",
    re.IGNORECASE,
)
_PASSIVE_LEAD = re.compile(
    r"(?:\b(?:is|are|be|hereby|now|being|and|or|by|further|also|therefore|thereby|entirety)|[,&])"
    r"(?:\s+(?:hereby|further|also|each|both|now|entirely|accordingly|intentionally|deemed|and"
    r"|automatically|in\s+(?:its|their)\s+entirety)){0,3}\s*$",
    re.IGNORECASE,
)
_ACTIVE_LEAD = re.compile(
    r"(?:\b(?:to|and|hereby|shall|or|then|by|also|further|agree|are|is|be|parties)|[,;:)\"”’])"
    r"(?:\s+(?:hereby|further|also|then)){0,2}\s*$",
    re.IGNORECASE,
)
_NOUN = re.compile(r"(?:ion|al|ement)$", re.IGNORECASE)
_INSTEAD = re.compile(
    r"\b(?:in\s+(?:lieu|place|substitution)\s+(?:thereof|therefor|of)"
    r"|in\s+(?:its|their)\s+(?:place|stead|lieu)|therefore?|instead|in\s+lieu)\b",
    re.IGNORECASE,
)
_NTH = (
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|final|penultimate"
    r"|next\s+to\s+last|second\s+to\s+last|introductory|opening|closing|concluding"
    r"|1st|2nd|3rd|\dth)\b"
)
_UNIT = re.compile(
    rf"\b(?:(?P<ord>{_NTH})\s+"
    r"(?:(?P<count>two|three|four|five)\s+|full\s+|complete\s+|grammatical\s+"
    r"|\(\S{1,4}\)\s+)?(?P<what>sentences?|paragraphs?|lines?|bullets?(?:\s+points?)?|rows?"
    r"|columns?|provisos?|subparagraphs?|clauses?)"
    rf"|(?P<whole>(?:the|an?|both|each)\s+(?:entire\s+)?(?:(?!{_NTH})[a-z]+\s+){{0,2}}"
    r"(?:table|list|chart"
    r"|address(?:es)?|preamble|heading|title|caption|proviso|parenthetical|formula|footnote"
    r"|sentence|figure|number|percentage|amount|phrase|words?)))\b",
    re.IGNORECASE,
)
_LASTING = {"table", "list", "chart", "preamble", "heading", "title", "caption", "footnote"}
_TERM_BEFORE = re.compile(
    r"\b(?:definitions?|defined\s+terms?|meaning)\s+(?:(?:of|for)\s+)?(?:the\s+)?"
    r"(?:defined\s+)?(?:terms?\s+)?$",
    re.IGNORECASE,
)
_DEFINITIONS = re.compile(r"\b(?:definitions?|defined\s+terms?)\b", re.IGNORECASE)
_ALIAS_BEFORE = re.compile(
    r"\(\s*(?:(?:the|each|a|an|as|collectively|together|titled|entitled|this)[\s,]+){0,3}$"
    r"|\b(?:titled|entitled|captioned|headed|called)\s*,?\s*$",
    re.IGNORECASE,
)
_NOT_TARGET = re.compile(
    r"\b(?:in\s+accordance\s+with|pursuant\s+to|subject\s+to|notwithstanding|specified\s+in"
    r"|as\s+(?:defined|provided|set\s+forth|specified|described|referenced)\s+in|unamended"
    r"|relat\w+\s+to|such|contemplated\s+(?:by|in)|as\s+per|this|comply\s+with|required\s+by|under|attached\s+as"
    r"|attached\s+hereto\s+as|set\s+forth\s+(?:on|in)\s+the\s+attached|with|by|per|via"
    r"|conform\s+to|identified\s+in|except\s+for|including(?:,?\s+without\s+limitation,?)?)"
    r"\s+(?:the\s+|a\s+|an\s+|new\s+|attached\s+|such\s+){0,3}$",
    re.IGNORECASE,
)
# "the price payable under Section 6 is increased": the thing that changes stands in Section 6
_HELD_IN = re.compile(
    r"\s*(?:(?:the\s+)?parties\s+(?:\w+\s+){0,2}agree\s+that\s+)?(?:the|any|all|each)\s+(?:[\w-]+\s+){1,8}?"
    r"(?:under|pursuant\s+to|as\s+(?:defined|provided|set\s+forth|specified|described)\s+in|specified\s+in)\s+",
    re.IGNORECASE,
)
_NEW_REF = re.compile(
    r"\b(?:new|additional|as|following)\s+(?:an?\s+|the\s+)?(?:new\s+|additional\s+)?"
    r"(?:\w+\s*,\s*)?$",
    re.IGNORECASE,
)
_BESIDE = re.compile(
    r"\b(?P<side>after|before|following|preceding|below|above|between|prior\s+to)\s+"
    r"(?:the\s+|existing\s+|current\s+|end\s+of\s+){0,3}$",
    re.IGNORECASE,
)
_AT_END = re.compile(
    r"\b(?:(?:at|to)\s+the\s+(?:very\s+)?(?:end|bottom|conclusion)\b|end\s+thereof)", re.IGNORECASE
)
_AT_START = re.compile(
    r"\bat\s+the\s+(?:very\s+)?(?:beginning|start|commencement)\b", re.IGNORECASE
)
_END_OF_UNIT = re.compile(
    rf"\bend\s+of\s+(?:the\s+)?({_NTH}\s+(?:sentence|paragraph|bullet|line|row|proviso))\b",
    re.IGNORECASE,
)
_ATTACHED = re.compile(
    r"\b(?:attached|annexed|appended)\b"
    r"|\b(?:Exhibit|Schedule|Annex|Appendix|Attachment)\s+\S{1,6}\s+(?:hereto|to\s+this)\b"
    r"|\bset\s+(?:forth|out)\s+(?:in|on)\s+(?:the\s+)?"
    r"(?:Exhibit|Schedule|Annex|Appendix|Attachment)\b",
    re.IGNORECASE,
)
_LEADS_IN = re.compile(
    r"\b(?:as\s+follows?|the\s+following|to\s+read|now\s+reads?|set\s+(?:forth|out)\s+below)"
    r"\W{0,2}$",
    re.IGNORECASE,
)
_COLON_LEAD = re.compile(
    r"\b(?:follow(?:s|ing)?|below|reads?|with|by|therefor|thereof|stead|place|lieu|to|entirety)"
    r"(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
_PREVIOUS = re.compile(
    r"\b(?:previously|formerly|currently|presently|originally)\s+"
    r"(?:reads?|stated?s?|provide[ds]?|required)(?:\s+as\s+follows|\s+to)?\s*:?\s*$"
    r"|\bwas\s+required\s+to\s*:?\s*$",
    re.IGNORECASE,
)
_NOW_READS = re.compile(
    r"(?:\b(?:it|this|such|the|which|and)\s+(?:\w+\s+){0,4}?)?"
    r"\b(?:(?:is\s+)?now\s+(?:reads?|required\s+to|provides?|states?)"
    r"|(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:amended|changed|revised|modified|replaced|deleted)"
    r"[^.;:\n]{0,80}?(?:read|follow(?:s|ing)|with|by)\b"
    r"|(?:shall|will)\s+(?:now\s+|hereafter\s+)?read)[^.;:\n\"“]{0,50}[:,]?",
    re.IGNORECASE,
)
_EVERYWHERE = re.compile(
    r"\b(?:each|every|all|any)\s+(?:and\s+(?:every|all)\s+)?"
    r"(?:references?|instances?|occurrences?|mentions?|uses?|place)\b"
    r"|\b(?:where|when)(?:ver|\s*soever)\s+(?:it|they|such|the|used)\b|\bthroughout\b"
    r"|\bin\s+each\s+(?:place|instance)\b|^\s*References?\s+to\b",
    re.IGNORECASE,
)
_WHOLE_AGREEMENT = re.compile(
    r"\bamend(?:ed|s|ing)?\s*,?\s+and\s+(?:hereby\s+)?restate[ds]?\b", re.IGNORECASE
)
_AGREEMENT = re.compile(
    r"\b(?:Agreement|Contract|Lease|Licen[cs]e|Deed|GMA|MSA|Plan|Letter|Note)\b"
)
_INLINE_NEW = re.compile(
    r"\b(?:(?:replac\w+|substitut\w+)\s+(?:it\s+|them\s+|same\s+|the\s+same\s+)?"
    r"(?:in\s+(?:its|their)\s+entirety\s+)?(?:with|by)"
    r"|(?:amended|changed|revised|modified|corrected|extended|increased|reduced|shortened)"
    r"(?:\s+from\s+(?P<old>[^;:]{1,120}?))?\s+to(?:\s+(?:be|read)(?:\s+as)?)?"
    r"|(?:shall|will|should)\s+(?:now\s+|hereafter\s+)?read(?:\s+as)?|now\s+reads?(?:\s+as)?"
    r"|set\s+at"
    r"|(?:chang|increas|reduc|decreas|extend|revis|adjust|modify)(?:e|ing)?\s+(?:the\s+)?[^;:]{0,80}?\s*from\s+(?P<was>[^;:]{1,80}?)\s+to)\s+(?P<new>\S[^;:]{0,400}?)\s*[.;]?\s*$",
    re.IGNORECASE,
)
_FROM_TO = re.compile(  # "to change the Expiry Date from May 1, 2020 to May 1, 2021"
    r"\b(?:chang|increas|reduc|decreas|extend|revis|adjust|modify)(?:e|ing|ed)?\s+(?:[^;:]{0,80}?\s)?"
    r"from\s+(?P<was>[^;:]{1,60}?)\s+to\s+(?P<new>[^;:]{1,60}?)\s*[.;]?\s*$",
    re.IGNORECASE,
)
_INFINITIVE = re.compile(
    r"(?:(?:be|also|further)\s+)?(?:provide|increase|decrease|reduce|add|include|delete|remove|replace|allow|permit|reflect"
    r"|extend|clarify|correct|change|require|state|make|give|grant|specify|incorporate|exclude|update|modify|amend"
    r"|eliminate|expand|limit|set|conform|ensure|take|adjust|substitute|insert|restrict|describe|show|waive)\b"
    r"(?!\s*[\"“])",
    re.IGNORECASE,
)
_AS_SAID = re.compile(
    r"\b(?:amended|modified|varied|changed)\s+(?:and\s+\w+\s+)?(?:only\s+)?(?:as|to\s+the\s+extent|in\s+the\s+manner)\s+"
    r"(?:expressly\s+)?(?:set\s+(?:forth|out)|provided|follows|described|stated|specified)\b",
    re.IGNORECASE,
)
_PROVIDES = re.compile(r"\bto\s+provide\s+that\s*:?\s+", re.IGNORECASE)
_MOVED = re.compile(
    rf"\bre-?(?:numbered|designated|lettered)\s+(?:as|to\s+be|to)\s+(?P<new>(?:(?:new|{_NUMBERED})\s+){{0,2}}(?:{_NUM_LABEL}))",
    re.IGNORECASE,
)
_DESCRIBED = re.compile(
    r"\bto\s+(?:provide|allow|permit|reflect|clarify|require|impose|adapt|ensure|conform"
    r"|delete\s+the\s+applicable|the\s+extent|remove\s+any|add\s+thereto\s+any|comply|modify)\b"
    r"|\bre-?(?:numbered|designated|lettered)\s+(?:as|to)\b|\bas\s+(?:needed|necessary|required|appropriate|applicable)\b|\bmutatis\s+mutandis\b"
    r"|\bso\s+as\s+to\b|\bin\s+good\s+faith\b",
    re.IGNORECASE,
)
_SEPARATE = re.compile(
    rf"\b(?:and|;|,)\s+(?:\(\w{{1,3}}\)\s+)?by\s+(?={_CHANGE})"
    rf"|(?:,|;|\band)\s+\((?:[a-z]{{1,4}}|\d)\)\s+(?=(?:by\s+)?(?:the\s+)?{_CHANGE})"
    r"|(?:(?:,|;|\band)\s+|(?<=amended\s))(?:such|so)\s+that\s+",
    re.IGNORECASE,
)
_SAID = (
    r"(?:(?:words?|phrases?|terms?|references?(?:\s+to)?|figures?|numbers?|date|amount|expression"
    r"|text|language|sentence|paragraph|percentage)(?:\s+and\s+(?:figures?|numbers?))?)"
)
_OLD_FOR = re.compile(
    r"\b(?:instead\s+of|in\s+(?:lieu|place|substitution)\s+of)\s+(?:the\s+)?(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
_NEW_BEFORE = re.compile(
    r"\b(?:with|by|to|be|read|reads|as|following|therefore?|thereof|stead|place|lieu|at|is|now)"
    rf"\s*[:,]?\s+(?:(?:the|a)\s+)?(?:(?:new\s+|following\s+)?{_SAID}\s*[:,]?\s+)?(?:to\s+)?$",
    re.IGNORECASE,
)
_ANCHOR_BEFORE = re.compile(
    r"(?<!\bthe\s)\b(?P<side>after|before|between|following|preceding|prior\s+to)\s+(?:the\s+)?"
    rf"(?:(?:[a-z]+\s+){{0,3}}?(?:{_SAID}|definition(?:\s+of)?)"
    r"(?:\s+(?:that\s+reads?|reading|beginning(?:\s+with)?|ending(?:\s+with)?))?\s*[:,]?\s+)?$",
    re.IGNORECASE,
)
_DEFINED = re.compile(
    r"(?:(?<![\w])(?P<label>\(?(?:\d{1,3}(?:\.\d{1,3}){0,4}[a-zA-Z]?|[a-zA-Z])[.)]?)[^\S\n]{1,20})?"
    r"[\"“'‘](?P<term>[^\"”“\n]{1,100}?)[\"”'’]\s{0,12}(?:\([^()\n]{0,80}\)\s{0,4})?"
    r"(?:,?\s?(?:in\s+respect\s+of|with\s+respect\s+to|when\s+used|as\s+to)\s[^\"“”.;\n]{1,80}?,?\s"
    r"(?=(?:shall\s|will\s)?means?\b))?"
    r"(?:,?\s{0,4}(?:shall|will)\s{1,12}(?:mean|have|be)|means?|has|is\s+defined|refers?)\b"
    r"|(?<![\w])[\"“](?P<term2>[^\"”“\n]{1,80}?)[\"”]\s{0,3}:(?=\s)"
    r"|(?<![\w])[\"“](?P<term3>[A-Z][^\"”“\n:]{1,60}?)(?<!\d)(?::\s|\s+means\s)(?=[^\"”“]{12})"
    r"|(?<![\w])[\"“](?P<term4>[A-Z][^\"”“\n:]{1,60}?)[\"”]\s{1,3}are\s"
    r"(?!\s{0,3}(?:each|hereby|deleted|amended|replaced|added|removed|further|defined|used|both)\b)"
)
# "Rent Date. The first day of each month." in quotation marks as a whole
_QUOTED_WHOLE = re.compile(
    r"(?m)^[^\S\n]*[\"“](?P<term>[A-Z][\w&/’'-]*(?:[^\S\n][\w&/’'-]+){0,7})\.\s(?=[A-Z][^\"“”\n]{20})"
)
# The same without quotation marks. It is only used where the instruction speaks of a definition.
_PLAIN_DEFINED = re.compile(
    r"(?m)^[^\S\n]*(?P<term>[A-Z][\w&/’'-]*(?:[^\S\n](?:[A-Z][\w&/’'-]*|of|and|for|the)){0,7})"
    r"(?::\s|[^\S\n]+(?:means?|(?:shall|will)[^\S\n]+mean|has[^\S\n]+the[^\S\n]+meaning)\b)"
)
_TERM_NAMED = re.compile(
    r"\bdefinitions?\s+(?:of|for)\s+(?:the\s+term\s+)?(?P<term>[A-Z][\w&/-]*(?:\s+(?:(?:of|and)\s+)?[A-Z][\w&/-]*){0,6})"
    r"(?=\s*(?:,|\b(?:in|is|are|shall|will|set|contained|appearing|under|hereby|and|as|by|to|with)\b))"
)
_VOID = re.compile(
    r"\b(?:null\s+and\s+void|of\s+no\s+(?:further\s+)?(?:force|effect)|no\s+longer\s+(?:applies|apply|applicable)"
    r"|(?:is|are)\s+(?:hereby\s+)?(?:waived|suspended|terminated|inapplicable))\b",
    re.IGNORECASE,
)
_CHANGE_NOUN = re.compile(
    r"\bthis\s+(?:amendment|addendum|letter)\s+(?:shall\s+|will\s+)?"
    r"(?:effects?|makes?|constitutes?)\s+an?\s+(?:change|modification)\b",
    re.IGNORECASE,
)
_MARKS_ONLY = re.compile(
    r"\b(?:delet|replac|remov|strik|substitut|chang)\w*\s+(?:the\s+)?(?:\w+\s+)?"
    r"(?:period|full\s+stop|comma|semi-?colon|punctuation)\b",
    re.IGNORECASE,
)
_READ_AS = re.compile(
    r"\b(?:(?:all|any|each|every)\s+(?:other\s+)?)?references?\s+(?:in\s+[^.;]{1,120}?\s)?to\b[^.;]{0,300}?"
    r"\b(?:shall|will|is\s+to|are\s+to|should|(?:is|are)\s+hereby)\s+"
    r"(?:(?:be|now|hereafter|hereby|also|instead|read\s+and(?:\s+be)?)\s+){0,3}"
    r"(?:read\s+as(?!\s+(?:follows?|set|[\"“]))|construed|interpreted|understood|deemed|treated|mean|refer)\b"
    r"|\b(?:sections?|clauses?|articles?|schedules?|exhibits?)\s+[\d(A-Z][^.;]{0,100}?"
    r"\b(?:shall|will|is\s+to|are\s+to)\s+(?:be\s+)?(?:\w+\s+)?"
    r"(?:read\s+as\s+(?:if|though)|construed|interpreted)\b",
    re.IGNORECASE,
)
_MEANS = re.compile(
    r"\b(?:(?:interpreted|construed|deemed|understood|treated|read)\s+(?:to\s+be|to\s+mean|to\s+include|as)"
    r"(?:\s+(?:referring\s+to|(?:a\s+)?references?\s+to))?|(?:shall|will)\s+(?:mean|refer\s+to)|references?\s+to(?=[^.;]{1,90}$))\s+",
    re.IGNORECASE,
)
_SELF_REFERENCE = re.compile(
    r"\breferences?\s+(?:in\s+[^.;]{1,120}?\s)?to\s+(?:the\s+|this\s+)?[\"“']?(?:\w+\s+){0,2}Agreement[\"”']?\s+[^.;]{0,120}"
    r"\b(?:amended|amendment)\b|"
    r"\bas\s+(?:so\s+)?(?:amended|modified|supplemented|varied|defined)\b|\b(?:this|such)\s+amendment\b"
    r"|\bmeanings?\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"[\s\"“(]*(?:provided\s*,?\s+(?:that|however)[\s,]+(?:that\s+)?)?"
    r"(?:if|in\s+the\s+event|unless|should|whenever|where|to\s+the\s+extent|in\s+case)\b",
    re.IGNORECASE,
)
# Words that limit a change or make it depend on something. Then a person has to read it.
_QUALIFIED = re.compile(
    r"\bexcept\b(?!\s+as\s+(?:\w+\s+){0,2}(?:amended|modified|provided|set|stated|herein|specified)\b)"
    r"|\bother\s+than\b|\bsave\s+(?:for|as|that|in)\b|\bwith\s+the\s+exception\s+of\b|\bexcluding\b"
    r"|\bbut\s+(?:not|only)\b|\bapart\s+from\b|\bunless\b|\bif\b(?!\s+any\b)|\bin\s+the\s+event\b"
    r"|\bprovided\s*,?\s+(?:that|however)\b|\b(?:subject\s+to|contingent\s+(?:up)?on)\b"
    r"|\b(?:when|once|as\s+soon\s+as)\b"
    r"|\b(?:(?:up)?on|after|following)\s+(?:the\s+)?"
    r"(?:(?:prior|written|final|regulatory|\w+['’]s)\s+){0,3}"
    r"(?:receipt|payment|completion|expiry|occurrence|satisfaction|delivery|closing|approval|consent)\b"
    r"|\bonly\s+(?:to|in|for|if|when|where|with)\b|\bsolely\b|\bto\s+the\s+extent\b"
    r"|\bfor\s+(?:the|a)\s+(?:\w+\s+)?period\b|\bfor\s+(?:the\s+)?purposes?\s+of\b(?!\s+(?:this|clarity))"
    r"|\buntil\b|\btemporarily\b|(?:^\W*|\b(?:deleted|replaced|amended|removed|entirety)\s+)"
    r"(?:in\s+(?:respect|relation)\s+(?:of|to)|with\s+respect\s+to)\b",
    re.IGNORECASE,
)
# "are added (or, to the extent already there, amended and restated)": both can be done
_ADDED_OR_RESTATED = re.compile(
    r"\(?\s*(?:and\s*/?\s*)?or,?\s+(?:to\s+the\s+extent|if|where)\s+[^().;:]{3,80}?"
    r"\b(?:amended|restated|replaced)\b[^().;:]{0,60}\)?"
    r"|\bto\s+the\s+extent\s+(?:not\s+)?already\s+(?:defined|included|set\s+forth|contained)[^().;:]{0,60}",
    re.IGNORECASE,
)
_NOT_DONE = re.compile(
    r"^[\s\"“(]*(?:neither|no\s+(?:part|provision)\s+of|none\s+of)\b|\bin\s+no\s+way\b"
    r"|\bnot\s+(?:be\s+)?(?:hereby\s+|being\s+)?(?:deleted|amended|replaced|modified|removed|changed|varied)\b",
    re.IGNORECASE,
)
_OWN_DATE = re.compile(
    r"\b(?:effective|with\s+effect|as|commencing|beginning|starting)"
    r"(?:\s+(?:from|on|as\s+of|as\s+from|of|and\s+including))*\s+(?=\S)",
    re.IGNORECASE,
)
_SIGNS = re.compile(r"\band\s+(?:\w+\s+)?(?:execute|deliver|enter|sign|issue)\b", re.IGNORECASE)
_UNKNOWN_DATE = re.compile(
    r"\b(?:effective|with\s+effect)\s+(?:from|upon|on|when)\s+(?:the\s+)?"
    r"(?!(?:date\s+(?:of\s+this|hereof)|effective|amendment|execution|signature|signing|first\s+set)\b)"
    r"(?=(?:completion|closing|receipt|payment|approval|expiry|occurrence|delivery|satisfaction)\b)",
    re.IGNORECASE,
)
_CONDITIONAL = re.compile(
    rf",\s+(?:then\s+)?(?=(?:{_NUMBERED}|{_NAMED})\s+(?:{_NUM_LABEL})\s+(?:is|are|(?:shall|will)\s+be)\s+"
    r"(?:hereby\s+|automatically\s+)?(?:deleted|replaced|amended|added|removed)\b)",
    re.IGNORECASE,
)
_RARE = re.compile(
    r"\b(?:is|are|(?:shall|will)\s+be)\s+(?:hereby\s+)?"
    r"(?:moved|relocated|reinstated|restored|transposed|swapped|reordered)\b",
    re.IGNORECASE,
)
_RENUMBERED = re.compile(
    r"\b(?:the\s+)?(?:remaining|following|subsequent|succeeding|later|other)\s+(?:\w+\s+){1,4}"
    r"(?:(?:shall\s+be|are|is|being|to\s+be)\s+)?(?:hereby\s+)?re-?(?:numbered|lettered)(?:\s+accordingly)?"
    r"|\bre-?(?:numbered|lettered)\s+accordingly\b",
    re.IGNORECASE,
)
_RANGE_JOIN = re.compile(
    r"[\s,]*(?:and\s+)?(?:through|thru|until|up\s+to|down\s+to|ending|concluding)\b[^\n]{0,40}",
    re.IGNORECASE,
)
_TO_JOIN = re.compile(
    rf"[\s,]*to\s+(?:and\s+including\s+)?(?:the\s+)?(?:{_SAID}\s+)?", re.IGNORECASE
)
_PART_OF = re.compile(
    rf"\b(?:beginning|starting|commencing|ending)\s+(?:with\s+)?(?:the\s+)?(?:{_SAID}\s+)?$",
    re.IGNORECASE,
)
_PAIR_WITH = re.compile(rf"\s*(?:with|by)\s+(?:the\s+)?(?:{_SAID}\s+)?", re.IGNORECASE)
_PAIR_AND = re.compile(rf"\s*(?:,|;|,?\s*and)\s+(?:the\s+)?(?:{_SAID}\s+)?", re.IGNORECASE)
_QUOTED_NEXT = (
    rf"(?:(?:the|each)\s+)?(?:{_SAID}\s+)?[\"“][^\"“”\n]*[\"”]\s+(?:is|are|(?:shall|will)\s+be)\s+"
    rf"(?:hereby\s+)?{_CHANGE}"
)
_NEXT_CHANGE = re.compile(
    rf"(?:,\s*and|;\s*and|\band|,|;)\s+(?=(?:{_QUOTED_NEXT}"
    rf"|in\s+(?:the\s+)?(?:{_NUMBERED}|{_NAMED})\s+(?:{_NUM_LABEL})[^.;]*?\b{_CHANGE}))",
    re.IGNORECASE,
)
_ADDS_ELSEWHERE = re.compile(
    r"(?:,\s*and|;\s*and|\band|,|;)\s+(?=(?:by\s+)?(?:insert|add)(?:ing)?\b)", re.IGNORECASE
)
_PLACED = re.compile(
    r"\b(?:after|before|following|preceding|at\s+the\s+(?:end|beginning|start))\b", re.IGNORECASE
)
_WITH = re.compile(r"\b(?:with|by)\b", re.IGNORECASE)
_BY_REFERENCE = re.compile(
    r"\bincorporated\s+(?:herein|hereby|into\s+this\s+(?:amendment|addendum))\b|\bmade\s+(?:a\s+)?part\s+hereof\b",
    re.IGNORECASE,
)
_CAPTION = re.compile(
    r"(?m)^[^\S\n]*((?!SECTION|ARTICLE|CLAUSE|PART)[A-Z][A-Z&-]+(?:,?[ ][A-Z&-]{2,}){0,7})"
    r"[.:](?=\s)"
)
_CLAUSE_WORDS = re.compile(
    r"\b(?:provisions?|text|terms|content|entirety|language|wording|whole|remainder|definitions?"
    r"|(?:sub-?)?sections?|(?:sub-?)?clauses?|(?:sub-?)?paragraphs?|articles?|exhibits?|schedules?|following|new|parties|existing"
    r"|foregoing|same|agreement|parts?|items?|is|are|be|to|by|hereby|references?|term)\b",
    re.IGNORECASE,
)
_WHICH_ONE = re.compile(
    r"(?i)\b(?:first|second|third|fourth|last|final|\d(?:st|nd|rd|th))\s+"
    r"(?:\w+\s+)?(?:instance|occurrence|reference|appearance|time|place|use|mention|line)s?\b"
    r"|\bother\s+than\b|\bexcept\b|\bonly\b"
)
_STRETCH = re.compile(
    r"(?i)\b(?:before|after|from|between|beginning|starting|ending|through|until|following|preceding"
    r"|everything|heading|definitions?)\b[^.;]{0,40}$"
)
_TAKES = re.compile(r"(?i)\b(?:replac|delet|strik|remov|chang|amend)\w*\b[^.;]{0,80}$")
_GIVES = re.compile(
    r"(?i)(?:\bwith|\bby|\binserting|\bsubstituting|\badding|\bto|\binsert|\bsubstitute)\s+"
    r"(?:(?:therefor|in\s+(?:lieu|place)\s+thereof|in\s+its\s+place)\s*,?\s+)?"
    r"(?:(?:a|an|the|new|following)\s+){0,3}(?:(?:references?|phrase|words?|text|term|amount|date"
    r"|number|figure|language)\s+)?(?:to\s+)?$"
)
_PUTS = re.compile(r"(?i)\b(?:insert|add)(?:ing|ed|s)?\b[^.;]{0,60}$")
_BESIDE_WORDS = re.compile(
    r"(?i)\W*(?:(?:immediately|directly)\s+)?(?P<side>after|before|following|preceding|prior\s+to)\s+"
    r"(?:(?:the|each|every|any|instances?|occurrences?|references?|words?|phrase|text|term|of|to"
    r"|where|it|appears?)\s+){0,6}"
)
_UNIT_OF_TERM = re.compile(
    rf"(?i)\b(?P<verb>delet|replac|strik|remov|amend|restat)\w*\s+(?:and\s+restating\s+)?the\s+"
    rf"(?P<unit>(?:(?:{_NTH})\s+(?:sentence|paragraph))|(?:pricing\s+|rate\s+)?(?:grid|table|chart)"
    r"|proviso)\s+(?:(?:appearing|contained|set\s+forth|included)\s+)?"
    r"(?:(?:of|in|at\s+the\s+end\s+of)\s+(?:the|said|such|that)\s+definition|there(?:in|of))\b"
)
_BESIDE_TABLE = re.compile(  # "the language prior to the table is amended"
    r"(?i)\b(?:language|text|words?|wording|provisions?)\s+(?:\w+\s+)?(?:prior\s+to|preceding|before|after"
    r"|following|above|below|under)\s+(?:the\s+|such\s+)?(?:\w+\s+)?(?:table|grid|chart|list|proviso)\b"
)
_PIECE_GOES = re.compile(
    # "The lead-in clause to Section 8(a)", "by deleting the schedule therein"
    r"(?i)\b(?:lead-?\s?in|introductory|opening)\s+(?:\w+\s+)?(?:to|of|in)\b"
    r"|\bdeleting\s+the\s+(?:schedule|table|grid|chart|matrix|formula)\b(?!\s*\d)"
)
_PLAIN_TERM = re.compile(  # a term without quotation marks
    r"\bdefinition\s+of\s+(?P<term>[A-Z][\w’'&/()-]*(?:\s+(?:(?:of|and|the|or|in|to|for)\s+)?"
    r"[A-Z(][\w’'&/()-]*){0,9})\s*(?=$|[.,;]|in\s+(?:its|their)\b|there(?:in|from)\b|from\b|and\b)"
)
_PART_OF_TERM = re.compile(
    r"(?i)\b(?:grid|table|chart|matrix|proviso|sentence|parenthetical|paragraph)s?\s+"
    r"(?:\w+\s+){0,3}?(?:in|of|to|within|from|under)\s+(?:the\s+)?definitions?\b"
)
_OBJECT = re.compile(
    r"\s*(?:the|that|any|all|such)\s+(?P<what>[A-Za-z][^,;:.\"“”]{2,90}?)"
    r"(?:,?\s+(?:as\s+)?(?:contained|set\s+forth|specified|listed|stated|provided|described|referred\s+to|shown|found))?"
    r"\s+(?:in|of|under|from|at|on|to)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_PASSIVE = re.compile(r"\s*(?:is|are|be|(?:shall|will)\s+be)\s+(?:hereby\s+)?")
_IN_THEIR_PLACE = re.compile(r"(?i)in\s+(?:its|their|lieu|place)\s+(?:place|stead|lieu|thereof)\b")
_DIRECT = re.compile(
    r"\s*(?:(?:the|existing|current|old|all\s+of|entire(?:ty\s+of)?"
    r"|(?:text|provisions?|contents?|language|wording)\s+(?:of|in))\s+){0,4}",
    re.IGNORECASE,
)
_ALL_OF_IT = re.compile(
    r"\b[Tt]he\s+(?:[\w-]+\s+){0,4}(?:Agreement|Plan|Lease|Contract|Indenture)\s+(?:is|be|shall\s+be)\s+"
    r"(?:hereby\s+)?(?:further\s+)?amended\s+as\s+follows"
)
# "This Section is deleted", or "Deleted in its entirety" below a heading
_MEANS_CLAUSE = re.compile(
    r"^\W*(?:(?:is|are|shall\s+be)\s+)?(?:hereby\s+)?(?:by\s+)?delet\w+\W*(?:$|in\s|it\b|the\s+same\b)"
    rf"|\b(?:this|such|the|said|that)\s+(?:\w+\s+)?(?:{_NUMBERED}|provisions?)\b",
    re.IGNORECASE,
)
_THESE_PARTS = re.compile(
    r"\bfollowing\s+(?:provisions|sections|clauses|articles|terms)\s+(?:of|in)\s+the\s+(?:[\w-]+\s+){0,4}"
    r"(?:Agreement|Plan|Lease|Contract|Indenture)\b",
)
_IN_LIEU_OF = re.compile(
    r"\b(?:in\s+(?:lieu|place|substitution)\s+of|instead\s+of)\b(?!\s+the\s+following)",
    re.IGNORECASE,
)
# 'effective as of the "Start Date" as defined in the Plan' gives a day, not wording
_DAY_BEFORE = re.compile(r"\b(?:effective|as\s+of|from|on|upon)\s+(?:the\s+)?$", re.IGNORECASE)
_DEFINED_THERE = re.compile(r",?\s+(?:\(?as\s+)?defined\s+in\b", re.IGNORECASE)
_UNDER_HEADING = re.compile(
    r"\bunder\s+(?:the\s+)?(?:headings?|captions?|titles?|section(?:\s+for)?)\s+(?:of\s+)?$",
    re.IGNORECASE,
)
_WHOLE_GOES = re.compile(
    r"\s*,?\s*(?:is|are|(?:shall|will)\s+be)\s+(?:hereby\s+)?deleted\s+in\s+(?:its|their)\s+entirety\b",
    re.IGNORECASE,
)
_UNREAD_PART = re.compile(
    rf"\s+(?:(?:the|existing|current)\s+)?(?:{_NUMBERED})\s+(?:[a-z]{{1,4}}[.)(]|\(|\d|[A-Z]{{1,4}}\b)",
    re.IGNORECASE,
)
_OF_AMENDMENT = re.compile(
    r"\s+(?:\([^()]*\)\s+)?(?:of|to|in)\s+the\s+(?:\w+\s+)?(?:Amendment|Addendum)\b(?!\s+(?:No|Number|\d))"
)
_EVERY_REFERENCE_TO = re.compile(
    r"\b(?:all|any|each|every)\s+(?:such\s+)?references?\s+(?:therein\s+)?to\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_OF_THE_CONTRACT = re.compile(  # "Section 7 of the Lease and Section 8 of the Lease"
    r"^\s*of\s+the\s+(?:[A-Z][\w-]*\s+){0,3}(?:Agreement|Amendment|Contract|Deed|Indenture|Lease|Note|Plan)\b"
)
_REFERENCE_TO = re.compile(r"\breferences?\s+(?:therein\s+)?to\s+(?:the\s+)?$", re.IGNORECASE)
# "deleting the grid set forth in such Section"
_PART_GONE = re.compile(
    r"\s+(?:the|such|that|each|any|all)\s+(?:(?:existing|current|entire|whole|old)\s+){0,2}"
    r"(?P<what>[A-Za-z](?:[\w’'/-]|\s){2,70}?)(?=\s*(?:[,(;:]|\b(?:set\s+(?:forth|out)|contained|appearing"
    r"|listed|shown|found|included|therein|thereof|in|of|under|from|at|on|and|with|by|as)\b))",
    re.IGNORECASE,
)
_IN_DEFINITION = re.compile(
    rf"\b(?:{_NUMBERED})\s+(?:{_NUM_LABEL})\s*(?:\([^()]*\)\s*)?(?:thereof\s+)?"
    r"(?:,?\s*(?:contained|set\s+forth)\s+)?(?:of|in|under|to|from)\s+(?:the\s+)?(?:\w+\s+)?(?-i:definitions?)\b",
    re.IGNORECASE,
)
_END_MARK = re.compile(
    r"\b(?P<mark>period|full\s+stop|comma|semi-?colon|punctuation(?:\s+mark)?)\s+at\s+the\s+(?:very\s+)?end\b",
    re.IGNORECASE,
)
_BOTH_SIDES = re.compile(r"\s*,?\s*(?:and\s+)?(?:immediately\s+)?before\b", re.IGNORECASE)
_MARKED_TEXT = re.compile(
    r"\b(?:stricken|struck(?:[- ]through)?|(?:double[- ])?underlined|redlined?|bold(?:ed)?)"
    r"\s+text\b",
    re.IGNORECASE,
)
_ALSO = re.compile(r"[\s,]*(?:and|or|&)?[\s,]*(?:the\s+)?")
_HERE = re.compile(
    r"\b(?:hereby|(?:shall|will)\s+be|agrees?|(?:is|are)\s+(?:further\s+)?(?:amended|modified|extended"
    r"|changed|varied|revised|deleted|replaced|increased|reduced|shortened|corrected|renumbered))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Verb:
    start: int
    end: int
    type: str


@dataclass(slots=True)
class _Item:
    """A numbered paragraph of the amendment itself."""

    start: int
    marks: tuple[_Mark, ...]
    end: int = 0
    heading: str = ""
    sentences: list[Range] = field(default_factory=list)
    changes: int = 0
    container: bool = False  # it only leads in the changes below it


@dataclass(slots=True)
class _Scene:
    """What one stretch of a sentence says, before deciding what kind of change it is."""

    start: int
    end: int
    words: str
    labels: tuple[str, ...]
    explicit: bool
    unit: str | None
    everywhere: bool
    attached: bool
    old: Range | None = None
    new: Range | None = None

    def make(self, op: Op, rule: str, confidence: float, target: str | None) -> Instruction:
        return Instruction(
            op=op,
            range=(self.start, self.end),
            target=target,
            old=self.old,
            new=self.new,
            unit=self.unit,
            attached=self.attached,
            everywhere=self.everywhere,
            confidence=confidence,
            rule=rule,
        )

    def other(self, rule: str) -> list[Instruction]:
        """Record a change that is announced but cannot be applied by rule."""
        target = self.labels[0] if self.labels else None
        return [replace(self.make("other", rule, 0.6, target), old=None)]


_CONFORMED = re.compile(
    r"\b[Tt]he\s+(?P<name>(?:[A-Z][\w-]*\s+(?:(?:and|of)\s+)?){0,6}?"
    r"(?:Agreement|Contract|Lease|Plan|Letter|Deed|Note|Guaranty))\b"
    r"[^.;:]{0,160}?\b(?:is|are|(?:shall|will)\s+be)\s+(?:hereby\s+)?(?P<verb>amended|restated|replaced)\b"
    r"[^;:]{0,240}?\b(?:set\s+forth|attached|provided|reflected|contained|in\s+the\s+form)\b"
    rf"[^.;:]{{0,90}}?\b(?i:{_NAMED})\s+(?:{_NAME_LABEL})"
)
_IN_FULL = re.compile(
    r"(?i)\b(?:entirety|entirely|restated?|conformed|to\s+read|replaced|shall\s+read)\b"
)
_MARKED_COPY = re.compile(
    r"(?i)\b(?:marked|underlin\w+|double[- ]underlin\w+|strike\w*|struck|stricken|redlin\w+"
    r"|blacklin\w+|changes\s+(?:shown|indicated|reflected|set\s+forth))\b"
)
_INSTRUMENT = re.compile(
    r"[\W\d]{0,6}(?:[^.;:,]{0,60}(?:,\s+\d{4})?,\s+)?(?:[Tt]he|Each|Each\s+of\s+the)\s+(?P<name>(?:[A-Z][\w-]*\s+){0,4}(?:Notes?|Warrants?|Guarant(?:y|ee|ies)"
    r"|Mortgages?|Deed\s+of\s+Trust|Pledge\s+Agreement|Security\s+Agreement|Escrow\s+Agreement"
    r"|Debentures?|Side\s+Letter|Fee\s+Letter|Security\s+Instrument))\s+"
    r"(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:further\s+)?(?:amended|modified)\b"
)
_RUNNING = re.compile(
    r"\bconfidential\b|\bomitted\b|\bsource:|\bpage\b|\bredacted\b", re.IGNORECASE
)
_RUNNING_LINE = re.compile(
    r"(?m)^[^\S\n]*(?:Source:[^\n]{0,200}|\|?[A-Z]{2,8}[-_]DOCS\\[^\n]{1,40}"
    r"|\W{0,2}\d{4}-\d{4}-\d{4}(?:[ .v][^\s]{1,12}){0,2}|[^\n]{3,60}\([Cc]ontinued\)"
    r"|(?i:page)\s\d{1,3}(?:\sof\s\d{1,3})?)[^\S\n]*$"
)
_ACTS = re.compile(
    r"\b(?:hereby|amended\s+(?:by|to|as)|deleted|replaced\s+(?:with|by)|in\s+witness|follow\w*|by:"
    r"|name:|title:|date:)",
    re.IGNORECASE,
)


def _shared_start(lines: list[str]) -> str:
    first, last = min(lines), max(lines)
    return first[: next((i for i, c in enumerate(first) if last[i : i + 1] != c), len(first))]


def _without_furniture(text: str, start: int, end: int) -> str:
    """Blank out running headers and footers, at the same offsets.

    A long line that comes back again and again belongs to the page and not to the amendment,
    also where one copy of it stands in the same line as an instruction.
    """
    seen: dict[str, int] = {}
    begun: dict[str, list[str]] = {}  # lines in front of it that a sentence may run on from
    piece = text[start:end]
    for line in re.finditer(r"[^\s\n][^\n]{24,600}", piece):
        said = line[0].strip()
        seen[said] = seen.get(said, 0) + 1
        before = piece[max(0, line.start() - 600) : line.start()].rstrip(" \t\xa0")
        if re.search(r"[^\W\d][,;’')]?[ \t\xa0]?\n$", before):
            begun.setdefault(said, []).append(before[:-1].rpartition("\n")[2].strip())
    running = {  # the rest of a sentence, and not the second line of a footer
        said
        for said, lines in begun.items()
        if 2 * sum(seen.get(x, 0) < 2 for x in lines) > seen[said]
    }
    repeated = [
        x
        for x, n in seen.items()
        if n > 1
        and (n > 2 or _RUNNING.search(x))
        and (_RUNNING.search(x) or not (x in running or _ACTS.search(x)))
    ]
    openings: dict[str, list[str]] = {}
    for said in seen:
        if _RUNNING.search(said):
            openings.setdefault(said[:40], []).append(said)
    for group in openings.values():
        shared = _shared_start(group)
        shared = shared[: shared.rfind(". ") + 1]
        if len(group) > 1 and len(shared) > 60:
            repeated.append(shared)
    for said in sorted(repeated, key=len, reverse=True)[:12]:
        piece = piece.replace(said, " " * len(said))
    piece = re.sub(r"[-_=]{5,}", lambda m: " " * len(m[0]), piece)
    piece = re.sub(
        r"(?<=\n)[^\S\n]*-?\d{1,3}-?(?=[^\S\n]*\n\s*\n {40})", lambda m: " " * len(m[0]), piece
    )
    piece = _RUNNING_LINE.sub(lambda m: " " * len(m[0]), piece)
    return text[:start] + piece + text[end:]


def _full_labels(
    run: list[_Target], context: tuple[str, ...], subject: tuple[str, ...]
) -> tuple[str, ...]:
    """Return the clauses a run of names stands for, "(b)" read as part of the clause in hand."""
    labels = tuple(dict.fromkeys(x for t in run for x in t.labels))
    if labels and context and all(x.startswith("(") for x in labels):
        return tuple(join_label(context[0], x) for x in labels)
    if (
        labels
        and subject
        and len(run) == 1
        and run[0].kind in {"para", "part"}
        and _NAMED_LABEL.match(subject[0])
        and not _NAMED_LABEL.match(labels[0])
    ):
        return tuple(join_label(subject[0], x) for x in labels)  # Item 2 of that exhibit
    return labels


class _Reader:
    """Reads one amendment. Each sentence is looked at once."""

    def __init__(
        self,
        text: str,
        start: int,
        end: int,
        *,
        own_terms: bool = True,
        strict: bool = False,
        base_title: str | None = None,
        base_alias: str | None = None,
    ) -> None:
        self.base_alias = base_alias  # the short name that it gives the contract
        self.strict = strict  # nothing says that the text is an amendment
        self.own_terms = own_terms  # report new terms that name no clause
        text = self.text = _without_furniture(text, start, end)
        self.start = start
        self.end = end
        self.quotes: list[_Quoted] = []
        pieces = [" " * start]
        edges = [start, *(m.end() for m in _BREAK.finditer(text, start, end)), end]
        pos = start
        for a, b in pairwise(edges):
            for q in _quotes_in(text, a, b):
                self.quotes.append(q)
                ends = q.end - 3 > q.start and text[q.end - 2] in ".?!"  # it may end the sentence
                pieces += [text[pos : q.start + 1], _HIDE * (q.end - q.start - 2 - ends)]
                pos = q.end - 1 - ends
        pieces.append(text[pos:end])
        # The same offsets as the text, without quoted wording and idle phrases.
        self.said = "".join(pieces)  # quoted wording is hidden, nothing else
        self.m = _IDLE.sub(lambda m: " " * len(m[0]), self.said)
        self.m = re.sub(r"(?<=[a-z]\s)\[([A-Z]|\d{1,2})\]", r" \1 ", self.m)
        self.m = re.sub(r"(?m)(?<=^)\s{0,8}[•·▪●◦*–](?=\s)|(?<=\s)[•▪●◦](?=\s)", _blank, self.m)
        self.m = _OWN_HEADING.sub(_blank, self.m)
        self.m = _LEAD_IN.sub(lambda m: " " * len(m[0]), self.m)
        self.quote_starts = [q.start for q in self.quotes]
        self.stack: list[_Mark] = []
        self.context: tuple[tuple[str, ...], int] | None = None
        self.by_heading = False
        self.vague = False  # it is unclear which clause the last piece means
        self.foreign: int | None = None  # depth of a part that amends another document
        self.outer: tuple[str, ...] = ()  # the clause around the one that was just read
        self.out: list[Instruction] = []
        self.items: list[_Item] = []
        self.operative = start
        self.announces = False  # there are words such as "the parties agree as follows"
        opening = _as_lines(text[start : min(end, start + 600)])
        titles = {_plain(t[0]) for t in _TITLE.finditer(opening)}
        self.titles = titles | {re.sub(r"\s*between.*$", "", t) for t in titles}
        head = text[start : min(end, start + _OPENING)]
        self.base_words = frozenset(re.findall(r"\w+", (base_title or "").lower()))
        self.aliases = {_plain(m[1]) for m in _ALIAS.finditer(head)}
        self.aliases |= {_plain(m[1]) for m in _ALIAS_LAST.finditer(head)}
        self.closing = _closing_words(head, base_title or "")

    # -- walking -----------------------------------------------------------

    def read(self) -> list[Instruction]:
        stop = self._signatures()
        self._walk(self.start, stop)
        if any(i.op == "restate_agreement" for i in self.out):
            return self.out
        extra = _CHANGES_IN_SCHEDULE.search(self.text, stop, self.end)
        if extra is not None:
            self.stack.clear()
            self.context = None
            self._walk(extra.end(), self.end)
        if self.own_terms:
            self._standalone()
        self._not_read()
        if not self.out:
            self._title_only()
        self.out.sort(key=lambda i: i.range)
        return [_unsure(i, "only_a_part") if self._only_part(i) else i for i in self.out]

    def _only_part(self, i: Instruction) -> bool:
        """Tell whether a change to a whole clause seems to be meant for a part of it.

        A wrong guess would throw away wording that stays in force, so any sign is enough.
        """
        if i.op not in {"replace_clause", "delete_clause"} or i.target is None:
            return False
        new = self.text[slice(*i.new)] if i.new else ""
        if _STILL_AN_ORDER.match(new):
            return True
        label, last = _OPENS_WITH.match(new), _LAST_PART.search(i.target)
        if label and not (last and last[1].lower() == label[1].lower()):
            return True  # "(c) ..." for all of Section 8
        start, end = i.range
        shared = [j.new[0] for j in self.out if j.new and j.range == i.range]
        end = min([end, *shared])  # "Sections 1 and 2 are replaced with: 1. ... 2. ..."
        lead = _WITH_WORDS.sub(" ", self.m[start:end])
        if _PIECE_GOES.search(lead):
            return True
        return bool(_PART_NAMED.search(lead)) and not _ALL_OF_CLAUSE.search(lead)

    def _signatures(self) -> int:
        agree = _AGREE.search(self.text, self.start, self.end)
        first = _FIRST_ITEM.search(self.text, self.start, self.end)
        anchor = min((x.start() for x in (agree, first) if x), default=self.start)
        self.operative = agree.end() if agree else anchor
        self.announces = agree is not None
        signed = _SIGNED.search(self.text, anchor, self.end)
        if signed is None:
            return self.end
        if "/s/" in signed[0]:  # names and dates often stand before it on the line
            return max(self.text.rfind("\n\n", anchor, signed.start()), anchor)
        return signed.start()

    def _walk(self, pos: int, stop: int) -> None:
        text = self.text
        while True:
            while pos < stop and text[pos].isspace():
                pos += 1
            mark = _MARK.match(self.m, pos, stop)
            if mark is not None and _is_marker(mark):
                self._push(_mark(mark), mark.start())
                pos = mark.end()
            if pos >= stop:
                break
            end, colon = self._sentence(pos, stop)
            before = len(self.out)
            after = self._sentence_changes(pos, end, stop, colon=colon)
            if self._amends_another(pos, end):
                self.foreign = len(self.stack)
            if self.foreign is not None:
                self.out[before:] = [_unsure(i, "other_document") for i in self.out[before:]]
            if pos < self.operative and self.announces:
                self.out[before:] = [i for i in self.out[before:] if i.op != "other"]
            if self.strict:
                said = _PERFORMS.search(self.m, pos, end)
                sure = said and not _MAY_HAPPEN.search(self.m[pos : said.end()])
                self.out[before:] = [i for i in self.out[before:] if sure and i.op != "other"]
            if self.items:
                item = self.items[-1]
                item.sentences.append((pos, end))
                item.end = end
                item.changes += len(self.out) - before
            if len(self.out) > before and self.out[-1].op == "restate_agreement":
                break
            pos = max(after, end, pos + 1)

    def _amends_another(self, start: int, end: int) -> bool:
        """Tell whether "The Note is amended as follows" leads in changes to another document."""
        said = _INSTRUMENT.match(self.m, start, end)
        if said is None or not self.base_words:
            return False
        words = set(re.findall(r"\w+", said["name"].lower())) - _COMMON_TITLE
        return bool(words) and not words & self.base_words

    def _push(self, mark: _Mark, start: int) -> None:
        level = next((i for i, old in enumerate(self.stack) if mark in _after(old)), None)
        if level is None:
            level = next((i for i, old in enumerate(self.stack) if _kind(old) == _kind(mark)), None)
        if level is not None:
            del self.stack[level:]
        self.stack.append(mark)
        if self.context and len(self.stack) <= self.context[1]:
            self.context = None
        if self.foreign is not None and len(self.stack) <= self.foreign:
            self.foreign = None
        self.items.append(_Item(start, tuple(self.stack), start))

    def _sentence(self, pos: int, stop: int) -> tuple[int, bool]:
        """End of the sentence starting at ``pos``, and whether a colon ends it."""
        masked = self.m
        for m in _SENTENCE_END.finditer(masked, pos, stop):
            mark = m[0]
            if mark == ";" and _word_at(masked, m.end(), stop).startswith("provided"):
                continue
            if mark == ";" and self._in_brackets(pos, m.start(), stop):
                continue  # "Section 1.3(a) (Letters of Credit; General Terms) is amended"
            if mark == ";":
                return m.end(), False
            if mark == ":":
                if self._colon_ends(pos, m.start(), stop):
                    return m.end(), True
                continue
            if mark.isspace() and "\n" not in mark:
                return m.start(), False
            if mark in ".?!":
                rest = _word_at(masked, m.end(), stop)
                if (
                    rest
                    and rest[0].islower()
                    and (
                        not re.match(r"[a-z]{1,4}[.)]\s", rest)
                        or re.search(
                            r"(?i)\b(?:in|of|from|items?)\s+\d{1,2}$", masked[pos : m.start()]
                        )
                    )
                ):
                    continue
                before = masked[max(pos, m.start() - 24) : m.start()]
                short = _ABBREVIATION.search(before) and rest[:4] not in {"The ", "All ", "This"}
                lettered = _LETTER_LIST.search(before) and re.match(r"[A-Z]\.", rest)
                if mark == "." and (short or lettered):
                    continue
                end = m.end()
                while end < stop and masked[end] in "\"”’')]":
                    end += 1
                return end, False
            skipped = _PAGE_BREAK.match(masked, m.start(), stop)
            resume = skipped.end() if skipped else m.end()
            if resume < stop and masked[resume].islower() and not _MARK.match(masked, resume, stop):
                continue
            return m.start(), False
        return stop, False

    def _in_brackets(self, pos: int, at: int, stop: int) -> bool:
        """Tell whether a mark stands inside a short remark in brackets."""
        opened = self.m.rfind("(", max(pos, at - 90), at)
        if opened < 0 or ")" in self.m[opened:at]:
            return False
        shut = re.compile(r"[^()\n]{0,90}\)").match(self.m, at, stop)
        return shut is not None and not re.match(r"\(\w{1,5}\)", self.m[opened : opened + 7])

    def _colon_ends(self, pos: int, colon: int, stop: int) -> bool:
        """Not in "Delete Attachment 5: Loan List and replace it with ..."."""
        said = self.m[pos:colon]
        if _COLON_LEAD.search(said[-60:]) or not _IMPERATIVE.match(said):
            return True
        after = self.m[colon + 1 : min(stop, colon + 8)]
        if re.match(r"\s{3,}|\s+\(?\d", after):
            return True
        return "\n" in after or after.lstrip()[:1] in {'"', "“", "("}

    # -- new wording -------------------------------------------------------

    def _looks_like_change(self, pos: int) -> bool:
        stop = min(self.end, pos + 320)
        broken = _BREAK.search(self.m, pos, stop)
        piece = self.m[pos : broken.start() if broken else stop]
        piece = re.split(r"[.;:]\s+(?=\(?\w{1,4}[.)]\s+[A-Z])", piece, maxsplit=1)[0]
        if _IMPERATIVE.match(piece):
            return True
        found = _LOOKS.search(piece)
        if found is None:
            return False
        named = _REF.search(piece)
        subject = named is not None and named.start() < found.start()
        subject = subject or bool(_PART_NAMED.match(piece) or _HEADING_REF.search(piece))
        subject = subject or (named is not None and found[0].lower().startswith("agree"))
        return subject or ("hereby" in found[0] and (named is not None or "Agreement" in piece))

    def _change_at(self, pos: int) -> bool:
        """Tell whether there is an instruction at ``pos``, after its number and heading."""
        mark = _MARK.match(self.m, pos, self.end)
        after = mark.end() if mark else pos
        if self._looks_like_change(after):
            return True
        end, _ = self._sentence(after, self.end)
        return end - after < 200 and self._looks_like_change(end + 1)

    def _title_like(self, start: int, end: int) -> bool:
        """Tell whether a short sentence is a heading, by its capital letters."""
        words = re.findall(r"[^\W\d_][\w’'-]*", self.text[start:end])
        return 0 < len(words) <= 16 and all(w[0].isupper() or w in _TITLE_SMALL for w in words)

    def _own_change(self, at: int, *, marked: bool) -> bool:
        """Tell whether an instruction that no contract would hold starts at ``at``.

        This does not look at its number, which may be out of order or misread.
        """
        pos = at
        if marked:
            mark = _MARK.match(self.m, at, self.end)
            pos = mark.end() if mark else at
        if _CHANGE_HEADING.match(self.text, pos) or (marked and _SURE_ORDER.match(self.m, pos)):
            return True
        for _ in range(3):
            sure = _SURE_CHANGE.match(self.m, pos, min(self.end, pos + 700))
            if sure is not None:
                a, b = sure.span("subject")
                return not _HYPOTHETICAL.match(self.m, a, b) and bool(
                    _REF.search(self.m, a, b)
                    or _CHANGED_THING.search(self.m, a, b)
                    or _HEADING_REF.search(self.m, a, b)
                )
            if not marked:
                return False
            end, _ = self._sentence(pos, min(self.end, pos + 240))
            if end - pos > 200 or not self._title_like(pos, end):
                return False
            pos = end
            while pos < self.end and self.m[pos].isspace():
                pos += 1
            mark = _MARK.match(self.m, pos, self.end)
            if mark is not None and _is_marker(mark):
                if not _is_first(_mark(mark)):
                    return False
                pos = mark.end()
        return False

    def _own_part(self, at: int) -> bool:
        """Tell whether the amendment's own closing parts start at ``at``."""
        mark = _MARK.match(self.text, at, self.end)
        pos = mark.end() if mark else at
        if _OWN_EFFECT.match(self.text, pos):
            return True
        if mark is None and not re.match(r"(?i)(?:article|section|part)\s", self.text[at : at + 8]):
            return False
        part = _OWN_PART.match(self.text, pos)
        near = min(self.end, pos + 600)
        return part is not None and _OWN_NAME.search(self.text, part.end(), near) is not None

    def _wording(self, pos: int, stop: int, *, one_paragraph: bool) -> tuple[Range | None, int]:
        """Find the new wording that starts at or after ``pos``, and where reading goes on."""
        text = self.text
        page = _PAGE_NUMBER.match(text, pos, stop)
        pos = page.end() if page else pos
        while pos < stop and text[pos].isspace():
            pos += 1
        if pos >= stop:
            return None, stop
        opening = _QUOTE.match(text, pos)
        end = stop
        defines = opening and (_DEFINED.match(text, pos) or _DEFINED.match(text, opening.end()))
        if opening is not None and not defines:
            shut = _close_of(text, pos, stop)
            if shut is not None and self._closes_well(shut, stop):
                end = shut  # nothing behind the closing mark matters
        limit = self._unquoted_end(pos, end, one_paragraph=False, quoted=opening is not None)
        if limit == pos:
            return None, pos
        if opening is not None:
            close = _close_of(text, pos, stop)
            if close is not None and close > limit and self._change_at(limit):
                close = None
            defined = _DEFINED.match(text, pos)
            if close is not None and defined is None and not self._closes_well(close, stop):
                close = self._later_close(close, limit) or close
            if close is None:
                return self._unshut(self._trim((opening.end(), limit))), limit
            mark = _QUOTE.match(text, close)
            after = mark.end() if mark else close + 1
            if defined is None or after > pos + len(_defined_term(defined)) + 3:
                more = after
                while True:
                    # more definitions, each in its own quotation marks
                    while more < limit and text[more].isspace():
                        more += 1
                    beside = _DEFINED.match(text, more, limit)
                    if beside is None or beside["label"] or not _DEFINED.match(text, opening.end()):
                        return self._trim((opening.end(), close)), after
                    until = _BREAK.search(text, more, limit)
                    close = after = more = until.start() if until else limit
            # `"Term" means ...` is wording that starts with a quoted term.
            return self._trim((pos, limit)), limit
        if one_paragraph:
            limit = min(limit, self._unquoted_end(pos, stop, one_paragraph=True))
        return self._trim((pos, limit)), limit

    def _unshut(self, span: Range | None) -> Range | None:
        """Leave out a closing mark at the end whose opening mark is not in the wording."""
        if span is None or self.text[span[1] - 1] not in '"”':
            return span
        said = self.text[slice(*span)]
        if said.count('"') % 2 or said.count("”") > said.count("“"):
            return self._trim((span[0], span[1] - 1))
        return span

    def _closes_well(self, close: int, stop: int) -> bool:
        mark = _QUOTE.match(self.text, close)
        after = mark.end() if mark else close + 1
        rest = self.text[after : min(stop, after + 40)]
        return not rest.strip() or bool(
            re.match(
                r"[\s.,;)]*(?:\n|$|\(?\w{1,3}[.)]|\d|in\s+(?:lieu|its|their|place)|[A-Z]|and\b"
                r"|therefor)",
                rest,
            )
        )

    def _later_close(self, close: int, limit: int) -> int | None:
        """Correct an end that was a nested quote. Take the last mark that ends a paragraph."""
        best = None
        for m in re.finditer(r"[\"”](?=[.;,]?\s*(?:\n|$))", self.text[close + 1 : limit]):
            best = close + 1 + m.start()
        return best

    def _unquoted_end(
        self, pos: int, stop: int, *, one_paragraph: bool, quoted: bool = False
    ) -> int:
        """Where wording without quotation marks ends: at the amendment's own next item."""
        text = self.text
        ends = {after for mark in self.stack for after in _after(mark)}
        styles = {mark[0] for mark in self.stack}
        inner: dict[str, set[_Mark]] = {}  # numbering that belongs to the new wording
        for m in _PLACE.finditer(text, pos, stop):
            at = m.start()
            line = text[max(0, at - 200) : at].rstrip(" \t")
            fresh = not line or line.endswith("\n")
            paragraph = line.endswith("\n\n") or bool(fresh and re.search(r"\n\s*\n$", line))
            found = _MARK.match(text, at, stop)
            if at > pos:
                if (
                    (one_paragraph and paragraph)
                    or _STOP.match(text, at)
                    or (paragraph and self.closing.match(text, at))
                    or (not quoted and _CHANGE_INSIDE.match(text, at))
                ):
                    return self._item_start(at, pos)
                if paragraph and found is None and not quoted and self._looks_like_change(at):
                    return at
                numbered = found is not None and _is_marker(found)
                broken_off = not paragraph and re.search(r"[a-z,]\s*$|(?i:\bsections?)\s*$", line)
                if paragraph or (fresh and numbered and not broken_off) or _ENDED.search(line):
                    if self._own_change(at, marked=numbered):
                        return at
                    if (paragraph or fresh) and self._own_part(at):
                        return at
                if _NEXT_ACT.match(self.m, at):
                    return at
            if found is None or not (_is_marker(found) or fresh):
                continue
            mark = _mark(found)
            if at == pos and mark in ends and self._change_at(at):
                return at
            following = text[found.end() : found.end() + 1]
            upper = following.isupper() or following in "\"“'‘["
            if not fresh and mark[0] != "()" and not upper:
                if at > pos and mark in ends and self._change_at(at):
                    return at
                continue
            continues = mark in inner.get(mark[0], ())
            # a number in the middle of a sentence, in text that has lost its line breaks
            amid = not fresh and at > pos and text[at - 2 : at - 1].isalnum()
            if amid and (_CITED.search(line[-14:]) or mark not in ends or not self._change_at(at)):
                continue
            if at > pos and mark in ends and (not continues or self._change_at(at)):
                return at
            if mark[0] in styles and (continues or at == pos or _is_first(mark)):
                inner[mark[0]] = _after(mark)
        return stop

    def _item_start(self, at: int, pos: int) -> int:
        """Go back over a number and heading in front of ``at``, as in "9. Effect. Except as"."""
        line = self.text.rfind("\n", max(pos, at - 160), at) + 1
        if line <= pos:
            return at
        mark = _MARK.match(self.text, line, at)
        if mark is None or not _is_marker(mark):
            return at
        heading = self.text[mark.end() : at].strip()
        alone = not heading or (heading[-1] in ".:" and self._title_like(mark.end(), at))
        return line if alone else at

    def _trim(self, span: Range) -> Range | None:
        """Leave out white space, page footers and repeated titles at the end."""
        start, end = span
        text = self.text
        while True:
            while end > start and text[end - 1].isspace():
                end -= 1
            tail = text[max(start, end - 700) : end]
            found = _FURNITURE.search(tail)
            if found is not None and found.start() > 0:
                end -= len(tail) - found.start()
                continue
            cut = text.rfind("\n\n", start, end)
            heading = text[cut:end].strip() if cut > start and end - cut < 80 else ""
            upper = heading.isupper() and heading[-1].isalpha() and heading[0].isalpha()
            if heading and (upper or _BARE_HEADING.fullmatch(heading)):
                after = end
                while after < self.end and text[after].isspace():
                    after += 1
                if self._looks_like_change(after):  # the heading of the next change
                    end = cut
                    continue
            if cut > start and end - cut < 700:
                last = _plain(text[cut:end])
                if last in self.titles or re.sub(r"\s*between.*$", "", last) in self.titles:
                    end = cut
                    continue
            break
        while start < end and text[start].isspace():
            start += 1
        return (start, end) if start < end else None

    # -- one sentence ------------------------------------------------------

    def _verbs(self, start: int, end: int) -> list[_Verb]:
        out: list[_Verb] = []
        for m in _VERBS.finditer(self.m, start, end):
            kind = str(m.lastgroup)
            word = m[0].lower()
            lead = self.m[max(start, m.start() - 60) : m.start()]
            first = not lead.strip(' \t\n"“(')
            if kind == "now":
                ok = True
            elif _NOUN.search(word):
                follows = self.m[m.end() : m.end() + 14]
                ok = bool(re.search(r"(?i)\b(?:the|by|and)\s+$", lead)) and bool(
                    re.match(r"\s+(?:of|in|for|therefor|thereof)\b", follows)
                )
            elif word in {"substituted", "inserted", "added"} and re.search(
                r"(?i)\bfollowing\s+(?:\w+\s+){0,2}$", lead
            ):
                ok = True
            elif word in {"substituted", "inserted"} and _ATTACHED.search(self.m, start, m.start()):
                # "Exhibit F is deleted and the attached Exhibit F substituted"
                ok = any(v.type == "del" for v in out)
            elif word == "included":
                ok = bool(_PASSIVE_LEAD.search(lead) and re.search(r"(?i)\bfollowing\b", lead))
            elif word == "substitute" and re.match(r"(?i)\s*for\s+[\"“]", self.m[start:end]):
                ok = True
            elif word.endswith(("ed", "uck", "icken")):
                ok = bool(_PASSIVE_LEAD.search(lead))
            elif word in {"include", "including"}:
                ok = any(v.type == "am" for v in out) and bool(_ACTIVE_LEAD.search(lead))
            elif word.endswith("s"):
                ok = word.endswith("restates") or (
                    word == "includes" and lead.lower().endswith("now ")
                )
            else:
                ok = first or bool(_ACTIVE_LEAD.search(lead))
            if ok:
                out.append(_Verb(m.start(), m.end(), kind))
        return out

    def _sentence_changes(self, start: int, end: int, stop: int, *, colon: bool) -> int:
        """Read one sentence. Returns where to go on from."""
        if re.match(r"(?i)[\"“( ]*(?:whereas|nothing\s+in)\b", self.m[start : start + 16]):
            return end
        if _HYPOTHETICAL.match(self.m, start, end):
            self._conditional(start, end)
            return end
        meant = _READ_AS.search(self.m, start, end) if start >= self.operative else None
        if meant is not None and not _SELF_REFERENCE.search(self.text, meant.start(), end):
            if meant.start() > start + 20 and self._verbs(start, meant.start()):
                self._sentence_changes(start, meant.start(), stop, colon=False)
            elif meant.start() > start + 60 and _BINDS.search(self.m, start, meant.start()):
                self.out.append(self._announced(start, meant.start(), "standalone_term"))
            self.out.append(self._announced(meant.start(), end, "read_as"))
            return end
        verbs = self._verbs(start, end)
        if not verbs:
            self._heading(start, end)
            if start >= self.operative and self._rare(start, end):
                return end
            void = _VOID.search(self.m, start, end) if start >= self.operative else None
            if void is not None and not re.search(
                r"\b(?:this|such|shall)\s", self.m[start : void.start()]
            ):
                named = _targets(self.m, _refs(self.m, start, void.start()))
                if named and not _NOT_TARGET.search(self.m[start : named[0].start]):
                    said = self._announced(start, end, "described_change")
                    self.out.extend(replace(said, target=x) for x in named[0].labels)
                    return end
            if _CHANGE_NOUN.search(self.m, start, end):
                self.out.append(self._announced(start, end, "described_change"))
            return end
        refs = _refs(self.m, start, end, self.text)
        whole = _WHOLE_AGREEMENT.search(self.m, start, end)
        if whole and self._restates_agreement(whole, start, end, refs):
            self.out.append(
                Instruction(
                    op="restate_agreement",
                    range=(start, _strip_end(self.text, start, end)),
                    confidence=0.9,
                    rule="restate_agreement",
                )
            )
            return end
        if (
            _IN_THEIR_PLACE.match(self.m, start)
            and self.out
            and self.out[-1].op in {"delete_clause", "delete_text"}
            and self.out[-1].range[1] + 4 > start
            and _LEADS_IN.search(re.sub(r"\([^()]*\)", "", self.m[start:end]).rstrip())
        ):
            return self._late_replacement(end, stop)
        copy = self._attached_copy(start, end)
        if copy is not None:
            self.out.append(copy)
            return end
        resume = end
        first = len(self.out)
        subject: tuple[str, ...] = ()
        pieces = self._pieces(start, end, verbs, refs)
        verb_starts = [v.start for v in verbs]
        for index, (a, b) in enumerate(pieces):
            group = verbs[bisect_left(verb_starts, a) : bisect_left(verb_starts, b)]
            last = index == len(pieces) - 1
            if group:
                found, went, subject = self._piece(
                    a, b, group, stop, colon=colon and last, last=last, subject=subject
                )
                if not last and all(v.type == "am" for v in group):
                    # "is amended such that ..."
                    moved = re.search(r"(?i)\bre-?(?:number|designat|letter)", self.m[a:b])
                    found = [i for i in found if i.op != "other" or moved]
                self.out.extend(found)
                resume = max(resume, went)
        self.out[first:] = self._share_wording(self.out[first:])
        self.out[first:] = self._qualified(start, end, verbs[0].start, self.out[first:])
        return resume

    def _attached_copy(self, start: int, end: int) -> Instruction | None:
        """Read "the Agreement is amended to read in its entirety as set forth in Annex A"."""
        said = _CONFORMED.search(self.m, start, end)
        if said is None:
            return None
        verb = said.start("verb")
        subject = self.m[start:verb]
        if _refs(self.m, start, verb) or _UNIT.search(subject) or _DEFINITIONS.search(subject):
            return None
        i = Instruction(
            op="restate_agreement",
            range=(start, _strip_end(self.text, start, end)),
            attached=True,
            confidence=0.8,
            rule="attached_copy",
        )
        name = said["name"]
        words = set(re.findall(r"\w+", name.lower())) - _COMMON_TITLE
        if words - self.base_words and _plain(name) != self.base_alias:
            return _unsure(i, "other_document")
        if _MARKED_TEXT.search(self.m, start, end) or _MARKED_COPY.search(self.m, start, end):
            return _unsure(i, "marked_copy")
        return i if _IN_FULL.search(self.m, start, end) else None

    def _share_wording(self, found: list[Instruction]) -> list[Instruction]:
        """Read "(b) and (c) are replaced, and a new (d) is added, as follows: (b) ..."."""
        whole = {"replace_clause", "insert_clause"}
        without = [i for i in found if i.op in whole and i.new is None and i.target]
        last = found[-1] if found else None
        if (
            not without
            or last is None
            or last.new is None
            or last.op not in whole
            or any(_ATTACHED.search(self.m, *i.range) for i in without)
        ):
            return found
        ends = [i for i in found if i.op in whole and i.new and i.target]
        covered = (min(i.new[0] for i in ends if i.new), max(i.new[1] for i in ends if i.new))
        labels = [str(i.target) for i in (*without, *ends)]
        pieces = self._split_by_label(covered, labels)
        out: list[Instruction] = []
        for i in found:
            if i not in without and i not in ends:
                out.append(i)
            elif pieces:
                out.append(replace(i, new=pieces[str(i.target)], attached=False))
            else:
                out.append(_unsure(i, "unclear_change"))
        return out

    def _rare(self, start: int, end: int) -> bool:
        """Report a clause that is moved or brought back, which has to be done by hand."""
        moved = _RARE.search(self.m, start, end)
        named = _targets(self.m, _refs(self.m, start, moved.start())) if moved else []
        said = self._announced(start, end, "described_change") if named else None
        self.out.extend(replace(said, target=x) for t in named[:1] for x in t.labels if said)
        return bool(named)

    def _conditional(self, start: int, end: int) -> None:
        """Report "If the Buyer defaults, clause 5 is deleted"."""
        would = _CONDITIONAL.search(self.said, start, end)
        if would is not None and start >= self.operative:
            said = self._announced(start, end, "conditional_change")
            named = _targets(self.m, _refs(self.m, would.end(), end))
            self.out.extend(replace(said, target=x) for t in named[:1] for x in t.labels)

    def _qualified(
        self, start: int, end: int, verb: int, found: list[Instruction]
    ) -> list[Instruction]:
        """Hold back a change that is denied, limited or conditional, and note its own date."""
        if start < self.operative and self.announces:
            return found
        said = self.said[start:end]
        for i in found:
            for span in (i.new, i.old, i.anchor):
                if span and span[0] < end and span[1] > start:  # wording is not about the change
                    a, b = max(0, span[0] - start), min(end, span[1]) - start
                    said = said[:a] + " " * (b - a) + said[b:]
        extra: list[Instruction] = []
        if found and all(i.op != "other" for i in found):
            denied = _NOT_DONE.search(said)
            if denied and denied.start() <= verb - start:
                return []
            either = _ADDED_OR_RESTATED.sub(" ", said)
            defines = all(i.op in {"add_definition", "replace_definition"} for i in found)
            if either != said and defines and not _QUALIFIED.search(either):
                return [
                    replace(i, op="replace_definition", rule="replace_definitions") for i in found
                ]
            if _QUALIFIED.search(said) or _UNKNOWN_DATE.search(said):
                return [_unsure(i, "qualified_change") for i in found]
        rest = _RENUMBERED.search(said)
        if rest and not any(i.op == "other" for i in found):
            span = (start + rest.start(), start + rest.end())
            extra = [Instruction(op="other", range=span, confidence=0.6, rule="renumbered_rest")]
            found = [  # a new 4(b), and the old 4(b) becomes 4(c)
                replace(i, position=f"before {i.target}")
                if i.op == "insert_clause" and i.target and not (i.position or "").startswith("a")
                else i
                for i in found
            ]
        for m in _OWN_DATE.finditer(said):
            date = _DATE.match(said, m.end())
            if date is None:
                continue
            first = not said[: m.start()].strip(' \t\n"“(,')
            later = m.start() > verb - start and m[0][:2].lower() != "as"
            # "Section 1 of the Agreement is deleted effective ..." gives the day
            # of deletion. A document named *after* the verb may have its own date.
            named = re.search(
                r"\b(?:agreement|dated|entered|made)\b",
                said[max(verb - start, m.start() - 200) : m.start()],
                re.IGNORECASE,
            )
            if first or (later and not named):
                day = _iso(date)
                if day is None:
                    return [_unsure(i, "invalid_date") for i in found] + extra
                return [replace(i, effective=day) for i in found] + extra
        return found + extra

    def _meaning(self, start: int, end: int) -> Range | None:
        """Find what "references to X shall mean ..." says after its verb."""
        m = _MEANS.search(self.m, start, end)
        if m is None:
            return None
        quoted = next((q for q in self.quotes if m.end() <= q.start <= m.end() + 1), None)
        if quoted is not None:
            return quoted.inner
        rest = re.split(
            r",|;|\s(?:except|unless|as\s+applicable|provided)\b", self.m[m.end() : end]
        )[0]
        rest = rest.rstrip(" .\n\t")
        return (m.end(), m.end() + len(rest)) if rest else None

    def _announced(self, start: int, end: int, rule: str) -> Instruction:
        finish = _strip_end(self.text, start, end)
        target = new = None
        if rule == "read_as":
            new = self._meaning(start, finish)
        if rule == "read_as" and not re.match(
            r"(?i)(?:\w+\s+){0,2}references?\b", self.m[start:end]
        ):
            target = next(
                (x for t in _targets(self.m, _refs(self.m, start, end)) for x in t.labels), None
            )
        return Instruction(
            op="other", range=(start, finish), target=target, new=new, confidence=0.6, rule=rule
        )

    def _late_replacement(self, end: int, stop: int) -> int:
        """Read "Section 1 is deleted. In its place the parties agree to the following: ..."."""
        new, resume = self._wording(end, stop, one_paragraph=False)
        last = self.out[-1].range
        ops: dict[Op, Op] = {"delete_clause": "replace_clause", "delete_text": "replace_text"}
        for i, made in enumerate(self.out):
            if made.range == last and made.op in ops:
                finish = _strip_end(self.text, last[0], end)
                self.out[i] = replace(
                    made, op=ops[made.op], new=new, range=(last[0], finish), rule="late_replacement"
                )
        return resume

    def _restates_agreement(self, m: re.Match[str], start: int, end: int, refs: list[_Ref]) -> bool:
        if any(r.kind != "amendment" for r in refs if r.start < m.end() + 60):
            return False
        near = self.m[max(start, m.start() - 160) : min(end, m.end() + 160)]
        if (
            _UNIT.search(near)
            or _DEFINITIONS.search(near)
            or re.search(r"(?i)\breferences?\b", near)
        ):
            return False
        lead = self.m[max(start, m.start() - 40) : m.start()]
        if re.search(r"(?i)\b(?:this|the|an?)\s+(?:\w+,?\s+){0,3}$", lead):
            return False  # "this Amended and Restated Agreement" is a name
        if re.match(r"A\w+,?\s+(?:and|AND)\s+R\w+\s+[A-Z]", self.m[m.start() : m.end() + 4]):
            return bool(re.search(r"(?i)\b(?:is|are|be|hereby)\s+$", lead))
        return bool(_AGREEMENT.search(near))

    def _heading(self, start: int, end: int) -> None:
        """Keep the clause that a heading names for the sentences below it."""
        if end - start > 200:
            return
        if self.items and not self.items[-1].sentences:
            self.items[-1].heading = self.text[start:end]
        targets = _targets(self.m, _refs(self.m, start, end))
        named = re.match(
            r"(?i)\s*(?:in\s+|(?:amendments?|changes?|revisions?)\s+(?:to|of)\s+)?(?:the\s+)?"
            rf"(?:{_NUMBERED}|{_NAMED})",
            self.m[start : start + 60],
        )
        if len(targets) == 1 and named and start >= self.operative:
            self.context = (targets[0].labels, len(self.stack))

    def _pieces(self, start: int, end: int, verbs: list[_Verb], refs: list[_Ref]) -> list[Range]:
        """Split "by deleting X and by adding Y", and "2 is deleted and 3 is amended"."""
        masked = self.m
        ref_starts = [r.start for r in refs]
        cuts = {m.start() for m in _SEPARATE.finditer(masked, start, end)}
        cuts |= {m.start() for m in _NEXT_CHANGE.finditer(masked, start, end)}
        low = bisect_right(self.quote_starts, start - 1)
        for m in _ADDS_ELSEWHERE.finditer(masked, start, end):
            # 'by deleting "X" and adding "Y" at the end': the two are in different places
            quoted = low < len(self.quotes) and self.quotes[low].end <= m.start()
            if quoted and _PLACED.search(masked, m.end(), min(end, m.end() + 2000)):
                cuts.add(m.start())
        for previous, verb in pairwise(verbs):
            between = masked[previous.end : verb.start]
            if re.match(
                r"(?i)re-?(?:number|designat|letter)", masked[previous.start : previous.end]
            ):
                apart = re.search(r"\band\s+(?:by\s+)?$", between)
                if apart:
                    cuts.add(previous.end + apart.start())
                continue
            joined = re.search(
                r"(?i)[,;]?\s*(?:\band|,|;)\s+(?=(?:the|new|a|section|clause|article|exhibit"
                r"|schedule)\b)",
                between,
            )
            if joined is None:
                continue
            rest = between[joined.end() :]
            if not re.search(r"(?i)\b(?:is|are|be)\b", rest) or re.match(r"(?i)the\s+follow", rest):
                continue
            if _INSTEAD.search(masked, verb.start, min(end, verb.start + 2000)) and (
                "new" not in rest
            ):
                continue
            at = previous.end + joined.end()
            if bisect_left(ref_starts, at) < bisect_left(ref_starts, verb.start) or re.search(
                r"(?i)\bprovisions?\b|\bdefinition\b", rest
            ):
                cuts.add(previous.end + joined.start())
        verb_starts = [v.start for v in verbs]
        kept = [c for c in sorted(cuts) if verb_starts[0] < c <= verb_starts[-1]]
        final: list[int] = []
        kept = [  # a cut with no verb before the next one only starts the piece early
            c
            for n, c in enumerate(kept)
            if not n or bisect_left(verb_starts, kept[n - 1]) < bisect_left(verb_starts, c)
        ]
        for index, cut in enumerate(kept):
            # "by deleting X and by substituting Y" is one change
            following = masked[cut : min(end, cut + 60)]
            until = kept[index + 1] if index + 1 < len(kept) else end
            verb = verbs[min(bisect_left(verb_starts, cut), len(verbs) - 1)]
            if verb.type == "del":  # it has its own old wording
                final.append(cut)
                continue
            if re.search(r"(?i)\bsubstitut|\breplac\w+\s+(?:it|them|the\s+same)\b", following):
                continue
            if re.search(r"(?i)\b(?:insert|add)", following) and _INSTEAD.search(
                masked, cut, until
            ):
                continue
            final.append(cut)
        edges = [start, *final, end]
        return list(pairwise(edges))

    # -- one change --------------------------------------------------------

    def _roles(self, a: int, b: int, verbs: list[_Verb]) -> dict[str, list[_Quoted]]:
        """Decide what each quotation is: old or new wording, a place, or a defined term."""
        roles: dict[str, list[_Quoted]] = {
            "old": [],
            "new": [],
            "after": [],
            "before": [],
            "term": [],
        }
        low, high = bisect_right(self.quote_starts, a - 1), bisect_right(self.quote_starts, b - 1)
        previous = a
        role = ""
        for q in self.quotes[low:high]:
            lead = self.m[max(previous, q.start - 90) : q.start]
            previous = q.end
            if role == "beside":
                role = ""
                continue  # 'between "shall" and "pay"' is already placed after the first
            if role in {"old", "new", "term"} and re.fullmatch(
                r"\s*(?:,|,?\s*(?:and|or|&))\s*", lead
            ):
                roles[role].append(q)
                continue
            role = ""
            if _ALIAS_BEFORE.search(lead) or (
                self.m[q.end : q.end + 1] == ")" and re.search(r"(?i)\bthe\s+$", lead)
            ):
                continue
            if _DAY_BEFORE.search(lead) and _DEFINED_THERE.match(self.m, q.end):
                continue
            beside = _ANCHOR_BEFORE.search(lead)
            if beside:
                side = beside["side"].lower()
                gap = self.m[roles["after"][-1].end : q.start] if roles["after"] else ""
                if side == "before" and len(gap) < 90 and _BOTH_SIDES.match(gap):
                    continue  # 'after "fax" and before "to the"' is one place
                roles["after" if side in {"after", "following", "between"} else "before"].append(q)
                role = "beside" if side == "between" else ""
            elif _TERM_BEFORE.search(lead):
                role = "term"
                roles["term"].append(q)
            else:
                role = self._role(q, lead, verbs, had_old=bool(roles["old"]))
                if role:
                    roles[role].append(q)
        if not roles["term"] and not roles["new"][1:]:
            for m in _TERM_NAMED.finditer(self.m, a, b):
                span = m.span("term")
                roles["term"].append(_Quoted(*span, span))
        return roles

    def _role(self, q: _Quoted, lead: str, verbs: list[_Verb], *, had_old: bool) -> str:
        earlier = [v for v in verbs if v.end <= q.start]
        if not earlier:
            later = next((v for v in verbs if v.start >= q.end), None)
            if later is None:
                return ""
            follows = self.m[later.end : later.end + 20]
            if later.type == "sub" and re.match(r"(?i)\s*(?:therefor\s+)?(?:with|by)\b", follows):
                return "old"
            if later.type == "sub" and re.search(r"(?i)\bfor\s+(?:[a-z]+\s+){0,3}$", lead):
                return "old"  # for "X" substitute "Y"
            return "new" if later.type in {"ins", "sub"} else "old"
        kind = earlier[-1].type
        if _OLD_FOR.search(lead):
            return "old"
        if kind == "sub":
            passive = self.m[earlier[-1].start : earlier[-1].end].lower().endswith("ed")
            if had_old and re.fullmatch(r"(?i)\W*of\s+(?:the\s+)?(?:\w+\s+){0,2}", lead):
                return "new"  # by the substitution for "X" of "Y"
            if re.search(r"(?i)\bfor\b", lead) and not (passive and had_old):
                return "old"
            return "new"
        if kind == "rep" and not had_old and _EVERY_REFERENCE_TO.search(lead):
            return "old"  # 'replace all references to "X" with "Y"'
        if kind == "rep":
            return "new" if had_old or _NEW_BEFORE.search(lead) else "old"
        if kind == "del":
            later = next((v for v in verbs if v.start >= q.end), None)
            if (
                later is not None
                and later.type in {"ins", "sub"}
                and _PASSIVE.fullmatch(self.m, q.end, later.start)
            ):
                return "new"  # 'is deleted and "Y" is inserted in its place'
            return "new" if _INSTEAD.search(lead) else "old"
        if kind == "ins" and re.search(r"(?i)\bto\s+(?:the\s+)?$", lead):
            return "term"
        if kind == "am":
            return "new" if _NEW_BEFORE.search(lead) else "old"
        return "new"

    def _names(
        self, a: int, b: int, verbs: list[_Verb]
    ) -> tuple[list[_Target], list[_Target], str | None]:
        """Find the places that change, the clauses to add, and the place to add them."""
        masked = self.m
        inserts = any(v.type == "ins" for v in verbs)
        named: list[_Target] = []
        fresh: list[_Target] = []
        position = None
        for t in _targets(masked, _refs(masked, a, b, self.text)):
            lead = masked[max(a, t.start - 60) : t.start]
            beside = _BESIDE.search(lead)
            if inserts and re.search(r"(?i)\bthe\s+following\s+(?:new\s+|additional\s+)?$", lead):
                fresh.append(t)
            elif beside is not None and inserts:
                word = "after" if beside["side"].lower() in {"after", "following"} else "before"
                position = f"{word} {t.labels[-1]}"
            elif beside is not None and t.start > verbs[0].start:
                continue
            elif inserts and _NEW_REF.search(lead):
                fresh.append(t)
            elif not _NOT_TARGET.search(lead) or _HELD_IN.fullmatch(masked[a : t.start]):
                named.append(t)
        first_word = _WITH.search(masked, verbs[0].end, b)
        for t in _targets(masked, _refs(masked, a, b)):
            # "the Budget referred to in Article 6 and attached as Exhibit B is replaced by ..."
            lead = masked[max(a, t.start - 40) : t.start]
            if (
                verbs[0].type in {"rep", "sub", "del"}
                and re.search(
                    r"(?i)\b(?:attached|annexed)\s+(?:\w+\s+)?(?:to\s+the\s+\w+\s+)?as\s+$", lead
                )
                and (first_word is None or t.start < first_word.start())
                and not _SIGNS.search(masked, verbs[0].end, t.start)
                and not (t.start > verbs[0].start and named and named[0].start < verbs[0].start)
            ):
                return (
                    [_Target(t.start, t.end, (t.labels[0].rpartition(" > ")[2],))],
                    fresh,
                    position,
                )
        ahead = [t for t in named if t.start < verbs[0].start]
        if not ahead and {v.type for v in verbs} == {"am"}:
            passive = re.search(r"(?i)\b(?:is|are|be)\s+(?:\w+\s+)?$", masked[a : verbs[0].start])
            if passive:
                return [], fresh, position
        run = (ahead or named)[:1]
        inner = self._deeper(ahead, named, verbs)
        if inner:
            self.outer = ahead[0].labels
            return inner, fresh, position
        for t in (ahead or named)[1:]:
            gap = _ASIDE.sub("", masked[run[-1].end : t.start])
            if ahead:
                gap = _OF_THE_CONTRACT.sub("", gap)
            if not _ALSO.fullmatch(gap):
                break
            run.append(t)
        return run, fresh, position

    def _deeper(
        self, ahead: list[_Target], named: list[_Target], verbs: list[_Verb]
    ) -> list[_Target]:
        """Find the part meant by "Section 14.2 is amended by deleting subsection (b)".

        The part may have its whole number, as in "by deleting Section 14.2(b)".
        """
        if len(ahead) != 1:
            return []
        top = ahead[0].labels[0]
        out: list[_Target] = []
        for t in named:
            if t.start < verbs[0].start or t.labels == ahead[0].labels:
                continue
            if out and not _ALSO.fullmatch(_ASIDE.sub("", self.m[out[-1].end : t.start])):
                break
            verb = next((v for v in reversed(verbs) if v.end <= t.start), verbs[0])
            direct = verb.type in {"del", "rep", "sub"} and _DIRECT.fullmatch(
                self.m, verb.end, t.start
            )
            labels: tuple[str, ...] = ()
            if len(ahead[0].labels) == 1 and all(
                x.startswith((top + "(", top + ".", *([top + "-"] if direct else [])))
                for x in t.labels
            ):
                labels = t.labels
            elif t.labels[0].startswith("(") or (
                ahead[0].kind == "named"
                and (t.kind in {"para", "part"} or (direct and t.kind == "num"))
            ):
                labels = tuple(join_label(top, x) for x in t.labels)
            elif direct and ahead[0].kind in {"article", "roman"} and t.kind == "num":
                labels = t.labels
            elif direct:
                self.vague = True  # "Section 5 is amended by deleting Section 6"
            if not labels:
                break
            if _REFERENCE_TO.search(self.m[max(verb.end, t.start - 40) : t.start]):
                self.vague = True
                break
            out.append(_Target(ahead[0].start if not out else t.start, t.end, labels))
        gone = next((v for v in verbs if v.type in {"del", "rep", "sub"}), None)
        if not out and gone is not None and gone is not verbs[0]:
            part = _UNREAD_PART.match(self.m, gone.end)
            if part and not any(t.start < part.end() <= t.end for t in named):
                self.vague = True  # "by deleting subparagraphs a.(iii), c. and d."
        return out

    def _unit(self, a: int, words: str, verbs: list[_Verb], quoted: bool) -> str | None:
        inserts = next((v for v in verbs if v.type == "ins"), None)
        for m in _UNIT.finditer(words):
            place = words[max(0, m.start() - 14) : m.start()]
            if re.search(r"(?i)\b(?:the\s+following|new)\b", m[0]):
                continue
            if m["whole"]:
                last = m["whole"].split()[-1].lower()
                if last in {"word", "words", "phrase"} or (quoted and last not in _LASTING):
                    continue  # "the word 'x'" is a quotation, not a part of the clause
                if inserts is not None and m.start() + a > inserts.start:
                    continue
            if inserts is not None and re.search(r"(?i)\b(?:following|new|a)\s*$", place):
                continue
            return _plain(m[0])
        return None

    def _object(self, a: int, verbs: list[_Verb], run: list[_Target]) -> str | None:
        """Name what is changed when it is not the clause but something in it."""
        gone = next(v for v in verbs if v.type in {"del", "rep", "sub"})
        if not run:
            said = re.fullmatch(
                r"(?i)(?:the|such)\s+(?P<what>[^,;:.\"“”]{3,80}?)\s+(?:is|are|(?:shall|will)\s+be)\s+(?:hereby\s+)?",
                self.m[a : gone.start],
            )
        elif run[0].start < gone.start:
            said = _OBJECT.fullmatch(self.m, a, run[0].start)
        else:
            said = _OBJECT.fullmatch(self.m, gone.end, run[0].start)
        if said is None and run and run[0].start < gone.start and verbs[0].type == "am":
            said = _PART_GONE.match(self.m, gone.end)  # "7(b) is amended by deleting the grid"
            if said is not None and re.search(rf"(?i)\b(?:{_NAMED})\b", said["what"]):
                return None
        if said is None or _CLAUSE_WORDS.search(said["what"]):
            return None
        return _plain(f"the {said['what']}")

    def _piece(
        self,
        a: int,
        b: int,
        verbs: list[_Verb],
        stop: int,
        *,
        colon: bool,
        last: bool,
        subject: tuple[str, ...],
    ) -> tuple[list[Instruction], int, tuple[str, ...]]:
        """Read one change. Returns it, where reading goes on, and the clause it named."""
        text = self.text
        lead = re.match(r"[\s,;]*(?:(?:and|or)\s+)?", self.m[a:b])
        a += lead.end() if lead else 0
        words = self.m[a:b]
        kinds = {v.type for v in verbs}
        roles = self._roles(a, b, verbs)
        paired = self._paired(a, b) if kinds & {"rep", "sub"} else None
        if paired:
            roles["old"], roles["new"] = paired
        self.outer = ()
        self.vague = False
        run, fresh, position = self._names(a, b, verbs)
        at_large = bool(re.search(r"(?i)\bother\s+provisions?\b", words))
        if at_large:
            run = []
        self.by_heading = any(t.heading for t in run)
        context = subject or (self.context[0] if self.context else ())
        labels = _full_labels(run, context, subject)
        explicit = bool(labels)
        if not labels:
            labels = self._from_context(words, context, at_large=at_large)
        scene = _Scene(
            start=a,
            end=_strip_end(text, a, b),
            words=words,
            labels=labels,
            explicit=explicit,
            unit=self._unit(a, words, verbs, bool(roles["old"] or roles["new"])),
            everywhere=bool(_EVERYWHERE.search(words)),
            attached=False,
            old=roles["old"][0].inner if roles["old"] else None,
            new=roles["new"][0].inner if roles["new"] else None,
        )

        self._part_meant(scene, verbs, run, quoted=bool(roles["old"] or roles["term"]))

        if roles["old"] and roles["old"][0].start == a and explicit and "del" not in kinds:
            # `Section 5 reads: "X". Section 5 is amended to read: "Y".`
            roles["old"] = []
        if "am" in kinds and scene.old is None:
            scene.old = self._just_quoted(a)

        resume = b
        follows = last and (colon or bool(_LEADS_IN.search(words.rstrip())))
        attached = bool(_ATTACHED.search(words))
        if follows:
            nameless = not (labels or scene.unit or roles["term"] or fresh or position)
            made, resume = self._what_follows(scene, b, stop, kinds, nameless=nameless)
            if made is not None:
                return made, resume, labels
        scene.attached = attached and scene.new is None
        quoted = [q for role in roles.values() for q in role]
        found = self._decide(scene, kinds, roles, verbs, run, fresh, position)
        in_part = bool(scene.unit or _IN_DEFINITION.search(words))
        beside = scene.unit and _BESIDE_TABLE.search(words)
        found = [
            _unsure(i, "unclear_change")
            if _too_much(i, in_part=in_part) or self._term_alone(i) or (beside and i.unit)
            else i
            for i in found
        ]
        if run and self._elsewhere(run[-1].end):
            found = [_unsure(i, "other_document") for i in found]
        elif self.vague or self._unclear(a, b, kinds, roles, run) or self._left_over(quoted, found):
            found = [_unsure(i, "unclear_change") for i in found]
        if all(i.op == "other" and i.rule == "unclear_change" for i in found):
            found = self._two_quotes(scene) or self._part_of_definition(scene) or found
        outer = subject or self.outer or labels
        if found and explicit and self.context is None:
            self.context = (outer, len(self.stack))
        return found, resume if found else b, outer

    def _two_quotes(self, s: _Scene) -> list[Instruction]:
        """Read a change that is clear from the words around its only two quotations.

        `replacing the reference to "A" in clause (ii) with "B"` and
        `inserting "A" after the instance of "B"`.
        """
        quotes = [q for q in self._quotes_between(s.start, s.end) if q.end <= s.end]
        if len(quotes) != 2 or not s.labels or len(s.labels) > 1:
            return []
        one, two = quotes
        lead = self.m[max(s.start, one.start - 90) : one.start]
        between = self.m[one.end : two.start]
        after = self.m[two.end : s.end]
        if _WHICH_ONE.search(lead + between + after) or _TERM_BEFORE.search(lead):
            return []
        if _STRETCH.search(lead) or _WHOLE_GOES.match(after):
            return []  # "all words before X", "the words from X to Y"
        s.unit = None
        if _TAKES.search(lead) and _GIVES.search(between) and not _BESIDE_WORDS.search(after):
            made = replace(s.make("replace_text", "two_quotes", 0.8, s.labels[0]), old=one.inner)
            return [replace(made, new=two.inner, anchor=None)]
        beside = _BESIDE_WORDS.fullmatch(between)
        if _PUTS.search(lead) and beside:
            side = "after" if beside["side"].lower() in {"after", "following"} else "before"
            made = replace(s.make("insert_text", "two_quotes", 0.8, s.labels[0]), old=None)
            return [
                replace(made, new=one.inner, anchor=two.inner, position=f"{side} text", unit=None)
            ]
        return []

    def _part_of_definition(self, s: _Scene) -> list[Instruction]:
        """Read "deleting the last sentence of said definition and inserting the following"."""
        said = _UNIT_OF_TERM.search(self.m, s.start, s.end)
        name = next(
            (
                q
                for q in self._quotes_between(s.start, s.end)
                if _TERM_BEFORE.search(self.m[max(s.start, q.start - 60) : q.start])
            ),
            None,
        )
        if said is None or name is None or s.attached:
            return []
        gone = said["verb"].lower().startswith(("delet", "strik", "remov"))
        if s.new is None and not (gone and not re.search(r"(?i)\binsert|\breplac|\badd", s.words)):
            return []
        made = s.make("replace_text" if s.new else "delete_text", "part_of_definition", 0.75, None)
        return [
            replace(
                made,
                target=s.labels[0] if s.labels else None,
                term=_term(self.text, name),
                unit=_plain(said["unit"]),
                old=None,
            )
        ]

    def _term_alone(self, i: Instruction) -> bool:
        """Tell whether the wording of a new definition is only the term, cut off too early."""
        if i.op not in {"replace_definition", "add_definition"} or not i.new or not i.term:
            return False
        return _plain(self.text[slice(*i.new)]).strip(" \"“”'.") == _plain(i.term)

    def _paired(self, a: int, b: int) -> tuple[list[_Quoted], list[_Quoted]] | None:
        """Read 'replace "A" by "B" and "C" by "D"' as two pairs."""
        quotes = self._quotes_between(a, b)
        if len(quotes) < 4 or len(quotes) % 2:
            return None
        for n, (one, two) in enumerate(pairwise(quotes)):
            join = _PAIR_AND if n % 2 else _PAIR_WITH
            if not join.fullmatch(self.m, one.end, two.start):
                return None
        return quotes[::2], quotes[1::2]

    def _quotes_between(self, a: int, b: int) -> list[_Quoted]:
        low, high = bisect_right(self.quote_starts, a - 1), bisect_right(self.quote_starts, b - 1)
        return self.quotes[low:high]

    def _unclear(
        self,
        a: int,
        b: int,
        kinds: set[str],
        roles: dict[str, list[_Quoted]],
        run: list[_Target],
    ) -> bool:
        """Tell whether a removal names its words in a way that no rule here can follow."""
        if not kinds & {"del", "rep", "sub"}:
            return False
        if (roles["after"] or roles["before"]) and not roles["old"]:
            return True  # "deleting everything after 'X'"
        quotes = self._quotes_between(a, b)
        for q in roles["old"]:
            lead = self.m[max(a, q.start - 60) : q.start]
            if _UNDER_HEADING.search(lead):
                return True  # what stands below the heading goes, not the heading
            after = self.m[q.end : min(b, q.end + 80)]
            if re.search(r"[\w)],\s+$", lead) and _WHOLE_GOES.match(after):
                return True  # 'Section 5, "Fees", is deleted in its entirety'
        if any(_PART_OF.search(self.m[max(a, q.start - 60) : q.start]) for q in roles["old"]):
            return True
        for n, (one, two) in enumerate(pairwise(quotes)):
            if _RANGE_JOIN.fullmatch(self.m, one.end, two.start):
                return True
            if _TO_JOIN.fullmatch(self.m, one.end, two.start) and (
                kinds in ({"del"}, {"am", "del"}) or n + 2 < len(quotes)
            ):
                return True
        if roles["old"] or "ins" in kinds:
            return False
        words = self.m[a:b]
        lead = self.m[max(a, run[0].start - 24) : run[0].start] if run else ""
        if re.search(r"(?i)\breferences?\s+to\s+(?:the\s+)?$", lead):
            return True  # the references change and not the clause
        named = [m for m in _UNIT.finditer(words) if m["ord"]]
        if not named:
            return False
        places = [
            t
            for t in _targets(self.m, _refs(self.m, a, b))
            if not _NOT_TARGET.search(self.m[max(a, t.start - 60) : t.start])
        ]
        many = sum(len(t.labels) for t in places) > 1 and not re.search(r"(?i)s$", named[0][0])
        return len(named) > 1 or many

    def _elsewhere(self, pos: int) -> bool:
        """Tell whether a clause is "of the Loan Agreement" when another agreement is amended."""
        if _OF_AMENDMENT.match(self.m, pos):
            return True
        lead = re.compile(r"\s+(?:of|to|in|from)\s+(?:the|that(?:\s+certain)?)\s+").match(
            self.m, pos
        )
        name = _AGREEMENT_NAME.match(self.m, lead.end()) if lead else None
        if name is None or not self.base_words or _plain(name["title"]) in self.aliases:
            return False
        words = set(re.findall(r"\w+", name["title"].lower())) - _COMMON_TITLE
        return bool(words - self.base_words)

    @staticmethod
    def _left_over(quoted: list[_Quoted], found: list[Instruction]) -> bool:
        """Tell whether a quotation plays a part that no instruction records."""
        spans = [r for i in found for r in (i.old, i.new, i.anchor) if r]
        used = [q for q in quoted if not any(a <= q.inner[0] and q.inner[1] <= b for a, b in spans)]
        return bool(used) and not any(i.term for i in found)

    def _what_follows(
        self, scene: _Scene, b: int, stop: int, kinds: set[str], *, nameless: bool
    ) -> tuple[list[Instruction] | None, int]:
        """Take the wording after "as follows:" into the scene, or the whole change if it is one."""
        words, labels, resume = scene.words, scene.labels, b
        if _MARKED_TEXT.search(words):
            return None, resume
        if (
            _ATTACHED.search(words)
            and kinds & {"del", "rep", "sub"}
            and scene.new is None
            and re.search(r"(?i)\bfollowing\b", words)
        ):
            rows, went = self._listed(b, stop)
            if rows:
                scene.attached = True
                parent = labels[0] if labels else ""
                op: Op = "replace_clause" if kinds & {"rep", "sub"} else "delete_clause"
                made = [
                    scene.make(op, "listed_attachments", 0.7, join_label(parent, x)) for x in rows
                ]
                return made, went
        if _PREVIOUS.search(words.rstrip(": \n")):
            went_to = self._previously(b, stop)
            if went_to is not None:
                scene.old, scene.new, scene.end, resume = went_to
                if re.search(r"(?i)\brequired\s+to\W*$", words):
                    scene.unit = "requirement"
                kinds.add("now")
        elif scene.new is None:
            if (nameless and kinds == {"am"}) or self._more_changes_follow(b, stop, kinds):
                # A container: "Section 5 is amended as follows:" with the changes below it.
                self.context = (labels, len(self.stack)) if labels else None
                if self.items:
                    self.items[-1].changes += 1
                    self.items[-1].container = True
                return [], b
            if kinds <= {"am", "del"} and "del" in kinds and re.search(r"(?i)\bfollowing\b", words):
                scene.old, resume = self._wording(b, stop, one_paragraph=True)
                gone = scene.make("delete_text", "delete_following", 0.8, None)
                return [replace(gone, target=x) for x in labels or (None,)], resume
            single = bool(re.search(r"(?i)\b(?:sentence|words?|phrase)\b[^,.]{0,40}:?\s*$", words))
            scene.new, resume = self._wording(b, stop, one_paragraph=single)
        return None, resume

    def _decide(
        self,
        s: _Scene,
        kinds: set[str],
        roles: dict[str, list[_Quoted]],
        verbs: list[_Verb],
        run: list[_Target],
        fresh: list[_Target],
        position: str | None,
    ) -> list[Instruction]:
        if not s.labels and s.new is None and _AS_SAID.search(s.words):
            return []  # "the Agreement is amended as set forth herein" only leads in
        anchored = position or roles["after"] or roles["before"]
        replaces = bool(kinds & {"rep", "sub"}) or ("del" in kinds and s.new and not anchored)
        replaces = replaces or ("now" in kinds and "ins" not in kinds)
        whole = bool(_AGREEMENT.search(s.words)) or "Term" in s.words
        about = bool(s.labels) or whole
        firm = bool(_HERE.search(s.words) or _IMPERATIVE.match(s.words))
        changed = _FROM_TO.search(self.m, s.start, s.end) if "am" in kinds else None
        exact = changed is not None and bool(s.labels)
        if changed and exact and kinds == {"am"} and not s.old and not s.new and not s.unit:
            values = (_inline_range(self.text, changed, x) for x in ("was", "new"))
            s.old, s.new = values
            return [s.make("replace_text", "replace_inline", 0.8, x) for x in s.labels]
        if (
            verbs[0].type == "am"
            and s.old is None
            and s.new is None
            and not exact
            and _DESCRIBED.search(s.words)
        ):
            return self._described(s) if about else []
        if kinds == {"am"} and s.new is None and re.search(r"(?i)\bsupplementing\b", s.words):
            return s.other("described_change")
        if not anchored and ("del" in kinds or replaces):
            at_end = self._end_mark(s, kinds)
            if at_end:
                return at_end
        if s.old is None and (_MARKED_TEXT.search(s.words) or _MARKS_ONLY.search(s.words)):
            return s.other("described_change") if about else []
        if kinds == {"am"} and s.new is not None and re.search(r"(?i)\bsupplemented\b", s.words):
            return self._supplemented(s, s.new)
        both = self._deletes_and_adds(s, kinds, roles, verbs)
        if both:
            return both
        if "ins" in kinds and not replaces:
            return self._insertion(s, roles, verbs, run, fresh, position)
        if not replaces and "del" in kinds:
            return self._deletion(s, roles)
        terms = [_term(self.text, q) for q in roles["term"]]
        inline = None
        if s.new is None and not s.attached and (replaces or kinds == {"am"}):
            inline = _INLINE_NEW.search(self.m, s.start, s.end)
        if inline is not None:
            settled = self._inline(s, inline, sure=about and firm)
            if settled is not None:
                return settled
        if s.new is None and not s.attached:
            if "del" in kinds and s.labels and not kinds & {"rep", "sub"}:
                return self._deletion(s, roles)
            if kinds & {"rep", "sub"} and s.labels and not s.old and not s.unit:
                # "... replaced with the Loan List dated July 20": the wording is elsewhere.
                s.attached = True
                return [s.make("replace_clause", "replace_elsewhere", 0.6, x) for x in s.labels]
            return s.other("described_change") if about and firm else []
        if terms and not roles["old"]:
            return self._redefined(s, terms)
        if not s.labels and not roles["old"] and not s.unit:
            return s.other("no_clause_named") if whole and firm else []
        if not s.labels and s.old is None and not (s.unit and kinds & {"del", "rep", "sub"}):
            return s.other("no_clause_named") if firm else []
        own = roles["old"] or inline is not None or s.unit
        if own and (s.old is not None or s.unit or inline is not None):
            return self._text_change(s, roles)
        if self.by_heading and s.new and len(s.labels) == 1:
            s.labels = (self._numbered(s.new, s.labels[0]),)
        named = bool(_DEFINITIONS.search(s.words))
        defined = list(self._definitions(s.new, loose=named)) if s.new else []
        if defined and (
            _DEFINITIONS.search(s.words)
            or (len(defined) == 1 and len(s.labels) == 1 and defined[0][0] == s.labels[0])
        ):
            made = s.make("replace_definition", "replace_definitions", 0.8, s.labels[0])
            return [replace(made, term=term, new=span) for _, term, span in defined]
        pieces = self._split_by_label(s.new, s.labels) if s.new else {}
        confidence = 0.9 if s.explicit else 0.7
        if s.new and len(s.labels) > 1 and not pieces:
            fewer = self._fewer(s, s.new, confidence)
            if fewer is not None:
                return fewer
        return [
            replace(
                s.make("replace_clause", "replace_clause", confidence, x), new=pieces.get(x, s.new)
            )
            for x in s.labels
        ]

    def _deletes_and_adds(
        self, s: _Scene, kinds: set[str], roles: dict[str, list[_Quoted]], verbs: list[_Verb]
    ) -> list[Instruction]:
        """Read 'delete "promptly" and add a final sentence to read as follows: ...'."""
        if not {"del", "ins"} <= kinds or not s.old or not s.new or roles["new"] or not s.labels:
            return []
        adds = next(v for v in verbs if v.type == "ins")
        told = re.compile(
            r"\s+(?:a|an|the\s+following)\s+(?P<which>(?:\w+\s+){0,2})(?:sentence|paragraph)\b"
        ).match(self.m, adds.end, s.end)
        if told is None or adds.start < roles["old"][0].end:
            return []
        last = re.search(r"\b(?:last|final|concluding)\b", told["which"]) or _AT_END.search(s.words)
        gone = s.make("delete_text", "delete_quoted", 0.8, None)
        more = s.make("append_text", "append_text" if last else "append_no_place", 0.7, None)
        return [
            made
            for x in s.labels
            for made in (
                replace(gone, target=x, new=None),
                replace(more, target=x, old=None, position="end" if last else None),
            )
        ]

    def _part_meant(
        self, scene: _Scene, verbs: list[_Verb], run: list[_Target], *, quoted: bool
    ) -> None:
        """Settle which part of the clause changes, if it is not all of it."""
        if scene.unit and run:
            said = scene.words.lower().find(scene.unit.split()[-1]) + scene.start
            if run[0].start < said < run[0].end:
                scene.unit = None  # "clause (y) of the proviso to Section 6" is all of (y)
        kinds = {v.type for v in verbs}
        if (
            scene.unit is None
            and scene.labels
            and kinds & {"del", "rep", "sub"}
            and ("ins" not in kinds or (verbs[-1].type == "ins" and "del" in kinds))
            and not (quoted or self.by_heading)
        ):
            scene.unit = self._object(scene.start, verbs, run)

    def _redefined(self, s: _Scene, terms: list[str]) -> list[Instruction]:
        """Replace the definitions of the terms that are named."""
        if _PART_OF_TERM.search(s.words) or _UNIT_OF_TERM.search(s.words):
            return s.other("unclear_change")  # "the table in the definition of X"
        target = s.labels[0] if s.labels else None
        defined = list(self._definitions(s.new, loose=True)) if s.new else []
        found = {t.lower(): span for _, t, span in defined}
        wanted = {t.lower() for t in terms}
        for name in list(found):  # the definitions of "Loans" ... "Loan" means
            other = name[:-1] if name.endswith("s") else f"{name}s"
            if name not in wanted and other in wanted and other not in found:
                found[other] = found.pop(name)
        made = s.make("replace_definition", "replace_definition", 0.85, target)
        if len(found) > 1:
            more = {t.lower() for t in terms}
            return [
                replace(made, term=t, new=found.get(t.lower()), attached=t.lower() not in found)
                for t in terms
            ] + [
                replace(made, op="add_definition", term=t, new=span)
                for _, t, span in defined
                if t.lower() not in more and t.lower() in found
            ]
        if len(terms) > 1 and s.new is not None:
            return [_unsure(replace(made, term=t), "unclear_change") for t in terms]
        return [replace(made, term=t) for t in terms]

    def _from_context(
        self, words: str, context: tuple[str, ...], *, at_large: bool
    ) -> tuple[str, ...]:
        """Take the clause from what was named before, where the change names none."""
        if re.match(r"[A-Z]\.?\s+(?:\(|(?:is|are|shall)\b)", words):
            self.vague = True  # the letter is a part of the clause named before it
        whole = context and _NAMED_LABEL.match(context[0]) and _ALL_OF_IT.search(words)
        if at_large or whole or _THESE_PARTS.search(words):
            return ()  # it leads in changes to the whole, and the exhibit is the amendment
        return context

    def _end_mark(self, s: _Scene, kinds: set[str]) -> list[Instruction]:
        """Read "deleting the period at the end of Section 4 and substituting a word."""
        mark = _END_MARK.search(s.words)
        if mark is None or s.old is not None or not s.labels:
            return []
        s.unit = f"{_plain(mark['mark'])} at the end"
        if s.new is None and not kinds <= {"am", "del"}:
            return []
        op: Op = "replace_text" if s.new is not None else "delete_text"
        return [s.make(op, "end_mark", 0.8, x) for x in s.labels]

    def _described(self, s: _Scene) -> list[Instruction]:
        """Report what "is amended to provide that ..." says without giving the wording."""
        told = _PROVIDES.search(self.m, s.start, s.end)
        moved = _MOVED.search(self.m, s.start, s.end)
        noted = s.other("described_change")
        if told:
            finish = _strip_end(self.text, told.end(), s.end)
            finish -= self.text[finish - 1] == "."
            noted = [replace(i, new=(told.end(), finish)) for i in noted if finish > told.end()]
        elif moved:
            noted = [replace(i, new=moved.span("new")) for i in noted]
        return noted

    def _supplemented(self, s: _Scene, new: Range) -> list[Instruction]:
        inner = self._numbered_inside(new, s.labels[0] if s.labels else None)
        if inner:
            made = s.make("insert_clause", "insert_numbered", 0.75, None)
            made = replace(made, position=f"in {s.labels[0]}")
            return [replace(made, target=x, new=span) for x, span in inner]
        made = s.make("append_text", "append_no_place", 0.7, None)
        return [replace(made, target=x) for x in s.labels] or s.other("no_clause_named")

    def _text_change(self, s: _Scene, roles: dict[str, list[_Quoted]]) -> list[Instruction]:
        if s.new and s.old and re.match(r"(?i)\W*(?:the\s+)?definitions?\s+of\b", s.words):
            defined = list(self._definitions(s.new, loose=True))
            if defined and defined[0][2][0] == s.new[0]:
                made = s.make("replace_definition", "replace_definition", 0.7, None)
                target = s.labels[0] if s.labels else None
                return [
                    replace(made, target=target, term=t, old=None, new=span)
                    for _, t, span in defined
                ]
        olds, news = roles["old"], roles["new"]
        rule = "replace_quoted" if olds else "replace_unit" if s.unit else "replace_inline"
        term = _term(self.text, roles["term"][0]) if roles["term"] else None
        if olds and re.search(r"(?i)\bdefined|\breferred\s+to\s+as", s.words):
            term = _term(self.text, olds[0])
        pairs = [(s.old, s.new)]
        if len(olds) == len(news) > 1:
            pairs = [(o.inner, n.inner) for o, n in zip(olds, news, strict=True)]
        at_end = bool(olds) and bool(_ENDS_WITH.match(self.m, olds[-1].end))
        return [
            replace(
                s.make("replace_text", rule, 0.9 if olds else 0.75, label),
                old=old,
                new=new,
                term=term,
                position="end" if at_end else None,
            )
            for label in s.labels or (None,)
            for old, new in pairs
        ]

    def _deletion(self, s: _Scene, roles: dict[str, list[_Quoted]]) -> list[Instruction]:
        where = s.labels or (None,)
        if roles["term"]:
            made = s.make("delete_text", "delete_definition", 0.8, where[0])
            return [replace(made, term=_term(self.text, q)) for q in roles["term"]]
        plain = _PLAIN_TERM.search(self.text, s.start, s.end)
        if plain is not None and not roles["old"]:
            made = s.make("delete_text", "delete_definition", 0.7, where[0])
            return [replace(made, term=" ".join(plain["term"].split()))]
        if re.search(r"(?i)\bdefinitions?\s+of\b", s.words) and not roles["old"]:
            return s.other("unclear_change")  # a definition goes and not the clause around it
        if roles["old"]:
            side = "after" if roles["after"] else "before"
            beside = roles[side][0].inner if roles[side] and not s.everywhere else None
            return [
                replace(
                    s.make("delete_text", "delete_quoted", 0.85, x),
                    old=q.inner,
                    anchor=beside,
                    position=f"{side} text"
                    if beside
                    else ("end" if _ENDS_WITH.match(self.m, q.end) else None),
                )
                for x in where
                for q in roles["old"]
            ]
        if not s.labels:
            whole = _AGREEMENT.search(s.words) and _HERE.search(s.words)
            if re.search(r"(?i)\b(?:prior|previous)\b", s.words):
                return []  # "all prior negotiations are hereby cancelled"
            return s.other("no_clause_named") if whole else []
        if s.unit:
            return [s.make("delete_text", "delete_unit", 0.7, x) for x in s.labels]
        if s.everywhere or not (s.explicit or _MEANS_CLAUSE.search(s.words)):
            return s.other("unclear_change")  # something in the clause goes, or something else
        confidence = 0.9 if s.explicit else 0.6
        return [s.make("delete_clause", "delete_clause", confidence, x) for x in s.labels]

    def _inline(self, s: _Scene, inline: re.Match[str], *, sure: bool) -> list[Instruction] | None:
        """Take new wording that stands in the sentence without quotation marks.

        ``None`` means that the scene now has it and reading goes on.
        """
        if re.search(r"(?i)\bsupplement", self.m[s.start : inline.start("new")]):
            return s.other("described_change")
        elsewhere = re.match(
            rf"(?i)(?:(?:the|a|an)\s+)?(?:new\s+|attached\s+|revised\s+)*(?:{_NAMED})\b",
            self.m[inline.start("new") : inline.end("new")],
        )
        if elsewhere and not s.old:
            s.attached = True
            return [s.make("replace_clause", "replace_elsewhere", 0.7, x) for x in s.labels]
        if _INFINITIVE.match(self.m, inline.start("new")):
            return s.other("described_change") if sure else []
        s.new = _inline_range(self.text, inline)
        if s.old is None and (inline["old"] or inline["was"]):
            s.old = inline.span("old" if inline["old"] else "was")
        return None

    def _new_definitions(
        self,
        s: _Scene,
        found: list[tuple[str | None, str, Range]],
        place: str | None,
        position: str | None,
    ) -> list[Instruction]:
        """One instruction for each definition in the added wording."""
        made = replace(
            s.make("add_definition", "add_definition", 0.85, place),
            position=position or (f"in {place}" if place else None),
        )
        if found[0][0] in {"(a)", "a", "(i)", "i", "(1)", "1"}:
            # the numbers are those of the amendment's own list
            return [
                replace(made, term=term, new=self._past_mark(span) if n else span)
                for n, term, span in found
            ]
        return [
            replace(made, target=join_label(place or "", n) if n else place, term=term, new=span)
            for n, term, span in found
        ]

    def _new_clauses(
        self,
        s: _Scene,
        added: tuple[str, ...],
        holder: str | None,
        position: str | None,
        own: tuple[str, ...],
    ) -> list[Instruction]:
        """One instruction for each clause that is added under a number of its own."""
        side, _, neighbour = (position or "").partition(" ")
        if own and neighbour.endswith(")") and all(x.startswith("(") for x in own):
            parent = re.sub(r"\([^()]*\)$", "", neighbour)  # (iv) after 9.1(b)(iii)
            if parent.startswith("(") or not parent:  # "Section 6.02 ... (j) after clause (i)"
                above = holder or (s.labels[0] if s.labels else "")
                parent = join_label(above, parent) if parent and above else above or parent
                position = f"{side} {join_label(above, neighbour)}" if above else position
            added = tuple(join_label(parent, x) for x in own)
        pieces = self._split_by_label(s.new, added) if s.new else {}
        if s.new is None and not re.search(rf"(?i)\bhereto|\battach|\b(?:{_NAMED})\b", s.words):
            return s.other("no_wording")
        made = replace(
            s.make("insert_clause", "insert_clause", 0.9, None),
            position=position or (f"in {holder}" if holder else None),
            attached=s.new is None,
        )
        return [replace(made, target=x, new=pieces.get(x, s.new)) for x in added]

    def _insertion(
        self,
        s: _Scene,
        roles: dict[str, list[_Quoted]],
        verbs: list[_Verb],
        run: list[_Target],
        fresh: list[_Target],
        position: str | None,
    ) -> list[Instruction]:
        text = self.text
        place = s.labels[0] if s.labels else None
        if _BY_REFERENCE.search(s.words):
            return []
        if roles["old"] and roles["new"] and _IN_LIEU_OF.search(s.words):
            return self._text_change(s, roles)  # 'to insert "May" in lieu of "June"'
        if roles["old"] and s.new is not None and not roles["after"] and not roles["before"]:
            roles["after"] = roles["old"]  # "references to X are amended to include Y"
            s.old = None
        anchor = next(iter(roles["after"] + roles["before"]), None)
        if (
            anchor is not None
            and s.new is not None
            and not re.search(r"\w", text[slice(*anchor.inner)])
            and _ENDS_WITH.match(self.m, anchor.end)
        ):  # after the "." at the end of the section
            made = replace(s.make("append_text", "append_text", 0.85, None), position="end")
            return [replace(made, target=x) for x in s.labels or (None,)]
        if anchor is not None:
            position = "after text" if roles["after"] else "before text"
        defining = bool(_DEFINITIONS.search(s.words))
        if s.new is not None and not s.unit and not fresh and not _TO_DEFINITION.search(s.words):
            found = list(self._definitions(s.new, loose=defining))
            if found:
                return self._new_definitions(s, found, place, position)
        inside = any(v.type == "am" for v in verbs) or _TO_DEFINITION.search(s.words)
        if roles["term"] and inside and (s.new is None or not anchor):
            return [self._in_definition(s, _term(text, roles["term"][0]))]
        if defining and anchor is None and (roles["term"] or s.new is not None):
            made = replace(
                s.make("add_definition", "add_definition", 0.7, place),
                position=position or (f"in {place}" if place else None),
            )
            return [replace(made, term=_term(text, q)) for q in roles["term"]] or [made]

        added, holder = self._added(s, verbs, run, fresh, anchored=anchor is not None)
        if added:
            return self._new_clauses(s, added, holder, position, self._own_labels(fresh))
        if s.new is None:
            if re.search(
                r"(?i)\bthis\s+(?:amendment|addendum|letter)\b[^.]*\bincorporated", s.words
            ):
                return []
            sure = (s.explicit or _AGREEMENT.search(s.words)) and (
                _HERE.search(s.words) or any(v.type == "am" for v in verbs)
            )
            return s.other("no_wording") if sure else []
        if anchor is not None:
            return [
                replace(
                    s.make("insert_text", "insert_beside_text", 0.85, x),
                    position=position,
                    anchor=anchor.inner,
                    term=_term(text, roles["term"][0]) if roles["term"] else None,
                )
                for x in s.labels or (None,)
            ]
        made_beside = self._beside_unit(s)
        if made_beside:
            return made_beside
        own = _MARK.match(text, s.new[0], s.new[1])
        number = normal_label(own[0]).rstrip(".") if own and (own["num"] or own["sec"]) else None
        side, _, beside_label = (position or "").partition(" ")
        if position and place and beside_label.startswith("("):
            position = f"{side} {join_label(place, beside_label)}"
            if own and own["in"]:
                number = join_label(place, f"({own['in']})")
        if position:
            made = s.make("insert_clause", "insert_after_clause", 0.75, number)
            return [replace(made, position=position)]
        inner = self._numbered_inside(s.new, place) or (
            [] if s.labels else [(x, span) for x, span in self._captioned(s.new)]
        )
        if inner and not _AT_START.search(s.words):
            made = replace(
                s.make("insert_clause", "insert_numbered", 0.75, None),
                position=f"in {place}" if place else None,
            )
            return [replace(made, target=x, new=span) for x, span in inner]
        if s.labels:
            if _AT_START.search(s.words):
                made = replace(
                    s.make("insert_text", "insert_at_start", 0.8, None), position="start"
                )
            elif inner_end := _END_OF_UNIT.search(s.words):
                made = replace(
                    s.make("insert_text", "insert_at_unit_end", 0.7, None),
                    position=f"end of {_plain(inner_end[1])}",
                    unit=_plain(inner_end[1]),
                )
            elif _AT_END.search(s.words):
                made = replace(s.make("append_text", "append_text", 0.85, None), position="end")
            else:
                made = s.make("append_text", "append_no_place", 0.7, None)
            return [replace(made, target=x) for x in s.labels]
        if re.search(
            r"(?i)\b(?:agreement|contract|lease|deed|provisions?|sections?|clauses?)\b", s.words
        ):
            return [s.make("insert_clause", "insert_unplaced", 0.6, number)]
        return []

    def _past_mark(self, span: Range) -> Range:
        """Leave out a number at the start."""
        mark = _MARK.match(self.text, *span)
        return (mark.end(), span[1]) if mark else span

    @staticmethod
    def _own_labels(fresh: list[_Target]) -> tuple[str, ...]:
        return tuple(x for t in fresh for x in t.labels)

    def _numbered(self, new: Range, label: str) -> str:
        """Give a clause that is cited by its heading the number that its new wording shows."""
        parent, _, heading = label.rpartition(" > ")
        own = _MARK.match(self.text, new[0], new[1])
        if own is None or not (own["num"] or own["sec"]):
            return label
        if _plain(heading) not in _plain(self.text[own.end() : own.end() + len(heading) + 20]):
            return label
        return join_label(parent, normal_label(_mark(own)[1]))

    def _captioned(self, new: Range) -> list[tuple[str, Range]]:
        """Split wording made of clauses with a heading and no number."""
        at = [(new[0] + m.start(), m[1]) for m in _CAPTION.finditer(self.text[new[0] : new[1]])]
        if not at or at[0][0] > new[0]:
            return []
        ends = [*(a for a, _ in at[1:]), new[1]]
        spans = [(x, self._trim((a, b))) for (a, x), b in zip(at, ends, strict=True)]
        return [(x, span) for x, span in spans if span]

    def _numbered_inside(self, new: Range, place: str | None) -> list[tuple[str, Range]]:
        """Wording for a clause that starts with its own number is one or more whole clauses."""
        own = _MARK.match(self.text, new[0], new[1])
        if own is None or place is None or not (own["in"] or own["num"]):
            return []
        mark = _mark(own)
        if own["num"]:
            named = re.match(r"(?:Exhibit|Schedule|Annex|Appendix|Attachment)", place)
            if not named and not mark[1].startswith(place + "."):
                return []
            if not own["dot"] and "." not in mark[1]:
                return []
        out: list[tuple[str, int]] = []
        places = [new[0], *(m.start() for m in _PLACE.finditer(self.text, new[0] + 1, new[1]))]
        for at in places:
            found = _MARK.match(self.text, at, new[1])
            fresh = at == new[0] or self.text[at - 1] == "\n"
            if found and found["num"] and found["dot"]:
                fresh = fresh or bool(re.search(r"[.;]\s+$", self.text[at - 4 : at]))
            if found and fresh and (not out or _mark(found) in _after(mark)):
                mark = _mark(found)
                label = f"({mark[1]})" if mark[0] == "()" else mark[1]
                inside = label if label.startswith(place + ".") else join_label(place, label)
                out.append((inside, at))
        ends = [*(at for _, at in out[1:]), new[1]]
        spans = [(x, self._trim((at, end))) for (x, at), end in zip(out, ends, strict=True)]
        return [(x, span) for x, span in spans if span]

    @staticmethod
    def _in_definition(s: _Scene, term: str) -> Instruction:
        """Read "the definition of X is amended by adding Y": the definition itself stays."""
        place = s.labels[0] if s.labels else None
        if s.new is None:  # "... is amended to include Canada"
            made = s.make("other", "described_change", 0.6, place)
            return replace(made, term=term, old=None)
        if _AT_START.search(s.words):
            made = s.make("insert_text", "add_to_definition", 0.7, place)
            return replace(made, term=term, position="start")
        made = s.make("append_text", "add_to_definition", 0.7, place)
        return replace(made, term=term, position="end")

    def _beside_unit(self, s: _Scene) -> list[Instruction]:
        """Read "after the second sentence of Section 5, add ..."."""
        beside = (
            re.search(
                r"(?i)\b(?:after|following|before|preceding)\s+(?:the\s+)?$",
                s.words[: s.words.lower().find(s.unit.split()[0])],
            )
            if s.unit
            else None
        )
        if s.unit and beside:
            side = "before" if beside[0].lower().startswith(("before", "prec")) else "after"
            made = replace(
                s.make("insert_text", "insert_beside_unit", 0.75, None), position=f"{side} {s.unit}"
            )
            return [replace(made, target=x) for x in s.labels or (None,)]
        return []

    def _added(
        self,
        s: _Scene,
        verbs: list[_Verb],
        run: list[_Target],
        fresh: list[_Target],
        *,
        anchored: bool,
    ) -> tuple[tuple[str, ...], str | None]:
        """Labels of the clauses to add, and the clause or attachment they go in."""
        masked = self.m
        place = s.labels[0] if s.labels else None
        if fresh:
            added = tuple(x for t in fresh for x in t.labels)
            part = re.match(r"[A-Z][a-z]+ ", place or "") and not re.match(r"[A-Z][a-z]", added[0])
            if place and (part or added[0].startswith("(") or any(t.heading for t in fresh)):
                added = tuple(join_label(place, x) for x in added)
            return added, place if place not in added else None
        if not run or anchored or s.unit or _AT_END.search(s.words):
            return (), None
        verb = next(v for v in verbs if v.type == "ins")
        first = run[0]
        if first.start < verb.start:
            # "Section 4A is hereby added", but not "Section 4 is amended by adding ..."
            amended = any(v.type == "am" for v in verbs)
            inside = re.search(
                r"(?i)\b(?:in|to|of|into)\s+(?:the\s+)?$", masked[s.start : first.start]
            )
            return ((), None) if amended or inside else (s.labels, None)
        if re.search(
            r"(?i)\b(?:to|in|into|at|of|under|within)\s+(?:the\s+)?(?:\w+\s+){0,3}$",
            masked[verb.end : first.start],
        ):
            return (), None
        # "Add Attachment I, ..., and Attachment J, ..., to Attachment 1"
        every = [x for t in _targets(masked, _refs(masked, verb.end, s.end)) for x in t.labels]
        if not every:
            return (), None
        parent = every[-1].rpartition(" > ")[0]
        if not parent:
            return (every[0],), None
        return tuple(x if x.startswith(parent) else join_label(parent, x) for x in every), parent

    def _more_changes_follow(self, pos: int, stop: int, kinds: set[str]) -> bool:
        """Tell whether instructions, not new wording, follow "is amended as follows:"."""
        text = self.text
        while pos < stop and text[pos].isspace():
            pos += 1
        if _QUOTE.match(text, pos):
            return False
        mark = _MARK.match(self.m, pos, stop)
        if mark is None and kinds != {"am"}:
            return False
        after = mark.end() if mark else pos
        piece = self.m[after : after + 160]
        if self._looks_like_change(after) or _GERUND.match(piece):
            return True
        if mark is None or kinds != {"am"}:
            return False
        end, colon = self._sentence(after, stop)
        return colon or self._looks_like_change(end + 1)

    def _just_quoted(self, start: int) -> Range | None:
        """Find the old words where one sentence quotes them and the next one replaces them."""
        at = bisect_left(self.quotes, start, key=lambda q: q.start) - 1
        if at < 0:
            return None
        q = self.quotes[at]
        said = self.m[max(self.start, q.start - 80) : q.start]
        beside = not self.text[q.end : start].strip(" .\n\t")
        return q.inner if beside and _PREVIOUS.search(said) else None

    def _previously(
        self, pos: int, stop: int
    ) -> tuple[Range | None, Range | None, int, int] | None:
        """Read "previously read: X ... now reads: Y"."""
        text = self.text
        while pos < stop and text[pos].isspace():
            pos += 1
        opening = _QUOTE.match(text, pos)
        close = _close_of(text, pos, stop) if opening else None
        now = _NOW_READS.search(self.m, close or pos, min(stop, pos + 20000))
        if now is None:
            return None
        begin = opening.end() if opening else pos
        old = self._trim((begin, close if close is not None else now.start()))
        new, resume = self._wording(now.end(), stop, one_paragraph=False)
        return old, new, now.end(), resume

    def _listed(self, pos: int, stop: int) -> tuple[list[str], int]:
        end = self._unquoted_end(pos, stop, one_paragraph=False)
        rows: dict[str, None] = {}
        for m in re.finditer(
            rf"(?:^|\n|\s\s|\*\s)\s*(?P<kind>(?i:{_NAMED}))\s+(?P<label>{_NAME_LABEL})(?=\s*[-–:,\n])",
            self.text[pos:end],
        ):
            rows[f"{_stem(m['kind'])} {normal_label(m['label'])}"] = None
        return list(rows), end

    def _split_by_label(self, new: Range, labels: Sequence[str]) -> dict[str, Range]:
        """Give each clause its own piece of new wording that covers several."""
        if len(labels) < 2:
            return {}
        starts: list[int] = []
        pos = new[0]
        for label in labels:
            own = [re.escape(label.rsplit(" > ", 1)[-1]).replace(r"\(", r"\s?\(")]
            tail = re.search(r"\(\w+\)$", label)
            if tail:
                own.append(re.escape(tail[0]))
            pattern = re.compile(rf"[\"“]?(?:(?i:{_NUMBERED})\s+)?(?:{'|'.join(own)})\.?(?=\s)")
            places = [new[0]] if not starts else []
            places += [m.start() for m in _PLACE.finditer(self.text, pos, new[1])]
            at = next((p for p in places if pattern.match(self.text, p)), None)
            if at is None:
                return {}
            starts.append(at)
            pos = at + 1
        out: dict[str, Range] = {}
        for label, start, end in zip(labels, starts, [*starts[1:], new[1]], strict=True):
            span = self._trim((start, end))
            if span is None:
                return {}
            a, b = span
            a += self.text[a] in '"“'
            b -= self.text[b - 1] in '"”' and end != new[1]
            out[label] = self._unshut((a, b)) or (a, b)
        return out

    def _fewer(self, s: _Scene, new: Range, confidence: float) -> list[Instruction] | None:
        """Read "2.1 and 2.2 are replaced with: 2.1 ...": what has no new wording is deleted.

        Gives ``None`` for wording without a number, which each clause gets.
        """
        own = _MARK.match(self.text, new[0], new[1])
        if own is None or not (_is_marker(own) or "." in own[0]):
            return None
        made = s.make("replace_clause", "replace_fewer", confidence, None)
        for count in range(len(s.labels) - 1, 0, -1):
            kept, gone = s.labels[:count], s.labels[count:]
            if count == 1:
                number = normal_label(_mark(own)[1])
                last = re.search(r"\((\w+)\)$|([^ ]+)$", kept[0])
                same = last is not None and number in (last[1], last[2])
                pieces = {kept[0]: new} if same else {}
            else:
                pieces = self._split_by_label(new, kept)
            if pieces:
                return [replace(made, target=x, new=pieces[x]) for x in kept] + [
                    replace(made, op="delete_clause", target=x, new=None) for x in gone
                ]
        return [_unsure(replace(made, target=x), "unclear_change") for x in s.labels]

    def _definitions(
        self, new: Range, *, loose: bool = False
    ) -> Iterator[tuple[str | None, str, Range]]:
        """Split wording that holds one or more definitions."""
        starts: list[tuple[int, str | None, str]] = []
        for m in _DEFINED.finditer(self.text, new[0], new[1]):
            lead = self.text[max(new[0], m.start() - 60) : m.start()]
            gap = r"\n\s*$|[.;][\"”]?\s{2,}$" if m["label"] else r"\n\s*$|[.;][\"”]?\s+$"
            if m.start() == new[0] or re.search(gap, lead):
                label = normal_label(m["label"] or "")
                numbered = label if re.search(r"\w", label) else None
                starts.append((m.start(), numbered, _defined_term(m).strip(" ,.")))
        if loose and not starts:
            starts = [
                (m.start(), None, m["term"])
                for m in _QUOTED_WHOLE.finditer(self.text, new[0], new[1])
            ]
            head = _QUOTED_WHOLE.match("“" + self.text[new[0] : new[1]])
            if head and starts and starts[0][0] > new[0]:
                starts.insert(0, (new[0], None, head["term"]))
        if loose and not starts:
            for m in _PLAIN_DEFINED.finditer(self.text, new[0], new[1]):
                starts.append((m.start(), None, m["term"]))
            head = _PLAIN_DEFINED.match(self.text[new[0] : new[1]])
            if head and (not starts or starts[0][0] > new[0]):
                starts.insert(0, (new[0], None, head["term"]))
        if not starts or starts[0][0] > new[0]:
            return
        edges = [*(s for s, _, _ in starts[1:]), new[1]]
        for (start, number, term), end in zip(starts, edges, strict=True):
            span = self._trim((start, end))
            if span and self.text[span[1] - 1] in '"”':
                said = self.text[slice(*span)]
                if said.count('"') % 2 or said.count("”") > said.count("“"):
                    span = (span[0], span[1] - 1)
            if span:
                yield number, term, span

    # -- terms that stand alone --------------------------------------------

    def _standalone(self) -> None:
        """Report new terms that name no clause, because they still change the deal."""
        skip: tuple[_Mark, ...] | None = None
        taken = [i.range for i in self.out]
        for item in self.items:
            nested = (
                skip is not None and len(item.marks) > len(skip) and item.marks[: len(skip)] == skip
            )
            if item.start < self.operative or not item.sentences or nested:
                continue
            skip = None
            if item.changes:
                if not item.container:
                    skip = item.marks
                continue
            if _USUAL_HEADING.match(item.heading):
                skip = item.marks
                continue
            for start, end in item.sentences:
                said = self.text[start:end].strip()
                if _USUAL.search(said) and not _SUNSET.search(said):
                    skip = item.marks
                    break
                quoted = said[:1] in {'"', "“", "["} or (len(said) < 150 and _LEADS_IN.search(said))
                if len(said) > 40 and not quoted and _BINDS.search(said):
                    if not any(x < end and start < y for x, y in taken):
                        self.out.append(
                            Instruction(
                                op="other",
                                range=(start, _strip_end(self.text, start, end)),
                                confidence=0.4,
                                rule="standalone_term",
                            )
                        )
                        if not said.endswith(":"):
                            skip = item.marks
                    break

    def _not_read(self) -> None:
        """Report sentences that seem to change a clause in words that no rule here knows."""
        taken = sorted(x for i in self.out for x in (i.range, i.new) if x)
        known = {i.target.partition("(")[0] for i in self.out if i.target}
        for item in self.items:
            usual = _USUAL_HEADING.match(item.heading) and not _refs(
                item.heading, 0, len(item.heading)
            )
            if item.start < self.operative or usual:
                continue
            for start, end in item.sentences:
                said = self.m[start:end]
                verb = _MAY_CHANGE.search(said)
                if self.text[start : start + 1].islower() or said.isupper():
                    continue
                if verb is None or _NO_CHANGE.search(said) or _BEHIND.search(said[: verb.start()]):
                    continue
                named = [
                    t for t in _targets(self.m, _refs(self.m, start, end)) if t.kind != "amendment"
                ]
                named = [t for t in named if not _OF_AMENDMENT.match(self.m, t.end)]
                if not named or any(a < end and start < b for a, b in taken):
                    continue
                label = named[0].labels[0]
                if (
                    not re.search(r"\d|^[A-Z][a-z]+ [A-Z]", label)
                    or label.partition("(")[0] in known
                ):
                    continue
                known.add(label.partition("(")[0])
                finish = _strip_end(self.text, start, end)
                self.out.append(
                    Instruction(
                        op="other",
                        range=(start, finish),
                        target=label,
                        confidence=0.3,
                        rule="not_read",
                    )
                )

    def _title_only(self) -> None:
        """Report "Amendment to Section 2" with the instruction itself left out or redacted."""
        for m in _TITLE.finditer(self.text, self.start, min(self.end, self.start + 1500)):
            line = re.sub(r"[A-Z]{3,}", lambda w: w[0].capitalize(), m[0])
            targets = _targets(line, _refs(line, 0, len(line)))
            if targets:
                start = m.end() - len(m[0].lstrip())
                self.out.append(
                    Instruction(
                        op="other",
                        range=(start, m.end()),
                        target=targets[0].labels[0],
                        confidence=0.4,
                        rule="title_only",
                    )
                )
                return


_BINDS = re.compile(
    r"\b(?:shall|will|must|(?:waives|releases|consents\s+to|assigns)\s+(?:the|its|all|any|to)\b|grants?\s+(?:to\s+)?[A-Z]\w+|agrees?\s+to|may\s+not|(?:is|are)\s+entitled|undertakes?"
    r"|hereby\s+(?:grants?|appoints?|releases?|waives?|agrees?|assigns?|becomes?|consents?|acknowledges?|reserves?))\b",
    re.IGNORECASE,
)
_SUNSET = re.compile(
    r"\bshall\s+(?:automatically\s+)?(?:expire|terminate|lapse|revert)\b|\bno\s+further\s+force\b",
    re.IGNORECASE,
)
_USUAL_HEADING = re.compile(
    r"\s*(?:\w+\s+){0,2}(?:definitions?|interpretation|defined\s+terms|counterparts?"
    r"|governing\s+law|miscellaneous|entire\s+agreement|no\s+other|effect(?:iveness)?\b"
    r"|effective\s+date|ratification|continu|confirmation|headings?|captions?|conflict"
    r"|representations?|authority|costs|expenses|confidential|further\s+assurance|severab"
    r"|successors|notices?|jurisdiction|law\b|signature|recitals?|execution|full\s+force"
    r"|closing|release|acknowledge?ment|reaffirm|consent|no\s+waiver|guarant|fees\b|conditions?\b"
    r"|general|limited\s+effect|reference|survival|third\s+part|conditions?\s+precedent"
    r"|term\s+and\s+termination)",
    re.IGNORECASE,
)
_USUAL = re.compile(
    r"\b(?:capitali[sz]ed\s+terms|same\s+meanings?|counterparts|full\s+force"
    r"|governed\s+by\s+(?:and\s+construed|the\s+(?:\w+\s+)?laws?)|in\s+the\s+event\s+of\s+(?:a|any)\s+(?:conflict|inconsisten)"
    r"|(?:shall|will)\s+(?:prevail|control|take\s+precedence)|entire\s+agreement"
    r"|remains?\s+(?:unchanged|in\s+(?:full|effect|force))|ratified\s+and\s+confirmed"
    r"|continues?\s+(?:in\s+(?:full|effect|force)|without|unchanged)|duly\s+authori[sz]ed"
    r"|incorporated\s+herein|no\s+other\s+(?:changes|amendments|modifications)"
    r"|supersede\s+any\s+conflicting|same\s+instrument|for\s+convenience"
    r"|(?:amendment|addendum|letter)\s+(?:shall|will)\s+(?:be(?:come)?\s+effective"
    r"|enter\s+into\s+force|be\s+binding|be\s+deemed|remain\s+in\s+(?:effect|force)|constitute)"
    r"|future\s+amendments|represents?\s+and\s+warrants?\s+(?:to\s+the\s+other|that\s+it)"
    r"|(?:shall|must)\s+have\s+(?:been\s+)?(?:received|paid|delivered|executed|obtained|occurred|furnished)"
    r"|(?:executed|signed)\s+(?:\w+\s+)?counterpart|conditions?\s+(?:precedent|to\s+(?:the\s+)?effectiveness)"
    r"|(?:shall|will)\s+not\s+(?:be(?:come)?\s+)?effective\s+(?:unless|until)"
    r"|(?:releases?|forever\s+discharges?)\s+(?:and\s+(?:\w+\s+)?(?:releases?|discharges?)|the)\b"
    r"|(?:consents?\s+to|reaffirms?|ratif(?:y|ies))\s+(?:the\s+)?(?:foregoing|terms|all|its|each|and)"
    r"|no\s+(?:event\s+of\s+)?default\b[^.;]{0,60}\b(?:exists?|occurred|continuing)"
    r"|representations\s+and\s+warranties\b"
    r"|(?:execution|delivery)\b[^.;]{0,60}\bof\s+this\s+(?:\w+\s+)?(?:amendment|addendum|letter)"
    r"|(?:microfilm|optical|electronic)\s+(?:disk|image|cop)"
    r"|any\s+other\s+provision|may\s+be\s+terminated\s+at\s+any\s+time)",
    re.IGNORECASE,
)


# New wording that is itself an instruction: "is amended: to delete the definition of ..."
_MAY_CHANGE = re.compile(
    r"(?i)\b(?:adjust|chang|(?<!as\s)amend(?!ment)|modif|alter|vary|varied|replac|delet|remov|revis|increas|decreas|reduc"
    r"|extend|waive|suspend|supersed|correct|clarif|reinstat|conform|substitut|no\s+longer"
    r"|ceases?\s+to|(?:shall|will|does|do)\s+not\s+apply)\w*"
)
_NO_CHANGE = re.compile(
    r"(?i)\b(?:except\s+as|nothing|neither|none\s+of|no\s+(?:part|provision|way)|full\s+force|represent\w*\s+and\s+warrant|warrants?\s+that|counterparts?"
    r"|ratif\w+|confirms?|reaffirm\w*|(?:shall|will|does|do)\s+not\s+(?!apply\b)|deemed\s+to\s+be\s+a\s+waiver"
    r"|whereas|recitals?|in\s+accordance\s+with\s+section\s+\S+\s+of\s+the\s+\w+,?\s+this|have\s+received"
    r"|has\s+received|(?:costs|fees)\s+and\s+expenses|true\s+and\s+correct|representations?|acknowledges?\s+receipt"
    r"|jury|venue|jurisdiction|governed\s+by)\b|^\W*[\"“]"
)
# a verb behind these belongs to what the clause says and not to a change of it
_BEHIND = re.compile(r"(?i)\b(?:if|when|unless|may|to\s+the\s+extent|in\s+the\s+event)\b")
_STILL_AN_ORDER = re.compile(
    r"\W*(?:to|by)\s+(?:delet|add|insert|replac|remov|strik|substitut)", re.IGNORECASE
)
# "(c)" and later. A clause that is replaced as a whole may well begin with "(a)" or "(i)".
_OPENS_WITH = re.compile(r"[\s\"\u201c]*\(((?![aAiI1]\))[a-zA-Z]{1,4}|[2-9]\d?)\)\s")
_LAST_PART = re.compile(r"\(?([a-zA-Z0-9]+)\)?$")
_WITH_WORDS = re.compile(
    r"\b(?:with|by)\s+the\s+(?:words?|phrases?|text|language)\b", re.IGNORECASE
)
_PART_NAMED = re.compile(
    r"\bthe\s+(?:(?:first|second|third|last|final|following|existing|current)\s+)?"
    r"(?:words?|phrases?|sentences?|definitions?|references?\s+to|provisos?(?!\s+(?:to|of|in)\b)|tables?|numbers?|figures?)\b"
    r"|\b(?:language|text|words?)\s+(?:highlighted|shown|marked|underlined)\b",
    re.IGNORECASE,
)
_ALL_OF_CLAUSE = re.compile(
    r"\b(?:in\s+(?:its|their)\s+entiret(?:y|ies)|entirely|amended\s+and\s+restated)\b",
    re.IGNORECASE,
)


def _too_much(i: Instruction, *, in_part: bool) -> bool:
    """Tell whether it changes a whole where the text may name a part of it."""
    if i.op in {"replace_clause", "delete_clause"} and (i.target or "").startswith("("):
        return True  # "(b)" of an unknown clause
    return bool(in_part and i.term and not i.old and not i.anchor and i.op in _WHOLE_DEFINITION)


def _defined_term(m: re.Match[str]) -> str:
    return next(str(m[x]) for x in ("term", "term2", "term3", "term4") if m[x])


def _is_marker(m: re.Match[str]) -> bool:
    return not m["num"] or bool(m["dot"]) or "." in m["num"]


def _blank(m: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", m[0])


def _unsure(i: Instruction, rule: str) -> Instruction:
    """Keep what an instruction says, but leave it for a person to apply."""
    return replace(i, op="other", confidence=min(i.confidence, 0.5), rule=rule)


_WHOLE_DEFINITION = frozenset({"replace_definition", "replace_text", "delete_text"})
_COMMON_TITLE = frozenset(
    (
        "the",
        "original",
        "existing",
        "said",
        "principal",
        "main",
        "master",
        "agreement",
        "contract",
        "lease",
        "deed",
        "licence",
        "license",
        "amended",
        "restated",
        "and",
        "of",
        "for",
    )
)


def _closing_words(head: str, base_title: str) -> re.Pattern[str]:
    """Match the amendment's own last paragraphs, by the name it gives itself."""
    kinds = {"Deed", "Letter", "Variation", "Supplemental Agreement", "Supplemental Deed"}
    own = [k for k in kinds if re.search(rf"\bthis\s+{k}\b", head, re.I) and k not in base_title]
    parts = [
        r"The\s+(?:\w+\s+){0,2}(?:Agreement|Contract|Lease|Deed|Licen[cs]e)\s+(?:\w+\s+){0,4}?"
        r"(?:remains?|continues?)\s+(?:\w+\s+){0,3}?(?:in\s+(?:full\s+)?(?:force|effect)|unchanged)",
        r"The\s+[Pp]arties\s+(?:have|hereto\s+have)\s+(?:signed|executed|entered)",
    ]
    if own:
        names = "|".join(re.escape(k) for k in own)
        parts.append(rf"(?:[A-Z][\w ]{{2,40}}[.:]?\s+)?This\s+(?i:{names})\b")
    return re.compile("|".join(parts))


def _plain(text: str) -> str:
    return " ".join(text.split()).lower()


def _term(text: str, q: _Quoted) -> str:
    return " ".join(text[q.inner[0] : q.inner[1]].split()).strip(" ,.")


def _word_at(text: str, pos: int, stop: int) -> str:
    while pos < stop and (text[pos].isspace() or text[pos] in "\"”’')]("):
        pos += 1
    return text[pos : pos + 12]


def _strip_end(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _inline_range(text: str, m: re.Match[str], group: str = "new") -> Range | None:
    start, end = m.span(group)
    unless = re.search(
        r"\s+(?:unless|provided|subject\s+to|in\s+(?:its|their)\s+entirety)\b", text[start:end]
    )
    if unless:
        end = start + unless.start()
    while end > start and text[end - 1] in " .,;\n\t":
        end -= 1
    return (start, end) if start < end else None


# -------------------------------------------------- the opening and the close

_NAME_WORD = r"[A-Z][\w®™&'’/-]*"
_AGREEMENT_NAME = re.compile(
    rf"\b(?P<title>(?:(?:{_NAME_WORD},?\s+)(?:(?:and|of|for|the|to|&|on)\s+){{0,2}}){{0,12}}"
    r"(?:Agreement|AGREEMENT|Contract|CONTRACT|Lease|LEASE|Deed|DEED|Licen[cs]e))\b"
)
_LEAD_WORDS = re.compile(
    r"^(?:(?:The|This|That|A|An|Certain|Original|Existing|Such|To|And|WHEREAS|Whereas|No|Re|In|By"
    r"|Each|On|TO|THE|THIS|of|to|the|and|for|on|&),?\s+)+"
)
_NEAR_DATE = re.compile(
    r"\b(?:dated|date|effective|entered\s+into|made|executed|as\s+of|on)\b[^.;]{0,40}?$",
    re.IGNORECASE,
)
_EFFECTIVE = re.compile(
    r"\beffective(?:\s+for\s+all\s+purposes(?:\s+and\s+in\s+all\s+respects)?)?"
    r"(?:\s+date\s+(?:of\s+this\s+\w+\s+)?(?:is|shall\s+be|means))?"
    r"(?:\s+(?:as\s+of|as\s+from|from|on|date|the))*\s*[:,]?\s*(?=\S)",
    re.IGNORECASE,
)
_TAKES_EFFECT = re.compile(
    r"\b(?:(?:tak|hav)(?:e|es|ing)\s+effect|has\s+effect|(?:come|enter)s?\s+into\s+(?:force|effect)"
    r"|becomes?\s+effective|with\s+effect)\s+(?:(?:on|from|as\s+of|as\s+from|and\s+including|the)\s+)*(?=\S)",
    re.IGNORECASE,
)
_ITSELF = re.compile(
    r"\b(?:this\s+(?:\w+\s+){0,2}(?:amendment|addendum|deed|letter|variation|agreement)"
    r"|the\s+(?:\w+\s+)?(?:amendments?|variations?|changes))\b[^.;]*$",
    re.IGNORECASE,
)
_LATER = re.compile(
    r"(?:the\s+date\s+(?:that|which|falling)\s+)?(?:\w+\s+)?(?:\(\d+\)\s+)?(?:\w+\s+)?(?:days?|months?|weeks?)\s+"
    r"(?:after|following|from)\b|completion\b|closing\b|when\b|receipt\b",
    re.IGNORECASE,
)
_MADE = re.compile(
    r"\b(?:entered\s+into|made|dated|executed)\b"
    r"(?:\s*(?:and|entered|into|this|as|of|on|effective|the|in|at|by|:|,)(?=[\s,:]))*\s*(?=\S)",
    re.IGNORECASE,
)
_ON_SIGNING = re.compile(
    r"\b(?:date\s+(?:last\s+signed|of\s+(?:the\s+)?last\s+signature|executed\s+by"
    r"|of\s+its\s+signature)|last\s+(?:signature|date\s+signed)"
    r"|upon\s+(?:the\s+)?(?:execution|signature|signing)|(?:last|later|latest)\s+of\s+the\s+dates?"
    r"|effective\s+(?:date|when)\s+signed)\b",
    re.IGNORECASE,
)
_KEEPS_WHAT = re.compile(
    r"\b(?:full\s+force|unchanged|unmodified|unaltered|unamended|same\s+force"
    r"|(?:remains?|continues?|continuing)\s+(?:\w+\s+){0,3}(?:in\s+(?:force|effect)|binding)"
    r"|without\s{1,4}modification|ratified\s+and\s+confirmed|continue\s+to\s+(?:apply|bind)"
    r"|remains?\s+valid)\b",
    re.IGNORECASE,
)
_KEEPS_REST = re.compile(
    r"\b(?:other|remaining|except|save|subject\s+to|otherwise|as\s+(?:so\s+)?(?:modified|amended)"
    r"|not\s+inconsistent)\b",
    re.IGNORECASE,
)
_ALIAS = re.compile(r"\((?:[^()\"“”]{0,60})[\"“]([^\"“”\n]{2,60})[\"”'’]+\s*(?:\)|or)")
_ALIAS_LAST = re.compile(r"\bthe\s+[\"“]([^\"“”\n]{2,60})[\"”]\s*\)")
_COMPANY = re.compile(
    r"\b((?:[A-Z][\w&.'’-]*,?\s+){1,7}(?:Inc|INC|LLC|L\.L\.C|Ltd|LTD|Limited|LIMITED|Corp|CORP"
    r"|Corporation|CORPORATION|plc|PLC|LLP|L\.P|GmbH|S\.A|N\.V|B\.V|Company|COMPANY"
    r"|Incorporated)\b\.?)"
)
_NOT_PARTY = re.compile(
    r"\b(?:agreement|amendment|addendum|party|parties|effective|date|letter|contract|products?"
    r"|exhibit)",
    re.IGNORECASE,
)


def _opening_end(text: str, start: int, end: int) -> int:
    """Where the opening and the recitals end."""
    agree = _AGREE.search(text, start, min(end, start + 12000))
    first = agree or _FIRST_ITEM.search(text, start, min(end, start + 12000))
    return min(end, max(first.end() if first else 0, start + 1500))


def _base(text: str, start: int, end: int) -> tuple[str | None, str | None, Range | None]:
    """Find the agreement that is changed: the best named and dated mention in the opening."""
    stop = _opening_end(text, start, end)
    best: tuple[int, int, str, Range, str | None] | None = None
    fallback = None  # a date given beside a bare "the Agreement"
    agree = _AGREE.search(text, start, stop) or _FIRST_ITEM.search(text, start, stop)
    for m in _AGREEMENT_NAME.finditer(text, start, stop):
        title = re.sub(
            r"(?i)^.*\b(?:amendment|addendum)\b(?:\s+(?:no\.?|#)?\s*\d+)?",
            "",
            m["title"],
            flags=re.DOTALL,
        )
        title = re.sub(r"(?s)^.*\s(?:of|to)\s+the\s+", "", title.lstrip())
        title = _LEAD_WORDS.sub("", title)
        begin = m.end("title") - len(title)
        before = " ".join(text[max(start, begin - 90) : begin].split()) + " "
        rest = text[m.end() : min(end, m.end() + 420)]
        broken = re.search(r"\n\s*\n|(?<=[a-z\"”)0-9])[.;](?=\s+[A-Z][a-z])", rest)
        date, date_end = _date_beside(m.end(), rest[: broken.start()] if broken else rest)
        if date is None:
            lead = re.search(r"\b[Oo]n\s+([^.;]{6,30}?),?\s+(?:the\s+)?[Pp]arties\b[^.;]*$", before)
            found = _DATE.search(lead[1]) if lead else None
            date = _iso(found) if found else None
        this = bool(re.search(r"(?i)\bthis (?:(?!to |of |amendment |addendum )\w+ ){0,3}$", before))
        score = -6 if this else 0
        if re.search(r"(?i)\bthat certain $|\bamends? (?:the|that|an?) (?:certain )?$", before):
            score += 3
        if re.search(r"(?i)\b(?:their|an?|the) (?:\S+ )?$", before):
            score += 1
        if re.search(r"(?i)\b(?:amend(?:ment|ments|ed|s|)?|addendum)\b", before):
            score += 2
        if date:
            score += 3
        if re.match(r"[^\n]{0,380}?\(\s*(?:the\s+|this\s+)?[\"“](?:\w+\s+){0,3}Agreement", rest):
            score += 1
        if agree is not None and begin > agree.end() and best is not None and best[0] > 0:
            score -= 3  # an instruction may name another agreement
        if len(title.split()) == 1:
            score -= 3
            if date and not this and fallback is None:
                fallback = date
        if best is None or score > best[0]:
            best = (score, begin, title, (begin, date_end), date)
    if best is None or best[0] < 0:
        return None, None, None
    return " ".join(best[2].split()), best[4] or fallback, best[3]


def _date_beside(pos: int, rest: str) -> tuple[str | None, int]:
    """Find the date of an agreement, from the words after its name."""
    for d in _DATE.finditer(rest):
        lead = rest[: d.start()]
        if re.search(r"(?i)\bas\s+(?:previously\s+)?amended\s+on|\brenamed|\b(?:is|are)\b", lead):
            break
        if d.start() < 4 or _NEAR_DATE.search(lead[-60:]):
            return _iso(d), pos + d.end()
    return None, pos


_AMENDMENT_WORD = r"(?:amendment|addendum|variation|supplement(?:al\s+\w+)?|modification)"
_STATED = re.compile(  # "This Amendment shall be effective as of May 1, 2020"
    rf"\b(?:this|the)\s+(?:\w+\s+){{0,3}}{_AMENDMENT_WORD}\b[^.;:]{{0,60}}?"
    r"\b(?:is|(?:shall|will)\s+(?:be|become)|becomes?|(?:shall\s+)?takes?)\s+(?:effective|effect)"
    r"(?:\s+(?:as|of|on|from|and|the|date|for|all|purposes))*\s+(?=\S)",
    re.IGNORECASE,
)
_OPENS = re.compile(  # "THIS FIRST AMENDMENT (this "Amendment") is made and entered into as of ..."
    rf"\bthis\s+(?!sets\b)[^.;:]{{0,200}}?\b{_AMENDMENT_WORD}\b[^;:]{{0,330}}?"
    r"\b(?:made|entered\s+into|dated|executed|effective)\b"
    r"(?:[\s,]+(?:is|and|to|be|made|entered|into|dated|executed|effective|delivered|as|of|on|the|this)\b)*"
    r"[\s,]+(?P<date>\S)",
    re.IGNORECASE,
)
_AS_OF = re.compile(r"\bas\s+of\s+(?:(?:the|this)\s+)?(?=\S)", re.IGNORECASE)
_BLANK_DATE = re.compile(r"[\[_●•]|\$?\{")
_DATED_TITLE = re.compile(r"(?m)^[^\S\n]*(?:Dated|DATED):?\s+(?i:as\s+of\s+)?(?=\S)")


def _stated_date(text: str, start: int, end: int) -> str | None:
    """Read "This Amendment shall be effective as of ..." wherever it stands."""
    found = (_DATE.match(text, m.end()) for m in _STATED.finditer(text, start, end))
    return next((_iso(d) for d in found if d), None)


def _opening_date(text: str, start: int, end: int) -> Range | None:
    """Find the date, or the blank for it, in "This Amendment is made as of ..."."""
    near = min(end, start + _HEAD_SIZE)
    opens = _OPENS.search(text, start, near)
    if opens is None:
        return None
    at = opens.start("date")
    found = _DATE.match(text, at)
    if found is None and not _BLANK_DATE.match(text, at):
        # "is made by and between Alpha Inc. and Beta LLC, as of May 1, 2020"
        for m in _AS_OF.finditer(text, at, min(near, at + 500)):
            found = _DATE.match(text, m.end())
            if re.search(r"(?i)\bagreement\b|\bwhereas\b|\n\s*\n", text[at : m.start()]):
                return None
            if found is not None:
                return found.span()
        return None
    stop = found.end() if found else at + 1
    if _OF_THE_BASE.search(opens[0][:-1]) and not _NAMED_AFTER.match(text, stop):
        return None
    return at, stop


def _own_date(text: str, start: int, end: int) -> tuple[bool, str | None]:
    """Read the date in the amendment's first sentence about itself. False: there is none."""
    near = min(end, start + _HEAD_SIZE)
    opens = _opening_date(text, start, end)
    if opens is not None:
        also = _AND_EFFECTIVE.match(text, opens[1])
        effect = _DATE.match(text, also.end()) if also else None
        found = effect or _DATE.match(text, opens[0])
        return True, _iso(found) if found else None  # none for "as of [____], 2024"
    titled = _DATED_TITLE.search(text, start, min(near, start + 500))
    found = _DATE.match(text, titled.end()) if titled else None
    return found is not None, _iso(found) if found else None


# the date after "the Loan Agreement dated" is that of the contract, unless a name follows it
_OF_THE_BASE = re.compile(
    r"(?i)\b(?:agreement|contract|lease|plan|note|deed)\s*,?\s+(?:is\s+)?(?:made|entered|dated|executed|effective)"
    r"[^.;()]{0,40}$"
)
_NAMED_AFTER = re.compile(rf"(?i)\s*,?\s*\((?:the|this)\s+[\"“][^\"”]{{0,40}}{_AMENDMENT_WORD}\b")
_AND_EFFECTIVE = re.compile(
    r"(?i)[^.;]{0,60}?\b(?:and|but|to\s+be)\s+(?:is\s+|shall\s+be\s+)?effective(?:\s+(?:as|of|on|from))*\s+(?=\S)"
)
_HEAD_SIZE = 1500


def _effective(text: str, start: int, end: int, base: Range | None) -> str | None:
    stated = _stated_date(text, start, end)
    if stated:
        return stated
    stop = _opening_end(text, start, end)

    def dated(pattern: re.Pattern[str]) -> str | None:
        for m in pattern.finditer(text, start, stop):
            if base and base[0] <= m.start() < base[1]:
                continue
            sentence = max(text.rfind(". ", start, m.start()), text.rfind("\n\n", start, m.start()))
            before = text[max(start, sentence, m.start() - 400) : m.start()]
            if not re.search(r"(?i)\bthis\b|\bamendment\b|\baddendum\b|^\s*$", before):
                continue
            if re.search(
                r"(?i)\b(?:that\s+certain|an?|previously|having)\s+[^.]{0,150}"
                r"(?:Agreement|Contract|Lease)\b[^.]{0,120}$|^\W*whereas",
                before,
            ):
                continue
            d = _DATE.search(text, m.end(), min(end, m.end() + 60))
            if d is not None and d.start() <= m.end() + 12:
                return _iso(d)
        return None

    def witnessed() -> str | None:
        """Restated agreements often give their date only in the closing words."""
        m = re.search(r"(?i)\bin witness (?:whereof|hereof)\b[^.]{0,300}", text[stop:end])
        d = _DATE.search(m[0]) if m else None
        return _iso(d) if d else None

    for m in _TAKES_EFFECT.finditer(text, start, stop):
        before = text[max(start, m.start() - 300) : m.start()]
        if (base and base[0] <= m.start() < base[1]) or not _ITSELF.search(before):
            continue
        found = _DATE.match(text, m.end())
        if found is not None:
            return _iso(found)
        if _LATER.match(text, m.end()):
            return None
    if _ON_SIGNING.search(text, start, stop) is None:
        known, own = _own_date(text, start, end)
        if known:
            return own
    explicit = dated(_EFFECTIVE)
    if explicit:
        return explicit
    if _ON_SIGNING.search(text, start, stop) is None:
        made = dated(_MADE)
        if made:
            return made
        for d in _DATE.finditer(text, start, min(stop, start + 1500)):
            left = text[max(start, text.rfind("\n", start, d.start()) + 1) : d.start()]
            if not left.strip() and re.match(r"[ .]*(?:\n|$)", text[d.end() : d.end() + 9]):
                return _iso(d)  # the date line of a letter
        return witnessed()
    signed = _SIGNED.search(text, stop, end)
    if signed is None:
        return None
    block = re.sub(r"Source:[^\n]*", "", text[signed.start() : min(end, signed.start() + 2500)])
    return max((x for x in map(_iso, _DATE.finditer(block)) if x), default=None)


def _keeps(text: str, start: int, end: int) -> Range | None:
    """Find the sentence that keeps the rest of the agreement as it was."""
    agree = _AGREE.search(text, start, end)
    for m in _KEEPS_WHAT.finditer(text, agree.end() if agree else start, end):
        floor = max(start, m.start() - 500)
        begin = floor
        for stop in re.finditer(
            r"[.:;]\s+(?=[\"“(]?[A-Z])|\s{3,}(?=\()|\n\s*\n", text[floor : m.start()]
        ):
            begin = floor + stop.end()
        mark = _MARK.match(text, begin, m.start())
        if mark is not None:
            begin = mark.end()
        close = re.search(r"\.(?=\s|$)|\n\s*\n", text[m.start() : min(end, m.start() + 500)])
        finish = m.start() + close.end() if close else min(end, m.start() + 500)
        sentence = text[begin:finish]
        if re.search(r"(?i)\bprovisions?\s+of\s+(?:the\s+)?(?:clause|section|exhibit)", sentence):
            continue
        if _KEEPS_REST.search(sentence) and not re.match(
            r"(?i)\s*(?:whereas|in\s+the\s+event|this\s+(?:amendment|addendum)\b)", sentence
        ):
            while begin < finish and text[begin].isspace():
                begin += 1
            return begin, _strip_end(text, begin, finish)
    return None


def _party_names(text: str, start: int, end: int) -> tuple[str, ...]:
    stop = min(_opening_end(text, start, end), start + 5000)
    agree = _AGREE.search(text, start, stop) or _FIRST_ITEM.search(text, start, stop)
    names: dict[str, None] = {}
    for m in _COMPANY.finditer(text, start, stop):
        name = " ".join(m[1].split()).rstrip(",")
        names[re.sub(r"^(?:(?:TO|BY|AND|BETWEEN|AMONG|To|By|And|Between|Among)\s)+", "", name)] = (
            None
        )
    # after the opening, a term in brackets is a definition and not a party
    for m in _ALIAS.finditer(text, start, agree.start() if agree else stop):
        name = " ".join(m[1].split())
        if not _NOT_PARTY.search(name):
            names[name] = None
    return tuple(names)


# ------------------------------------------------------- is it an amendment

_NAMES_ITSELF = re.compile(
    r"\b[Tt](?:his|HIS)\s+(?:(?!(?:or|and|any|by|of|to|in|may|shall|section|clause)\b)[\w.-]+\s+){0,6}?"
    r"(?:Amendment|AMENDMENT|Addendum|ADDENDUM|Endorsement|Supplement|Rider|Variation|VARIATION"
    r"|(?:Deed|DEED|Agreement|AGREEMENT|Letter|LETTER)\s+(?:of|OF)\s+(?:Variation|VARIATION|Amendment|AMENDMENT)"
    r"|(?:Modification|Extension|Supplemental|Amending|SUPPLEMENTAL|MODIFICATION|EXTENSION)\s+"
    r"(?:Agreement|Deed|Letter|AGREEMENT|DEED|LETTER))\b(?!\s+(?:Agreement\b|[a-z]+ment\b))"
    r"|\bAddendum\s+(?:Number|No\.?|Effective)\b|\bThis\s+(?:amendment|addendum|endorsement)\b"
)
_MEANS_TO_AMEND = re.compile(
    r"(?<!\bif\s)(?<!\bshould\s)\b(?:the\s+(?:\w+\s+){0,2}|both\s+(?:\w+\s+){1,4}|\w+\s+and\s+\w+\s+|we\s+|hereby\s+|and\s+)"
    r"(?:(?:now|hereby|mutually|have|do|has)\s+){0,3}"
    r"(?:desires?|wish(?:es)?|want|intends?|agrees?|agreed|propose|need)\s+(?:\w+\s+){0,2}?to\s+"
    r"(?:\w+\s+){0,2}?(?:amend|modify|vary|supplement|extend|change|revise|add)\s+(?:(?:and|or)\s+\w+\s+)?"
    r"(?:(?:certain|some)\s+(?:of\s+the\s+)?(?:\w+\s+){1,3}(?:of|in)\s+)?(?:the|that|such|said|their|to\s+the|sections?|clauses?|articles?)\b"
    r"|\b(?:our|their)\s+(?:mutual\s+)?(?:agreement|understanding)\s+(?:with\s+respect\s+to|regarding|concerning|on|as\s+to)\s+"
    r"(?:(?:the|certain|some|following)\s+){0,2}(?:changes?|amendments?|modifications?|variations?)\s+(?:to|of)\b"
    r"|\b(?:our|their)\s+(?:mutual\s+)?agreement\s+to\s+(?:amend|vary|modify|change)\s+(?:the|that|our)\b"
    r"|\bagreement\s+(?:is|shall\s+be|be)\s+(?:hereby\s+)?(?:amended|varied|modified|changed)\s+as\s+(?:follows|set\s+out)\b"
    r"|\bpurpose\s+of\s+this\s+(?:document|agreement|letter|deed)\s+is\s+to\s+(?:amend|vary)"
    r"|\bthis\s+(?:deed|letter(?:\s+agreement)?)\s+(?:[^.;\n]|\.\S|\n(?!\s*\n)){0,240}?(?<!which\s)(?<!that\s)"
    r"\b(?:amends|varies|modifies|supplements)\s+(?:the|that|our)\b"
    r"|\bthis\s+agreement\s+(?:amends|varies|modifies|supplements)\s+(?:the|that)\b"
    r"|\bfollowing\s+(?:amendments?|changes?|modifications?|variations?)\s+(?:to|of|in|apply|are|is|shall)\b",
    re.IGNORECASE,
)
_CHANGES_DEFINITION = re.compile(
    r"(?im)^[^\S\n]*(?:[(\w]{1,4}[.)][ \t]+)?(?:the[ \t]+)?definition[ \t]+of[ \t]+"
    r"[\"“][^\"”\n]{1,100}[\"”][ \t]+(?:is|shall[ \t]+be)[ \t]+(?:hereby[ \t]+)?"
    r"(?:deleted|replaced|amended|restated)\b"
)
_PERFORMS = re.compile(
    rf"\b(?:{_NUMBERED}|{_NAMED})\s+(?:{_NUM_LABEL})[^.;:\n]{{0,120}}?\b(?:(?:is|are|shall\s+be|be)\s+"
    r"(?:(?:hereby|further|also)\s+)*(?:amended|modified|deleted|replaced|added|restated|varied|revised)"
    r"|hereby\s+(?:amended|deleted|replaced|added|varied))\b"
    r"|^[^\S\n]*(?:[(\w]{1,4}[.)]\s+)?(?:delete|replace|insert|amend|add)\s+(?:\w+\s+){0,3}"
    r"(?:sections?|clauses?|exhibit|schedule|paragraphs?)\b"
    r"|\b(?:parties|we|you)\s+(?:hereto\s+)?(?:hereby\s+|mutually\s+)?agree\s+to\s+(?:hereby\s+)?(?:amend|modify|replace|delete|add|insert"
    r"|substitute)\s+(?!this\b)"
    r"|\bthe\s+(?:\w+\s+){1,3}(?:section|definition|provision)s?\s+(?:of\s+(?:the|this)\s+\w+\s+)?(?:is|are)\s+"
    r"(?:hereby\s+)?amended\b"
    r"|\bAgreement\s+(?:is|shall\s+be)\s+(?:hereby\s+)?(?:further\s+)?(?:amended|modified|varied)\b[^.;\n]{0,40}\b(?:by|as|to)\b",
    re.IGNORECASE | re.MULTILINE,
)
_MAY_HAPPEN = re.compile(
    r"\b(?:if|unless|until|when|whenever|may|event|not|no|only|which|that|from\s+time)\b",
    re.IGNORECASE,
)
_RESTATED_TITLE = re.compile(
    r"(?im)^[^\S\n]*(?:\w+\s+){0,2}amended\s*(?:and|&)\s*restated\s[^\n]{3,200}"
)
_RESTATES = re.compile(
    r"\b(?:amends?|amended|amending)\s+and\s+(?:completely\s+|hereby\s+)?"
    r"(?:restates?|restated|restating)\s+(?:(?:in\s+(?:its|their)\s+entirety)|such|the|that|as\s+(?:follows|set)"
    r"|by\s+this|hereby|its|their)\b[^.;\n]{0,300}",
    re.IGNORECASE,
)
_OPENING = 5000
_TITLE_WORD = re.compile(r"\b(?:AMENDMENT|ADDENDUM|VARIATION|SUPPLEMENTAL|ENDORSEMENT\s+TO)\b")


def _weight(text: str, start: int, end: int) -> tuple[int, bool]:
    """Count the signs that this part is an amendment, and tell whether it does change something."""
    head = _as_lines(text[start : min(end, start + _OPENING)])
    weight = 0
    title = _TITLE.search(head, 0, 1500)
    if (title is not None and len(title[0].split()) > 1) or _TITLE_WORD.search(head, 0, 250):
        weight += 1
    if _NAMES_ITSELF.search(head):
        weight += 2
    if _MEANS_TO_AMEND.search(head):
        weight += 1
    if title is not None and _CHANGES_DEFINITION.search(text, start, end):
        return weight, True
    for m in _PERFORMS.finditer(text, start, end):
        lead = text[max(start, m.start() - 60) : m.start()]
        if not _MAY_HAPPEN.search(lead.rpartition(".")[2] + m[0]):
            return weight, True
    return weight, False


def _restated(text: str, start: int, end: int) -> Instruction | None:
    """Read "Amended and Restated Agreement": everything after it is the new agreement."""
    head = _as_lines(text[start : min(end, start + _OPENING)])
    title = _RESTATED_TITLE.search(head, 0, 1500)
    amends = _TITLE.search(head, 0, 1500)
    if title is None or amends is not None or _CHANGES_SOMETHING.search(title[0]):
        return None
    if _CHANGES_SOMETHING.search(head, 0, title.start()) or re.match(r"(?i)\s*as\s", title[0]):
        return None  # "SECOND AMENDMENT (2012-2) TO THE PLAN AS AMENDED AND RESTATED IN 2011"
    if _NAMES_ITSELF.search(head):
        return None
    a, b = (_RESTATES.search(head) or title).span()
    a = max(head.rfind(x, 0, a) + 1 for x in ".;\n")
    while a < b and head[a].isspace():
        a += 1
    return Instruction(
        op="restate_agreement",
        range=(start + a, start + _strip_end(head, a, b)),
        confidence=0.9,
        rule="restated_title",
    )


_CHANGES_SOMETHING = re.compile(r"\b(?:amendment|addendum|variation|supplement)\b", re.IGNORECASE)


_ATTACHMENT_LINE = re.compile(
    rf"(?m)^[^\S\n]*(?P<kind>(?i:exhibit|schedule|annex(?:ure)?|appendix|attachment))\s+(?P<label>{_NAME_LABEL})"
    r"(?P<rest>[^\n]{0,80})$"
)
_RUNS_ON = re.compile(r"\s*(?:[a-z,;)]|(?:is|are|to|of|and|or|by|in|as)\b)|[^\n]*[a-z][.;,]?\s+$")
_LEAST_ATTACHED = 60


def _attachments(text: str, start: int, end: int) -> dict[str, tuple[int, int, int]]:
    """Find what is attached, by label: where it starts, its wording starts, and it ends."""
    seen: list[tuple[str, int, int]] = []
    for m in _ATTACHMENT_LINE.finditer(text, start, end):
        if _RUNS_ON.match(m["rest"]) and not re.match(r"(?i)\s*to\b", m["rest"]):
            continue
        label = f"{_stem(m['kind'])} {normal_label(m['label'])}"
        if not seen or seen[-1][0].casefold() != label.casefold():
            seen.append((label, m.start(), m.end()))
    out: dict[str, tuple[int, int, int]] = {}
    twice: set[str] = set()
    for n, (label, begin, after) in enumerate(seen):
        stop = seen[n + 1][1] if n + 1 < len(seen) else end
        if len(text[after:stop].split()) * 6 < _LEAST_ATTACHED:
            continue  # a list of attachments, or a cover page
        if label.casefold() in out:
            twice.add(label.casefold())
        out[label.casefold()] = (begin, after, stop)
    return {k: v for k, v in out.items() if k not in twice}


def _with_attachments(
    text: str, end: int, found: tuple[Instruction, ...]
) -> tuple[Instruction, ...]:
    """Bring in new wording that is attached to the amendment in the same file."""
    waiting = [i for i in found if i.attached and i.new is None]
    if not waiting:
        return found
    held = _attachments(text, max(i.range[1] for i in waiting), end)
    out: list[Instruction] = []
    for n, i in enumerate(found):
        if not i.attached or i.new is not None or i.op == "other":
            out.append(i)
            continue
        if i.op == "insert_clause" and any(
            j.op == i.op and j.target == i.target and j.attached for j in found[n + 1 :]
        ):
            continue  # said in the heading first, and then in the sentence
        named = [x for x in labels_in(text[slice(*i.range)]) if _NAMED_LABEL.match(x)]
        if (
            len(named) > 1
            and i.target in named
            and any(j.range == i.range for j in found if j is not i)
        ):
            named = [i.target]  # "Schedules 1 and 2 ... as set forth on Schedules 1 and 2"
        place = held.get(named[-1].casefold()) if named else None
        if place is None:
            out.append(i)
            continue
        same = i.target is not None and named[-1].casefold() == i.target.casefold()
        begin, stop = place[0] if same else place[1], place[2]
        if i.op == "restate_agreement":
            stop = _end_of_copy(text, stop, end, text[i.range[1] : begin], named[-1])
        while begin < stop and text[begin].isspace():
            begin += 1
        out.append(replace(i, new=(begin, _strip_space(text, begin, stop))))
    return tuple(out)


_BY_MARKS = re.compile(
    r"\b(?:stricken|struck|strike(?:n|out|[- ]?through)|(?:double[- ]?)?under(?:lined|scored?)"
    r"|(?:red|black)lined?|marked)\b(?:[^.;:()]{0,40}?)\b(?:text|language|words?|copy|pages|version"
    r"|provisions|changes|typeface)\b|\bstrike[- ]?through\b|\b(?:lined|crossed)[- ]out\b",
    re.IGNORECASE,
)
_IS_CHANGED = re.compile(r"\b(?:amended|modified|restated|amend|modify)\b", re.IGNORECASE)
_COPY_NAMED = re.compile(
    rf"\b(?i:{_NAMED})\s+(?:{_NAME_LABEL})|\battached\s+(?:hereto|to\s+this)\b|\bset\s+forth\s+below\b"
)
_SIGNATURE = re.compile(r"(?m)^\W{0,5}(?:By|Name|Title)\s*:[^\n]*$")
_BEHIND_MARKS, _AHEAD_OF_MARKS = 1200, 1500
_FEWEST_MARKS = 3
_TAKEN = "\ue001"  # stands for one character of a copy that was already read
_NEARLY_ALL = 0.9


def _marked_copies(text: str, marks: Marks) -> list[Instruction]:
    """Find the copies that show the changes by striking words out and underlining others."""
    out: list[Instruction] = []
    at = 0
    while marks and (said := _BY_MARKS.search(text, at)):
        found = _marked_copy(text, marks, said, out[-1].new if out else None)
        at = said.end()
        if found is not None and found.new:
            out.append(found)
            at = found.new[1]
    return out


def _marked_copy(
    text: str, marks: Marks, said: re.Match[str], last: Range | None
) -> Instruction | None:
    """Read "amended to delete the stricken text ... as set forth in Exhibit A"."""
    floor = max(last[1] if last else 0, said.start() - _BEHIND_MARKS)
    changed = [m.start() for m in _IS_CHANGED.finditer(text, floor, said.start())]
    if not changed:
        return None
    begin = max(floor, text.rfind("\n\n", 0, changed[-1]) + 2)
    named = _COPY_NAMED.search(text, said.end(), said.end() + _AHEAD_OF_MARKS)
    named = named or _COPY_NAMED.search(text, changed[-1], said.start())
    if named is None:
        return None
    end = max(named.end(), said.end())
    paragraph = text.find("\n\n", end)
    body = paragraph if paragraph >= 0 else end
    total = marks.count(body, len(text))
    if total < _FEWEST_MARKS:
        return None

    def holds_the_marks(at: int) -> bool:
        return marks.count(at, len(text)) >= _NEARLY_ALL * total

    labels = {x.casefold() for x in labels_in(named[0]) if _NAMED_LABEL.match(x)}
    starts = [
        m.end()
        for m in _ATTACHMENT_LINE.finditer(text, body)
        if f"{_stem(m['kind'])} {normal_label(m['label'])}".casefold() in labels
    ]
    starts = [at for at in starts if holds_the_marks(at)] or [
        m.end() for m in _SIGNATURE.finditer(text, body) if holds_the_marks(m.end())
    ]
    start = starts[-1] if starts else body
    while start < len(text) and text[start].isspace():
        start += 1
    others = {x.casefold() for x in labels_in(text[begin:start]) if _NAMED_LABEL.match(x)} - labels
    stop = next(
        (
            m.start()
            for m in _ATTACHMENT_LINE.finditer(text, marks.last + 1)
            if f"{_stem(m['kind'])} {normal_label(m['label'])}".casefold() in others
        ),
        len(text),
    )
    return Instruction(
        op="restate_agreement",
        range=(begin, _strip_end(text, begin, end)),
        new=(start, _strip_space(text, start, stop)),
        attached=True,
        confidence=0.8,
        rule="marked_copy",
    )


def _with_marked_copies(
    copies: Sequence[Instruction], within: Range, marks: Marks, found: tuple[Instruction, ...]
) -> tuple[Instruction, ...]:
    here = [i for i in copies if within[0] <= i.range[0] < within[1]]
    out = [
        replace(i, rule="marked_copy")
        if i.op == "restate_agreement"
        and i.attached
        and i.new
        and marks.count(*i.new) >= _FEWEST_MARKS
        else i
        for i in found
        if not any(i.range[0] < c.range[1] and c.range[0] < i.range[1] for c in here)
    ]
    return tuple(sorted([*out, *here], key=lambda i: i.range))


def _end_of_copy(text: str, stop: int, end: int, body: str, own: str) -> int:
    """Find where an attached contract ends: its own schedules are a part of it.

    Only an attachment that the amendment itself names can follow it.
    """
    others = {x.casefold() for x in labels_in(body) if _NAMED_LABEL.match(x)} - {own.casefold()}
    later = [
        m.start()
        for m in _ATTACHMENT_LINE.finditer(text, stop, end)
        if f"{_stem(m['kind'])} {normal_label(m['label'])}".casefold() in others
    ]
    return later[-1] if later else end


def _strip_space(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _instructions(
    text: str,
    start: int,
    end: int,
    base_title: str | None = None,
    base: Range | None = None,
) -> tuple[Instruction, ...]:
    restated = _restated(text, start, end)
    if restated is not None:
        return (restated,)
    signs, performs = _weight(text, start, end)
    if signs < 2 and not performs:
        return ()
    named = _ALIAS_LAST.search(text, base[1], min(end, base[1] + 400)) if base else None
    reader = _Reader(
        text,
        start,
        end,
        own_terms=signs > 1,
        strict=not signs,
        base_title=base_title,
        base_alias=_plain(named[1]) if named else None,
    )
    return tuple(reader.read())


# -------------------------------------------------------------- entry points


def read_amendments(text: str, marks: Marks | None = None) -> tuple[Amendment, ...]:
    """Every amendment in the text, in order, each with its own dates and instructions.

    ``marks`` tells which words were struck out or underlined: see ``without_struck``.
    """
    marks = marks or Marks()
    copies = _marked_copies(text, marks)
    for i in copies:  # a copy of the contract has nothing to say about the amendment
        if i.new:
            text = text[: i.new[0]] + _TAKEN * (i.new[1] - i.new[0]) + text[i.new[1] :]
    parts = _parts(text)
    first = min((i.range[0] for i in copies), default=len(text))
    if first < parts[0][0]:
        parts.insert(0, (0, parts[0][0]))
    out: list[Amendment] = []
    for start, end in parts:
        own = _opening_date(text, start, end)
        said = text[: own[0]] + " " * (own[1] - own[0]) + text[own[1] :] if own else text
        title, date, span = _base(said, start, end)
        out.append(
            Amendment(
                base_title=title,
                base_date=date,
                base_range=span,
                effective_date=_effective(text, start, end, span),
                keeps_rest=_keeps(text, start, end),
                instructions=_with_marked_copies(
                    copies,
                    (start, end),
                    marks,
                    _with_attachments(text, end, _instructions(text, start, end, title, span)),
                ),
                parties=_party_names(text, start, end),
                range=(start, end),
                marks=marks,
            )
        )
    if marks.count(0, len(text)) >= _FEWEST_MARKS and not any(a.instructions for a in out):
        only = Instruction(  # the copy was filed without the amendment that it belongs to
            op="restate_agreement",
            range=(0, _strip_space(text, 0, min(len(text), 200))),
            new=(0, len(text)),
            attached=True,
            confidence=0.5,
            rule="marked_copy",
        )
        out[0] = replace(out[0], instructions=(only,))
    return tuple(out)


def read_amendment(text: str) -> Amendment:
    """Read the amendment in a text.

    When a file holds several, this gives the opening of the first and the
    instructions of all. Use ``read_amendments`` to keep them apart.
    """
    found = read_amendments(text)
    if len(found) == 1:
        return found[0]
    return replace(
        found[0],
        instructions=tuple(i for part in found for i in part.instructions),
        range=(found[0].range[0], found[-1].range[1]),
    )


def labels_in(text: str) -> tuple[str, ...]:
    """Clause labels cited in a text, such as "Sections 3.1 and 3.2"."""
    return tuple(x for t in _targets(text, _refs(text, 0, len(text))) for x in t.labels)


def dates_in(text: str) -> frozenset[str]:
    """Every calendar date in a text, as ISO 8601."""
    return frozenset(x for x in map(_iso, _DATE.finditer(text)) if x)
