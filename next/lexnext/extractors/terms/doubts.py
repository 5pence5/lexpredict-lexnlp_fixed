# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001, SIM905  # long word lists, and contracts use curly quotes
"""Plain explanations for what looks like a drafting fault.

A term may be defined in a way that no rule reads, a clause may be there under a heading
that was not read as one, and a number may belong to a law or to another paper. Each
answer here is looked up in lists that are made in one pass over the text.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from functools import cached_property

from .labels import number
from .mentions import split_label
from .model import Definition, Range
from .uses import Token, singular

type _Key = tuple[str, ...]

_MARKS = "\"“”„«»'‘’"
_WORD = r"[\w’'&/-]+"
_QUOTED = re.compile(
    rf"[{_MARKS}](?P<term>[A-Z][^{_MARKS}\n]{{1,60}})[{_MARKS}]\s{{0,3}}"
    r"(?:\)|[:=–—-]|\t|,?\s?(?:(?:shall|will)\s+)?(?:have|means?|refers?|includes?|is|are|has)\b)"
)
_OPENS = re.compile(
    r"^[ \t]*(?:\(?\w{1,4}[.)][ \t]+|\d[\d.]*[ \t]+|[•*·-][ \t]*)?"
    rf"(?P<term>[A-Z]{_WORD}(?:[ ]{_WORD}){{0,5}}?)"
    r"(?:[ ]?\t|[ ]?:|[ ][–—=][ ]|[ ](?:(?:shall|will)[ ])?(?:means?|refers?[ ]to|is[ ]defined)\b)",
    re.MULTILINE,
)
_BRACKETED = re.compile(
    rf"(?<=[\w.’'”\"])\s\((?:(?:the|each|an?|collectively|together)[ ,]+)*(?P<term>[A-Z]{_WORD}(?:[ ]{_WORD}){{0,4}})\)"
)
_CALLED = re.compile(
    r"\b(?:called|known\s+as|referred\s+to\s+(?:herein\s+)?as|hereinafter|hereafter|designated|termed)"
    rf"\s+(?:as\s+)?(?:(?:the|an?)\s+)?[{_MARKS}]?(?P<term>[A-Z]{_WORD}(?:[ ][A-Z]{_WORD}){{0,4}})"
)

# The heads of clauses and attachments, however they are printed
_KEYWORD = (
    r"(?:sections?|sec\.|articles?|clauses?|paragraphs?|para\.?|parts?|chapter|item|§{1,2}"
    r"|schedule|exhibit|annex(?:ure)?|appendix|attachment|addendum)"
)
_LABEL = (
    r"(?:\d{1,4}(?:[.-]\d{1,4}){0,4}(?:\.?[A-Za-z](?![A-Za-z]))?(?:\([A-Za-z\d]{1,5}\)){0,3}"
    r"|[IVXLC]{1,7}(?![A-Za-z])|[A-Z](?![A-Za-z]))"
)
_HEAD = re.compile(
    rf"(?:^|(?<=\s\s)(?=\S))[ \t#*_|]{{0,20}}+(?:(?P<word>{_KEYWORD})[ \t]*(?:no\.?[ \t]*|#[ \t]*)?)?"
    rf"[{_MARKS}]?(?P<label>{_LABEL})[{_MARKS}]?(?P<after>[^\n]{{0,60}})",
    re.IGNORECASE | re.MULTILINE,
)
_TITLED = re.compile(r"\s*$|\s*[.:)|*_–—-]|[ \t]+[\"“(\[]?[A-Z]|\t|\s{2,}")
_GOES_ON = re.compile(
    r"\s*(?:[,;]|\([a-z\d]+\)|(?:of|and|or|to|in|is|are|shall|will|may|above|below|hereof|hereto|attached|apply|applies)\b)"
)
_LEADS_IN = re.compile(
    r"(?:\b(?:in|on|as|to|by|see|per|under|with|of|and|or|the|this|at|from|than|both|through)|[,(])\s*$",
    re.IGNORECASE,
)
_ITEM = re.compile(
    r"(?:^|(?<=[\s;:,.]))(?P<open>\()?(?P<mark>[A-Za-z]{1,4}|\d{1,2})(?P<close>[).])(?=[\s(\"“*]|$)",
    re.MULTILINE,
)
_CITES = re.compile(
    rf"(?:\b{_KEYWORD}|\bsub-?\w+|\b(?:and|or|to|through|in)|[),])\s*$", re.IGNORECASE
)

# Another paper that has parts of its own
_PAPER = (
    r"(?:Acts?|Codes?|Laws?|Regulations?|Rules?|Orders?|Statutes?|Directives?|Conditions|Guidelines?|Guidance|"
    r"Standards?|Polic(?:y|ies)|Manual|Handbook|Circular|Treaty|Convention|Protocol|Charter|Constitution|"
    r"By-?[Ll]aws|Agreement|Contract|Lease|Deed|Indenture|Plan|Decision|Memorandum|Terms|Procedures?|"
    r"Provisions|Specifications?|Bulletin|Notice|C\.?F\.?R\.?|U\.?S\.?C\.?)\b"
)
_OF_ANOTHER = re.compile(
    r"\s*[\"”]?(?:\s?\([\w]{1,5}\)|\s[A-Z]\b)*,?\s*(?:(?:and|or|through|to|,)\s+[\d.()A-Za-z-]{1,9}\s*){0,4}"
    r"(?:of|in|to|under)\s+(?P<name>(?:the\s+|that\s+|such\s+|its\s+|their\s+)?"
    rf"(?:[A-Z«][\w’'».&-]*\s+(?:(?:of|and|for|on|the)\s+){{0,2}}){{1,7}}?(?:\d{{4}}\s+)?{_PAPER})"
)
_BARE_LAW = re.compile(
    r"\s*,?\s*(?:of|in|to|under)\s+(?:this\s+chapter|title\s+\d+|\d+\s+C\.?F\.?R|(?:the|that|such|said)\s+(?:Act|Code|Regulations?|Rules?|statute|law|General\s+Conditions|Standards?|Guidelines?|Policy|Manual)\b)",
    re.IGNORECASE,
)
_LAW_BEFORE = re.compile(
    r"(?:§\s?§?|\bC\.?\s?F\.?\s?R\b|\bU\.?\s?S\.?\s?C\b|\b[A-Z]\.?R\.?S\b\.?|\bStat\b|\bAnn\.|\bF\.?A\.?R\b"
    r"|\b(?:Act|Code|Regulations?|Rules?|Directive|Convention|Treaty|Guidelines?|Standards?|Statutes?|Conditions|Manual|Policy|Circular)\b(?!\s+(?:shall|will|must|may)\b))"
    r"[^.;\n(]{0,45}$"
)
# "Section 3.08 is deleted" changes another paper
_CHANGED = re.compile(
    r"\s*(?:\([\w]{1,5}\))*\s*(?:of\s+[^.;]{0,60}?)?\s*(?:is|are|shall\s+be)\s+(?:hereby\s+)?"
    r"(?:deleted|amended|changed|replaced|modified|renumbered|restated|added|revised|removed)\b",
    re.IGNORECASE,
)

_LONGER_BEFORE = re.compile(
    r"(?:\b[A-Z][\w’'-]+\s+(?:of|for)|\b(?:of|for)\s+[A-Z][\w’'-]+\s+(?:and|&))\s+(?:the\s+)?$"
)
_LONGER_AFTER = re.compile(
    r"(?:\s+(?:and|&|on|for|de|of)|\s*[-–])\s+(?:[A-Z][\w’'-]*\s+){1,4}?"
    r"(?:Administration|Commission|Agency|Act|Service|Services|Board|Office|Council|Committee|Project|"
    r"Authority|Department|Review|Bureau|Enforcement|Program(?:me)?|File|Association|Union|Center|Centre)\b"
    r"|\s+on\s+[A-Z][\w’'-]+|,?\s+(?:Inc|LLC|Ltd|Corp|LLP)\b"
)
# "the Working Party on Rural Lakes"
_ON_WHAT = re.compile(r"[ ]on[ ](?!\w+day\b)[A-Z][a-z]+(?:[ ][A-Z][a-z]+)+")
_BODIES = frozenset(
    "council ministry department division association society union club church hospital school centre center "
    "foundation embassy bureau administration tribe nation university college museum library parliament assembly "
    "secretariat ministry congress federation confederation league institute academy corps police "
    "officer deputy comptroller director secretary commissioner registrar ombudsman".split()
)
_ROLE = re.compile(r"(?:er|or|ee|ent|ant|ary|ist|ian)$")
_NOUNS = frozenset(
    "levy charge royalty contribution toll penalty premium commission bonus "
    "service product good work fee price term date period area site property share note loan security collateral "
    "event default project goods premises equipment software material data information territory claim loss cost "
    "expense amount payment benefit interest right obligation order invoice deliverable milestone budget person "
    "affiliate business account fund grant program programme facility plant system unit asset closing completion "
    "delivery option award policy schedule notice rent deposit warranty law tax vessel vehicle land building document".split()
)

_OPENING = re.compile(
    r"^[^\n]{0,60}?\bTh(?:is|e)\s+(?:[\w’'&-]+\s+){0,6}?(?:agreement|contract|deed|lease|memorandum|licen[cs]e)\b"
    r"[^.;]{0,80}?\b(?:made|entered\s+into|dated|concluded)\b",
    re.IGNORECASE | re.MULTILINE,
)
_TITLE_LINE = re.compile(
    r"^[ \t]*(?P<title>(?:[A-Z][A-Z&’'-]*[ ]){1,6}(?:AGREEMENT|CONTRACT|LEASE|DEED|MEMORANDUM))[ \t]*$",
    re.MULTILINE,
)


def _key(words: str) -> _Key:
    return tuple(singular(w).lower() for w in re.findall(r"[^\W_][\w’'&-]*", words))


def _plain(label: str) -> str:
    """Write a label one way: "II.A", "2.A" and "2(a)" are the same."""
    head, marks = split_label(label.strip())
    digits = number(head) if head else None
    front = ".".join(map(str, digits)) if digits else (head or "").upper()
    if head and not digits and (cut := re.fullmatch(r"(.+?)\.?([A-Za-z])", head)):
        first = number(cut[1])
        if first:
            return ".".join([*map(str, first), cut[2].lower()])
    return ".".join([front, *(m.lower() for m in marks)] if front else [m.lower() for m in marks])


class Doubts:
    """Answers for one text. The lists are made when first asked for."""

    def __init__(self, text: str, words: Sequence[Token]) -> None:
        self.text = text
        self.words = words

    @cached_property
    def _named(self) -> frozenset[_Key]:
        found = (_QUOTED, _OPENS, _BRACKETED, _CALLED)
        return frozenset(_key(m["term"]) for form in found for m in form.finditer(self.text))

    def is_named(self, phrase: Sequence[str]) -> bool:
        """Tell whether the text gives the term a meaning in some form, or uses it as a label."""
        return _key(" ".join(phrase)) in self._named

    def sounds_defined(self, phrase: Sequence[str]) -> bool:
        """Tell whether the words sound like a term of a contract, as "Termination Notice" does."""
        return len(phrase) > 1 and singular(phrase[-1]).lower() in _NOUNS

    def is_a_name(self, phrase: Sequence[str], places: Sequence[Range]) -> bool:
        """Tell whether the words are a body, an officer or a place, or part of a longer name."""
        low = [singular(w).lower() for w in phrase]
        if len(low) > 1 and low[-1] in _BODIES:
            return True
        if len(low) > 1 and any(_ON_WHAT.match(self.text, b) for _, b in places):
            return True
        inside = sum(
            _LONGER_BEFORE.search(self.text, max(0, a - 60), a) is not None
            or _LONGER_AFTER.match(self.text, b) is not None
            for a, b in places
        )
        if 2 * inside >= len(places):
            return True
        return (
            len(low) == 1
            and low[0] not in _NOUNS
            and _ROLE.search(low[0]) is None
            and low[0] not in self._common
        )

    @cached_property
    def _common(self) -> frozenset[str]:
        """The words that the text also writes without a capital."""
        return frozenset(singular(t.word) for t in self.words if t.word[:1].islower())

    @cached_property
    def _stems(self) -> tuple[list[str], dict[str, list[int]]]:
        stems = [re.sub(r"\W", "", singular(t.word).lower()) for t in self.words]
        places: dict[str, list[int]] = defaultdict(list)
        for i, stem in enumerate(stems):
            places[stem].append(i)
        return stems, places

    def is_used(self, d: Definition) -> bool:
        """Tell whether the term comes back in other capitals or in another number."""
        stems, places = self._stems
        wanted = [re.sub(r"\W", "", part) for part in _key(d.term)]
        if not wanted:
            return False
        skip = d.body if d.kind != "inline" else (d.start, d.end)
        low, high = min(skip[0], d.start), max(skip[1], d.end)
        return any(
            stems[i : i + len(wanted)] == wanted and not low <= self.words[i].start < high
            for i in places.get(wanted[0], ())
        )

    @cached_property
    def _heads(self) -> frozenset[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        for m in _HEAD.finditer(self.text):
            after = m["after"]
            if _GOES_ON.match(after) or not _TITLED.match(after):
                continue
            before = self.text[max(0, m.start() - 20) : m.start()]
            if _LEADS_IN.search(before) or (m["word"] is None and _CITES.search(before)):
                continue  # the line only goes on from "as shown in"
            word = (m["word"] or "").lower().rstrip("s.")
            out.add(("annex" if word == "annexure" else word, _plain(m["label"])))
        return frozenset(out)

    def is_headed(self, keyword: str, label: str, *, attached: bool = False) -> bool:
        """Tell whether some line opens with this number, as the head of the clause would."""
        plain = _plain(re.sub(rf"^{_KEYWORD}\s+", "", label, flags=re.IGNORECASE))
        if attached:
            return (keyword, plain) in self._heads
        return bool(plain) and any(
            (word, plain) in self._heads
            for word in ("", keyword, "section", "article", "clause", "paragraph", "part", "§")
        )

    @cached_property
    def _items(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = defaultdict(list)
        for m in _ITEM.finditer(self.text):
            if m["close"] == "." and m["open"]:
                continue
            if m["open"] and _CITES.search(self.text, max(0, m.start() - 16), m.start()):
                continue
            if m["mark"].isalpha() and m["close"] == "." and len(m["mark"]) > 1:
                continue
            out[m["mark"].lower()].append(m.start())
        return out

    def has_item(self, mark: str, start: int = 0, end: int | None = None) -> bool:
        """Tell whether an item with this mark stands between two places."""
        at = self._items.get(mark.lower(), [])
        first = bisect_left(at, start)
        return first < len(at) and (end is None or at[first] < end)

    def of_another(self, start: int, end: int) -> bool:
        """Tell whether the cited part belongs to a law or to another named paper."""
        text = self.text
        if _BARE_LAW.match(text, end) or _CHANGED.match(text, end):
            return True
        if _LAW_BEFORE.search(text[max(0, start - 90) : start]):
            return True
        named = _OF_ANOTHER.match(text, end, min(len(text), end + 220))
        if named is None:
            return False
        name = " ".join(
            re.sub(r"^(?:the|that|such|its|their)\s+", "", named["name"]).lower().split()
        )
        return " " in name and name not in " ".join(text[:600].lower().split())

    @cached_property
    def _openings(self) -> list[int]:
        titles: dict[str, int] = {}
        for m in _TITLE_LINE.finditer(self.text):
            titles.setdefault(m["title"], m.start())  # and not the same head on every page
        return sorted({*(m.start() for m in _OPENING.finditer(self.text)), *titles.values()})

    def in_other_papers(self, a: int, b: int) -> bool:
        """Tell whether a second agreement opens between two places in one file."""
        low, high = min(a, b), max(a, b)
        at = bisect_right(self._openings, high) - 1
        return at > 0 and self._openings[at] > low


def is_head_line(text: str, at: Range) -> bool:
    """Tell whether the cited number opens its line and a title follows, as in a contents list."""
    line = text.rfind("\n", 0, at[0]) + 1
    before = text[line : at[0]]
    return (
        re.fullmatch(rf"[ \t#*_|]*(?:{_KEYWORD})?[ \t]*", before, re.IGNORECASE) is not None
        and re.match(r"\s?(?:[.:]|[ \t]*[–—-])[ \t]*[\"“]?[A-Z]", text[at[1] : at[1] + 12])
        is not None
    )
