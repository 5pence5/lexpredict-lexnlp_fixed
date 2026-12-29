# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Finding the words that cite a provision, before working out what they point at."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import zip_longest

from lexnext.scanning import Scanner

from .labels import NUMBER_WORDS, ORDINALS, readings

_KEYWORDS = {
    "section": r"(?:sub[-‐‑]?)?sections?|secs?\.|§{1,2}",
    "article": r"articles?|arts?\.",
    "clause": r"(?:sub[-‐‑]?)?clauses?|conditions?",
    "paragraph": r"(?:sub[-‐‑]?)?paragraphs?|paras?\.?|points?|provisos?",
    "part": r"parts?",
    "item": r"items?",
    "recital": r"recitals?",
    "rule": r"rules?|regulations?",
    "schedule": r"schedules?",
    "exhibit": r"exhibits?",
    "annex": r"annex(?:es|ures?)?",
    "appendix": r"appendix|appendices|appendixes",
    "attachment": r"attachments?",
    "addendum": r"addend(?:um|a)",
}
ATTACHMENTS = frozenset({"schedule", "exhibit", "annex", "appendix", "attachment", "addendum"})
_KEYWORD = re.compile(
    r"(?<![\w-])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _KEYWORDS.items()) + r")(?![A-Za-z])",
    re.IGNORECASE,
)

# Spaces, at most one line break, and the marks for reading direction that Word leaves behind.
_S = r"[ \t\xa0\u200b-\u200f\ufeff]"
_GAP = rf"{_S}*+(?:\r?\n{_S}*+)?+"
_ANY_GAP = re.compile(_GAP)
_WIDE = r"[ \t\xa0]*+(?:\r?\n[ \t\xa0]*+){0,3}+"  # with an empty line, as at the end of a page
_WRAPPED_ATTACHMENT = re.compile(r"\s{2,16}(?=\d{1,3}(?:\.\d{1,3})*[,;])")
_MARK = (  # also "(1.)" and "( b )", as older agreements print them
    r"(?:[ \xa0]{0,2}\([ \xa0]?(?:[a-z]{1,2}|[ivxl]{3,5}|\d{1,2}|[A-Z]{1,2}|[IVXL]{3,5})"
    r"\.?[ \xa0]?\))"
)
_DECIMAL = (
    r"\d{1,4}(?:\.\d{1,4})*"
    r"(?:[A-Z](?![A-Za-z])(?:\.\d{1,3})*|(?!(?:is|in|of|to|or|as|by|if"
    r"|at)\b)[a-z]{1,2}(?:[-\xad\u2011]\d{1,3})?(?![\w]))?"
    rf"{_MARK}*"
)
_WORD = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
NOT_IDS = frozenset({"OF", "TO", "BY", "IN", "OR", "AS", "IS", "AT", "ON", "AN", "NO", "IF"})
_CLAUSE_LABEL = re.compile(
    # "7.f", "4.1.a" and "II.B.1.b", with full stops where others write brackets
    r"(?P<dotted>(?:\d{1,2}(?:\.\d{1,2})*\.(?:[a-z]|[A-Z](?=\W))|[A-Z]\.\d{1,2}|[IVX]{1,5}\.[A-Z])"
    r"(?:\.(?:\d{1,2}|[a-z]|[ivx]{2,4}|[A-Z]))*)(?![\w(]|\.\w)"
    # "4(1)a" and "4(1) a", where the last letter has no brackets
    rf"|(?P<trailing>\d{{1,3}}(?:\.\d{{1,3}})*{_MARK}+(?:[a-z](?!\w)"
    r"|[ \xa0][a-z](?=[,;.]|[ \xa0]?\(|\s+(?:and|or|of)\b)))"
    rf"|(?P<marks>{_MARK}+)"
    r"|(?P<statute>\d{1,3}-\d{3,5}(?:\.\d+)?)(?!\w)"  # Section 5-1401 of a code
    rf"|(?P<decimal>{_DECIMAL})(?:(?![\w%$£€])|(?<=\.\d)(?=[a-z]{{2,}}\b)"
    r"|(?<=\.\d\d)(?=[a-z]{2,}\b))"  # "Section 3.3shall mean"
    rf"|(?P<roman>[IVXL]{{1,7}}(?:\.\d{{1,3}})*{_MARK}*)(?![\w-])"
    rf"|(?P<word>(?:{_WORD}))\b"
    r"|(?P<nth>\d{1,2}(?:st|nd|d|rd|th))(?!\w)"  # "Article 3d"
    rf"|(?P<coded>[A-Z]{{1,2}}\d{{1,2}}(?:\.\d{{1,3}})+{_MARK}*)(?![\w-]|\.\d)"  # "clause S2.16"
    rf"|(?P<letter>[A-Z](?:\.\d{{1,3}})*{_MARK}*)(?![\w'’&-])"
)
_SCORE = re.compile(r"(?:\b(?:basis|percentage|decimal)|\d)[ \t\xa0]+$", re.IGNORECASE)
# "pursuant to Clause", a page break, "13.2 the date"
_OVER_BREAK = re.compile(
    r"\s{2,8}(?P<label>\d{1,2}(?:\.\d{1,2})*"
    r"|[IVX]{1,5}(?:\.[A-Z](?:\.\d{1,2})?))(?![\w]|\.\w|\)?[ \t]+(?!PROVIDED\b)[A-Z])"
)
_INTO_BREAK = re.compile(
    r"\b(?:to|under|with|in|at|per|of|by|and|or)[ \t\xa0]+(?:sub-?)?"
    r"(?:clauses?|sections?|paragraphs?)$",
    re.IGNORECASE,
)
_ORDINAL = Scanner(
    rf"\b(?P<id>{'|'.join(w.capitalize() for w in ORDINALS)})[ \t\xa0]+"
    r"(?P<word>Schedule|Appendix|Annex(?:ure)?)(?![\w’'-])"
)
# "the rights set out in the Schedule", when a title says THE SCHEDULE and nothing else
_ONLY_TITLE = re.compile(
    r"^[ \t]*(?:(?:THE[ \t]+)?(?:SCHEDULE|APPENDIX|ANNEX(?:URE)?)[ \t]*(?:$|:)"
    r"|THE[ \t]+SCHEDULE\b)",
    re.MULTILINE,
)
_NEIGHBOUR = re.compile(
    rf"\bthe{_GAP}(?:(?:last|immediately|next){_GAP})?(?P<way>foregoing|preceding|previous|following|succeeding"
    rf"|next){_GAP}(?P<sub>sub[-‐‑]?)?(?P<word>paragraph|clause|section|article)(?!\w|\s*[-–—:])",
    re.IGNORECASE,
)
# "this provision" and "under that clause"
_THIS_PROVISION = re.compile(rf"\bthis{_GAP}(?P<word>provision)(?!\w)", re.IGNORECASE)
_THAT_ONE = re.compile(
    rf"\b(?:in|to|of|under|by|with){_GAP}that{_GAP}"
    r"(?P<word>(?:sub[-‐‑]?)?(?:clause|section|paragraph|article)|schedule|annex|exhibit|appendix)(?!\w)"
    r"(?![ \t\xa0]+(?:[\d(]|of\b|[A-Z]))"
)
# "including the attached Exhibits"
_ALL_ATTACHED = re.compile(
    rf"\b(?:the|its|all|any|said|these|and|or|attached){_GAP}(?P<list>(?P<word>schedules|exhibits|annexes"
    r"|annexures|appendices|attachments))(?![\w’'-])(?![ \t\xa0]*(?:[\d(]|[A-Z]{1,2}\b))",
    re.IGNORECASE,
)
_SINGULAR = {
    "schedules": "schedule",
    "exhibits": "exhibit",
    "annexes": "annex",
    "annexures": "annex",
    "appendices": "appendix",
    "attachments": "attachment",
}
# "the third article"
_ORDINAL_CLAUSE = re.compile(
    rf"\bthe{_GAP}(?P<id>{'|'.join(ORDINALS)}){_GAP}(?P<word>article|section|clause|paragraph)(?!\w)"
    r"(?!\s+of\s+(?:the|an?|each|such)\s+(?-i:[a-z]))",  # "the first section of the road"
    re.IGNORECASE,
)
# "the first paragraph of this Agreement" is the opening, before any number.
_OPENING = re.compile(
    r"\s+(?:hereof|hereto|above|of\s+(?:this|the)\s+"
    r"(?:agreement|amendment|contract|deed|lease|letter|licen[cs]e|plan))\b",
    re.IGNORECASE,
)
_IN_ARTICLE = re.compile(r"\bArticle\s+[IVXL\d]+,\s+$")  # "Article II, section E"
_THE_ONLY = re.compile(
    r"\b(?:in|to|of|under|by|with|at|on)\s+(?:the|its|the\s+attached)\s+(?P<word>Schedule|Appendix|Annex(?:ure)?)"
    r"(?![\w’'-])(?!\s+(?:[\dA-Z(]|(?:to|of)\s+(?:the|that|such|an?)\b))"
)
_PLAIN = r"(?:\d{1,2}(?:\.\d{1,2})+(?:\([a-z]{1,3}\))*|\d{1,2}\.[a-z](?!\w))"
# "as specified in 7.1.1", "in accordance with 8.2 or 8.3"
_NUMBER_ALONE = re.compile(
    rf"\b(?:in|with|under|to|by|where|per|(?:virtue|breach|provisions|terms) of)"
    rf"[ \t\xa0]+(?P<list>{_PLAIN}"
    rf"(?:(?:,[ \t\xa0]*|,?[ \t\xa0]+(?:and|or)[ \t\xa0]+){_PLAIN})*)"
    r"(?![\w%.]?[\w%]|[ \t\xa0]*(?:%|per[ \t]?cent|million|billion|times|[a-z]{0,2}m\b|hours|days"
    r"|months|years|acres|miles|metres|feet|x\b))"
)
_WORD_LABEL = re.compile(rf"(?:{_WORD}|{'|'.join(ORDINALS)})\b", re.IGNORECASE)
_ATTACHMENT_LABEL = re.compile(
    rf"[\"“']?(?P<id>\d{{1,3}}(?:[.-]\d{{1,3}})*(?:[A-Z](?![A-Za-z]))?{_MARK}*"
    rf"|[IVXL]{{1,6}}(?![\w])"
    rf"|[A-Z]{{1,2}}(?:[.-]?\d{{1,3}})*(?:-[A-Z](?![a-z]))?{_MARK}*)(?![\w])[\"”']?"
)
_TITLE = re.compile(
    r"[ \t\xa0]*+\r?\n?[ \t\xa0]*+[(\[]"
    r"(?P<title>[\"“]?[A-Z][^()\[\]\n]{2,90}(?:\([^()\n]{1,40}\)[^()\n]{0,40})?)[)\]]"
)
_SEPARATOR = re.compile(
    rf"{_GAP}(?:(?P<range>through|thru|to|[-–—])|,?{_GAP}(?:and/or|and|or|&)"
    rf"|[,;]){_GAP}(?:(?:both|either|also|and{_GAP}including|including){_GAP})?",
    re.IGNORECASE,
)
# "Sections 4, 5 (as to amounts accrued), 7 and 8"
_LIST_ASIDE = re.compile(rf"{_GAP}\([a-z]\w+ [^()\n]{{3,80}}\)(?={_GAP}(?:,|and\b|or\b))")
_NOT_A_LABEL = re.compile(
    rf"{_GAP}(?:\([^()]{{1,12}}\){_GAP})?(?:calendar|business|working|consecutive|days?|weeks?"
    rf"|months?|years?|hours?|minutes?"
    r"|percent|per cent|times|copies|million|thousand|shares|units|monthly|weekly|daily|quarterly"
    rf"|yearly|annual(?:ly)?|or more|others|different|(?:other|more)(?!{_GAP}than\b)"
    r"|January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
_BLANK = re.compile(r"[ \xa0]{0,2}(?:\[\s*(?:[•●_.…]|\s|\d?X)*\s*\]|_{2,}|●|\.{4,}|#{1,3}(?!\w))")
# "the matters referred to in (b) and (c) above"
_LOOSE = re.compile(
    rf"\b(?:in|to|under|of|by|with|per|and|or|through){_GAP}(?P<list>\((?:[a-z]{{1,2}}"
    rf"|[ivxl]{{3,5}}|\d{{1,2}}|[A-Z])\)"
    rf"(?:{_WIDE}(?:,|and|or|,{_WIDE}(?:and|or)){_WIDE}\((?:[a-z]{{1,2}}|[ivxl]{{3,5}}|\d{{1,2}}"
    rf"|[A-Z])\)){{0,4}}){_GAP}(?:immediately{_GAP})?(?:above|below|hereof)\b"
)
_ERROR = re.compile(r"Error! (?:Reference source not found|Bookmark not defined)\.?", re.IGNORECASE)
_LINK_OUT = re.compile(
    rf"{_GAP},?{_GAP}(?:of|to|in|under|from|contained in|set forth in"
    rf"|set out in){_GAP}(?P<this>this|the|such|said|that|its)?{_GAP}(?:foregoing |above )?",
    re.IGNORECASE,
)
_ONLY_ONE = re.compile(
    rf"{_GAP},?{_GAP}(?:of|to|in){_GAP}the{_GAP}(?P<word>Schedule|Annex(?:ure)?|Appendix)"
    rf"(?![\w’'-])(?!{_GAP}[\dA-Z(])"
)
_DEFINITION_OF = re.compile(
    rf"{_GAP}(?:of|in|to){_GAP}(?:the|such){_GAP}(?:foregoing )?definitions?{_GAP}(?:of|for)?{_GAP}"
    r"(?:the )?(?:term )?(?P<term>[\"“'‘][^\"”\n]{1,80}?[\"”'’](?!\w)|[A-Z][\w’'&-]*(?: (?:of "
    r"|and |or |the )?[A-Z][\w’'&-]*){0,6})"
)


@dataclass(slots=True)
class Item:
    """One cited label inside a mention."""

    start: int
    end: int
    label: str
    keyword: str
    until: bool = False  # the end point of "3 to 7"
    title: tuple[int, int] | None = None


@dataclass(slots=True)
class Mention:
    """A keyword and the labels that follow it."""

    start: int
    end: int
    keyword: str
    items: list[Item] = field(default_factory=list)
    this: bool = False
    bare: bool = False  # "this Section", with no number
    sub: bool = False  # "this sub-clause", one level below "this clause"
    blank: bool = False  # "Section [●]"
    container: Mention | None = None  # "Schedule 2" in "paragraph 3 of Schedule 2"
    of_term: tuple[int, int] | None = None  # "Plants" in "of the definition of Plants"
    outer: bool = False  # it is the container of another mention
    silent: bool = False  # "the Schedule", with no number: a container and nothing more
    back: bool = False  # "that clause": the one cited just before
    ordinal: bool = False  # "the third article", kept only when there is one
    every: bool = False  # "the Exhibits", all there are
    step: int = 0  # -1 for "the foregoing paragraph", 1 for "the following paragraph"
    foreign: bool | None = None  # a model says whether it cites a law or another document
    main: bool = False  # "Section 2 of this Agreement": the body, not the schedule it is in


# "paragraphs e. and f.", for items that are printed as "e." and "f."
_LOW_LETTER = re.compile(r"[a-z](?:(?=\.(?:[\s,;)–-]|$))|\.$)")
_LOW_NEXT = re.compile(
    r"\.(?P<sep>[ \t\xa0]*(?:,|-|–|\band\b|\bor\b|\bto\b)[ \t\xa0]*)"
    r"(?P<next>[a-z])(?=\.(?:[\s,;)–-]|$))"
)
_DOTTED = re.compile(
    r"(?P<head>\d+(?:\.\d+)*(?=\.[A-Za-z])|[IVX]+(?=\.[A-Z])|[A-Z](?=\.\d))(?P<rest>(?:\.\w+)+)"
)


_DOT_IN_LIST = re.compile(r"(?<=\d)\.(?=[ \t]?[–—-][ \t]?\d+\.\d)")


def _clean(label: str) -> str:
    return re.sub(r"\s+", "", label).replace(".)", ")").strip("\"“”'").rstrip(".")


@lru_cache(maxsize=4096)
def split_label(label: str) -> tuple[str, tuple[str, ...]]:
    """Split "5.1(b)(ii)" into "5.1" and ("b", "ii")."""
    label = _clean(label)
    if m := _DOTTED.fullmatch(label):
        return m["head"], tuple(m["rest"].strip(".").split("."))
    label = re.sub(r"\)([a-z])$", r")(\1)", label)  # "4(1)a"
    head = label.split("(", 1)[0]
    return head, tuple(re.findall(r"\((\w+)\)", label[len(head) :]))


def _inherit(previous: str, marks: tuple[str, ...]) -> str:
    """Give "(i)" in "9.2(h) and (i)" the stem it leaves out: "9.2(i)"."""
    head, old = split_label(previous)
    if not old:
        if all(value > 1 for _, value in readings(marks[0])):
            return ""
        return head + "".join(f"({m})" for m in marks)
    new = readings(marks[0])
    best = None
    for depth in range(len(old) - 1, -1, -1):
        for style, value in readings(old[depth]):
            for new_style, new_value in new:
                if (
                    style == new_style
                    and new_value - value < 20
                    and (new_value > value or (new_value == value and len(marks) > 1))
                ):
                    rank = (new_value - value, len(old) - depth)
                    if best is None or rank < best[0]:
                        best = (rank, depth)
    if best is None and all(value > 1 for _, value in new):
        return ""  # "Section 4.9(g), or (iii) any costs": the next item of a running list
    depth = best[1] if best else len(old) - 1
    return head + "".join(f"({m})" for m in (*old[:depth], *marks))


def _keyword_of(match: re.Match[str]) -> str:
    return match.lastgroup or ""


def _is_plural(word: str) -> bool:
    low = word.lower().rstrip(".")
    return low.endswith(("s", "ces", "da")) or low == "§§"


def _first_label(text: str, pos: int, keyword: str, word: str) -> tuple[int, int, str] | None:
    gap = _ANY_GAP.match(text, pos)
    at = gap.end() if gap else pos
    if at == pos and not word.endswith((".", "§")) and text[pos : pos + 1] != "(":
        return None
    if keyword in ATTACHMENTS:
        if wrapped := _WRAPPED_ATTACHMENT.match(text, pos):
            at = wrapped.end()
        m = _ATTACHMENT_LABEL.match(text, at)
        if m is None or m["id"] in NOT_IDS:
            return None
        if "\n" in text[pos:at] and text[max(0, pos - len(word) - 20) : pos - len(word)].rstrip(
            " \t\xa0"
        )[-1:] in {"", "\n"}:
            return None  # the title SCHEDULE, and "1." of its first paragraph
        if not (word[0].isupper() or m["id"].isdigit() or re.fullmatch("[A-HJ-Z]", m["id"])):
            return None
        return m.start("id"), m.end("id"), m["id"]
    if keyword == "paragraph" and (low := _LOW_LETTER.match(text, at)):
        return low.start(), low.end(), f"({low[0]})"
    m = _CLAUSE_LABEL.match(text, at)
    if (
        m is None
        and (far := _OVER_BREAK.match(text, pos))
        and _INTO_BREAK.search(text[max(0, pos - 30) : pos])
    ):
        return *far.span("label"), far["label"]
    if word[:1] in "cC" and word[1:2] == "o":  # a condition is a clause only with a number
        return (*m.span(), m[0]) if m and m["decimal"] else None
    if m is None:
        m = (
            _WORD_LABEL.match(text, at)
            if word[0].isupper() and keyword in {"article", "section", "clause", "part"}
            else None
        )
        return (m.start(), m.end(), m[0]) if m else None
    if m["letter"] and (
        keyword not in {"part", "recital", "section", "paragraph", "article"}
        or not (
            word[0].isupper()
            or (keyword == "paragraph" and not _is_plural(word))
            or _IN_ARTICLE.search(text[max(0, pos - len(word) - 20) : pos - len(word)])
        )
    ):
        return None
    if m["word"] and not word[0].isupper():
        return None
    return m.start(), m.end(), m[0]


def _more(text: str, mention: Mention, plural: bool) -> None:
    """Read the rest of a list: ", 5.2(a), (b) and 7 to 9"."""
    while _LOW_LETTER.fullmatch(text, mention.items[-1].start, mention.items[-1].end + 1):
        last = mention.items[-1]
        m = _LOW_NEXT.match(text, last.end)
        if m is None:
            return
        label = f"({m['next']})"
        until = m["sep"].strip() in {"-", "–", "to"}
        mention.items.append(Item(*m.span("next"), label, mention.keyword, until=until))
        mention.end = m.end("next")
    while True:
        last = mention.items[-1]
        pos = last.end
        if text.startswith(".", pos) and _DOTTED.fullmatch(text, last.start, pos):
            pos += 1  # "paragraphs I.C. (Plan amendment) and I.D."
        elif _DOT_IN_LIST.match(text, pos):
            pos += 1  # "paras 5.2.1.-5.2.2."
        if title := _TITLE.match(text, pos):
            last.title = title.span("title")
            pos = title.end()
        mention.end = max(mention.end, pos)
        sep = _SEPARATOR.match(text, pos)
        if sep is None and plural and (aside := _LIST_ASIDE.match(text, pos)):
            sep = _SEPARATOR.match(text, aside.end())
        if sep is None:
            return
        if sep[0] == "," and not (plural and re.match(r"\d{1,2}(?!\d)", text[pos + 1 : pos + 4])):
            return
        if not plural and (mention.this or ";" in sep[0]):
            return
        at = sep.end()
        if mention.keyword in ATTACHMENTS:
            m = _ATTACHMENT_LABEL.match(text, at) if plural or text[at : at + 1].isdigit() else None
            if m is None or (not plural and _NOT_A_LABEL.match(text, m.end())):
                return
            if not plural and not re.match(
                rf"{_GAP}(?:[.,;)]|to\b|of\b|and\b)", text[m.end() : m.end() + 12]
            ):
                return
            span, label = m.span("id"), m["id"]
        else:
            m = _CLAUSE_LABEL.match(text, at)
            if m is None:
                return
            if m["word"] or (
                m["letter"]
                and mention.keyword not in {"recital", "part"}
                and not (plural and last.label.isalpha())
            ):
                return
            span, label = m.span(), m[0]
            if m["marks"]:
                # "(b)" after a comma may open the next item of a running list instead.
                after = text[m.end() : m.end() + 24]
                joined = "(" in last.label or plural
                if not joined or (
                    sep[0].strip() in {",", ";"}
                    and not re.match(
                        r"\s*(?:[,.;)]|(?:and|or|of|above|below|hereof|hereto|through|to|shall"
                        r"|are|is|will)\b)",
                        after,
                    )
                ):
                    return
                if ";" in sep[0]:
                    return
                label = _inherit(last.label, split_label(label)[1])
                if not label:
                    return
            elif (m["decimal"] and _NOT_A_LABEL.match(text, m.end())) or (
                m["decimal"]
                and not plural
                and len(mention.items) < 2
                and not re.search(r"[.(]", label)
                and not re.match(
                    rf"{_GAP}(?:[.;)]|,|(?:of|above|below|hereof|shall|and|or)\b)",
                    text[m.end() : m.end() + 14],
                )
            ):
                return
        mention.items.append(Item(*span, _clean(label), mention.keyword, until=bool(sep["range"])))
        mention.end = span[1]


_FOOTER = Scanner(
    r"\b(?:exhibit|schedule|annex|appendix)[ \t]+(?P<name>[A-Z0-9]{1,3})-(?P<page>\d{1,3})\b"
    r"(?P<alone>[ \t\r]*(?:\n|$))?",
    re.IGNORECASE,
)


def page_footers(text: str) -> frozenset[int]:
    """Return where page numbers such as "Exhibit A-6", page 6 of Exhibit A, start.

    They count up from page to page and always end their line, while a real
    Exhibit A-6 is also named inside a sentence.
    """
    groups: dict[str, list[re.Match[str]]] = {}
    for m in _FOOTER.finditer(text):
        groups.setdefault(m["name"].upper(), []).append(m)
    out: set[int] = set()
    for group in groups.values():
        pages = [int(m["page"]) for m in group]
        if (
            len(pages) > 2
            and pages == sorted(set(pages))
            and all(m["alone"] is not None for m in group)
        ):
            out.update(m.start() for m in group)
    return frozenset(out)


_NUMBERED_LINE = re.compile(r"^[ \t\xa0]*(\d{1,2}(?:\.\d{1,2})+)\.?(?=\s)", re.MULTILINE)


def numbered_lines(text: str) -> frozenset[str]:
    """Return the numbers such as "7.1.1" that open a line."""
    return frozenset(m[1] for m in _NUMBERED_LINE.finditer(text))


def mention_in(text: str, start: int, end: int) -> Mention | None:
    """Read a passage that is known to be a reference, such as "(b)" or one cut by a page break."""
    passage = re.sub(r"\s", " ", text[start:end])
    for lead in ("", "clause ") if re.match(r"[(\d]", passage) else ("",):
        for found in find_mentions(lead + passage)[:1]:
            by = start - len(lead)
            box = found.container
            for part in (found, box) if box else (found,):
                part.start, part.end = max(start, part.start + by), part.end + by
                for item in part.items:
                    item.start, item.end = item.start + by, item.end + by
            return found
    return None


def _not_cited(word: str, label: str, before: str) -> bool:
    """Whether "point" or "proviso" is an ordinary word here, as in "percentage points"."""
    return word[:3].lower() in {"poi", "pro"} and (
        not re.match(r"[\d(]", label) or word[0].isupper() or _SCORE.search(before) is not None
    )


def find_mentions(text: str) -> list[Mention]:
    """Every place that cites a provision by number, by letter or as "this Section"."""
    out: list[Mention] = []
    footers = page_footers(text)
    done = 0
    for m in _KEYWORD.finditer(text):
        if m.start() < done or text.startswith("§", m.end()):
            continue
        keyword, word = _keyword_of(m), m[0]
        before = text[max(0, m.start() - 24) : m.start()]
        this = before[-1:].isspace() and before.lower().split()[-1:] == ["this"]
        first = _first_label(text, m.end(), keyword, word)
        if first is None:
            if blank := _BLANK.match(text, m.end()):
                if keyword in {"part", "item", "rule"}:
                    continue
                out.append(Mention(m.start(), blank.end(), keyword, blank=True))
                done = blank.end()
            elif word[1:2] == "o" and word[0] in "cC":
                continue
            elif (
                this
                and keyword not in {"part", "item", "rule"}
                and not _is_plural(word)
                and word.lower() != "point"  # "at this point"
            ):
                out.append(
                    Mention(
                        *m.span(),
                        keyword,
                        this=True,
                        bare=True,
                        sub=word[:3].lower() == "sub",
                    )
                )
            continue
        start, end, label = first
        if m.start() in footers:
            continue
        if _not_cited(word, label, before):
            continue
        if keyword in {"part", "item"} and not word[0].isupper() and not re.match(r"[\d(]", label):
            continue
        if keyword == "recital" and word.isupper() and text[end : end + 1] == ".":
            continue  # the title above the recitals, and the first of them
        if (
            keyword not in ATTACHMENTS
            and _NOT_A_LABEL.match(text, end)
            and "." not in label
            and "(" not in label
        ):
            continue
        mention = Mention(m.start(), end, keyword, this=bool(this))
        mention.items.append(Item(start, end, _clean(label), keyword))
        _more(text, mention, _is_plural(word))
        out.append(mention)
        done = mention.end
    spans = [(x.start, x.end) for x in out]
    for m in _LOOSE.finditer(text):
        start, end = m.span("list")
        i = bisect.bisect_right(spans, (start, len(text))) - 1
        if i >= 0 and spans[i][1] > start:
            continue
        loose = Mention(start, end, "clause")
        loose.items = [
            Item(start + k.start(), start + k.end(), k[0], "clause")
            for k in re.finditer(r"\(\w+\)", m["list"])
        ]
        out.append(loose)
    out += _unusual(text, spans)
    for m in _ERROR.finditer(text):
        out.append(Mention(m.start(), m.end(), "section", blank=True))
    out.sort(key=lambda x: x.start)
    _join(text, out)
    return out


def _unusual(text: str, spans: list[tuple[int, int]]) -> list[Mention]:
    """Citations with no keyword, "in accordance with 8.2", and "the First Schedule"."""
    out: list[Mention] = []
    known = numbered_lines(text) if _NUMBER_ALONE.search(text) else frozenset()
    for m in _NUMBER_ALONE.finditer(text):
        start = m.start("list")
        items = [
            Item(start + k.start(), start + k.end(), k[0], "clause")
            for k in re.finditer(r"[\d.]*\d(?:\.[a-z]\b|(?:\(\w+\))*)", m["list"])
        ]
        i = bisect.bisect_right(spans, (m.end(), len(text))) - 1
        covered = i >= 0 and spans[i][1] > start
        if not covered and all(
            item.label.split("(")[0] in known
            or (
                item.label[-1].isalpha()
                and (text.startswith(f"{item.label[:-1]} ") or f"\n{item.label[:-1]} " in text)
            )
            for item in items
        ):
            out.append(Mention(start, m.end("list"), "clause", items))
    for m in _NEIGHBOUR.finditer(text):
        i = bisect.bisect_right(spans, (m.end(), len(text))) - 1
        if i < 0 or spans[i][1] <= m.start("word"):
            step = 1 if m["way"].lower() in {"following", "next", "succeeding"} else -1
            word = m["word"].lower()
            sub = m["sub"] is not None
            out.append(Mention(m.start("way"), m.end(), word, bare=True, sub=sub, step=step))
    for m in _THIS_PROVISION.finditer(text):
        out.append(Mention(*m.span("word"), "provision", this=True, bare=True))
    for m in _THAT_ONE.finditer(text):
        word = re.sub(r"^sub[-‐‑]?", "", m["word"])
        out.append(Mention(*m.span("word"), word, bare=True, back=True))
    for m in _ORDINAL_CLAUSE.finditer(text):
        value = str(ORDINALS[m["id"].lower()])
        span = m.start("id"), m.end()
        word = m["word"].lower()
        if word == "paragraph" and _OPENING.match(text, m.end()):
            continue
        out.append(Mention(*span, word, [Item(*span, value, word)], ordinal=True))
    for m in _ALL_ATTACHED.finditer(text):
        span = m.span("word")
        out.append(Mention(*span, _SINGULAR[m["word"].lower()], bare=True, every=True))
    if _ONLY_TITLE.search(text):
        for m in _THE_ONLY.finditer(text):
            word = m["word"].lower().removesuffix("ure")
            i = bisect.bisect_right(spans, (m.end(), len(text))) - 1
            if i < 0 or spans[i][1] < m.start() - 2:  # not "paragraph 2 of the Schedule"
                out.append(Mention(*m.span("word"), word, [Item(*m.span("word"), "", word)]))
    for m in _ORDINAL.finditer(text):
        word = m["word"].lower().removesuffix("ure")
        item = Item(*m.span(), str(ORDINALS[m["id"].lower()]), word)
        out.append(Mention(*m.span(), word, [item]))
    return out


def _join(text: str, mentions: list[Mention]) -> None:
    """Attach "Schedule 2" to "paragraph 3", whichever of the two is written first."""
    for here, after in zip_longest(mentions, mentions[1:]):
        if here.blank or here.bare:
            continue
        if term := _DEFINITION_OF.match(text, here.end):
            here.of_term = term.span("term")
            here.end = term.end()
            continue
        if here.keyword not in ATTACHMENTS and (only := _ONLY_ONE.match(text, here.end)):
            span = only.span("word")
            word = only["word"].lower().removesuffix("ure")
            here.container = Mention(*span, word, [Item(*span, "", word)], outer=True, silent=True)
            continue
        if after is None or after.start - here.end > 60 or after.blank or after.start < here.end:
            continue
        between = text[here.end : after.start]
        link = _LINK_OUT.fullmatch(between)
        if (link and after.keyword != here.keyword and _below(here.keyword, after.keyword)) or (
            link
            and after.keyword == here.keyword
            and all(i.label.startswith("(") for i in here.items)
        ):
            here.container, after.outer = after, True
        elif (
            re.fullmatch(rf",?{_GAP}(?:at{_GAP})?(?:the{_GAP})?", between)
            and len(here.items) == 1
            and not here.this
            and not after.this
            and after.keyword != here.keyword
            and _below(after.keyword, here.keyword)
        ):
            after.container, here.outer = here, True


_RANK = {
    "article": 3,
    "part": 3,
    "section": 2,
    "clause": 1,
    "paragraph": 1,
    "item": 1,
    "recital": 1,
    "rule": 2,
}


def _below(inner: str, outer: str) -> bool:
    if "provision" in {inner, outer}:  # "this provision" has no level of its own
        return False
    if outer in ATTACHMENTS:
        return True
    if inner in ATTACHMENTS:
        return False
    if outer == "clause" and inner == "paragraph":
        return True
    return (
        _RANK[inner] < _RANK[outer]
        or (inner == "paragraph" and outer == "part")
        or (inner == "part" and outer == "paragraph")
    )
