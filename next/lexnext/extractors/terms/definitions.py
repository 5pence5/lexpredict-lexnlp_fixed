# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Finding where a contract gives a term its meaning."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise, zip_longest
from typing import Final

from lexnext.scanning import Scanner

from .model import DefinitionKind, Range
from .outline import Outline

_OPEN = "\"“”„‟«'‘`"
_QUOTED = re.compile(
    r"(?:(?<![\w.])|(?<=\.\d)|(?<=\.\d\d))(?:"  # also 1.6"Facilities"
    r"[“„‟](?P<a>[^“”\"\n]{1,120}?(?:\n[^“”\"\n]{1,80}?)?)[”\"“]"
    r"|\"(?P<b>[^“”\"\n]{1,120}?(?:\n[^“”\"\n]{1,80}?)?)[\"”]"
    r"|``(?P<c>[^`'\n]{1,120}?)''"
    # two single marks for a double one, and either the wrong way round
    r"|(?:[‘’]{2}|“)(?P<e>[A-Za-z][^‘’'\"“”]{0,80}?(?:’s\s[^‘’'\"“”]{1,60}?)?)(?:[‘’]{2}|”)"
    r"|[‘'](?P<d>[A-Za-z][^‘’'\"“”\n]{0,80}?(?:[’'](?=s\b)[^‘’'\"“”\n]{1,60}?)?)[’'](?!\w)"
    r")"
)
_SPACE = r"[\s\xa0]"
_VERB = re.compile(
    r"(?P<pointer>(?:shall|will)?\s*(?:each\s+)?(?:have|has|having|bears?|carr(?:y"
    r"|ies))\s+(?:the|its|such|that|a(?=\s+corresponding))\s+(?:respective\s+|same\s+|corresponding\s+)?"
    r"(?:meanings?|definitions?)|(?:is|are|shall be|will be|has been"
    r"|have been)\s+(?:as\s+)?(?:defined|described|specified|set\s+(?:forth|out))"
    r"|(?:shall|will)\s+be\s+as\s+(?:defined|set\s+(?:forth|out))"
    r"|(?:shall|will|is\s+to|are\s+to)\s+be\s+(?:construed|interpreted|read)\s+accordingly)"
    r"|(?P<includes>(?:shall|will)?\s*(?:mean\s+and\s+)?includes?\b(?!\s+(?:the\s+)?words)"
    r"|including\s+means)"
    r"|(?P<excludes>excludes?\b|does\s+not\s+include\b)"
    r"|(?P<means>(?:(?:shall|will)\s+be\s+and\s+|shall|will|is\s+used\s+to|is\s+intended\s+to|may)?\s*(?:only\s+|also\s+"
    r"|each\s+|collectively\s+|individually\s+)?(?:means?|refers?\s+to|denotes?|comprises?)\b"
    r"|(?:shall|will)\s+(?:for\s+[^,;.]{3,60}\s+)?be\s+(?:deemed|construed|interpreted"
    r"|understood)\s+(?:to\s+|as\s+)"
    r"|(?:shall|will)\s+(?=(?:begin|commence|start|run|extend|continue|consist"
    r"|exist\s+if|occur\s+(?:if|when|where|with))\b)"
    r"|(?:is|are|shall\s+be|will\s+be)\s+(?:used\s+)?(?:defined\s+)?(?:as|to\s+mean)\b|(?:shall"
    r"|will)\s+be\s+(?=(?:the|a|an|all|any|each|determined|calculated)\s)|(?:is"
    r"|are)\s+(?=(?:the|an?|any|all|each|those|\(\w\))\s))",
    re.IGNORECASE,
)
_JOIN = re.compile(
    rf"{_SPACE}*,?{_SPACE}*(?:and/or|and|or|/)?,?{_SPACE}*(?:(?:the|a|an|each"
    rf"|as well as)\s+)?(?:(?:words?|terms?|phrases?|expressions?)\s+)?",
    re.IGNORECASE,
)
_ASIDE = re.compile(
    r"[\s,]*(?:\([^()]{0,160}\)|,?\s*(?:with\s+respect\s+to|when\s+used|as\s+used"
    r"|in\s+relation\s+to|in\s+respect\s+of|as\s+it\s+relates\s+to|as\s+applied\s+to"
    r"|for\s+(?:the\s+)?purposes?\s+of|under\s+(?:this|the)|in\s+(?:this|the)|where\s+used"
    r"|used\s+(?:herein|in)|of\s+(?:a|any|the)|herein|hereunder|as)\b[^;:.\"“]{0,200}?)?[\s,:]*",
    re.IGNORECASE,
)
_LEAD_OK = re.compile(
    r"(?:^|[\s,;:(—–-])(?:the|an?|each|any|every|all|such|this|as|or|and|collectively|together"
    r"|individually|jointly|severally|singly|hereinafter|hereafter|herein|hereunder"
    r"|sometimes|referred\s+to|called|known|being|namely|defined|termed|designated|i\.e\.|also"
    r"|simply|both|either|its?|their|respectively|party|parties|company)?[\s,:]*$",
    re.IGNORECASE,
)
_CALLED = re.compile(
    r"\b(?:(?:here(?:in)?after|here(?:in)?|sometimes|also|collectively|individually|each|both"
    r"|jointly|together|be|is|are|was|were|being)[\s,]+)*"
    r"(?:th(?:is|at)\s+(?:amount|sum|date|period|fee|price|rate|percentage|time|total)\s+is"
    r"|(?:referred|refer)\s+to(?:\s+[\w,]+){0,8}?\s+(?:as|by)|(?:called|known\s+as"
    r"|designated(?:\s+as)?|defined\s+as|termed|styled|abbreviated\s+as|identified\s+as)"
    r"|here(?:in)?after|shall\s+be(?:\s+deemed)?(?:\s+to\s+be)?|constitutes?|will\s+be)[\s,:]*"
    r"(?:(?:the|an?|each|either|as|individually|collectively|or|and|its|a\s+party's)[\s,]+){0,4}$",
    re.IGNORECASE,
)
_TERM_WORD = re.compile(
    r"\b(?:terms?|words?|phrases?|expressions?|references?\s+to)\s*,?\s*$", re.IGNORECASE
)
_NOT_DEFINED = re.compile(
    r"\b(?:as\s+(?:such\s+terms?\s+(?:is|are)\s+)?defined|within\s+the\s+meaning|other\s+than"
    r"|entitled|captioned|marked|titled|labell?ed|headed|except|not|such\s+as"
    r"|e\.g\.)\b[^\"“]{0,40}$",
    re.IGNORECASE,
)
_AS_DEFINED = re.compile(r"\s*,?\s*(?:is\s+)?as\s+defined\b", re.IGNORECASE)
_NOT_TERMS = {
    "as is",
    "none",
    "n/a",
    "as-is",
    "where is",
    "where-is",
    "as is, where is",
    "with all faults",
    "as available",
    "s",
    "x",
    "sic",
    "and",
    "or",
}

# Unquoted: "Applicable Law means ..." at the start of a clause or a line.
_PLAIN_VERB = Scanner(
    r"(?<=[\s\xa0,)])(?:(?:shall |will )?means?\b|(?:shall |will )?(?:have"
    r"|has) the (?:same )?meanings?\b|(?:is|are|shall be) (?:defined\b"
    r"|specified in\b)|shall (?:be equal to|equal)\b)"
)
_PLAIN = re.compile(
    r"(?P<term>[A-Z][\w’'&/.-]*(?:[ \xa0](?:(?:of|and|or|the|to|for|in|on|by|with"
    r"|&)[ \xa0])*(?:[A-Z(][\w’'&/.()-]*|\d[\w.-]*)){0,8})"
    r"(?P<aside>[ \xa0]*[:,]?[ \xa0]*(?:\([^()\n]{1,60}\))?[ \xa0]*)$"
)
# "Varied lease means", at the start of a line
_LOWER = re.compile(
    r"(?:^|\n)[ \t]*(?P<term>[A-Z][a-z]+(?: (?!this|that|which|by|any)[a-z]+){1,3})"
    r"(?P<aside>)[ \xa0]*$"
)
_ROW = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?:[-–•▪][ \t\xa0]+)?(?:(?:[Tt]he"
    r"|[Aa]n?)[ \xa0])?[“\"‘']?(?P<term>[A-Z][\w’'&/.-]*(?:[ \xa0](?:(?:of|and|or|the|to|for|in"
    r"|on|by|with|&)[ \xa0])*[A-Z(][\w’'&/.()-]*){0,7})[”\"’']?"
    r"[ \xa0]*(?P<sep>:[ \t\xa0]*\n?[ \t]*|\t+[ \t]*|\n[ \t]*(?=(?:means?|has the meaning|the"
    r"|an?|any|all|each|is|as)\b))(?=\S)"
)
# (the Effective Date), (collectively, the Services), ("Celebrity), (Developer )
_LOOSE_BRACKET = re.compile(
    r"(?P<lead>(?:(?i:the|he|an?|each|both|collectively|collective|individually|together"
    r"|jointly|hereinafter|hereafter|herein|referred\s+to\s+as|called|as|and|or)[,\s]+)*)"
    r"(?P<open>[\"“”'‘’]?)\s*(?P<term>(?:(?:19|20)\d\d\s{1,4})?[A-Z][\w’'&/.-]*(?:\s{1,4}(?:(?:of|and|or|the|to|for|in"
    r"|on|by|with|&)\s)*(?:[A-Z][\w’'&/.-]*|(?:19|20)\d\d\b)){0,6})\s*(?P<close>[\"“”'‘’]?)\s*(?:(?:,\s*|\s+or\s+)(?:you|your|us|we|our|ours)\b)*(?:;[^()]*)?"
)
# "clause 9 (Dispute Resolution)" gives the title of the clause
_CITED_PART = re.compile(
    r"\b(?:clauses?|sections?|articles?|paragraphs?|parts?|schedules?|exhibits?|annex|appendix"
    r"|conditions?|rules?|items?)[\s\xa0]+[\w.()\u200e-]+[\s\xa0]*$",
    re.IGNORECASE,
)
_BORROWED = re.compile(
    r"[\s,]*\(?(?:as|which)\s+(?:such|that|this|the)?\s*(?:terms?|phrase|expression)\s+(?:is"
    r"|are)\s+(?:used\s+and\s+)?defined\b",
    re.IGNORECASE,
)
_GATHERS = re.compile(
    r"\b(?:collectively?|together|jointly|hereinafter|hereafter|called|referred)\b", re.IGNORECASE
)
_DEFINITIONS_TITLE = re.compile(
    r"\b(?:definitions?|defined\s+terms|interpretation|glossary)\b", re.IGNORECASE
)
_DEFINITIONS_ONLY = re.compile(r"\b(?:definitions?|defined\s+terms|glossary)\b", re.IGNORECASE)
# (see Attachment "B") cites, and names nothing
_SEE_PART = re.compile(r"\b(?:exhibit|schedule|annex|appendix|attachment)\s+$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.;](?=\s+[A-Z\"“(\[\d]|\s*\n|\s*$)|\n[ \t\xa0]*\n")
_ABBREVIATION = re.compile(
    r"(?:\b(?:Inc|Ltd|Co|Corp|No|Nos|Mr|Mrs|Ms|Dr|St|vs?|Sec|Art|U\.S|U\.K|S\.A|N\.V|B\.V|i\.e"
    r"|e\.g|a\.m|p\.m|L\.P|N\.A)|\b[A-Z])$"
)


@dataclass(slots=True)
class Found:
    """A definition before it has an id."""

    term: str
    start: int
    end: int
    kind: DefinitionKind
    body: Range
    rule: str
    group: int = 0


@dataclass(slots=True)
class _Quote:
    start: int  # of the words, not the quote mark
    end: int
    outer_start: int
    outer_end: int


# Spaces, marks for bold type, and the article in “the Works”.
_EDGE = re.compile(r"[\s_*]*(?:(?:[Tt]he|[Aa]n|a)\s+(?=[A-Z]))?")


def _quotes(text: str) -> list[_Quote]:
    out = []
    pos = 0
    while m := _QUOTED.search(text, pos):
        name = m.lastgroup or "b"
        start, end = m.span(name)
        inner = text[start:end]
        if text[m.start()] in "\"'" and (
            inner[:1].isspace() or (inner[-1:].isspace() and not inner[:1].isalpha())
        ):
            pos = m.start() + 1  # this mark closed something else
            continue
        pos = m.end()
        lead = len(_EDGE.match(inner)[0])  # type: ignore[index]
        tail = len(inner)
        while tail > lead and (inner[tail - 1].isspace() or inner[tail - 1] in ",;:_*"):
            tail -= 1
        if tail > lead:
            if (
                inner[lead:tail].endswith(".")
                and inner[lead:tail].count(".") == 1
                and not _ABBREVIATION.search(inner[lead : tail - 1])
            ):
                tail -= 1
            out.append(_Quote(start + lead, start + tail, m.start(), m.end()))
    return out


def _is_term(term: str) -> bool:
    low = " ".join(term.lower().split())
    if (
        low in _NOT_TERMS
        or not any(c.isalnum() or c in "$£€" for c in term)
        or len(term.split()) > 12
    ):
        return False
    return not re.search(
        r"[.!?;]\s+\w",
        term.replace("No. ", "")
        .replace("Inc. ", "")
        .replace("vs. ", "")
        .replace("U.S. ", "")
        .replace("St. ", ""),
    )


@lru_cache(maxsize=2)
def _breaks(text: str) -> list[int]:
    """Return every place where a sentence ends."""
    return [
        m.end()
        for m in _SENTENCE_END.finditer(text)
        if text[m.start()] != "."
        or not _ABBREVIATION.search(text, max(0, m.start() - 6), m.start())
    ]


def sentence_start(text: str, pos: int, floor: int = 0) -> int:
    """Where the sentence that contains ``pos`` begins, but not before ``floor``."""
    low = max(floor, pos - 1500)
    ends = _breaks(text)
    i = bisect_right(ends, pos) - 1
    found = max(low, ends[i]) if i >= 0 else low
    while found < pos and text[found].isspace():
        found += 1
    return found


def sentence_end(text: str, pos: int, ceiling: int) -> int:
    """Where the sentence that contains ``pos`` ends, but not after ``ceiling``."""
    ceiling = min(ceiling, pos + 4000)
    for m in _SENTENCE_END.finditer(text, pos, ceiling):
        if text[m.start()] == "." and _ABBREVIATION.search(
            text, max(pos, m.start() - 6), m.start()
        ):
            continue
        if text[m.start()] in ".;":
            return m.start() + 1
        if text[pos : m.start()].strip(" \t\r\xa0:"):  # else the meaning starts on the next line
            ceiling = m.start()
            break
    while ceiling > pos and text[ceiling - 1].isspace():
        ceiling -= 1
    return ceiling


def _parentheses(text: str) -> dict[int, int]:
    """Return the closing position of each round bracket that closes within 600 characters."""
    out: dict[int, int] = {}
    stack: list[int] = []
    for m in re.finditer(r"[()]", text):
        if m[0] == "(":
            stack.append(m.start())
        elif stack:
            start = stack.pop()
            if m.start() - start <= 600:
                out[start] = m.start()
    return out


class _Finder:
    """Finds definitions that are set in quotation marks."""

    def __init__(self, text: str, outline: Outline) -> None:
        self.text = text
        self.outline = outline
        self.quotes = _quotes(text)
        self.brackets = _parentheses(text)
        self.found: list[Found] = []
        self.taken: set[int] = set()  # where a defined term starts
        self._group = 0

    def run(self) -> None:
        """Fill ``found`` and ``taken``."""
        self._bracketed()
        i = 0
        while i < len(self.quotes):
            items = self._together(i)
            if items[0].start not in self.taken:
                self._sentence(i, items)
            i += len(items)

    def _add(self, items: list[_Quote], kind: DefinitionKind, body: Range, rule: str) -> None:
        self._group += 1
        for q in items:
            term = self.text[q.start : q.end]
            if q.start not in self.taken and _is_term(term):
                self.taken.add(q.start)
                self.found.append(Found(term, q.start, q.end, kind, body, rule, self._group))

    def _bracketed(self) -> None:
        """Find (the "Buyer") and ("Buyer" or "Purchaser")."""
        text, quotes, opens = self.text, self.quotes, sorted(self.brackets)
        k = 0
        stack: list[int] = []
        inside: dict[int, int] = {}
        for i, q in enumerate(quotes):
            while k < len(opens) and opens[k] < q.outer_start:
                stack.append(opens[k])
                k += 1
            while stack and self.brackets[stack[-1]] < q.outer_start:
                stack.pop()
            if stack and self.brackets[stack[-1]] >= q.outer_end:
                inside[i] = stack[-1]
        by_bracket: dict[int, list[int]] = {}
        for i, start in inside.items():
            by_bracket.setdefault(start, []).append(i)
        for start, members in by_bracket.items():
            items = _bracket_terms(text, start, self.brackets[start], [quotes[i] for i in members])
            if items:
                self._add(
                    items,
                    "inline",
                    (
                        sentence_start(text, start),
                        _bracket_end(text, start, self.brackets[start] + 1),
                    ),
                    "bracket",
                )

    def _together(self, i: int) -> list[_Quote]:
        """Return the quotes from ``i`` on that share one definition: "X" and "Y" mean."""
        text, quotes = self.text, self.quotes
        j = i
        while j + 1 < len(quotes) and quotes[j + 1].outer_start - quotes[j].outer_end < 40:
            m = _JOIN.fullmatch(text, quotes[j].outer_end, quotes[j + 1].outer_start)
            between = text[quotes[j].outer_end : quotes[j + 1].outer_start]
            if not m and not re.fullmatch(
                r"\s*\((?:or|and|collectively,?|together,?)?\s*", between
            ):
                break
            if not between.strip(" ,\n\t") and "," not in between:
                break
            j += 1
        return quotes[i : j + 1]

    def _sentence(self, first_index: int, items: list[_Quote]) -> None:
        """Find "X" means, hereinafter "X", and rows of a definitions table."""
        text, quotes, outline = self.text, self.quotes, self.outline
        first, last = items[0], items[-1]
        clause = outline.at(last.outer_end)
        ceiling = clause.end if clause else len(text)
        at = _ASIDE.match(text, last.outer_end, min(len(text), last.outer_end + 260))
        verb = _VERB.match(text, at.end()) if at else None
        if verb is None and at is not None:
            verb = _verb_after_aside(text, last.outer_end)
        named = bool(_TERM_WORD.search(text[max(0, first.outer_start - 24) : first.outer_start]))
        opening = _opens(text, first.outer_start, outline)
        before = text[max(0, first.outer_start - 90) : first.outer_start]
        if verb and _accept_verb(text, verb, named, opening, first):
            kind: DefinitionKind = (
                "pointer"
                if verb["pointer"]
                else "includes"
                if verb["includes"] or verb["excludes"]
                else "means"
            )
            end = _body_end(text, verb.end(), last.outer_end, ceiling, outline)
            self._add(items, kind, (first.outer_start, end), "means")
        elif (
            (
                (_CALLED.search(before) and not _denied(text, first.outer_start))
                or _continues_list(text, quotes, first_index, self.taken)
            )
            and not _NOT_DEFINED.search(before)
            and not _AS_DEFINED.match(text, last.outer_end)
        ):
            self._add(
                items, "inline", (sentence_start(text, first.outer_start), last.outer_end), "called"
            )
        elif borrowed := _BORROWED.match(text, last.outer_end):
            self._add(
                items,
                "pointer",
                (first.outer_start, sentence_end(text, borrowed.end(), ceiling)),
                "borrowed",
            )
        elif opening and (
            row := re.compile(
                r"[ \t\xa0]*(?::|[–—]|-(?=\s)|\t|\n+(?=[ \t]*(?:means|the|an?|any|all)\b))\s*(?=\w)"
            ).match(text, last.outer_end)
        ):
            if _signature(text, first.outer_start):
                return
            if (
                _in_definitions(text, outline, first.outer_start)
                or ":" in row[0]
                or _neighbours_are_rows(text, items, quotes, first_index + len(items))
            ):
                self._add(
                    items, "row", (first.outer_start, sentence_end(text, row.end(), ceiling)), "row"
                )


def _names_a_part(text: str, pos: int) -> bool:
    """Whether the words before a bracket cite an attachment or a clause."""
    return bool(
        re.search(
            r"\b(?:exhibit|schedule|annex|appendix|attachment|section|clause|article|paragraph)"
            r"\s+[\w.()-]{1,14}\s*\(\s*[\"“'‘]\s*$",
            text[max(0, pos - 50) : pos],
            re.I,
        )
    )


# Annex "B" is a map of the site.
_PART_NAME = re.compile(r"[A-Z]{1,2}|[A-Z]?[-.]?\d{1,3}[A-Za-z]?")
_PART_BEFORE = re.compile(
    r"\b(?:exhibit|schedule|annex(?:ure)?|appendix|attachment|part|form|table|figure|plan|drawing|lot|zone)"
    r"\s+[\"“'‘]\s*\Z",
    re.IGNORECASE,
)
_CODE = re.compile(r"[A-Z]{2,4}")
_CODE_IN_BRACKETS = re.compile(r"\(([A-Z]{2,4})\)")
_CODE_NEXT = re.compile(r"\)\s*(?:[;,]|(?:[;,]\s*)?\band\b)\s*[^();.\n]{2,60}\(([A-Z]{2,4})\)")
_SHORT_NAME = re.compile(r"(?=(?:.*[A-Z]){2})[A-Z][A-Za-z\d]{1,7}")


def _without_codes(text: str, found: list[Found]) -> list[Found]:
    """Leave out "Eastmere Central (EM); Marlow Bridge (MB)": codes in a list that nothing uses."""
    plain = [f for f in found if f.rule == "bracket-unquoted" and _CODE.fullmatch(f.term)]
    if not plain:
        return found
    listed: set[int] = set()
    group: list[int] = []
    for m in _CODE_IN_BRACKETS.finditer(text):
        group.append(m.start(1))
        if _CODE_NEXT.match(text, m.end(1)):
            continue
        # "Marlow Bridge (MB)" has the letters of its name, "Eastmere Central (EM)" has not.
        if any(not _abbreviates(text, at - 1, text[at : text.index(")", at)]) for at in group):
            listed.update(group)
        group = []
    uses = Occurrences(text).count
    codes = {f.start for f in plain if f.start in listed and not uses(f.term, f.end)}
    return [f for f in found if f.start not in codes]


def _after_titles(text: str, low: int, item: Found) -> int:
    """Start the meaning of "Yearly Lake Charge (YLC)" below the titles that stand over it."""
    if item.kind != "inline" or not _SHORT_NAME.fullmatch(item.term):
        return low
    line = text.rfind("\n", low, item.start) + 1
    if line <= low or not (
        _abbreviates(text[line : item.start], item.start - line, item.term)
        or _shortens(text[line : item.start], item.start - line, item.term)
    ):
        return low
    over = text[low : line - 1].rsplit("\n", 1)[-1].strip()
    stop = text.find("\n", item.start)
    here = text[line : stop if stop >= 0 else len(text)].strip()
    first = here.split(maxsplit=1)[0]
    # A wrapped line is about as long as the others. A title is a short line, and
    # the first word below it would have fitted on it.
    if first[0].isupper() and over[-1:].isalnum() and len(over) + len(first) < 0.7 * len(here):
        return line + len(text[line:]) - len(text[line:].lstrip()) if text[line].isspace() else line
    return low


def find_definitions(text: str, outline: Outline, emphasis: Iterable[Range] = ()) -> list[Found]:
    """Return every definition in the text, in order.

    ``emphasis`` is the bold or underlined ranges, where a reader knows them.
    Some contracts mark defined terms that way and use no quotation marks.
    """
    finder = _Finder(text, outline)
    finder.run()
    found, taken = finder.found, finder.taken
    found += _unquoted_brackets(text, finder.brackets, taken)
    found += _plain(text, outline, taken)
    found += _announced_plain(text, taken | {f.start for f in found})
    found += _key_terms(text, taken)
    found += _emphasised(text, outline, emphasis, taken)
    found.sort(key=lambda f: (f.start, f.end))
    out: list[Found] = []
    bodies = {f.term: f.body for f in found if f.kind == "means"}
    known = Counter(f.term for f in found)
    # Exhibit 3 ("Price List") gives the title of the exhibit, if the term is defined elsewhere.
    found = [
        f
        for f in found
        if not (f.rule == "bracket" and known[f.term] > 1 and _names_a_part(text, f.start))
        and not (_PART_NAME.fullmatch(f.term) and _PART_BEFORE.search(text[: f.start][-30:]))
    ]
    found = _without_codes(text, found)
    for item in found:
        low, high = bodies.get(item.term, (0, 0))
        if item.rule == "called" and low <= item.start < high:
            continue  # the definition mentions its own term
        if not out or item.start >= out[-1].end:
            low, high = item.body
            while low < high and text[low].isspace():
                low += 1
            while high > low and text[high - 1].isspace():
                high -= 1
            item.body = (_after_titles(text, low, item), high)
            out.append(item)
    return out


_FEW: Final = 40
_IN_WORD: Final = re.compile(r"(?<=\w)")


class Occurrences:
    """Counts how often a term is written, without reading the text again each time."""

    def __init__(self, text: str, but: re.Pattern[str] | None = None) -> None:
        self._text = text
        self._but = but
        self._places: dict[str, list[int]] | None = None
        self._known: dict[str, list[int]] = {}

    def count(self, term: str, after: int = 0) -> int:
        """Return the number of places from ``after`` on, except where ``but`` matches behind."""
        if term not in self._known:
            self._known[term] = self._find(term)
        found = self._known[term]
        return len(found) - bisect_left(found, after)

    def _starts(self, term: str) -> Iterable[int]:
        """Return where the first word of a term stands, as a whole word."""
        head = re.match(r"\w+", term)
        if head is None:
            return
        if len(self._known) < _FEW:
            at = self._text.find(term)
            while at >= 0:
                if not _IN_WORD.match(self._text, at):
                    yield at
                at = self._text.find(term, at + 1)
            return
        # With many terms it is faster to list all words once.
        if self._places is None:
            self._places = {}
            for m in re.finditer(r"\w+", self._text):
                self._places.setdefault(m[0], []).append(m.start())
        yield from self._places.get(head[0], [])

    def _find(self, term: str) -> list[int]:
        found = []
        for start in self._starts(term):
            end = start + len(term)
            behind = self._text[end : end + 1]
            if (
                self._text.startswith(term, start)
                and not (behind.isalnum() or behind == "_")
                and not (self._but and self._but.match(self._text, end))
            ):
                found.append(start)
        return found


def _bracket_terms(text: str, start: int, end: int, items: list[_Quote]) -> list[_Quote]:
    """Return the quoted words in ``(... "X" ...)`` that the bracket defines."""
    lead = text[start + 1 : items[0].outer_start]
    if _NOT_DEFINED.search(lead) or _SEE_PART.search(lead):
        return []
    tail = text[items[-1].outer_end : end]
    if _VERB.match(tail.lstrip(" ,")) and len(tail) > 30:
        return []  # a full definition that happens to stand in brackets
    good = bool(_LEAD_OK.search(" " + lead)) and (
        len(lead) < 60
        or bool(_CALLED.search(lead))
        or bool(re.search(r"\b(?:the|an?|collectively|each|as|together)[\s,]*$", lead, re.I))
    )
    if not good and not _CALLED.search(lead):
        return []
    if re.match(r"\s*[\w,]", tail) and not re.match(
        r"[\s,]*(?:and|or|as|in\s+(?:the\s+)?(?:singular|plural)|if|which|with|when|for|and/or"
        r"|collectively|individually|together|respectively|herein|here|being|under|each|unless"
        r"|to|of|it\s+being|provided|where|but|is|are|shall|will|including|subject|a|an|the"
        r"|such)\b",
        tail,
        re.I,
    ):
        return []
    out = [items[0]]
    for before, q in pairwise(items):
        between = text[before.outer_end : q.outer_start]
        if len(between) > 140 or _NOT_DEFINED.search(between):
            break
        if not _LEAD_OK.search(" " + between) and not _CALLED.search(between):
            break
        out.append(q)
    return out


def _unquoted_brackets(text: str, brackets: dict[int, int], taken: set[int]) -> list[Found]:
    """Definitions in brackets whose quotation marks are missing, or missing on one side.

    A bracket with half its marks was meant as a definition. One with none
    counts when the words before it say so, and a bare name in brackets only
    when the contract keeps doing it or the letters abbreviate what is before.
    """
    sure: list[Found] = []
    led: list[Found] = []
    bare: list[Found] = []
    quoted = plain = repeated = 0
    shortened: set[str] = set()
    uses = Occurrences(text).count
    for start, end in sorted(brackets.items()):
        inner = text[start + 1 : end]
        if len(inner) > 160 or _IN_TITLE.match(text, end + 1):
            continue
        if any(t in taken for t in range(start, end)):
            quoted += 1
            continue
        m = _LOOSE_BRACKET.fullmatch(inner.strip())
        if m is None or not _is_term(m["term"]) or _BRACKET_NOISE.match(m["term"]):
            continue
        at = start + 1 + len(inner) - len(inner.lstrip()) + m.start("term")
        body = (sentence_start(text, start), end + 1)
        item = Found(
            " ".join(m["term"].split()),
            at,
            at + len(m["term"]),
            "inline",
            body,
            "bracket-unquoted",
            (1 << 22) + start,
        )
        if m["open"] or m["close"] or _GATHERS.search(m["lead"]):
            sure.append(item)
        elif _after_party(text, start) and uses(m["term"]) > 1:
            sure.append(item)  # "Acme Limited, a company registered in England (Supplier)"
            plain += bool(m["lead"])
        elif _CITED_PART.search(text[max(0, start - 40) : start]):
            continue
        elif m["lead"]:
            led.append(item)
        elif _repeats(text, start, m["term"]) and uses(m["term"], end) > 2:
            sure.append(item)
            repeated += 1
        elif _abbreviates(text, start, m["term"]) or (
            _shortens(text, start, m["term"])
            and uses(m["term"], end) > 0
            and m["term"] not in shortened
            and not (_PARTY.match(text, end + 2) and uses(m["term"], end) < 3)
        ):
            sure.append(item)
            shortened.add(m["term"])
        else:
            bare.append(item)
    if (
        led and len(led) + plain >= 3 and len(led) + plain > quoted
    ):  # this contract defines its terms so
        sure += led
        sure += [f for f in bare if uses(f.term) > 2]
        return sure
    sure += [
        f
        for f in led
        if re.search(r"\b(?:the|each an?)\s{1,4}$", text[f.start - 12 : f.start], re.IGNORECASE)
        and uses(f.term) > 1
    ]
    again = [f for f in bare if uses(f.term, f.end) > 0 and text[f.start - 2].isspace()]
    if len(again) + repeated >= 3 and len(again) + repeated > 2 * quoted:
        sure += again
    return sure


_BRACKET_NOISE = re.compile(
    r"(?:[A-Z]|[IVXL]+|Seal|SEAL|Signature|Print(?:ed)?|Name|Title|Date|Address|City|State"
    r"|Section|Article|Clause|Schedule|Exhibit|Annex|Appendix|Page|See|Note|If|In|For|Including"
    r"|USD?|EU|EC|EEC|GMT|EST|PST"
    r"|Inc|Rev|Continued|January|February|March|April|May|June|July|August|September|October"
    r"|November|December)\b",
    re.IGNORECASE,
)


_PARTY = re.compile(
    r"\b(?:limited|ltd|plc|llp|llc|inc|corp(?:oration)?|company|partnership|gmbh|incorporated"
    r"|registered|organi[sz]ed|whose|residing|resident)\b",
    re.IGNORECASE,
)


def _after_party(text: str, pos: int) -> bool:
    """Whether the bracket at ``pos`` closes the description of a company or a person."""
    if pos > 8000:
        return False
    line = text[max(0, pos - 500) : pos].rsplit("\n", 1)[-1]
    if not re.search(r"[;.)]?\s*(?:and|or)?\s*(?:\n|$)|\.", text[pos + 1 : pos + 80]):
        return False
    return bool(_PARTY.search(line)) and bool(
        re.match(r"\s*(?:\(?(?:\d{1,2}|[a-z])[.)]\s*)?(?:[A-Z][\w&’'-]*[\s,.]+){2}", line)
    )


# "the Employment Protection (Consolidation) Act 1978"
_IN_TITLE = re.compile(r"\s+(?:(?:[A-Z][\w’'-]+|and|of)\s+){0,4}(?:Act|Order|Regulations|Rules)\b")
# A term with no quotation marks, but words that can only introduce one
_CALLED_PLAIN = re.compile(
    r"\b(?:here(?:in)?after\s+(?:be\s+)?(?:referred\s+to(?:\s+in\s+this\s+\w+)?,?\s+as|called"
    r"|known\s+as|the)|(?:shall|will)\s+be\s+(?:referred\s+to(?:,?\s+in\s+this\s+\w+)?,?\s+as"
    r"|called|known\s+as)|to\s+be\s+known\s+as"
    r"|referred\s+to\s+(?:in\s+th(?:is|ese)\s+[A-Z]\w+|here(?:in)?after)\s+as)[\s:]+"
    r"(?:(?:(?P<the>the)|an?|collectively|individually)\s+)*"
    r"(?P<term>[A-Z][\w’'&/.-]*(?:[ \xa0](?:(?:of|and|for|in)[ \xa0])?[A-Z][\w’'&/.-]*){0,6}"
    r"|(?<=\bthe\s)[a-z][\w-]*(?:[ ][a-z][\w-]*){0,3}(?=[.;,)]))"
)
# "the term duty includes any taxes"
_TERM_PLAIN = re.compile(
    r"\bthe\s+(?:term|expression)\s+(?P<term>[A-Za-z][\w-]*(?:[ ][\w-]+){0,3}?)\s+"
    r"(?P<verb>means?|includes?|refers\s+to|shall\s+(?:mean|include))\b"
)


def _announced_plain(text: str, taken: set[int]) -> list[Found]:
    """Find "hereinafter called the Customer" and "the term duty includes", with no quotes."""
    out: list[Found] = []
    for m in _CALLED_PLAIN.finditer(text):
        start = m.start("term")
        term = m["term"]
        if term.count(".") == 1:
            term = term.rstrip(".")
        if start not in taken and _is_term(term) and not _BRACKET_NOISE.fullmatch(term):
            body = (sentence_start(text, m.start()), start + len(term))
            group = (1 << 24) + start
            out.append(Found(term, start, start + len(term), "inline", body, "called-plain", group))
    for m in _TERM_PLAIN.finditer(text):
        start, end = m.span("term")
        if start not in taken:
            kind: DefinitionKind = "includes" if "include" in m["verb"] else "means"
            body = (start, sentence_end(text, m.end(), len(text)))
            out.append(Found(m["term"], start, end, kind, body, "term-plain", (1 << 24) + start))
    return out


def _repeats(text: str, pos: int, term: str) -> bool:
    """Whether "(Commission)" picks up words that stand before it: "the Commerce Commission"."""
    after = text[pos + len(term) + 2 : pos + len(term) + 10]
    if not text[pos - 1 : pos].isspace() or not re.match(
        r"[ \t]*(?:[.;\r\n]|,(?!\s*(?:Inc|L|P\.))|$)", after
    ):
        return False  # a name goes on: "Acme (Canada), Inc."
    if re.search(r"\b(?:Act|Regulations?|Rules|Code|Order)\s+$", text[max(0, pos - 14) : pos]):
        return False  # "the Securities Act (Ontario)"
    before = set(re.findall(r"\w+", text[max(0, pos - 160) : pos].lower()))
    return len(term) > 3 and all(w in before for w in re.findall(r"\w+", term.lower()))


def _abbreviates(text: str, pos: int, short: str) -> bool:
    """Whether "NCS" stands behind "Northgate Cedar Supply"."""
    if act := re.fullmatch(r"([A-Z]{2,5}) Act", short):  # Occupational Safety and Health Act
        pos -= 4 if re.search(r"\bAct\s*$", text[max(0, pos - 6) : pos]) else 0
        short = act[1]
    elif re.fullmatch(r"[A-Z][of][A-Z]{1,2}", short):  # Department for Transport (DfT)
        short = short.upper()
    if not (2 <= len(short) <= 6 and short.isalpha() and short.isupper()):
        return False
    initials = "".join(
        w[0] for w in re.findall(r"[A-Za-z][\w’']*", text[max(0, pos - 90) : pos]) if w[0].isupper()
    )
    words = re.findall(r"[A-Za-z]+", text[max(0, pos - 90) : pos])
    every = "".join(w[0] for w in words[-len(short) :]).upper()
    return short in initials[-len(short) - 3 :] or short == every


def _shortens(text: str, pos: int, short: str) -> bool:
    """Whether "HS2" or "WAFB" picks letters, in order, from "High Speed Two" or "Warbucks AFB"."""
    if not re.fullmatch(r"(?=(?:.*[A-Z]){2})[A-Z][A-Za-z\d]{1,7}", short):
        return False
    before = text[max(sentence_start(text, pos), pos - 90) : pos]
    letters = re.sub(r"\d", "", short).lower()
    for m in re.finditer(rf"\b{short[0]}", before):
        rest = iter(before[m.start() :].lower())
        if all(c in rest for c in letters):
            return re.search(rf"\b{re.escape(short)}\b", before) is None
    return False


def _denied(text: str, pos: int) -> bool:
    """Whether it says that something is not the term: "none of these shall be a "Loss""."""
    before = text[max(sentence_start(text, pos), pos - 260) : pos]
    return bool(
        re.search(
            r"(?:\b(?:none|neither|nor|no(?!\s+(?:later|less|more|longer)))\b[^\"“.;]{0,120}"
            r"\b(?:be|constitutes?)|\bnot\s+(?:be|constitute))\b[^\"“]{0,40}$",
            before,
            re.I | re.S,
        )
    )


def _continues_list(text: str, quotes: list[_Quote], i: int, taken: set[int]) -> bool:
    """Return the "Parties" in: each called a "Party" and collectively as the "Parties"."""
    if i == 0 or quotes[i - 1].start not in taken:
        return False
    between = text[quotes[i - 1].outer_end : quotes[i].outer_start]
    return len(between) < 60 and bool(
        re.fullmatch(
            r"[\s,]*(?:and|or)[\s,]+(?:(?:collectively|individually|together|jointly|each|as"
            r"|the|an?|to)[\s,]+)+",
            between,
            re.I,
        )
    )


# The "Trigger Date" of this Agreement as used herein shall be ...
_OF_THIS = re.compile(
    r"\s+(?:of|under|for)\s+(?:this|the)\s+(?:Agreement|Contract|Lease|Deed|Licen[cs]e|Plan)(?:,?\s+as\s+used\s+(?:herein|in\s+this\s+\w+),?)?"
    r"\s+(?=(?:shall|will|is|are|means?)\b)"
)
# The rest of a sentence that goes on after (the "Price"): "shall be ten dollars"
_GOES_ON = re.compile(
    r"\s*,?\s*(?:(?:(?:shall|will)\s+)?(?:means?|equals?)|(?:shall|will)\s+be"
    r"(?=\s+(?:(?:the|an?)\b|equal|calculated|determined|US|USD|EUR|GBP|[$£€\d]"
    r"|(?:one|two|three|four|five|six"
    r"|seven|eight|nine|ten|twenty|thirty|fifty)\b)))\b",
    re.IGNORECASE,
)
_NEXT_ITEM = re.compile(
    r"\s*(?:\([a-z\d]{1,4}\)|[a-z\d]{1,3}[.)])\s(?!\s*[“\"])"  # not (b) “Company” means
    r"|[ \t]*\r?\n\s*(?=[a-z]{2})(?!references\b|the\s+term|and\s+[“\"])"  # items with no label
)


def _verb_after_aside(text: str, pos: int) -> re.Match[str] | None:
    """Find the verb after a long aside: "Losses", in relation to any claim ..., means."""
    if m := _OF_THIS.match(text, pos):
        return _VERB.match(text, m.end())
    window_end = min(len(text), pos + 260)
    if not re.compile(r"\s*[,(]|\s+(?:as|when|with|for|in|of|used|or)\b").match(text, pos):
        return None
    stop = _SENTENCE_END.search(text, pos, window_end)
    window_end = min(window_end, stop.start() if stop else window_end)
    quote = re.compile('["“]').search(text, pos, window_end)
    window_end = quote.start() if quote else window_end
    m = re.compile(
        r"[\s,)](?=(?:shall\s+|will\s+)?(?:means?|have\s+the\s+meanings?|has\s+the\s+meaning)\b)"
    ).search(text, pos, window_end)
    return _VERB.match(text, m.end()) if m else None


def _opens(text: str, pos: int, outline: Outline) -> bool:
    """Whether this is the first thing in its line, sentence or clause."""
    before = text[max(0, pos - 40) : pos]
    if re.search(
        r"(?:^|\n)[\s\xa0•·*\-–—o]*(?:the\s+(?:term|word|phrase|expression)s?\s+)?$",
        before if pos > 40 else "\n" + before,
        re.I,
    ):
        return True
    if re.search(r"[.;:]\s*(?:the\s+(?:term|word|phrase|expression)s?\s+)?$|\s{2}$", before, re.I):
        return True
    clause = outline.at(pos)
    return clause is not None and not text[clause.label_end : pos].strip(" \t\n\r\xa0.:-–—")


def _accept_verb(text: str, verb: re.Match[str], named: bool, opening: bool, first: _Quote) -> bool:
    word = " ".join(verb[0].lower().split())
    if verb["means"] and not re.search(
        r"\b(?:means?|refers? to|denotes?|comprises?|to mean|defined as)\b", word
    ):
        # "shall be" and "is" are weak on their own: "The "Term" shall be the period ..."
        article = re.search(
            r"(?:^|[.;:\n)]\s*|\s{2}|\bhereof,\s+|\bAgreement,\s+)(?:the|an?)\s+$",
            text[max(0, first.outer_start - 40) : first.outer_start],
            re.I,
        )
        if first.end - first.start == 1 and text[first.start].isalpha():
            return True  # “t” is the number of months, in a formula
        return named or ((opening or article is not None) and text[first.start].isupper())
    if verb["includes"] or verb["excludes"]:
        return named or opening or text[first.start : first.end][:1].isupper()
    if verb["pointer"] and not re.search(r"meaning|definition|defined|accordingly", word):
        return named or opening
    return True


def _bracket_end(text: str, start: int, pos: int) -> int:
    """End of a definition in brackets, which may go on: (the "Price") shall be ten dollars."""
    if _GATHERS.search(text, start, pos) or not _GOES_ON.match(text, pos):
        return pos
    return sentence_end(text, pos, len(text))


def _through_list(text: str, pos: int, end: int, ceiling: int) -> int:
    """Go on to the end of a list whose items stand on lines of their own."""
    while (
        end - pos < 4000
        and re.search(r"[;:]$|[;,]\s*(?:and|or)$", text[max(pos, end - 6) : end])
        and (m := _NEXT_ITEM.match(text, end, min(ceiling, end + 40)))
        and (after := sentence_end(text, m.end(), ceiling)) > end
    ):
        end = after
    return end


def _body_end(text: str, pos: int, floor: int, ceiling: int, outline: Outline) -> int:
    """End of a definition: its sentence, or its clause when the meaning is a list."""
    end = _through_list(text, pos, sentence_end(text, pos, ceiling), ceiling)
    here = outline.at(floor)
    if here is not None:
        kids = [
            c for c in outline.children.get(here.id, []) if c.marks and floor < c.start <= end + 3
        ]
        if kids:
            last = [
                c for c in outline.children.get(here.id, []) if c.start >= kids[0].start and c.marks
            ][-1]
            return max(end, sentence_end(text, last.label_end, min(last.end, ceiling)))
    return end


def _signature(text: str, pos: int) -> bool:
    """Whether this is a label in a signature block."""
    return (
        len(
            re.findall(
                r"\b(?:By|Name|Title|Signature|Signed|Date)\s*:|_{5,}|/s/",
                text[max(0, pos - 200) : pos + 300],
                re.I,
            )
        )
        >= 2
    )


def _in_definitions(text: str, outline: Outline, pos: int, *, strict: bool = False) -> bool:
    title = _DEFINITIONS_ONLY if strict else _DEFINITIONS_TITLE
    return any(
        c.heading and title.search(text[c.heading[0] : c.heading[1]])
        for c in outline.chain(outline.at(pos))
    )


def _announced(text: str, outline: Outline, pos: int) -> bool:
    """Whether a clause called "Interpretation" says that definitions follow."""
    return _in_definitions(text, outline, pos) and any(
        re.search(r"\bdefinitions?\b|\bfollowing\b", text[c.start : min(pos, c.start + 300)], re.I)
        for c in outline.chain(outline.at(pos))[:2]
    )


def _neighbours_are_rows(text: str, items: list[_Quote], quotes: list[_Quote], after: int) -> bool:
    if after >= len(quotes):
        return False
    here = text[items[-1].outer_end : items[-1].outer_end + 3].strip()[:1]
    there = text[quotes[after].outer_end : quotes[after].outer_end + 3].strip()[:1]
    return (
        here == there
        and here in {":", "–", "—", "-"}
        and re.search(r"[.;]\s*$", text[items[-1].outer_end : quotes[after].outer_start])
        is not None
    )


# "Grant is the amount payable each year", in a clause of definitions
_IS_THE = re.compile(
    r"(?:^|(?<=\n))[ \t\xa0]*(?P<term>[A-Z][\w’'&/-]*"
    r"(?:[ ](?:(?:of|and|in|for)[ ])?[A-Z][\w’'&/-]*){0,5})"
    r"[ ]is[ ](?:the|an?|any|all|each|those)[ ]"
)
_COMMON_OPENERS = re.compile(
    r"(?:Source|This|That|There|The|It|In|If|Any|No|By|Such|Said|Nothing|Each|All|For|Which|What|Neither)\b"
)


def _begins(text: str, pos: int, outline: Outline) -> bool:
    """Whether a sentence begins here, and not just a line."""
    if re.search(r"(?:^|[.;:])\s*$", text[max(0, pos - 20) : pos]):
        return True
    clause = outline.at(pos)
    return clause is not None and not text[clause.label_end : pos].strip(" \t\n\r\xa0.:-–—")


def _starts_entry(text: str, outline: Outline, pos: int) -> bool:
    """Whether a line opens an entry in a list of definitions, and is no broken line or item."""
    clause = outline.at(pos)
    if clause is None or clause.marks:
        return False
    before = text[:pos].rstrip(" \t\r\n\xa0")
    title = clause.heading is not None and len(before) == clause.heading[1]
    return title or before[-1:] == "."


def _entries_with_is(text: str, outline: Outline, taken: set[int]) -> list[Found]:
    """Find "Grant is the amount payable each year" among other definitions."""
    out: list[Found] = []
    for m in _IS_THE.finditer(text):
        start, end = m.span("term")
        if (
            start not in taken
            and not _COMMON_OPENERS.match(m["term"])
            and _in_definitions(text, outline, start, strict=True)
            and _starts_entry(text, outline, start)
        ):
            clause = outline.at(start)
            ceiling = clause.end if clause else len(text)
            body = (start, _body_end(text, m.end(), start, ceiling, outline))
            out.append(Found(m["term"], start, end, "means", body, "plain", (1 << 25) + start))
    return out


def _plain(text: str, outline: Outline, taken: set[int]) -> list[Found]:
    """Definitions with no quotation marks, only where a clause or line begins."""
    out: list[Found] = []
    group = 1 << 20
    for v in _PLAIN_VERB.finditer(text):
        low = max(0, v.start() - 180)
        clause = outline.at(v.start())
        if clause is not None and low < clause.label_end < v.start():
            low = clause.label_end
        m = _PLAIN.search(text[low : v.start()]) or (
            _LOWER.search(text[low : v.start()]) if v[0].startswith("means") else None
        )
        if m is None:
            continue
        verb, start = v[0], low + m.start("term")
        term = m["term"].strip()
        if title := re.match(r".*[a-z]{3}\.[ \xa0]+(?=[A-Z])", term):
            start += title.end()  # "7. Price. The Option Price shall equal"
            term = term[title.end() :]
        if start in taken or start + 1 in taken:
            continue
        opening = start
        article = re.match(r"(?:The|A|An)[ \xa0](?=[A-Z])", term)
        if article:
            start += article.end()
            term = term[article.end() :]
        if _COMMON_OPENERS.match(term) or not _opens(text, opening, outline):
            continue
        if "equal" in verb and not _begins(text, opening, outline):
            continue
        if verb.endswith("mean") and " " not in verb and not term.endswith("s"):
            continue
        group += 1
        ceiling = clause.end if clause else len(text)
        kind: DefinitionKind = (
            "pointer" if "meaning" in verb or "defined" in verb or "specified" in verb else "means"
        )
        out.append(
            Found(
                term,
                start,
                start + len(term),
                kind,
                (start, _body_end(text, v.end(), start, ceiling, outline)),
                "plain",
                group,
            )
        )
    out += _entries_with_is(text, outline, taken)
    done = {f.start for f in out}
    for m in _ROW.finditer(text):
        start, end = m.span("term")
        if (
            start in taken
            or start in done
            or not (
                _in_definitions(text, outline, start, strict=True)
                or (":" in m["sep"] and _announced(text, outline, start))
            )
        ):
            continue
        if any(c.start <= start < c.label_end for c in outline.chain(outline.at(start))):
            continue
        if (
            _signature(text, start)
            or _DEFINITIONS_TITLE.fullmatch(m["term"].strip())
            or (_COMMON_OPENERS.match(m["term"]) and " " not in m["term"])
        ):
            continue
        clause = outline.at(start)
        if (
            clause is not None
            and clause.heading
            and clause.heading[0] <= start < clause.heading[1]
            and ":" not in m["sep"]
            and "\t" not in m["sep"]
        ):
            continue
        group += 1
        ceiling = clause.end if clause else len(text)
        out.append(
            Found(
                m["term"],
                start,
                end,
                "row",
                (start, sentence_end(text, m.end(), ceiling)),
                "row",
                group,
            )
        )
    return out


_KEY_TERM = re.compile(
    r"(?<![\w.])(?P<term>[A-Z][\w’'&/-]{0,60}(?:[ \xa0](?:(?:of|and|or|the|to|for|per|in|on|by|with"
    r"|&)[ \xa0])?[A-Za-z][\w’'&/-]{0,60}){0,5})[ \xa0]?:(?=\s)"
)


def _key_terms(text: str, taken: set[int]) -> list[Found]:
    """Find a table of key terms, such as "Holder: J. Smith   Issue Date: 30 April".

    Nothing marks where one value stops and the next name starts, so the name
    is the longest run of words before the colon that the contract uses again.
    """
    counter = Occurrences(text, but=re.compile(r"\s?:"))
    runs: list[list[tuple[int, int, int]]] = []
    last = -1000
    for m in _KEY_TERM.finditer(text):
        if m.start() - last > 250:
            runs.append([])
        last = m.end()
        if re.match(r"\s*(?:means?|shall|refers?)\b", text[m.end() : m.end() + 12]):
            continue
        cut = re.search(
            r"[\w:.,)] $", text[max(0, m.start() - 2) : m.start()]
        )  # a value runs into the next name
        for word in re.finditer(r"(?<![\w’'&/-])[A-Z]", m["term"]):
            start = m.start("term") + word.start()
            term = text[start : m.end("term")]
            if (
                len(term) < 3
                or _KEY_NOISE.match(term)
                or re.search(
                    r"\b(?:the|of|an?|this|exhibit|schedule|if\s+to|for)\s+$",
                    text[max(0, start - 12) : start],
                    re.I,
                )
            ):
                continue
            if start > m.start() and not (
                cut or term.isupper() != text[m.start() : start].isupper()
            ):
                break  # part of a longer name
            if counter.count(term, m.end()) >= 2:
                runs[-1].append((start, m.end("term"), m.end()))
                break
    out: list[Found] = []
    for run in runs:
        if len(run) < 3 or len({text[a:b] for a, b, _ in run}) < len(run):
            continue
        for (start, end, value), after in zip_longest(run, run[1:]):
            if start in taken or _signature(text, start):
                continue
            stop = sentence_end(text, value, min(after[0] if after else len(text), end + 600))
            out.append(
                Found(
                    text[start:end],
                    start,
                    end,
                    "row",
                    (start, max(stop, value)),
                    "key-term",
                    (1 << 23) + start,
                )
            )
    return out


_KEY_NOISE = re.compile(
    r"(?:By|Name|Title|Date|Address|Attention|Attn|Phone|Telephone|Tel|Fax|Facsimile|E-?mail"
    r"|Source|Re|To|From|Cc|Note|Notes|Exhibit|Schedule|Annex|Appendix|Article|Section|WHEREAS"
    r"|Whereas|Table|Witness|WITNESSETH|Recitals|Background)\b",
    re.IGNORECASE,
)


# "Schedule 17 (" and the "4 (" of "Clauses 3 (Warranties), 4 (Term)"
_CITED_TITLE = re.compile(
    r"(?:\b(?:clause|section|article|paragraph|part|schedule|exhibit|annex|appendix|condition)s?\s+"
    r"[\w.]+|(?<![\w,.])\d{1,3}(?:\.\d{1,3})*|\([a-z\d]{1,4}\))\s*\(\s*[“\"‘]?$",
    re.IGNORECASE,
)


def _emphasised(
    text: str, outline: Outline, emphasis: Iterable[Range], taken: set[int]
) -> list[Found]:
    """Terms set in bold and followed by "means", a colon or a tab."""
    out: list[Found] = []
    group = 1 << 21
    for low, high in emphasis:
        start, end = low, high
        while start < end and (text[start].isspace() or text[start] in _OPEN):
            start += 1
        while end > start and (text[end - 1].isspace() or text[end - 1] in ":,”\"’'"):
            end -= 1
        term = text[start:end]
        if start in taken or not term or len(term) > 100 or not _is_term(term):
            continue
        if text[max(0, low - 1) : low] == "[" or _CITED_TITLE.search(text, max(0, low - 60), low):
            continue  # a drafting note, or "Schedule 17 (**Governance**)"
        clause = outline.at(start)
        ceiling = clause.end if clause else len(text)
        after = _ASIDE.match(text, end, min(len(text), end + 200))
        verb = _VERB.match(text, after.end()) if after else None
        group += 1
        bracket = re.search(
            r"\((?:(?:the|an?|each|together|collectively|and)[\s,]+)*$",
            text[max(0, start - 40) : start],
            re.I,
        )
        if verb and _opens(text, start, outline) and re.search(r"mean|includ|defin", verb[0]):
            kind: DefinitionKind = (
                "pointer"
                if verb["pointer"]
                else "includes"
                if verb["includes"] or verb["excludes"]
                else "means"
            )
            out.append(
                Found(
                    term,
                    start,
                    end,
                    kind,
                    (start, sentence_end(text, verb.end(), ceiling)),
                    "emphasis",
                    group,
                )
            )
        elif bracket and re.match(r"\s*\)", text[end : end + 3]):
            out.append(
                Found(
                    term,
                    start,
                    end,
                    "inline",
                    (sentence_start(text, start), end),
                    "emphasis",
                    group,
                )
            )
        elif (
            _in_definitions(text, outline, start)
            and _opens(text, start, outline)
            and re.match(r"\s*(?::|\t)", text[end : end + 4])
        ):
            out.append(
                Found(
                    term,
                    start,
                    end,
                    "row",
                    (start, sentence_end(text, end + 1, ceiling)),
                    "emphasis",
                    group,
                )
            )
    return out
