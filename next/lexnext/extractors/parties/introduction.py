# SPDX-License-Identifier: MIT
# ruff: noqa: E501, PLR0915, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading the parties from the opening of a contract."""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise

from .legal_forms import ENTITY_TYPE_RE, FORM_RE, GOVERNMENT_RE, strip_form
from .names import BLANK_RE, PERSON_RE, has_form, looks_organisational, read_name
from .places import COUNTRIES, PLACE, place_code
from .records import Alias, PartyKind, Value
from .roles import is_role, only_role

_ENTRY = re.compile(
    r"(?i)(?=[\t abeimtp])\b(?:b\s+e\s+t\s+w\s+e\s+e\s+n|by\s+and\s+(?:between|among|amongst)|by\s+and\s+(?:between|among)\s+and\s+among|(?:between|among|amongst)(?:\s+(?:and\s+among|the\s+following(?:\s+parties)?))?"
    r"|entered\s+into\s+by|is\s+made\s+by|made\s+by|(?:the\s+)?parties\s+to\s+(?:this|the)\s+(?:[\w\-]+\s+){0,4}(?:agreement|contract)(?:\s+are)?|(?m:^[ \t]*parties[ \t]*$)|the\s+parties\s*:?|parties\s*:|parties(?=\s*\(?1[).]))(?!\s+(?:the\s+)?parties\b)(?:\s+and\s+between)?(?!\w)\s*:?"
)
_STOP = re.compile(
    r"(?=[\t 1ABDFINPRSWafi\u0130\u0131])(?:\bWHEREAS\b|\bWhereas\b|\bW\s*I\s*T\s*N\s*E\s*S\s*S\s*E\s*T\s*H\b|\bRECITALS?\b|\bRecitals?\b|\bBACKGROUND\b|\bBackground\b(?=\s*[:\n])|\bPREAMBLE\b|\bPRELIMINARY\s+STATEMENTS?\b|\bPremises\b"
    r"|\bNOW,?\s+THEREFORE|\bNow,?\s+therefore|\b(?i:in\s+consideration\s+of|for\s+the\s+purposes?\s+of\s+(?:ensuring|establishing|setting))|\b(?i:it\s+is\s+(?:hereby\s+)?(?:agreed|mutually))|\b(?i:agree(?:s)?\s+as\s+follows)"
    r"|(?<=\n)[ \t]*(?:ARTICLE|Article|SECTION|Section)\s+[1I]\b|(?<=\n)[ \t]*(?:1|I|A)\.?\s+[A-Z][A-Za-z ]{3,40}[.:\n]|\b1\.\s+[A-Z][A-Z]{3,}|\bDEFINITIONS\b)"
)
_QUOTE_OPEN = r"(?:\"|“|”|''|``|‘|’’|(?<![\w])['’])"
_QUOTE_CLOSE = r"(?:\"|”|“|''|’’|’(?!\w)|'(?!\w)|‘)"
_LABEL = re.compile(
    rf"{_QUOTE_OPEN}\s*((?:[A-Za-z0-9]|\.(?=\w))(?:[^\"“”\n]|\n(?![ \t]*\n)){{0,70}}?)\s*[,.;]?\s*(?:{_QUOTE_CLOSE}|(?=\)))"
)
_NOT_LABEL = re.compile(
    r"(?i)^(?:(?:this\s+|the\s+)?(?:\w+\s+){0,3}(?:agreement|contract|amendment|lease|licen[cs]e|addendum|deed)|effective\s+date|execution\s+date|closing\s+date|commencement\s+date|"
    r"signing\s+date|.*\bdate|section\s+\d+|term|products?|services?|(?:common\s+|preferred\s+)?(?:stock|shares?|units?)|warrants?(?:\s+shares?)?|plans?|committee|performance\s+units?|grant\s+\w+|notes?|officers?|program|project|territory|purchase\s+price|name(?:\s+of\s+.*)?|website|site|.*\bact)$"
)
_COLLECTIVE = re.compile(r"(?i)^(?:the\s+)?(?:contracting\s+)?part(?:y|ies)$")
_BARE_ALIAS = re.compile(
    r"\(\s*(?:(?:hereinafter|hereafter|herein|the|referred|called|known|to|as|collectively|individually|also|and)\s*,?\s+)*((?:[A-Z][\w&.\-]*)(?:\s+[A-Z][\w&.\-]*){0,3})(?:(?:\s*,|\s+or|\s+and)\s+(?:you|your|we|us|our)\b){0,3}\s*\)"
)
_UNQUOTED = re.compile(
    r"(?:hereinafter|hereafter|herein)\s+(?:(?:collectively|individually|sometimes|also)\s+)?(?:(?:referred\s+to|called|known|designated)\s+)?(?:as\s+)?(?:the\s+)?([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*){0,3})"
)
# A name after these words belongs to somebody else, who only describes the party.
_RELATION = re.compile(
    r"(?i)(?:\b(?:division|subsidiary|affiliate|affiliates|parent|institution|campus|component|agency|services|unit|member|branch|successor(?:\s+in\s+interest)?|part|shareholders?|stockholders?|behalf|assignee|name|laws|state|bank|benefit|partner|"
    r"trustee|manager|owner|director|officer|president|care|administrator|agent|adviser|advisor)\s+(?:of|for|to)|\b(?:by|through|via|under|formerly(?:\s+known\s+as)?|f/?k/?a|d/?b/?a|a/?k/?a|n/?k/?a|as|c/o|at|in|near|represented\s+by|from|with|dated|its|"
    r"doing\s+business\s+as|trading\s+as|known\s+as|than|within|attn:?|attention:?))\s*(?:the\s+)?$"
)
_FORMER = re.compile(
    r"(?i)(?:formerly(?:\s+known\s+as)?|f/?k/?a|previously(?:\s+known\s+as)?)\s*[\"“]?\s*"
)
_REGISTRATION = re.compile(
    r"(?i)\b(?:(?:company|registered|registration|corporate|entity|business|incorporation|trade\s+register|commercial\s+register)\s*(?:registration\s+)?(?:number|no\.?|nr\.?|n°|nº|#)|"
    r"(?:registered|incorporated)\s+(?:in\s+[\w ]{3,40}\s+)?(?:with|under)\s+(?:company\s+|registered\s+|registration\s+)?(?:number|no\.?)|CRN|ABN|ACN|HRB)\s*:?\s*(?:is\s+)?((?:[A-Z]{1,4}\s?)?\d[\d/\-. ]{2,18}\d[A-Z]?)"
)
_JURISDICTION = [
    re.compile(
        rf"(?i:(?:organi[sz]ed|incorporated|formed|existing|registered|established|constituted|chartered|validly\s+existing)\b[^;()]{{0,90}}?\b(?:laws?|legislation)\s+(?:of|in)\s+(?:the\s+)?((?:(?:State|Commonwealth|Province|Republic|Kingdom)\s+of\s+(?:the\s+)?)?{PLACE}))"
    ),
    re.compile(
        rf"(?i:(?:incorporated|registered|organi[sz]ed|formed|established|domiciled)\s+(?:and\s+\w+\s+)?(?:in|under)\s+(?:the\s+)?((?:(?:State|Commonwealth|Province|Republic|Laws)\s+of\s+(?:the\s+)?)?{PLACE}))"
    ),
    re.compile(
        rf"\b(?i:an?)\s+((?i:State\s+of\s+|Commonwealth\s+of\s+)?(?i:{PLACE}))\s*,?\s+(?:[\w\-]+\s+){{0,3}}?(?={ENTITY_TYPE_RE.pattern.replace('(?i)', '')})",
        re.I,
    ),
    re.compile(
        rf"(?i:(?:corporation|company|partnership|trust|bank)\s+(?:of|in)\s+(?:the\s+)?((?:(?:State|Commonwealth|Province)\s+of\s+)?{PLACE}))"
    ),
    re.compile(
        rf"(?:^|,\s*)(?i:an?\s+)?({PLACE})\s+(?i:{ENTITY_TYPE_RE.pattern.replace('(?i)', '')})"
    ),
]
_ADDRESS_CUE = re.compile(
    r"(?i)(?:\b(?:having|with|whose|maintaining|at|and|has|located|its|a|an|the|their|of|principal|main|primary|registered|corporate|executive|chief|head|current|usual|mailing|business|legal|notice|residence|situated|residing|resident|domiciled)\b[\s,]{0,6}){0,14}"
    r"(?:\b(?:offices?|place\s+of\s+business|places\s+of\s+business|headquarters|address|residence|domicile|seat|located|situated|residing|resident|headquartered|domiciled)\b)"
    r"(?:\s+(?:being|is|are|located|situated|at|in|of|for\s+notice|address|and\s+place\s+of\s+business|for\s+the\s+transaction\s+of\s+business|principally))*\s*(?:at|in|is|of|:|,)?\s*(?:the\s+following\s+address:?\s*)?"
)
_LEADING = re.compile(
    r"(?:(?:\d{1,2}\.){1,3}\d{1,2}\s|\s|,|;|:|\.|&(?=\s)|-{2,}|-(?=\s)|_{3,}(?=\s*\n)|(?:\(?(?:\d{1,2}|[ivx]{1,4}|[a-z]|[A-Z](?<!and [A-Z])(?!\.\s[A-Z]\.\s))[).](?=\s))|(?i:and|between|among|the\s+following|each\s+of|on\s+the\s+one\s+hand|on\s+the\s+other(?:\s+hand)?|parties)\b)+"
)
_BREAK = re.compile(
    r"(?i)(?<=[\s,;)\"”\-])and\s*:?(?:\s|-)+(?:\(?(?:\d{1,2}|[ivx]{1,4}|[a-z](?!(?<=(?-i:and [A-Z]))\.))[).]\s+)?|;\s*|\n\s*(?:\(?(?:\d{1,2}|[ivx]{1,4}|[a-zA-Z])[).]\s+)?|(?<=[\s,;])\(?(?:\d{1,2}|[ivx]{1,4}|[a-z])\)\s+|(?<=\))\s*,?\s*|(?<=[a-z.]),\s+|(?<=[A-Z]{2}),\s+"
)


@dataclass(slots=True)
class Draft:
    """A party being read. Turned into a ``Party`` once the whole contract is seen."""

    name: str | None
    start: int
    end: int
    kind: PartyKind = "company"
    aliases: list[Alias] = field(default_factory=list)
    entity_type: Value | None = None
    jurisdiction: Value | None = None
    address: Value | None = None
    registration_number: Value | None = None
    former_names: list[str] = field(default_factory=list)
    source: str = "introduction"
    score: float = 0.0
    rules_agree: bool | None = None  # set only when a model gave the list
    sure: bool = False  # the text says who it is, so no later check drops it


def clean(value: str) -> str:
    """Collapse the white space that line breaks and columns leave in a value."""
    return re.sub(r"\s+", " ", value).strip()


def _paren_end(text: str, pos: int, limit: int) -> int:
    depth = 0
    for i in range(pos, min(limit, pos + 700)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return min(limit, pos + 1)


def _parens(text: str, start: int, end: int) -> list[tuple[int, int]]:
    out = []
    pos = start
    while (pos := text.find("(", pos, end)) >= 0:
        close = _paren_end(text, pos, end)
        out.append((pos, close))
        pos = max(close, pos + 1)
    return out


def _labels(text: str, start: int, end: int) -> list[tuple[str, int, int]]:
    out = []
    for match in _LABEL.finditer(text, start, end):
        label = (
            clean(match[1]).strip(",.;: ")
            if not re.search(r"\b(?:Inc|Co|Ltd|Corp|L\.P)\.$", match[1])
            else clean(match[1])
        )
        label = re.sub(r"^(?:the|The|THE)\s+", "", label)
        if label.count("(") > label.count(")"):
            continue  # "the Contract(s)", which is no name for a party
        if label and not _NOT_LABEL.match(label) and len(label.split()) <= 6:
            out.append((label, match.start(1) + match[1].find(label.split()[0]), match.end(1)))
    return out


@lru_cache(2)
def find_region(text: str) -> tuple[int, int] | None:
    """Find the passage that introduces the parties."""
    best: tuple[float, int, int] | None = None
    window = min(len(text), 14000)
    stops = [m.start() for m in _STOP.finditer(text, 0, min(len(text), window + 9100))]
    for match in _ENTRY.finditer(text, 0, window):
        start = match.end()
        at = bisect_left(stops, start + 20)
        near = at < len(stops) and stops[at] < start + 9000
        end = stops[at] if near else min(len(text), start + 2500)
        following = _ENTRY.search(text, start + 10, end)
        repeated = bool(
            following and re.match(r"(?i)(?:by\s+and\s+)?(?:between|among)", following[0])
        )
        if following and repeated:
            end = following.start()
        head = text[start : min(end, start + 700)]
        lead = _LEADING.match(text, start, end)
        name = read_name(text, lead.end() if lead else start, end)
        score = 0.0
        if name:
            score += 2 + 2 * has_form(text[slice(*name)]) + bool(BLANK_RE.match(text[slice(*name)]))
        labels = [
            x for x in _labels(text, start, min(end, start + 700)) if not _COLLECTIVE.match(x[0])
        ]
        plain = {
            m[1] for m in _BARE_ALIAS.finditer(text, start, min(end, start + 700)) if is_role(m[1])
        }
        score += min(2, len(labels) + len(plain)) * 1.5
        score += (
            bool(
                re.search(
                    r"(?i)\b(?:corporation|limited\s+liability\s+company|company|laws\s+of|principal\s+place|offices?|located)\b",
                    head,
                )
            )
            * 1.0
        )
        before = text[max(0, match.start() - 260) : match.start()]
        score += (
            bool(
                re.search(
                    r"(?i)\b(?:agreement|contract|deed|amendment|lease|made|entered|dated|effective)\b",
                    before,
                )
            )
            * 1.5
        )
        score -= match.start() / 5000
        score -= repeated
        if (
            (name or len(labels) + len(plain) > 1)
            and score >= 4.5
            and (best is None or score > best[0])
        ):
            best = (score, start, end)
    return (best[1], best[2]) if best else None


# "... Alder ACORN MINING LIMITED a company ...": a list with no commas, or by "parts".
_RUN_ON = re.compile(
    r"(?:(?<=[a-z\d]\s)|\bof\s+the\s+(?:first|second|third|fourth|one|other)\s+part,?\s+(?i:and\s+)?)"
    r"(?=(?!AND\s)(?:[A-Z][A-Z.&'’\-]*\s+){1,8}(?:\([A-Z]+\)\s+)?(?:[A-Z.]+\s+)?an?\s+(?i:company|corporation)\b)"
)


def _candidate_starts(text: str, start: int, end: int) -> list[int]:
    lead = _LEADING.match(text, start, end)
    starts = [lead.end() if lead else start]
    parens = _parens(text, start, end)
    for match in _BREAK.finditer(text, start, end):
        pos = match.end()
        if not any(a < pos < b for a, b in parens):
            lead = _LEADING.match(text, pos, end)
            starts.append(lead.end() if lead else pos)
    starts += [
        m.end()
        for m in _RUN_ON.finditer(text, start, end)
        if not any(a < m.end() < b for a, b in parens)
    ]
    skip = re.compile(r"\(([A-Z][a-z]+)\)\s+(?:\n?\(?\d[.)]\s+)?(?=[A-Z])")
    return sorted(
        {m.end() if (m := skip.match(text, s, end)) and is_role(m[1]) else s for s in starts}
    )


def _sentence_end(text: str, start: int, end: int) -> int:
    """Return where the introducing sentence ends, reading past abbreviations and parentheses."""
    parens = _parens(text, start, end)
    for match in re.finditer(r"\.(?=\s+(?:[A-Z]|\d+\.)|\s*$)", text[start:end]):
        pos = start + match.start()
        if any(a < pos < b for a, b in parens):
            continue
        word = re.search(r"([\w.&/]+)$", text[max(start, pos - 14) : pos])
        token = word[1] if word else ""
        if re.fullmatch(
            r"(?i)(?:.*\.)?\w|inc|co|corp|ltd|llc|no|nos|st|ste|ave|blvd|rd|dr|mr|mrs|ms|jr|sr|dept|bldg|fl|attn|tel|u\.s|n\.?v|s\.a|bhd|sdn|pte|pty|pvt|hwy|pkwy|ln|ct|p\.o|vs|etc|sq|cir|plc|nr|n\.a|cnr",
            token,
        ):
            following = text[pos + 1 : pos + 60].lstrip()
            if not re.match(
                r"(?:The|This|In|Each|For|Unless|Capitalized|On|As|It|Both|Whereas|WHEREAS|Under|Pursuant|If)\b",
                following,
            ):
                continue
        return pos + 1
    return end


def _describe(text: str, draft: Draft, end: int) -> None:
    """Fill in the description between the name and the next party."""
    chunk_start = draft.end
    chunk = text[chunk_start:end]
    parens = _parens(text, chunk_start, end)
    outside = chunk
    for a, b in parens:
        outside = outside[: a - chunk_start] + " " * (b - a) + outside[b - chunk_start :]
    entity = None
    for match in ENTITY_TYPE_RE.finditer(outside):
        before = outside[max(0, match.start() - 90) : match.start()]
        if re.search(
            r"(?i)(?:\ban?\b|\bas\b|,)\s+(?:[\w'’,\-]+\s+){0,7}$", before
        ) and not re.search(
            r"(?i)\b(?:of|by|subsidiary|the|for)\s+(?:an?\s+)?(?:[\w'’\-]+\s+){0,3}$",
            re.sub(
                r"(?i)\b(?:state|commonwealth|province|republic|people['’]s|district|isle)\s+(?:republic\s+)?of\b",
                "",
                before,
            ),
        ):
            entity = match
            break
    if entity:
        a, b = entity.span()
        prefix = re.search(
            r"(?i)(federal|charitable|registered|special\s+purpose|nonprofit|exempted|municipal|statutory)\s+$",
            outside[:a],
        )
        draft.entity_type = Value(
            clean(outside[a:b]) if not prefix else clean(outside[prefix.start() : b]),
            chunk_start + (prefix.start() if prefix else a),
            chunk_start + b,
        )
    found = [(m.start(1), m) for p in _JURISDICTION if (m := p.search(outside))]
    if found:
        match = min(found, key=lambda x: x[0])[1]
        value = match[1]
        if place_code(value):
            draft.jurisdiction = Value(
                clean(value), chunk_start + match.start(1), chunk_start + match.end(1)
            )
    if number := _REGISTRATION.search(chunk):
        draft.registration_number = Value(
            clean(number[1]), chunk_start + number.start(1), chunk_start + number.end(1)
        )
    for match in _FORMER.finditer(text, chunk_start, end):
        if name := read_name(text, match.end(), end):
            draft.former_names.append(clean(text[slice(*name)]))
    draft.address = _address(text, chunk_start, end)


_ADDRESS_END = re.compile(
    r"(?i)\s{0,6}(?:;|\(\s{0,6}(?:the\s|hereinafter|hereafter|herein|\"|“|'|‘|together|collectively|each|[A-Z][a-z]+\s{0,6}\)|\d\)|fax|tel|phone)|,?\s{1,6}(?:and|,)\s{1,6}(?:its|their|represented|having|with|hereinafter|registered|is|entered|in\s{1,6}the\s{1,6}presence|recorded|listed)\b|,?\s{0,6}(?:in\s{1,6}the\s{1,6}presence|hereinafter|hereafter|represented\s{1,6}by|on\s{1,6}behalf|acting|herein|duly|as\s{1,6}(?:the\s{1,6})?[\"“]|a\s{1,6}(?:company|corporation|limited)|an?\s{1,6}\w+\s{1,6}(?:corporation|company|limited\s{1,6}liability)|is\s{1,6}(?:dated|made|entered)|incorporated|organi[sz]ed|(?:whose|which|who)\b|being\s{1,6}represented|page\s\d{1,3}\sof\b|telephone|facsimile|princip(?:al|le)\s{1,6}contact|tel\b|fax\b|phone|e-?mail|attention|attn|with\s{1,6}(?:registration|company))"
    r"|\n\s{0,6}\n|\n\s{0,6}(?-i:[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s?:|(?<=[a-z\d])[.,]?\s{1,6}(?-i:The)\s{1,6}(?-i:[A-Z]?[a-z]+)\s{1,6}(?-i:[a-z]{2,})\b|\n\s{0,6}(?:and|AND)\b|,?\s{1,6}and\s{0,6}$|\s{0,6}[\"“][Tt]he\s|\s{0,6}\((?:individually|each|the)|[.,]?\s{0,6}$)"
)
_ADDRESS_SHAPE = re.compile(
    r"(?i)\d|\b(?:street|road|avenue|drive|suite|floor|building|house|park|lane|court|way|boulevard|plaza|square|center|centre|highway|box|"
    + PLACE[3:].split(")(?!")[0]
    + r")\b"
)


_ONLY_DATE = re.compile(
    r"(?i)\d{1,2}(?:st|nd|rd|th)?\s(?:of\s)?(?:january|february|march|april|may|june|july|august|september|october|november|december),?\s\d{4}\b(?:\s*[-–—to]+\s*\d.*)?$"
)


def _address(text: str, start: int, end: int) -> Value | None:
    options = [m.end() for m in _ADDRESS_CUE.finditer(text, start, end)]
    options += [
        m.end()
        for m in re.compile(
            r"(?:^|(?<=[,)\n])|(?<=\bof)|(?<=\bat))\s*(?=(?:\d{1,6}[A-Z]?(?:-\d+)?,?\s+[A-Z0-9]|(?:Suite|Room|Unit|Floor|P\.?\s?O\.?\s+Box|Building|One|Two)\s+[\w#]))"
        ).finditer(text, start, end)
    ]
    if re.match(
        r"[\s,]*(?:\d{1,6}[A-Z]?(?:-\d+)?,?\s+[A-Z0-9]|\d{1,3}(?:st|nd|rd|th)\s|(?:Suite|Room|Unit|Floor|P\.?\s?O\.?\s+Box|Building|One|Two)\s+[\w#])",
        text[start:end],
    ):
        options.append(start)
    for option in sorted(set(options)):
        pos = option
        while pos < end and text[pos] in " \n\t,:":
            pos += 1
        if pos >= end or not (text[pos].isupper() or text[pos].isdigit() or text[pos] == "#"):
            continue
        stop = _ADDRESS_END.search(text, pos, end)
        finish = stop.start() if stop else end
        value = text[pos:finish].rstrip(" ,.;\n(")
        if (
            6 <= len(value) <= 260
            and _ADDRESS_SHAPE.search(value)
            and not _ONLY_DATE.match(value)
            and not re.match(r"(?i)(?:the\s+)?laws\b", value)
        ):
            return Value(clean(value), pos, pos + len(value))
    return None


# 'referred to as "Company" or "Boyd"'
_OR_LABEL = re.compile(
    r"\s{0,3},?\s{1,3}or\s{1,3}(?:the\s)?[\"“](?:the\s)?([A-Z][\w&.'’\- ]{1,40}?)[.,]?[\"”]"
)


# The role in "Each party is called the Recipient when ..." cannot be
# assigned to the company immediately before that sentence.
_NEXT_SUBJECT = re.compile(
    r"\b(?:each|either)\s+(?:party|of\s+the\s+parties)\b"
    r"(?:\s+to\s+(?:this|the)\s+(?:agreement|contract|deed))?\s+"
    r"(?:is|shall|will|may|must|undertakes|agrees|intends)\b",
    re.I,
)


def _read_aliases(text: str, drafts: list[Draft], index: int, end: int) -> None:
    draft = drafts[index]
    if subject := _NEXT_SUBJECT.search(text, draft.end, end):
        end = subject.start()
    seen = {a.text for a in draft.aliases}
    spans = _parens(text, draft.end, end)
    for a, b in spans:
        inner = text[a:b]
        labels = [
            x
            for x in _labels(text, a, b)
            if not _COLLECTIVE.match(x[0]) or (draft.name is None and x[0] == "Party")
        ]
        before = text[draft.end : a]
        if _UNNAMED.search(text, draft.end, a + 1):
            continue
        if re.match(r"\(\s*(?:formerly|f/?k/?a|previously|NYSE|NASDAQ|Nasdaq|OTC)", inner, re.I):
            continue
        if not labels and (match := _BARE_ALIAS.match(text, a, b)):
            label = clean(match[1])
            if re.fullmatch(r"[A-Z]|[IVX]{2,5}", label):
                continue  # dirt from a scan, or the number of a schedule
            if (
                (
                    re.search(r"(?i)hereinafter|hereafter|\bthe\b", inner)
                    or is_role(label)
                    or (draft.name and _is_short_form(label, draft.name))
                )
                and not _COLLECTIVE.match(label)
                and not _NOT_LABEL.match(label)
            ):
                labels = [(label, match.start(1), match.end(1))]
        if not labels:
            continue
        # A label right after another organisation's name belongs to that organisation.
        other = re.search(
            r"([A-Z][\w.&'\-]*(?:,?\s+(?:[A-Z&][\w.&'\-]*|of|and))*)\s*,?\s*$", before
        )
        if (
            other
            and (has_form(clean(other[1])) or all(x[0] in clean(other[1]) for x in labels))
            and _RELATION.search(before[: other.start()])
            and not re.search(r"(?i)doing\s+business|d/?b/?a", before)
            and (draft.aliases or (b < end - 2 and re.search(r"[(\"“]", text[b:end])))
        ):
            continue
        if draft.aliases and re.search(PLACE + r"\s*$", before, re.I):
            continue
        if draft.aliases and any(m.end() == a for m in _ORGAN.finditer(text, draft.end, a + 1)):
            continue  # "Canada, as represented by the Minister of Farms (the "Minister")"
        joint = (
            re.search(
                r"(?i)\b(?:collectively|together|jointly)\b(?!\s+with\s+(?:its|their|all|any))",
                inner,
            )
            and index > 0
        )
        for label, s, e in labels:
            if label in seen:
                continue
            seen.add(label)
            lead = text[a:s].lower()
            target = [draft]
            if joint and ("collectively" in lead or "together" in lead or "jointly" in lead):
                target = _joint_targets(text, drafts, index, label)
            for member in target:
                if label not in {x.text for x in member.aliases}:
                    member.aliases.append(Alias(label, s, e, is_role(label)))
    # Labels given without parentheses.
    if not draft.aliases:
        for match in re.finditer(
            rf"(?i:hereinafter|hereafter|herein|referred\s+to|called|known)\s+(?:(?i:referred|to|in\s+this\s+(?:agreement|contract)|called|as|collectively|the|simply|known)\s+)*{_LABEL.pattern}",
            text[draft.end : end],
        ):
            label = re.sub(r"^(?:the|The)\s+", "", clean(match[1]).strip(",. "))
            if not _COLLECTIVE.match(label) and not _NOT_LABEL.match(label):
                at = draft.end + match.start(1)
                draft.aliases.append(Alias(label, at, draft.end + match.end(1), is_role(label)))
                if other := _OR_LABEL.match(text, draft.end + match.end(), end):
                    draft.aliases.append(
                        Alias(clean(other[1]), *other.span(1), is_role(clean(other[1])))
                    )
        if (
            not draft.aliases
            and (match := _UNQUOTED.search(text, draft.end, end))
            and not _COLLECTIVE.match(match[1])
            and not _NOT_LABEL.match(match[1])
        ):
            draft.aliases.append(
                Alias(clean(match[1]), match.start(1), match.end(1), is_role(match[1]))
            )
    if not draft.aliases:
        for label, s, e in _labels(text, draft.end, end):
            if re.fullmatch(r"[\s,]*", text[draft.end : s - 1]) and not _COLLECTIVE.match(label):
                draft.aliases.append(Alias(label, s, e, is_role(label)))


_CALLED_THE = re.compile(
    r"[^()\"“”;]{0,160}?,\s*(?:hereinafter|hereafter|herein)\s+(?:(?:referred\s+to|called|known)\s+)?(?:as\s+)?(?:the\s+)?[\"“](?:the\s+)?([A-Z][\w ]{2,30})[\"”]"
)


def _add_agency(text: str, draft: Draft, end: int) -> None:
    """Take the short name in "the United States of America, acting through the Park Service (NPS)"."""
    if not draft.name or not GOVERNMENT_RE.match(draft.name):
        return
    acting = re.compile(
        r"(?i)\b(?:acting\s+(?:in\s+this\s+(?:matter|agreement|contract)\s+)?(?:by|(?:by\s+and\s+)?through)|represented\s+by)\s+(?:the\s+)?"
    ).search(text, draft.end, end)
    agency = read_name(text, acting.end(), end) if acting else None
    if agency is None:
        return
    # "acting by the Director of the Park Service, hereinafter referred to as the "Director""
    called = _CALLED_THE.match(text, agency[1], end)
    if called and "minister" not in called[1].lower() and not draft.aliases:
        label = clean(called[1])
        draft.aliases.append(Alias(label, *called.span(1), is_role(label)))
        return
    opened = text.find("(", agency[1], min(end, agency[1] + 60))
    if opened < 0:
        return
    found = _labels(text, opened, _paren_end(text, opened, end))[:1]
    if not found and (bare := _BARE_ALIAS.match(text, opened, end)):
        found = [(clean(bare[1]), bare.start(1), bare.end(1))]
    for label, a, b in found:
        if "minister" not in label.lower() and label not in {x.text for x in draft.aliases}:
            draft.aliases.append(Alias(label, a, b, is_role(label)))


def _add_stated_role(text: str, draft: Draft, end: int) -> None:
    """Take the role from "Harbor Bank, as Administrative Agent and Collateral Agent"."""
    if any(a.is_role for a in draft.aliases):
        return
    match = AS_ROLE.match(text, draft.end, end)
    while match and is_role(role := clean(match["role"])):
        draft.aliases.append(Alias(role, match.start("role"), match.end("role"), True))
        match = _AND_ROLE.match(text, match.end(), end)


# "Harbor Bank, as a Lender"
AS_ROLE = re.compile(
    r"[\s,]{0,6}(?:individually\s+and\s+)?(?:as|AS)\s+(?:an?\s+|the\s+)?(?P<role>[A-Z][A-Za-z\-]+(?:\s[A-Z][A-Za-z\-]+){0,2})\b"
)
_AND_ROLE = re.compile(
    r"\s+(?:and|AND)\s+(?:as\s+)?(?:an?\s+|the\s+)?(?P<role>[A-Z][A-Za-z\-]+(?:\s[A-Z][A-Za-z\-]+){0,2})\b(?!\s*,?\s+as\b)"
)


def _joint_targets(text: str, drafts: list[Draft], index: int, label: str) -> list[Draft]:
    """Find the parties that a joint label such as "collectively, the Sellers" covers."""
    first = index
    while first > 0:
        previous = drafts[first - 1]
        labels = [a for a in previous.aliases if a.is_role]
        if (
            labels
            and is_role(label)
            and not any(label.lower().rstrip("s") in a.text.lower() for a in labels)
        ):
            break
        stem = label.split(maxsplit=1)[0].lower()
        if (
            previous.aliases
            and stem not in (previous.name or "").lower()
            and any(stem in (d.name or "").lower() for d in drafts[first : index + 1])
        ):
            break  # "the Marathon Parties" covers the names that say Marathon
        if any(
            a.start > previous.end
            and re.search(r"(?i)collectively|together", text[previous.end : a.start][-40:])
            for a in previous.aliases
        ):
            break
        first -= 1
    return drafts[first : index + 1]


def _is_short_form(label: str, name: str) -> bool:
    low = re.sub(r"[^a-z0-9]", "", label.lower())
    initials = "".join(w[0] for w in re.findall(r"[A-Za-z]+", name)).lower()
    full = re.sub(r"[^a-z0-9]", "", name.lower())
    if label.isupper() and low and full.startswith(low[0]):
        rest = iter(full)
        if all(letter in rest for letter in low):  # "USA MCO" for USA Managed Care Organization
            return True
    return bool(low) and (low in full or initials.startswith(low))


_PUBLIC = re.compile(
    r"(?i)\bcounty$|\bdepartment\s+of\b|\bcorporation\s+of\s+the\s+(?:city|town|village|county|district|municipality)"
    r"|\boffice\s+of\s+(?:the\s+)?.*\b(?:prosecutor|attorney)|\b(?:attorney|prosecutor)['’]?s?['’]?\s+office$"
    r"|\battorney\s+general$|\b(?:school|water|fire|hospital|sanitation|irrigation|park|utility|transit)\s+district$|\bpolice(?:\s+(?:force|service|department|authority))?$"
    r"|^(?:the\s+)?(?:embassy|consulate|high\s+commission|commissioners?|governments|parliament|treasury|treasurer)\b.*\bof(?:the)?\b|\bport\s+authority$|\bpeople['’]s\s+republic$|\b(?:first\s+)?nation$|\b(?:city|town|county|borough|parish|district)\s+council$"
    r"|^(?:the\s+)?(?:shire|municipality|prefecture|canton|parish)\s+of\s|^(?:ayuntamiento|municipio|commune|mairie|stadt|gemeinde|prefeitura|comune)\s+(?-i:[a-zA-Z])|\bcustoms\s+union$|^the\s+(?:king|queen|crown)\s+in\s+right\s+of\b"
)


# "Smith and Jones Agency" and "Sons of Leeds Transport" are firms, so the words must stand right.
_PUBLIC_WORD = re.compile(
    r"(?i)^Transport\s+for\s|(?<!\blaw\s)\b(?:bureau|office|comptroller|secretary|superintendent|commission(?:er)?"
    r"|council|count(?:y|ies)|tribes?|corps|minister|ministry|authority|agency)\s+(?:of|for|on)\s"
    r"|\b(?:health|safety|drug)\s(?:administration|executive)$|\btrade\sbureau$"
)


# "PT Laut Biru", "Universidad del Lago"
_BODY_ABROAD = re.compile(
    r"(?:PT|CV|AS|OOO|ZAO|PJSC|OJSC)\s[A-Z][a-z]|(?i:universi(?:dad|dade|t[éeà]|tät|teit)|institut[oe]?|hochschule|fundaci[óo]n|funda[çc][ãa]o|stiftung|verein|c[âa]mara|associa(?:tion|[çc][ãa]o)|asociaci[óo]n|soci[ée]t[ée]|sociedade?|syndicat|sindicato|f[ée]d[ée]ration)\b"
)


def kind_of(name: str | None, described: bool) -> PartyKind:
    """Classify a party from its name and whether a legal form was described."""
    if name is None:
        return "company" if described else "other"
    if GOVERNMENT_RE.match(name) or _PUBLIC.search(name) or name.lower() in COUNTRIES:
        return "government"
    if re.match(r"(?i)the\s", name):
        return "company"
    if has_form(name) or described or looks_organisational(name) or _BODY_ABROAD.match(name):
        return "company"
    if re.search(r"(?i)\s(?:of|for|and)\s", name):  # "Transport for Leeds" is no person
        return "government" if _PUBLIC_WORD.search(name) else "company"
    if (PERSON_RE.fullmatch(name) and not name.isupper()) or (
        PERSON_RE.fullmatch(name.title()) and len(name.split()) in (2, 3, 4)
    ):
        return "individual"
    return "company"


def read_introduction(text: str) -> list[Draft]:
    """Read the parties from the introducing passage, or return an empty list."""
    labelled = _read_labelled(text)
    if len(labelled) >= 2:
        return labelled
    region = find_region(text)
    if region is None or region[0] > 2500:
        drafts = _read_statement(text)
        if len(drafts) >= 2 or region is None:
            return drafts if len(drafts) >= 2 else _read_cover(text) or drafts
    start, end = region
    greeting = _SALUTATION.search(text, 0, min(start, 6000))
    if greeting:
        drafts = _read_statement(text)
        if len(drafts) >= 2:
            return drafts
    end = _sentence_end_of_list(text, start, end)
    drafts = _with_listed(text, start, _read_passage(text, start, end, 3))
    return drafts if len(drafts) >= 2 else _read_cover(text) or drafts


# A title page that has only "one party / and / the other", with a form's blank for either.
_BARE_COVER = re.compile(
    r"(?m)^[ \t]*(?:\(1\)\s*)?(?P<a>[A-Z\[][^\n]{2,90}?)[ \t]*(?:\(1\))?[ \t]*\n\s{0,20}(?:AND|And|and|&)[ \t]*\n\s{0,20}(?:\(2\)\s*)?(?P<b>[A-Z\[][^\n]{2,90}?)[ \t]*(?:\(2\))?[ \t]*$"
)
_FIELD_NAME = re.compile(r"\[\s*(?:the\s+|insert\s+)?(?P<role>[A-Za-z]+(?:\s[A-Za-z]+){0,2})\s*\]")


def _read_bare_cover(text: str) -> list[Draft]:
    match = _BARE_COVER.search(text, 0, min(len(text), 2500))
    if match is None:
        return []
    drafts: list[Draft] = []
    for group in ("a", "b"):
        if field_name := _FIELD_NAME.fullmatch(match[group]):
            if not is_role(field_name["role"]):
                return []
            at = match.start(group) + field_name.start("role")
            label = Alias(field_name["role"].title(), at, at + len(field_name["role"]), True)
            drafts.append(
                Draft(None, label.start, label.end, kind="other", aliases=[label], score=2.0)
            )
            continue
        span = read_name(text, match.start(group), match.end(group))
        name = clean(text[slice(*span)]) if span else ""
        if not span or not (looks_organisational(name) or GOVERNMENT_RE.match(name)):
            return []
        if not re.fullmatch(r"\s*(?:\([^()]*\))?\s*", text[span[1] : match.end(group)]):
            return []
        drafts.append(Draft(name, *span, kind=kind_of(name, described=False), score=3.0))
    return drafts


_COVER = re.compile(
    r"\b(?:BETWEEN|Between|between|AMONG|Among)\s{0,20}:?\s{0,20}(?P<a>[A-Z][^\n]{2,90})\n\s{0,20}(?:AND|And|and|&)\s{0,20}\n?\s{0,20}(?P<b>[A-Z][^\n]{2,90})\n"
)


def _read_cover(text: str) -> list[Draft]:
    """Read a title page that prints "BETWEEN / one party / AND / the other", each on its line."""
    match = _COVER.search(text, 0, min(len(text), 4000))
    if match is None:
        return _read_bare_cover(text)
    drafts = []
    for group in ("a", "b"):
        span = read_name(text, match.start(group), match.end(group))
        if span is None:
            return []
        rest = text[span[1] : match.end(group)]
        if rest.strip(" .,") and not re.match(r"\s*(?:,|\()", rest):
            return []  # part of a sentence, not a line of its own
        name = clean(text[slice(*span)])
        drafts.append(Draft(name, *span, kind=kind_of(name, described=False), score=3.0))
    return drafts


def _find_label(text: str, draft: Draft, start: int) -> None:
    """Find the first place in the body that gives a party's name and then its label."""
    core = re.sub(r"(?i)^the\s+(?:borough|city|town|county|village)\s+of\s+", "", draft.name or "")
    core = strip_form(core.split(",")[0])
    if len(core) < 4:
        return
    words = r"\s+".join(re.escape(w) for w in core.split())
    body = re.compile(rf"(?i:(?<!\w){words})[^\n()\"“;]{{0,30}}\s?\((?=[^()]{{0,40}}[\"“])")
    found = body.search(text, start)
    if found is None:
        return
    for label in _labels(text, found.end() - 1, _paren_end(text, found.end() - 1, len(text)))[:2]:
        if not _COLLECTIVE.match(label[0]):
            draft.aliases.append(Alias(*label, is_role(label[0])))


_FORM_FIELD = re.compile(
    r"(?<![^\s.;,)])(?:\(?\d{1,2}[).]\s*)?((?:Party|PARTY)\s+(?:[A-D]|[1-4]|I{1,3}|One|Two)|[A-Z][A-Za-z]+(?:[ ][A-Z][a-z]+)??)(?:\s+Name)?\s*(?:\([^)]{0,40}\))?\s*[:：]\s*"
)


def _read_labelled(text: str) -> list[Draft]:
    """Read openings laid out as a form: 'Party A: Acme Ltd  Party B: Beta Ltd'."""
    window = min(len(text), 5000)
    drafts: list[Draft] = []
    fields = [
        m
        for m in _FORM_FIELD.finditer(text, 0, window)
        if re.match(r"(?i)party\s", m[1]) or is_role(m[1])
    ]
    for i, match in enumerate(fields):
        span = read_name(text, match.end(), window)
        name = clean(text[slice(*span)]) if span else ""
        if not span or not (
            has_form(name) or (re.match(r"(?i)party\s", match[1]) and len(name.split()) > 1)
        ):
            continue
        if any(match[1] == a.text or name == d.name for d in drafts for a in d.aliases):
            continue
        draft = Draft(name, *span, score=5.0)
        draft.aliases.append(Alias(match[1], match.start(1), match.end(1), True))
        following = [f.start() for f in fields[i + 1 :]]
        stop = _STOP.search(text, span[1], window)
        limit = min([*following, stop.start() if stop else window, span[1] + 600])
        _describe(text, draft, limit)
        draft.kind = kind_of(name, draft.entity_type is not None)
        drafts.append(draft)
    return drafts


_SALUTATION = re.compile(
    r"(?i)\b(?:ladies\s+and\s+gentlemen|gentlemen|dear\s+[^\n:,]{2,60})\s*[:,]"
)
_MAKES = re.compile(
    r"(?i)\b(?:confirms?|agrees?|sets?\s+forth|enters?|hereby|will\s+confirm|serves?|(?:agreement|understanding)\s+(?:of|with|between))\b"
)


def _read_statement(text: str) -> list[Draft]:
    """Read openings without "between", such as letters: 'A, Inc. ("A") and B agree ...'."""
    window = min(len(text), 6000)
    greeting = _SALUTATION.search(text, 0, window)
    starts = [greeting.end()] if greeting else []
    starts += [m.end() for m in re.finditer(r"\n\s*\n|(?<=[a-z\d])\.\s+(?=[A-Z])", text[:window])][
        :25
    ]
    best: list[Draft] = []
    for start in starts:
        end = _sentence_end(text, start, min(len(text), start + 2500))
        if not _MAKES.search(text, start, end):
            continue
        drafts = _read_passage(text, start, end, 3.5)
        drafts = [d for d in drafts if d.aliases]
        if len(drafts) > len(best):
            best = drafts
        if len(best) >= 2:
            break
    return best


_UNNAMED = re.compile(
    r"(?i)\b(?:each|the|every|all|any)\s+(?:of\s+the\s+)?(?:other\s+)?(?:part(?:y|ies)|persons?|entit(?:y|ies)|investors?|undersigned|stockholders?|shareholders?|purchasers?|holders?)\b[^.()]{0,120}?"
    r"\b(?:signature\s+pages?(?:\(s\))?|undersigned|signator(?:y|ies)|schedule|exhibit|annex)\b[^.()]{0,80}\("
    r"|\band\s+the\s+(?:undersigned|signator(?:y|ies))\b[^.()]{0,80}\("
)


def unnamed_label(text: str) -> Alias | None:
    """Return the label given to parties that only the signature pages name."""
    region = find_region(text)
    match = _UNNAMED.search(text, region[0], region[1]) if region else None
    if match is None:
        return None
    labels = [
        x
        for x in _labels(text, match.end() - 1, _paren_end(text, match.end() - 1, len(text)))
        if not _COLLECTIVE.match(x[0])
    ]
    return Alias(*labels[0], is_role(labels[0][0])) if labels else None


_CALLED = re.compile(
    r"(?<![\w.])(?P<name>[A-Z][\w&.'’\-]*(?:\s[A-Z][\w&.'’\-]*){0,4})\s+(?:is|shall\s+be|will\s+be)\s+"
    r"(?:hereinafter|hereafter|herein)\s+(?:(?:referred\s+to|called|known)\s+)?(?:as\s+)?(?:the\s+)?(?=[\"“])"
)
_SHARED = re.compile(
    r"\b[Ee]ach\s+of\s+([^.;]{3,200}?)\s+(?:(?:is|are|shall\s+be|will\s+be|being|may\s+be)\s+)?(?:sometimes\s+)?(?:hereinafter\s+|herein\s+|hereafter\s+)?"
    r"(?:individually\s+)?(?:referred\s+to\s+(?:herein\s+|hereinafter\s+)?as|called)\s+(?:an?\s+|the\s+)?(?=[\"“])"
)


def add_shared_labels(text: str, drafts: list[Draft]) -> None:
    """Read 'each of A and B is referred to as a "Supplier"' after the opening."""
    if not drafts:
        return
    last = max(d.end for d in drafts)
    for draft in drafts:
        if draft.name and not draft.aliases:
            _find_label(text, draft, last)
        if draft.name and not draft.aliases:
            _find_label(text, draft, 0)
    for match in _CALLED.finditer(text, min(d.start for d in drafts), min(len(text), last + 1500)):
        label = next(iter(_labels(text, match.end(), min(len(text), match.end() + 60))), None)
        for draft in drafts:
            names = [a.text for a in draft.aliases] + ([draft.name] if draft.name else [])
            if label and match["name"].removeprefix("The ") in names and label[0] not in names:
                draft.aliases.append(Alias(*label, is_role(label[0])))
    for match in _SHARED.finditer(text, min(d.start for d in drafts), min(len(text), last + 3000)):
        label = next(iter(_labels(text, match.end(), min(len(text), match.end() + 60))), None)
        if label is None or _COLLECTIVE.match(label[0]):
            continue
        for draft in drafts:
            names = [a.text for a in draft.aliases] + ([draft.name] if draft.name else [])
            if any(re.search(rf"(?<!\w){re.escape(n)}s?(?!\w)", match[1]) for n in names) and all(
                a.text != label[0] for a in draft.aliases
            ):
                draft.aliases.append(Alias(*label, is_role(label[0])))


# "between the Harbor Association and the bidder named in Section 11"
_ANYBODY = re.compile(r"(?i)(?:persons?|individuals?|undersigned|parties|holders?|members?)")
_NAMED_ELSEWHERE = re.compile(
    r"\b(?:and|between|among)\s+(?:the|each)\s+(?:several\s+|other\s+|various\s+)?(?P<role>[A-Za-z]+(?:\s[a-z]+)?)\s+"
    r"(?:named|whose|identified|specified|listed|signing|described|who)\b"
)
_NAMELESS = re.compile(r"(?i)\b(?:and|between|by)(?:\s+you)?[\s,:_.…]*(?=\()")


_LAW = re.compile(
    r"(?:\bAct(?:\s+(?:of\s+)?\d{4})?|\b(?:U\.?S\.?C|C\.?F\.?R)\.?[^()]{0,40})[\s,]*\(\s*(?:the\s+)?[\"“]?$"
)


def settle_labels(text: str, drafts: list[Draft]) -> None:
    """Take away labels of laws, and leave a label to the party whose name it follows."""
    names = {
        re.sub(r"(?i)^the\s+", "", clean(d.name)).lower().rstrip("."): d for d in drafts if d.name
    }
    for draft in drafts:
        for alias in list(draft.aliases):
            before = clean(text[max(0, alias.start - 200) : alias.start])
            opened = re.search(r"[\s,.]*\(\s*(?:the\s+)?[\"“]?$", before)
            if opened is None:
                continue
            head = before[: opened.start()].lower()
            # Try whole names, longest first. "Alder LLC" does not own the label
            # that follows "South Alder LLC" or "MacAlder LLC".
            owner = next(
                (
                    names[tail]
                    for word in re.finditer(r"(?<!\w)\S", head)
                    if (tail := head[word.start() :]) in names
                ),
                None,
            )
            if (
                owner is not None
                and draft.kind == owner.kind != "company"
                and any(a.start == alias.start for a in owner.aliases)
            ):
                continue  # both people of "Petra Lund and Olof Berg ("Tenant")"
            if (owner is not None and owner is not draft) or (
                _LAW.search(before)
                and not (draft.source == "introduction" and only_role(alias.text))
            ):
                draft.aliases.remove(alias)
                if owner and all(a.text != alias.text for a in owner.aliases):
                    owner.aliases.append(alias)


def _nameless(
    text: str, start: int, end: int, picks: list[tuple[int, int, float]]
) -> list[tuple[int, int, float]]:
    """Find roles that stand where a form leaves the name out: "between ____ (Lessor) and (Lessee)"."""
    spots = [m.end() for m in _NAMELESS.finditer(text, max(0, start - 12), end)]
    opened = text.find("(", start, end)
    # "between ______ , a nonprofit corporation ("Grantee")"
    if opened >= 0 and re.match(r"[\s,]*(?:_{3,}|…{2,})", text[start:opened]):
        spots.append(opened)
    out: list[tuple[int, int, float]] = []
    for at in sorted(set(spots)):
        if any(a <= at <= b + 1 for a, b, _ in picks) or (
            at == opened and picks and picks[0][0] < at
        ):
            continue
        if re.match(r"\s+[A-Z]", text[_paren_end(text, at, end) :][:8]):
            continue  # "(Client) Acme Inc." names the party after its role
        bare = _BARE_ALIAS.match(text, at, end)
        label = clean(bare[1]) if bare else ""
        if not label:
            quoted = _labels(text, at, min(end, _paren_end(text, at, end)))
            label = quoted[0][0] if quoted else ""
        if label and is_role(label) and not _COLLECTIVE.match(label):
            out.append((at, at, 3.5))
    return out


# "the several banks party hereto (the "Lenders")", "you, the applicant (“You”)"
_SIDE = re.compile(
    r"(?:,\s(?=(?:the|certain)\s(?:several|various|other|banks|lenders|financial|persons|investors|holders|guarantors|subsidiaries))|\b(?:between|among|amongst|and|AND|BETWEEN|AMONG)\b[\s:\-–—]*(?:\(?\w{1,2}[.)]\s+)?|\n\s*(?:\(?\w{1,2}[.)]\s+)?|(?<=\))\s*;\s*)"
    r"(?P<what>(?:(?i:the|an?|each|those|all|every|any|certain)\s|you\b)[^()\"“”;]{2,280}?)\s*(?=\()"
)
_IN_CLASS = re.compile(
    r"(?i)\b(?:listed|named|identified|described|specified|set\s+out|designated|whose\s+names?|part(?:y|ies)\s+here(?:to|in)|from\s+time\s+to\s+time|that\s+(?:join|sign)|by\s+signing|who\s+(?:sign|join|accept)|signator(?:y|ies))\b"
)
_PEOPLE = re.compile(
    r"(?i)\b(?:persons?|people|companies|firms?|entit(?:y|ies)|farms?|farmers?|districts?|boards?|banks?|lenders?|holders?|investors?|members?|owners?|employers?|employees?|unions?|"
    r"schools?|growers?|part(?:y|ies)|individuals?|sellers?|buyers?|shareholders?|stockholders?|councils?|authorit(?:y|ies)|organi[sz]ations?|institutions?|agents?|applicants?|partners?|agenc(?:y|ies)|universit(?:y|ies)|hospitals?)\b"
)
_NO_SIDE = re.compile(
    r"(?i)(?:an?|the|each)\s+(?:[\w\-]+\s+){0,4}?(?:company|corporation|partnership|trust|association|agreement|contract|property|premises|land|division|subsidiary|laws?|date|other|foregoing|above|registered|address|number|same|sum|amount|parties)\b"
)


def _described(
    text: str, start: int, end: int, picks: list[tuple[int, int, float]]
) -> tuple[list[tuple[int, int, float]], list[Draft]]:
    """Find sides that the opening describes and does not name, with their labels."""
    sides: list[Draft] = []
    for match in _SIDE.finditer(text, max(0, start - 12), end):
        a, b = match.span("what")
        what = match["what"]
        in_class = bool(_IN_CLASS.search(what))
        reader = what.lower().startswith("you")
        if not (in_class or reader or re.match(r"(?:an?|the|each|all)\s[a-z]+\s?[a-z,]", what)):
            continue
        if (_NO_SIDE.match(what) and not in_class) or _UNNAMED.search(text, a, match.end() + 1):
            continue
        inside = [p for p in picks if p[0] < b and p[1] > a and p[0] < p[1]]
        if any(has_form(clean(text[p[0] : p[1]])) for p in inside) or (inside and not in_class):
            continue
        close = _paren_end(text, match.end(), end)
        labels = [
            x
            for x in _labels(text, match.end(), close)
            if not _COLLECTIVE.match(x[0])
            and (
                is_role(x[0])
                or x[0].lower() in {"you", "your"}
                or (
                    in_class
                    and x[0][:1].isupper()
                    and _PEOPLE.search(what[:90])
                    and _PEOPLE.search(x[0])
                )
            )
        ]
        if not labels:
            continue
        picks = [p for p in picks if p not in inside]
        aliases = [Alias(x, s, e, is_role(x)) for x, s, e in labels]
        sides.append(
            Draft(None, a, b, kind="other", aliases=aliases, score=3.5, source="described")
        )
    return picks, sides


# "at the hospital of Harbor Health Trust (the "Employer")"
_OTHER_ROLE = re.compile(
    r"\)[^()]{0,120}\s(?:of|for|at)\s+(?:the\s+)?(?=[A-Z][\w&.'’\-]*(?:\s[A-Z&][\w&.'’\-]*){1,7}\s\((?:the\s)?[\"“](?:Employer|Client|Customer|Owner|Principal|Guarantor|Landlord)[\"”]\))"
)


# "as represented by the Minister of Farms and Fisheries and Associate Minister of Trade"
_ORGAN = re.compile(
    r"(?i)\b(?:represented\s+(?:herein\s+)?by|acting\s+(?:by\s+and\s+)?through)\s+(?:(?:the|its)\s+)?(?:(?:\w+\s+){0,3}(?:ministers?|ministry|ministries|departments?|secretary|secretaries|chief|council|president|director)\b)[^();“\"]{0,160}(?=\()"
)


def _read_passage(text: str, start: int, end: int, least: float) -> list[Draft]:
    picks: list[tuple[int, int, float]] = []
    starts = _candidate_starts(text, start, end)
    run_on = {m.end() for m in _RUN_ON.finditer(text, start, end)}
    partner = re.compile(
        r"(?i)\b(?:agreement|agrees?|understanding|contract)s?\s+(?:with|between)\s+(?:you,?\s+)?"
    ).search(text, start, end)
    if partner:
        starts = sorted({*starts, partner.end()})
    starts = sorted({*starts, *(m.end() for m in _OTHER_ROLE.finditer(text, start, end))})
    starts = sorted(
        {
            *starts,
            *(
                m.end()
                for m in re.compile(r"\band\s+\[(?=[A-Z][a-z]+\s[A-Z][a-z]+\s)").finditer(
                    text, start, end
                )
            ),
        }
    )
    organs = [m.span() for m in _ORGAN.finditer(text, start, end)]
    starts = [s for s in starts if not any(a < s < b for a, b in organs)]
    for order, pos in enumerate(starts):
        if picks and pos < picks[-1][1]:
            continue
        span = read_name(text, pos, end)
        if span is None or any(pos < r < span[1] for r in run_on):
            continue
        score = _score(text, span, start, end, first=order == 0)
        if score >= least:
            picks.append((*span, score))
    picks, sides = _described(text, start, end, picks)
    picks = sorted([*picks, *_nameless(text, start, end, picks)])
    drafts: list[Draft] = []
    for a, b, score in picks:
        name = clean(text[a:b])
        blank = a == b or bool(BLANK_RE.fullmatch(name))
        draft = Draft(None if blank else name, a, b, score=score)
        lead = re.search(r"\(([A-Z][a-z]+)\)\s*$", text[max(start, a - 30) : a])
        if lead and is_role(lead[1]) and not (drafts and "\n" in lead[0]):  # "(Client) Acme Inc."
            at = max(start, a - 30) + lead.start(1)
            draft.aliases.append(Alias(lead[1], at, at + len(lead[1]), True))
        drafts.append(draft)
    for i, draft in enumerate(drafts):
        stop = drafts[i + 1].start if i + 1 < len(drafts) else end
        stop = min([stop, *(s.start for s in sides if s.start >= draft.end)])
        _describe(text, draft, stop)
        _read_aliases(text, drafts, i, stop)
        _add_stated_role(text, draft, stop)
        _add_agency(text, draft, stop)
        draft.kind = kind_of(draft.name, draft.entity_type is not None)
    drafts = sorted([*drafts, *sides], key=lambda d: d.start)
    for match in _NAMED_ELSEWHERE.finditer(text, max(0, start - 12), end):
        if any(s.start <= match.start("role") <= s.aliases[0].start for s in sides):
            continue
        if is_role(match["role"]) and not _ANYBODY.fullmatch(match["role"]):
            label = Alias(match["role"], match.start("role"), match.end("role"), True)
            drafts.append(
                Draft(None, label.start, label.end, kind="other", aliases=[label], score=3.0)
            )
    for draft in [d for d in drafts if d.name is None]:
        # "[NAME] ... (the Recipient) and [NAME] ... (the Discloser)" are two parties.
        roles = [a for a in draft.aliases if a.is_role]
        for one, two in pairwise(roles):
            if re.match(r"[\"”]?\s{0,3}\)\s*,?\s*(?i:and)\b", text[one.end : two.start]):
                draft.aliases.remove(two)
                drafts.append(
                    Draft(None, two.start, two.end, kind="other", aliases=[two], score=draft.score)
                )
    for draft in drafts:
        if draft.start == draft.end and draft.aliases:  # no name, so the label marks the place
            draft.start, draft.end = draft.aliases[0].start, draft.aliases[0].end
    return [d for d in drafts if d.name or d.aliases]


_PERSON = r"[A-Z][\w.'’\-]*(?:\s[A-Z][\w.'’\-]*){1,3}"
_AND_LAST = re.compile(rf"(?P<list>(?:{_PERSON},\s+)*{_PERSON}),?\s+and\s+$")


def _with_listed(text: str, start: int, drafts: list[Draft]) -> list[Draft]:
    """Add A, B and C of "A, B, C and D (each a “Seller”)", where D was read with the label."""
    out: list[Draft] = []
    for draft in drafts:
        label = next(iter(draft.aliases), None)
        each = label and re.search(
            r"\(\s*(?:each,?|individually,?|together,?|collectively,?|jointly,?)\s+(?:an?\s+|the\s+)?[\"“]?$",
            text[draft.end : label.start],
        )
        before = (
            _AND_LAST.search(text[max(start, draft.start - 500) : draft.start]) if each else None
        )
        if before and label:
            at = max(start, draft.start - 500)
            if re.search(
                r"(?:\bamong|\bbetween|\band|[,;:)])\s*$",
                text[max(0, at + before.start() - 12) : at + before.start()],
            ):
                for match in re.finditer(_PERSON, before["list"]):
                    a, b = (at + before.start("list") + p for p in match.span())
                    if any(d.name and d.start < b and a < d.end for d in drafts):
                        continue
                    name = clean(text[a:b])
                    if is_role(name):
                        continue
                    person = Draft(
                        name, a, b, kind=kind_of(name, described=False), score=draft.score
                    )
                    person.aliases = list(draft.aliases)
                    out.append(person)
        out.append(draft)
    return out


def share_with_pair(text: str, drafts: list[Draft]) -> None:
    """Give both people of "Petra Lund and Olof Berg ("Tenant")" the label."""
    for one, two in pairwise(drafts):
        if (
            one.kind == two.kind == "individual"
            and not one.aliases
            and one.name
            and len(drafts) > 2
            and re.fullmatch(r"\s*(?i:and|&)\s*", text[one.end : two.start])
            and all(a.is_role for a in two.aliases)
        ):
            one.aliases = list(two.aliases)


def _sentence_end_of_list(text: str, start: int, end: int) -> int:
    """Cut the passage at its last sentence that still introduces somebody."""
    first = _sentence_end(text, start, end)
    if re.match(r"[\s:]*\(?[1aAi][.)]\s", text[start:end]) and re.search(
        r"\n\s*\(?(?:2|b|B|ii)[.)]\s", text[start:end]
    ):
        return end
    names = [m[0] for m in _labels(text, start, first) if not _COLLECTIVE.match(m[0])]
    names += [m[1] for m in _BARE_ALIAS.finditer(text, start, first) if is_role(clean(m[1]))]
    if len(names) >= 2 or (re.search(r"\band\b", text[start:first]) and len(names) >= 1):
        return first
    # Numbered or line-by-line lists put each party in a sentence of its own.
    return end if first < end else first


_NOT_A_NAME = re.compile(
    r"(?i:(?:[\w/]+\s+)?(?:board|committee)\s+of\s+(?:the\s+)?(?:board|directors)|directors?\s+of|(?:executive\s+|senior\s+)?vice[\s\-]+president|chair\w*\s+(?:and|of)|(?:chief|senior|executive)\s[\w\s,&]{0,50}\bofficer|law\s+of|have\b|(?:compensation|operating\s+company$|no/\d|president\s*(?:&|and)))"
    r"|.*(?:['’]s$|(?i:\bsignator(?:y|ies)\s+hereto|\bparty\s+hereto|\bmay\s+make\b|\blegal\s+name\b))"
    r"|(?i:documents?|amendments?|business(?:es)?|assets|on|intellectual\s+property(?:\s+rights)?|restructuring\s+documents)$"
    r"|(?:[A-Z]{1,2}\d{1,2}[A-Z]?\s+)?\d[A-Z]{2}$"
    "|"
    r"(?i:(?:the\s+)?(?:(?:titling\s+)?company(?:\s+group)?|restated|amended|second\s+amended|servicing|underwriting|indenture|securities\s+intermediary|trading\s+day|board|parties|undersigned)$"
    r"|of\s|(?:president|secretary|treasurer|director|officer|chairman|chief\s[\w\s]{3,30}|(?:common\s+)?stock|shares?|board|subsidiary|affiliate|registrar)\s+of\s|depositor\s+and\s|use\s+only"
    r"|(?:amended|restated)\b|(?:employee|executive|company|payee|maker|holder|lender|borrower|purchaser|seller|buyer)s?\s+(?:and|affiliates?|shareholders?|stockholders?)\b"
    r"|(?:purchase\s+price|down\s+payment|mail\s+code|fair\s+market\s+value|secured\s+party|payors?|financial\s+assets|security|securities\s+exchange\s+act|(?:securities\s+and\s+)?exchange\s+commission|(?:human\s+resources|compensation)\s+committee|trust|companies|l\.?p\.?|distribution|separation|appendix\s+\w+)$"
    r"|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d"
    r")"
)


def _score(text: str, span: tuple[int, int], start: int, end: int, *, first: bool) -> float:
    a, b = span
    name = text[a:b]
    after = text[b : min(end, b + 400)]
    if re.match(r"[A-Z]{2}-?\d{4,}\s", name):
        return 0  # a postal code
    before = re.sub(r"\([A-Z][a-z]+\)\s*$", "", text[max(start, a - 60) : a])
    if re.match(r"(?i)united\s+states\s+of\s+america$", name):
        # At the end of an address it is only the country.
        named = _BARE_ALIAS.match(text, b + 1, end) or _labels(text, b, min(end, b + 40))
        return 5 if first or named or re.match(r"[\s,]*(?:acting|represented)\b", after) else 0
    if BLANK_RE.fullmatch(name):
        apart = re.search(r"(?:\n|;|(?i:\band)[\s:\-–—]*|\)\s)[ \t]*$", before)
        called = re.match(
            r"[^;]{0,300}?\b(?:hereinafter|hereafter|herein)\b[^;\"“]{0,40}[\"“]", after
        )
        return (
            3.5
            if first
            or (apart and called)
            or (re.match(r"[^()]{0,250}\(", after) and _labels(text, b, min(end, b + 320)))
            else 0
        )
    if re.match(
        r"(?i)(?:effective|date|suite|floor|p\.?\s?o\.?\s+box|room|building|unit|attention|page|source|exhibit|section|tel|fax|phone|united\s+states(?!\s+(?:department|small|\w+\s+(?:service|agency|administration)))|u\.?s\.?a\.?$|its|registration|company\s+number|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d|company\s+and|in$|department\s+of\s+justice\s+complaint)\b",
        name,
    ) or re.search(r",\s+Co\.$", name):
        return 0
    if re.match(r"(?i)(?:as\s+)?represented\s+by\b|in\s+(?:its|their|his|her)\s+capacity\b", name):
        return 0
    if _NOT_A_NAME.match(name) and not re.match(r"(?i)(?:the\s+)?secretary\s+of\s+state\b", name):
        return 0
    formed = has_form(name)
    if not formed and re.match(r"\s*:", after):
        return 0  # a field label
    if not formed and re.match(PLACE + r"(?:$|\s+(?:\d|of\b))", name, re.I):
        return 0
    score = 0.0
    separated = False
    if formed and (row := re.search(r"([\w.]+),\s+$", before)) and FORM_RE.fullmatch(row[1]):
        score += 1  # "ACME CORPORATION, BETA INC."
    if (
        not formed
        and re.search(r"[^)\s]\s*,\s*$", before)
        and not re.search(r"(?i)\band\b\W*$", before)
    ):
        score -= 2  # inside a list of address lines more often than not
    if formed:
        score += 2.5
    elif looks_organisational(name):
        score += 1
    if first:
        score += 2
    if re.search(
        r"(?i)(?:\band[\s:\-–—]*(?:\(?\w{1,3}[).]\s*)?(?:the\s+)?|;\s*|\)\s*,?\s*|\(\w{1,3}\)\s*|\b\d\.\s*|\n\s*)$",
        before,
    ):
        score += 1
        separated = True
    paren = re.match(r"[\s,]*\(", after)
    labels = _labels(text, b, min(end, b + 60)) if paren else []
    if not paren and score > 0:
        chunk = re.split(r"(?i)[),]\s+and\s", text[b : min(end, b + 320)])[0]
        score += (2 if separated else 0.75) * any(
            not _COLLECTIVE.match(x[0]) for x in _labels(text, b, b + len(chunk) + 1)
        )
    if (job := AS_ROLE.match(text, b, min(end, b + 90))) and is_role(clean(job["role"])):
        score += 2.5
    # "..., and Ann Reed and Bo Lee."
    if (
        separated
        and re.fullmatch(r"[A-Z][a-z]+\s(?:[A-Z]\.\s?|[A-Z][a-z]+\s){1,2}[A-Z][a-z]+", name)
        and not looks_organisational(name)
        and re.match(r"(?:,?\s+and\s+[A-Z]|\.\s|,?\s*$)", after)
    ):
        score += 2
    if labels and not _COLLECTIVE.match(labels[0][0]):
        score += 2.5 + 0.5 * bool(PERSON_RE.fullmatch(name))
    elif paren and (bare := _BARE_ALIAS.match(text, b + paren.end() - 1, end)):
        score += 3 if is_role(clean(bare[1])) else 1.5
    if re.match(
        r"(?i)[\s,]*(?:\([^)]{0,80}\))?[\s,]*(?:an?\s+(?:individual|resident|citizen|natural\s+person|(?:single|married)\s+(?:wo)?man)|residing)\b",
        after,
    ):
        score += 1.5
    if re.match(
        r"(?i)[\s,]*(?:\([^)]{0,80}\))?[\s,]*(?:an?|the|whose|having|with|located|organi[sz]ed|incorporated|existing|of|at|acting|represented|duly|residing|on\s+behalf|doing|formerly|d/b/a|f/k/a)\b",
        after,
    ):
        score += 1.5
        if re.match(
            rf"(?i)[\s,]*(?:an?\s+)(?:[\w'’\-]+\s+){{0,5}}?(?:{ENTITY_TYPE_RE.pattern.replace('(?i)', '')})",
            after,
        ):
            score += 1.5
    elif re.match(r"[\s,]*\d{1,5}\s+[A-Z]", after):
        score += 1.5
    if (
        _RELATION.search(before)
        and not re.search(r"(?i)\b(?:agreement|agrees?|understanding|contract)\s+with\s+$", before)
    ) or (not formed and re.search(r"\b(?:in|at|of)\s+[A-Z]\w+,?\s+and\s+$", before)):
        score -= 4
    if (
        place_code(name)
        or re.fullmatch(r"[\d\W]+", name)
        or (re.match(r"\d+\s+\w+", name) and not formed)
    ):
        score -= 4
    if re.match(r"\s*,?\s+[A-Z]{2}\s+\d{5}", after) or (
        re.match(r"\s*,\s*" + PLACE, after) and not formed
    ):
        score -= 3
    if not formed and re.search(
        r"(?i)\b(?:street|road|avenue|drive|suite|floor|boulevard|lane|highway|building|parkway|plaza)\b(?!\s+(?:properties|partners|capital|bank|associates|investors|holdings|trust|fund|realty|corp|inc))",
        name,
    ):
        score -= 4
    if only_role(name) and not formed:
        score -= 2
    if text.count(";", start, end) >= 3 and a > start:  # one name after the other
        if formed and re.search(r"[a-z],\s+$", before):
            score += 1
        if re.search(r";\s*$", before) and re.fullmatch(
            r"[A-Z][a-z]+(?:\s[A-Z]\.)?\s[A-Z][a-z]+", name
        ):
            score += 2
    return score
