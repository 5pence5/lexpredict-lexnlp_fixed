# SPDX-License-Identifier: MIT
"""Find the price table or named fee section an action expressly incorporates.

A reference to a whole schedule says very little by itself. Require a payment
action, words tying its price to that schedule, and a matching table heading.
Keep the table intact. An entry may be a threshold, a share or a total.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from .facts import Amount, Clause, Norm, Range, Reference
from .intervals import Within

_PAY: Final = re.compile(
    r"(?:pay|remit|share|divide|distribute|deposit|contribute|make|transfer)\b", re.I
)
_SUBJECT: Final = re.compile(
    r"\b(deposit|revenue|proceed|fee|charge|payment|instal{1,2}ment|rate|price|rent|premium|"
    r"contribution|commission|royalty|royaltie)s?\b",
    re.I,
)
_POINTS: Final = re.compile(
    r"\b(?:(?:as\s+)?(?:set\s+(?:out|forth)|specified|listed|detailed|shown|stated|described)"
    r"\s+(?:in|on|under)|in\s+accordance\s+with|according\s+to|as\s+per|"
    r"(?:at\s+)?(?:the\s+)?rates?\s+in)\s+(?:the\s+)?(?:attached\s+)?$",
    re.I,
)
_OTHER_ACT: Final = re.compile(
    r"[;!?]|\.(?:\s|$)|\b(?:shall|must|may|will|agrees?|provided|if|unless|except|"
    r"subject\s+to|notwithstanding|only|portion|rather\s+than|excluding|instead\s+of|"
    r"in\s+lieu\s+of|no|not(?!\s+limited\s+to))\b",
    re.I,
)
_OTHER_TOPIC: Final = re.compile(
    r"\b(?:accounts?|addresses|address|methods?|details?|dates?|times?|timing|procedures?|"
    r"forms?|formats?|registers?|records?|reports?|invoices?|documents?|notices?|refunds?|"
    r"reimbursements?|damages|penalties|deductibles?|instructions?|manner|frequency|place)\b",
    re.I,
)
_ALTERNATIVE: Final = re.compile(
    r"\s*(?:,\s*)?(?:or\b|and\s+(?:schedule|annex|appendix|exhibit|table|section|clause)\b)",
    re.I,
)
_QUALIFIER: Final = re.compile(
    r"[\s,]*(?:(?:without|regardless\s+of|irrespective\s+of)\s+[^;.!?]{1,160},\s*)?", re.I
)
_SAMPLE: Final = re.compile(
    r"\b(?:examples?|illustrations?|illustrative|sample|hypothetical|specimen|proposed|"
    r"indicative|non[- ]?binding|estimates?|for\s+information\s+only)\b",
    re.I,
)
_BREAK: Final = re.compile(r"[.!?;]\s+")
_COLUMNS: Final = re.compile(
    r"\b(?:thresholds?|tiers?|bands?|above|below|minimum|maximum|total|per\s+unit)\b", re.I
)
_LEVEL: Final = re.compile(r"\b(?:tiers?|bands?|plans?|classes|levels?|packages?)\b", re.I)
_MAX_TABLE: Final = 3000
_MAX_HEADER: Final = 360
_MAX_REQUEST: Final = 600
_TAIL: Final = 180  # a trailing qualifier and "as per the attached Schedule ..."


def _subject(words: str) -> str | None:
    if match := _SUBJECT.search(words):
        return match[1].lower().replace("royaltie", "royalty").replace("install", "instal")
    return None


def request(
    text: str, norm: Norm, joined: Range | None, references: Within[Reference]
) -> tuple[str, Reference] | None:
    """Return an unambiguous price reference in this action, or its immediate qualifier."""
    if norm.kind != "obligation" or not norm.action:
        return None
    start, end = norm.action
    if not _PAY.match(text, start, end):
        return None
    # Never reach into a second promise quoting the same opening.
    stop = min(start + _MAX_REQUEST, joined[1] if joined else end + _TAIL)
    if boundary := _BREAK.search(text, start, stop):
        stop = boundary.start()
    refs = [r for a, b, r in references.overlapping(start, stop) if a >= start and b <= stop]
    if len(refs) != 1:
        return None
    ref = refs[0]
    if ref.relation != "refers_to" or len(ref.targets) != 1:
        return None
    if any(
        a < ref.end and ref.start < b for a, b in (*norm.conditions, *norm.exceptions, *norm.timing)
    ):
        return None
    before = text[start : ref.start]
    cue = _POINTS.search(before)
    if not cue or _OTHER_ACT.search(before) or _OTHER_TOPIC.search(before):
        return None
    if _ALTERNATIVE.match(text, ref.end, stop) or _SAMPLE.search(text, start, stop):
        return None
    price = before[: cue.start()]
    # Permit a trailing list of examples of the revenue being shared. Do
    # not follow a citation past another act such as "and keep accounts".
    main = price.split(",", 1)[0]
    if re.search(r"\b(?:and|or|then)\b", main, re.I):
        return None
    if price.lower().startswith("make ") and not re.search(
        r"\b(?:payments?|deposits?|contributions?|instal{1,2}ments?)\b", main, re.I
    ):
        return None
    if ref.start > end and not _QUALIFIER.fullmatch(price[end - start :]):
        return None
    subject = _subject(main) or _subject(cue[0])
    return (subject, ref) if subject else None


@dataclass(frozen=True, slots=True)
class PriceTable:
    """The original words, including headers, and the individual entries."""

    subject: str
    span: Range
    entries: tuple[Amount, ...]


def read_table(text: str, clause: Clause, amounts: Within[Amount]) -> PriceTable | None:
    """Accept a single compact grid with a visible subject and repeated prices."""
    cells = amounts.overlapping(*clause.range)
    if not 2 <= len(cells) <= 160:
        return None
    first, last = cells[0][0], cells[-1][1]
    if first < clause.start or last > clause.end or last - first > _MAX_TABLE:
        return None
    # Start at the heading, after any preamble incorporating the schedule.
    prefix = text[max(clause.start, first - _MAX_HEADER) : first]
    cut = max((m.end() for m in _BREAK.finditer(prefix)), default=0)
    heading = prefix[cut:].lstrip()
    start = first - len(heading)
    subject = _subject(heading)
    if not subject or _SAMPLE.search(
        text, max(clause.start, start - 120), min(clause.end, last + 120)
    ):
        return None
    if _OTHER_ACT.search(heading) or _OTHER_TOPIC.search(heading):
        return None
    if any(_subject(m[0]) != subject for m in _SUBJECT.finditer(heading.splitlines()[0])):
        return None
    entries = []
    currencies = set()
    prev = first
    rows = 1
    for a, b, amount in cells:
        if a < prev or amount.kind not in {"fixed", "percent", "rate"}:
            return None
        if amount.currency:
            currencies.add(amount.currency)
        gap = text[prev:a]
        if len(gap) > 100 or _OTHER_ACT.search(gap) or _OTHER_TOPIC.search(gap):
            return None
        # In a grid of fee bands, "Premium" may be the name of a level.
        tier = gap.strip().lower() == "premium" and _LEVEL.search(heading)
        if not tier and any(_subject(m[0]) != subject for m in _SUBJECT.finditer(gap)):
            return None
        if "\n" in gap:
            rows += 1
        entries.append(amount)
        prev = b
    if len(currencies) > 1:
        return None
    # PDF and HTML readers sometimes deliver all the columns on one line.
    # A list of figures in prose does not suffice in that case.
    if rows < 2 and (len(entries) < 4 or not _COLUMNS.search(heading)):
        return None
    return PriceTable(subject, (start, last), tuple(entries))


@dataclass(frozen=True, slots=True)
class NamedPrice:
    """A specifically named section of a schedule. Without a figure, quote it for review."""

    section: Clause
    figure: Amount | None


_NAME: Final = re.compile(
    r"(?:[\w-]+\s+){1,4}(?:fees?|charges?|royalt(?:y|ies)|rents?|premiums?|"
    r"contributions?|commissions?|deposits?|instal{1,2}ments?)",
    re.I,
)
# Recognise a simple payee and an optional article. "Pay half of the"
# and "pay an amount equal to the" change what is actually payable.
_REMIT: Final = re.compile(
    r"(?:pay|remit)(?: to (?:the )?[\w-]+)?(?: (?:the [\w-]+ )?(?:the|a|an))?"
)
_NUMBER: Final = re.compile(r"^\s*(?:\d{1,3}(?:\.\d{1,3})*[.)]?|\([a-z]\))\s+", re.I)
_ANNIVERSARY: Final = (
    r"anniversary(?:\s+of\s+(?:the\s+)?(?:effective\s+date|start\s+date|commencement|"
    r"signing|execution|delivery))?"
)
_STATES: Final = re.compile(
    r"\s*(?:(?:pursuant\s+to|under)\s+(?:this|the)\s+(?:contract|agreement)\s+)?"
    r"(?:(?:is|are|equals?|shall\s+be|will\s+be)\s*)?[:=]?\s*"
    rf"(?:(?:on\s+)?(?:(?:the\s+)?(?:1st|first)\s+{_ANNIVERSARY}\s+and\s+)?"
    rf"each\s+(?:(?:subsequent|following)\s+)?{_ANNIVERSARY}(?:\s+during\s+the\s+term)?\s*:)?",
    re.I,
)
_CITES: Final = re.compile(
    r"\s+(?:(?:due|payable)\s+)?(?:under|pursuant\s+to|in)\s+"
    r"(?:clause|section|paragraph|article)\s+\d",
    re.I,
)
_UNCERTAIN: Final = re.compile(
    r"\b(?:if|unless|except|or|plus|instead|including|additional|provided|less|"
    r"subject\s+to|not|no|up\s+to|at\s+least|cap(?:ped)?|threshold|above|below|"
    r"waived|discounted|reduced|refundable|nonbinding|maximum|deduct(?:ed|ible)?|"
    r"multiplied|divided|adjust(?:able|ment|ed)|exclusive|excluding|approximately)\b",
    re.I,
)


def _normal(text: str) -> str:
    return " ".join(text.casefold().split()).replace("licence", "license")


def _matches(section: Clause, payment: str) -> bool:
    """Require the whole charge name, including qualifiers such as 'annual'."""
    heading = _normal(section.heading).strip(" .:-")
    if not _NAME.fullmatch(heading) or not payment.endswith(" " + heading):
        return False
    lead = payment[: -len(heading)].strip()
    return _REMIT.fullmatch(lead) is not None


def named_price(
    text: str,
    norm: Norm,
    ref: Reference,
    schedule: Clause,
    children: Iterable[Clause],
    amounts: Within[Amount],
) -> NamedPrice | None:
    """Read one charge explicitly incorporated from a uniquely titled schedule section."""
    if not norm.action or _SAMPLE.search(schedule.heading):
        return None
    lead = text[norm.action[0] : ref.start]
    point = _POINTS.search(lead)
    if not point:
        return None
    payment, _, detail = _normal(lead[: point.start()]).partition(",")
    sections = (schedule, *children)
    first_child = min((c.start for c in sections[1:]), default=schedule.end)
    if _SAMPLE.search(text, schedule.start, min(first_child, schedule.start + _MAX_HEADER)):
        return None
    options = [c for c in sections if _matches(c, payment.strip())]
    if len(options) != 1:
        return None
    section = options[0]
    if not schedule.start <= section.start < section.end <= schedule.end:
        return None
    if section.end - section.start > 1800 or _SAMPLE.search(text, *section.range):
        return None
    cells = amounts.overlapping(*section.range)
    if not cells or any(a < section.start or b > section.end for a, b, _ in cells):
        return None
    start, _, first = cells[0]
    heading = _normal(section.heading).strip(" .:-")
    head = _normal(text[section.start : start])
    pos = head.find(heading)
    if pos < 0 or pos > 48:
        return None
    # "1. SERVICE FEE 1.1 The service fee is $40". A nearby figure in a
    # sentence about expenses or a different charge is insufficient.
    body = _NUMBER.sub("", head[pos + len(heading) :].lstrip(" .:-"))
    body = body.removeprefix("the ")
    if body.startswith(heading) and not body[len(heading) : len(heading) + 1].isalnum():
        body = body[len(heading) :]
    elif body:
        return None
    if not _STATES.fullmatch(body):
        return NamedPrice(section, None) if _CITES.match(body) else None
    if (
        len(cells) != 1
        or detail.strip(", ")
        or _UNCERTAIN.search(text, *section.range)
        or _UNCERTAIN.search(text, ref.end, norm.end)
        or not re.fullmatch(r"\d+(?:\.\d+)?", first.value or "")
        or first.cap is not None
        or not first.currency
        or first.caution
        or not (
            first.kind in {"fixed", "rate"}
            or (first.kind == "floor" and heading.startswith("minimum "))
        )
    ):
        return NamedPrice(section, None)
    return NamedPrice(section, first)
