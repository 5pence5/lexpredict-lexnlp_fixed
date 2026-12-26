# SPDX-License-Identifier: MIT
"""Keep the labels on an inline list of rates or a payment schedule.

The duty may end at the colon, in the first row, or after the entire list.
Read only the immediately following entries with the same form. Each
quotation comes from the source, even if the arithmetic disagrees.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

from .facts import Amount, Norm, Range
from .intervals import Within

_PAY: Final = re.compile(r"(?:pay|remit|be\s+paid|charge|be\s+charged)\b", re.I)
_RATES: Final = re.compile(
    r"\bfollowing\s+(?:(?:hourly|daily|weekly|monthly|annual)\s+)?rates?\s*$", re.I
)
_NEW_ACT: Final = re.compile(
    r"\b(?:shall|will|may(?=\s+[a-z])|must|agrees?|pays?|charges?|refunds?|if|unless|except|or|"
    r"examples?|illustrative|estimates?|estimated|alternative|instead|excluding|reimbursements?)\b",
    re.I,
)
_RATE_LABEL: Final = re.compile(
    r"(?:\([a-z\d]{1,5}\)\s*)?[\w\u2019'/& -]{1,65}[:\-\u2013\u2014]?", re.I
)
_ROW_START: Final = re.compile(r"\s*(?:(?:\([a-z\d]{1,5}\)|\d{1,2}[.)]|-)\s*)?", re.I)
_NEXT_ROW: Final = re.compile(r"(?:\s*and\b)?" + _ROW_START.pattern, re.I)
_ALTERNATIVE: Final = re.compile(r"\s*(?:or|whichever|instead|alternatively)\b", re.I)
_PAIR: Final = re.compile(r"\s*(?:(?:deposit|instal{1,2}ment)\s*)?\(\s*", re.I)
_WHEN: Final = re.compile(
    r"\s*\)\s*(?:(?:to\s+be\s+paid|payable|due)\s+)?"
    r"(?:at|on|upon|within|after|before|by)\s+",
    re.I,
)
_CLOSE: Final = re.compile(r"\s*\)")
_DUE: Final = re.compile(
    r"\s*(?:(?:to\s+be\s+paid|payable|due)\s+)?"
    r"(?P<cue>on\s+or\s+(?:before|after)|not?\s+(?:later|earlier)\s+than"
    r"|at|on|upon|within|after|before|by)\s+",
    re.I,
)
_END: Final = re.compile(r"[;\n]|\.(?=\s|$)")
_ABBREVIATION: Final = re.compile(
    r"\b(?:jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|no|art|sec|para)$", re.I
)
_CLOCK_DATE: Final = re.compile(r"(?<=[ap]\.m)\.\s+(?:[a-z]{2,4}\s+)?on\b", re.I)
_TOTAL: Final = re.compile(
    r"\b(?:the\s+)?(?:(?:total|contract|aggregate)\s+)?(?:fees?|price|cost|amount|sum|total)"
    r"(?:\s+for\s+[^.:;\n]{1,55})?(?:\s+(?:shall\s+be|is|are|of)|\s*:)\s*$",
    re.I,
)
_SCHEDULE: Final = re.compile(
    r"\s*[.;]?\s*(?:payment\s+schedule|schedule\s+of\s+payments|instal{1,2}ments)\s*:\s*", re.I
)
_LIMIT: Final = 1800


@dataclass(frozen=True, slots=True)
class PriceList:
    """A group of figures that need their row labels to be understood."""

    rule: str
    lead: Range
    span: Range
    entries: tuple[Amount, ...]
    note: str


def _lead(text: str, norm: Norm, stop: int) -> Range | None:
    """Look for a colon in the action. Never cross the next duty."""
    if norm.kind != "obligation" or not norm.action:
        return None
    start, end = norm.action
    if not (verb := _PAY.match(text, start, end)):
        return None
    colon = text.find(":", start, min(end + 3, start + 128, stop))
    if colon < 0 or _NEW_ACT.search(text, verb.end(), colon):
        return None
    return start, colon


def following(text: str, norm: Norm, amounts: Within[Amount], stop: int) -> PriceList | None:
    """Keep the printed rates or instalment amounts beside their labels."""
    lead = _lead(text, norm, stop)
    if not lead:
        return None
    start, colon = lead
    stop = min(stop, colon + _LIMIT)
    rows = [a for _, _, a in amounts.overlapping(colon + 1, stop)]
    if len(rows) < 2 or rows[0].start < colon + 1:
        return None
    if _RATES.search(text, start, colon):
        return _rates(text, start, colon, rows)
    if len(rows) < 4 or not re.match(r"(?:pay|remit)\b", text[start:colon], re.I):
        return None
    return _instalments(text, norm, colon, stop, rows, amounts)


def _rates(text: str, start: int, colon: int, rows: list[Amount]) -> PriceList | None:
    first = rows[0]
    if first.kind != "rate" or not first.currency or not first.per:
        return None
    prev = colon + 1
    entries: list[Amount] = []
    for a in rows:
        gap = text[prev : a.start]
        if a.start < prev or len(gap) > 75:
            break
        if entries and not re.search(r"[\n;,|.]", gap):
            break
        label = gap.strip().lstrip(".,;|").strip()
        if not _RATE_LABEL.fullmatch(label) or _NEW_ACT.search(label):
            break
        if a.kind != first.kind or a.currency != first.currency or a.per != first.per:
            return None
        entries.append(a)
        prev = a.end
    if len(entries) < 2:
        return None
    return PriceList(
        "rate_list",
        (start, colon + 1),
        (first.start - len(text[colon + 1 : first.start].lstrip()), prev),
        tuple(entries),
        "Check which row applies before using an individual rate.",
    )


def _total(text: str, norm: Norm, amounts: Within[Amount]) -> tuple[int, Amount] | None:
    """Require an explicit total immediately before the payment schedule heading."""
    nearby = amounts.overlapping(max(0, norm.start - 56), norm.start)
    if len(nearby) != 1:
        return None
    start, end, amount = nearby[0]
    if amount.kind != "fixed" or end > norm.start or not _SCHEDULE.fullmatch(text, end, norm.start):
        return None
    if cue := _TOTAL.search(text, max(0, start - 115), start):
        if _NEW_ACT.search(text, max(0, cue.start() - 20), cue.start()):
            return None
        return cue.start(), amount
    return None


def _check(entries: list[Amount], total: Amount | None) -> str:
    """Compare the printed figures exactly, without any float or decimal rounding."""
    unknown = "Check the instalments against the original payment schedule."
    values = []
    for a in entries + ([total] if total else []):
        if (
            a.caution
            or not isinstance(a.value, str)
            or not re.fullmatch(r"\d{1,32}(?:\.\d{1,18})?", a.value)
        ):
            return unknown
        values.append(Fraction(a.value))
    expected = values.pop() if total else sum(values[1::2])
    shares = values[::2]
    if sum(shares) != 100:
        return "The printed instalment percentages do not add up to 100%."
    if any(p * expected != v * 100 for p, v in zip(shares, values[1::2], strict=True)):
        return (
            "The printed instalment amounts and percentages do not reconcile. Check the schedule."
        )
    return "The percentages and amounts describe the same instalments. Count each payment once."


def _row_end(text: str, value: Amount, stop: int) -> int | None:
    """Include the event in the price quotation, including a date or clause number."""
    when = _WHEN.match(text, value.end, stop)
    return _event_end(text, when.end(), stop) if when else None


def _event_end(text: str, start: int, stop: int, *, timing: bool = False) -> int | None:
    limit = min(stop, start + 120)
    for mark in _END.finditer(text, start, limit):
        if mark[0] == "." and (
            _ABBREVIATION.search(text, start, mark.start())
            or (timing and _CLOCK_DATE.match(text, mark.start(), limit))
        ):
            continue
        end = mark.end()
        break
    else:
        if limit != len(text):
            return None
        end = limit
    event = text[start:end]
    if not re.search(r"\w", event) or re.search(r"[%$£€]", event) or _NEW_ACT.search(event):
        return None
    return end


def payment_times(text: str, norm: Norm, figures: Within[str], stop: int) -> tuple[Range, ...]:
    """Read the times in repeated rows even if the price itself is redacted."""
    lead = _lead(text, norm, stop)
    if not lead:
        return ()
    start, colon = lead
    if not re.match(r"(?:pay|remit)\b", text[start:colon], re.I) or _RATES.search(
        text, start, colon
    ):
        return ()
    prev = colon + 1
    stop = min(stop, colon + _LIMIT)
    rows = figures.overlapping(prev, stop)
    shape = ""
    times: list[Range] = []
    i = 0
    while i < len(rows):
        left, right, kind = rows[i]
        lead_in = _NEXT_ROW if times else _ROW_START
        if left < prev or not lead_in.fullmatch(text, prev, left):
            break
        i += 1
        if kind == "percent" and i < len(rows) and _PAIR.fullmatch(text, right, rows[i][0]):
            # "25% ($250) upon delivery" gives one time, not two.
            if rows[i][2] != "money" or not (close := _CLOSE.match(text, rows[i][1], stop)):
                return ()
            right, kind = close.end(), "pair"
            i += 1
        if shape and shape != kind:
            return ()
        shape = kind
        when = _DUE.match(text, right, stop)
        if not when or not (end := _event_end(text, when.end(), stop, timing=True)):
            return ()
        if _ALTERNATIVE.match(text, end, stop):
            return ()
        begin = when.start("cue")
        times.append((begin, begin + len(text[begin:end].rstrip(" \t\r\n.;"))))
        prev = end
    return tuple(times) if len(times) >= 2 else ()


def _instalments(
    text: str, norm: Norm, colon: int, stop: int, rows: list[Amount], amounts: Within[Amount]
) -> PriceList | None:
    """Keep rows such as '25% ($250) on signing' and '75% ($750) on delivery' together."""
    prev = colon + 1
    entries: list[Amount] = []
    for i in range(0, len(rows) - 1, 2):
        share, value = rows[i : i + 2]
        if share.kind != "percent" or not _ROW_START.fullmatch(text, prev, share.start):
            break
        if (
            value.kind != "fixed"
            or share.end > value.start
            or not _PAIR.fullmatch(text, share.end, value.start)
        ):
            return None
        if not value.currency or (entries and value.currency != entries[-1].currency):
            return None
        end = _row_end(text, value, stop)
        if end is None:
            return None
        entries.extend((share, value))
        prev = end
    if len(entries) < 4:
        return None
    # Do not claim a percentage mismatch when another instalment has been
    # cut off or is missing its own printed amount.
    gap = _ROW_START.match(text, prev, min(stop, prev + 48))
    if gap and re.match(r"\d+(?:\.\d+)?\s*%", text[gap.end() : gap.end() + 20]):
        return None
    start = norm.start
    total = None
    if before := _total(text, norm, amounts):
        start, total = before
        if total.currency != entries[-1].currency:
            return None
    note = _check(entries, total)
    if total:
        entries.insert(0, total)
    return PriceList("instalments", (norm.start, colon + 1), (start, prev), tuple(entries), note)
