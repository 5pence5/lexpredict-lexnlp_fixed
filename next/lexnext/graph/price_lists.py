# SPDX-License-Identifier: MIT
"""Keep the labels on an inline list of fees, rates or a payment schedule.

The duty may end at the colon, in the first row, or after the entire list.
Read only the immediately following entries with the same form. Each
quotation comes from the source, even if the arithmetic disagrees.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

from .facts import Amount, Norm, Range, Term
from .intervals import Within
from .model import ContractGraph, Edge, Span

_PAY: Final = re.compile(r"(?:pay|remit|be\s+paid|charge|be\s+charged)\b", re.I)
_RATES: Final = re.compile(
    r"\bfollowing\s+(?:(?:hourly|daily|weekly|monthly|annual)\s+)?rates?\s*$", re.I
)
_PAYEE: Final = r"(?:(?i:the)\s+)?[A-Z][\w'\u2019-]*(?:\s+[A-Z][\w'\u2019-]*){0,2}"
_FEE_HEADING: Final = re.compile(
    r"(?i:pay|remit|be\s+paid|charge|be\s+charged)\s+"
    rf"(?:(?!(?i:the\s+following)\b)(?P<recipient>{_PAYEE})\s+)?"
    r"(?i:(?:(?:the\s+)?following|these)\s+(?:service\s+)?"
    r"(?P<fees>fees(?:\s+and\s+charges)?|charges|prices))"
    rf"(?:\s+(?i:to)\s+(?P<to>{_PAYEE}))?\s*"
)
_FEE_SEPARATOR: Final = re.compile(r"(?:[ \t]*(?:[.,;|\n]|\r\n)\s*(?:and\s+)?|\s+and\s+)", re.I)
_FEE_ROW: Final = re.compile(
    r"(?:(?:\([a-z\d]{1,4}\)|[a-z\d]{1,2}[.)]|[\u2022-])\s*)?"
    r"(?P<label>[^\W\d_]+(?:[ '&/\u2019-]+[^\W\d_]+)*)"
    r"(?:\s*[:\u2013\u2014]|\s+-)\s*",
    re.I,
)
_OTHER_PRICE: Final = re.compile(
    r"\b(?:or|no|not|optional|additional|extra|waive[ds]?|tax(?:es)?|vat|total|subtotal|net|"
    r"examples?|sample|estimates?|maximum|minimum|limit|cap|balance|credits?|deductions?|"
    r"rebates?|discounts?|available|including|interest|penalt(?:y|ies)|late|damages|"
    r"liability|deposits?|invoices?|costs?|when|upon|until|reduced|discounted|previous|"
    r"except|any|other|prior|free|deducted|allowances?|grants?|overdue|subject|minus)\b",
    re.I,
)
_PARAGRAPH: Final = re.compile(r"\n[ \t\r]*\n")
_QUALIFIER: Final = (
    r"if|unless|except|or|whichever|provided\s+that|subject\s+to|only\s+when|"
    r"instead|alternatively|on\s+condition\s+that"
)
_NEW_ACT: Final = re.compile(
    rf"\b(?:shall|will|may(?=\s+[a-z])|must|agrees?|pays?|charges?|refunds?|{_QUALIFIER}|"
    r"examples?|illustrative|estimates?|estimated|alternative|excluding|reimbursements?)\b",
    re.I,
)
_RATE_LABEL: Final = re.compile(
    r"(?:\([a-z\d]{1,5}\)\s*)?[\w\u2019'/& -]{1,65}[:\-\u2013\u2014]?", re.I
)
_ROW_START: Final = re.compile(r"\s*(?:(?:\([a-z\d]{1,5}\)|\d{1,2}[.)]|-)\s*)?", re.I)
_NEXT_ROW: Final = re.compile(r",?(?:\s*and\b)?" + _ROW_START.pattern, re.I)
_INLINE_ROW: Final = re.compile(r"(?:,(?:\s*and\b)?|\s+and\b)" + _ROW_START.pattern + r"\Z", re.I)
_ALTERNATIVE: Final = re.compile(rf"\s*(?:(?:and|but)\s+)?(?:{_QUALIFIER})\b", re.I)
_PAIR: Final = re.compile(r"\s*(?:(?:deposit|instal{1,2}ment)\s*)?\(\s*", re.I)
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
_NUMBERS: Final = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_NUMBER: Final = rf"(?:{'|'.join(_NUMBERS)}|\d{{1,2}})"
_COUNT: Final = re.compile(rf"\b({_NUMBER})\s+(?:equal\s+)?instal{{1,2}}ments?\b", re.I)
_PARTS: Final = re.compile(
    r"\s*,?\s*(?:(?:payable|to\s+be\s+paid)\s+)?(?:as\s+follows|"
    rf"in\s+(?:(?:the\s+)?following\s+|(?:{_NUMBER}\s+)?(?:equal\s+)?)instal{{1,2}}ments)"
    r"\s*",
    re.I,
)
_LIMITED: Final = re.compile(
    r"\b(?:above|below|over|under|up\s+to|more\s+than|less\s+than|exceed(?:ing)?|"
    r"limited\s+to|least|most|maximum|minimum|cap|threshold|between)\b",
    re.I,
)
_LIMIT: Final = 1800
_SELECT: Final = re.compile(
    r"(?:pay|repay|prepay|withdraw|redeem|transfer|distribute|contribute)\s+"
    r"(?:(?:the|an?|its|their)\s+)?",
    re.I,
)
_SHARE: Final = re.compile(r"\b(?:percentage|proportion|fraction|share|rate)$", re.I)
_BOUND: Final = re.compile(
    r"\b(?:(?:minimum|maximum)(?:\s+of)?|at\s+(?:least|most)|"
    r"(?:more|less|greater|lower)\s+than|up\s+to|not\s+exceed(?:ing)?)\s*$",
    re.I,
)
_OTHER_SUM: Final = re.compile(
    r"[$£€¥%]|\d|\b(?:plus|minus|less|and|or|except|net\s+of|subject\s+to)\b", re.I
)
_ILLUSTRATION: Final = re.compile(
    r"\b(?:e\.g\.|(?:examples?|illustrations?|illustrative|estimated?|hypothetical|"
    r"formerly|replaced|for\s+instance|without\s+limitation)\b)",
    re.I,
)
_GROSS: Final = re.compile(r"\bgross\b", re.I)
_NET: Final = re.compile(r"\bnet\b", re.I)
_FOLLOWS: Final = re.compile(r"\s*,?\s*(?:payable\s+)?as\s+follows\s*:", re.I)
_ONE_PRICE: Final = re.compile(
    r"(?i:pay|remit|be\s+paid|charge|be\s+charged)\s+"
    rf"(?:(?:(?i:to)\s+)?(?P<recipient>{_PAYEE})\s+)?"
    r"(?i:(?:(?:(?:an?|the|its|their)\s+)?"
    r"(?:(?:annual|quarterly|monthly|weekly|yearly|earned|licen[cs]e|service)\s+){0,2}"
    r"(?:royalty|commission|fee|sum|price|amount|payment)\s+)?as\s+follows)\s*"
)
_NUMBERED: Final = re.compile(r"(?P<number>\d{1,3}(?:\.\d{1,3}){1,6})\.?\s+")
_FIRST: Final = re.compile(r"(?:\((?:a|i|1)\)|(?:a|i|1)[.)])\s*", re.I)
_OF: Final = re.compile(r"\bof\b", re.I)
_BASE: Final = re.compile(
    r"\bof\s+(?:(?:the\s+)?(?:sum|amount|value|total)\s+of\s+)?"
    r"(?:(?:the|its|their)\s+)?"
    r"(?:(?:annual|yearly|monthly|quarterly|weekly|adjusted|gross|net|total|invoiced)\s+){0,4}"
    r"(?:sales|revenues?|profits?|proceeds|receipts|income|turnover|premiums?|"
    r"royalties|earnings|fees|invoice\s+(?:amount|value)|purchase\s+price)$",
    re.I,
)
_FULL_STOP: Final = re.compile(r"\.(?=\s|$)")


@dataclass(frozen=True, slots=True)
class PriceList:
    """A group of figures with their row labels. Empty entries mean review only."""

    rule: str
    lead: Range
    span: Range
    entries: tuple[Amount, ...]
    note: str
    events: tuple[Range | None, ...] = ()
    definition: Term | None = None


def defined_limits(
    text: str, norm: Norm, amounts: Within[Amount], uses: Within[Term]
) -> PriceList | None:
    """Quote all bounds on a defined percentage together, including retained shares."""
    if not norm.action or norm.kind not in ("obligation", "permission", "right"):
        return None
    start, stop = norm.action
    intro = _SELECT.match(text, start, stop)
    if not intro:
        return None
    terms = [
        (a, b, term)
        for a, b, term in uses.overlapping(start, stop)
        if a == intro.end() and b <= stop and _SHARE.search(term.term)
    ]
    if len(terms) != 1:
        return None
    a, b, term = terms[0]
    if any(s < b and a < e for s, e in (*norm.conditions, *norm.exceptions, *norm.timing)):
        return None
    if term.end - term.start > 640 or not (b <= term.start or term.end <= a):
        return None
    if text[a:b].casefold().split() != term.term.casefold().split():
        return None
    if _OTHER_SUM.search(text, b, stop) or _ILLUSTRATION.search(text, term.start, term.end):
        return None
    if (_GROSS.search(text, b, stop) and _NET.search(text, term.start, term.end)) or (
        _NET.search(text, b, stop) and _GROSS.search(text, term.start, term.end)
    ):
        return None
    # A formula reader may only have found the reference itself, extending
    # into a deadline. Never replace a separate price printed in the action.
    for left, right, amount in amounts.overlapping(*norm.range):
        if (
            amount.kind != "formula"
            or amount.value is not None
            or amount.caution
            or amount.currency
            or amount.cap is not None
            or not (left == a and right >= b)
        ):
            return None
    entries = []
    for left, right, amount in amounts.overlapping(*term.range):
        if (
            left < term.start
            or right > term.end
            or amount.kind not in ("percent", "floor", "cap")
            or amount.currency
            or amount.per
            or amount.value is None
            or amount.cap is not None
            or not re.search(r"%|\bper\s*cent\b", text[left:right], re.I)
            or not _BOUND.search(text, max(term.start, left - 48), left)
        ):
            return None
        entries.append(amount)
    if not 2 <= len(entries) <= 4:
        return None
    return PriceList(
        "defined_limits",
        (a, b),
        term.range,
        tuple(entries),
        "Read the limits together. A percentage may apply to the remaining balance.",
        definition=term,
    )


@dataclass(frozen=True, slots=True)
class _Schedule:
    """A run of similar rows. A share and a price in the same row have one time."""

    shape: str
    times: tuple[Range, ...]
    end: int


def _lead(text: str, norm: Norm, stop: int) -> Range | None:
    """Look for a colon in the action. Never cross the next duty."""
    if norm.kind != "obligation" or not norm.action:
        return None
    start, end = norm.action
    if not (verb := _PAY.match(text, start, end)):
        return None
    colon = text.find(":", start, min(end + 3, start + 128, stop))
    if colon < 0:
        # Some readers end the action before "as follows", but keep
        # the words in the duty. Do not reach into a different sentence.
        follows = _FOLLOWS.match(text, end, min(norm.end + 3, start + 128, stop))
        if not follows:
            return None
        colon = follows.end() - 1
    if act := _NEW_ACT.search(text, verb.end(), colon):
        # "Charges" may be a noun in a fee heading.
        heading = _FEE_HEADING.fullmatch(text, start, colon)
        if not heading or not heading.start("fees") <= act.start() < heading.end("fees"):
            return None
    return start, colon


def following(text: str, norm: Norm, amounts: Within[Amount], stop: int) -> PriceList | None:
    """Keep the printed fees, rates or instalment amounts beside their labels."""
    lead = _lead(text, norm, stop)
    if not lead:
        return None
    start, colon = lead
    if fee := _FEE_HEADING.fullmatch(text, start, colon):
        if fee["recipient"] and fee["to"]:
            return None
        recipient = fee["recipient"] or fee["to"]
        if recipient and (_NEW_ACT.search(recipient) or _OTHER_PRICE.search(recipient)):
            return None
        end = stop
        if blank := _PARAGRAPH.search(text, colon + 1, min(stop, colon + _LIMIT + 2)):
            end = blank.start()
        if end - colon <= _LIMIT:
            rows = [a for _, _, a in amounts.overlapping(colon + 1, end)]
            if (
                rows
                and 0 < rows[0].start - colon <= 101
                and _FEE_ROW.fullmatch(text[colon + 1 : rows[0].start].lstrip())
            ):
                return _fees(text, start, colon, end, rows)
    end = min(stop, colon + _LIMIT)
    rows = [a for _, _, a in amounts.overlapping(colon + 1, end)]
    if not rows or rows[0].start < colon + 1:
        return None
    if len(rows) >= 2 and _RATES.search(text, start, colon):
        return _rates(text, start, colon, rows)
    if len(rows) >= 2 and re.match(r"(?:pay|remit)\b", text[start:colon], re.I):
        figures = [(a.start, a.end, "money" if a.kind == "fixed" else a.kind) for a in rows]
        if schedule := _schedule(text, start, colon, end, figures):
            return _instalments(text, norm, colon, schedule, rows, amounts)
    return _one_price(text, start, colon, stop, rows)


def _one_price(
    text: str, start: int, colon: int, stop: int, rows: list[Amount]
) -> PriceList | None:
    """Keep the base of a single royalty or commission with the figure after a colon."""
    lead = _ONE_PRICE.fullmatch(text, start, colon)
    if not lead or (lead["recipient"] and _OTHER_PRICE.search(lead["recipient"])):
        return None
    first = rows[0]
    if first.start - colon > 64 or first.end > stop:
        return None
    gap = text[colon + 1 : first.start].lstrip()
    marker = _NUMBERED.fullmatch(gap)
    if marker:
        if marker["number"].split(".")[-1] != "1":
            return None
    elif gap and not _FIRST.fullmatch(gap):
        return None
    # An amount with its own payment event may introduce instalments.
    if _DUE.match(text, first.end, stop):
        return None
    end = min(stop, colon + _LIMIT)
    # A blank line can separate two rates or a rate and its cap.
    # It cannot establish that the first rate stands alone.
    if punctuation := _FULL_STOP.search(text, first.start, end):
        row_end = punctuation.start()
        after = text[punctuation.end() : end].lstrip()
        # "2.1.1 5% of net sales. 2.2 Returns." ends the subsection.
        # "2.1.2" is a sibling of the price and needs the rest of the list.
        if marker and (heading := _NUMBERED.match(after)):
            if heading["number"].count(".") < marker["number"].count("."):
                end = row_end
        elif not after:
            end = row_end
    else:
        row_end = end
    if end == colon + _LIMIT or first.end > end:
        return None
    span = (start, start + len(text[start:end].rstrip()))
    value = text[first.start : row_end].rstrip()
    one = first.end == first.start + len(value)
    if first.kind == "percent":
        base = _OF.search(value)
        one = (
            base is not None
            and _BASE.fullmatch(value, base.start()) is not None
            and len(value[: base.start()].rstrip()) <= first.end - first.start
            and not _NEW_ACT.search(value)
        )
        note = "Read the percentage with its quoted base."
    else:
        one = one and first.kind in ("fixed", "rate") and bool(first.currency)
        note = "Read the price with its billing period and terms."
    if (
        not one
        or end != row_end
        or (len(rows) > 1 and rows[1].start < end)
        or not re.fullmatch(r"\d+(?:\.\d+)?", first.value or "")
        or first.caution
        or first.cap is not None
    ):
        return PriceList(
            "fee_review",
            (start, colon + 1),
            span,
            (),
            "Check the complete payment terms before relying on this figure.",
        )
    return PriceList("single_price", (start, colon + 1), span, (first,), note)


def _fees(text: str, start: int, colon: int, stop: int, rows: list[Amount]) -> PriceList:
    """Do not detach a single fee when we cannot read its neighbours safely."""
    review = PriceList(
        "fee_review",
        (start, colon + 1),
        (start, start + len(text[start:stop].rstrip())),
        (),
        "Check the fee list and any qualifications before relying on an individual charge.",
    )
    prev = colon + 1
    entries: list[Amount] = []
    labels: set[str] = set()
    for amount in rows:
        left, right = amount.range
        if (
            left < prev
            or left - prev > 100
            or right > stop
            or amount.kind not in ("fixed", "rate")
            or (amount.kind == "rate") != bool(amount.per)
            or not amount.currency
            or (entries and amount.currency != entries[0].currency)
            or amount.caution
            or amount.cap is not None
            or amount.base
            or not re.fullmatch(r"\d+(?:\.\d+)?", amount.value or "")
        ):
            return review
        gap = text[prev:left]
        if entries:
            separator = _FEE_SEPARATOR.match(gap)
            if not separator:
                return review
            gap = gap[separator.end() :]
        row = _FEE_ROW.fullmatch(gap.lstrip())
        if not row:
            return review
        label = row["label"].casefold()
        if label in labels or _NEW_ACT.search(label) or _OTHER_PRICE.search(label):
            return review
        labels.add(label)
        entries.append(amount)
        prev = right
    if len(entries) < 2 or text[prev:stop].strip() not in ("", ".", ";"):
        return review
    return PriceList(
        "fee_list",
        (start, colon + 1),
        (start, prev),
        tuple(entries),
        "Read each fee with its label and billing period. The amounts may recur.",
    )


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


def _check(entries: list[Amount], total: Amount | None, shape: str) -> str:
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
    if shape == "money":
        if not total:
            return "Read each instalment with its payment event."
        if values[-1] != sum(values[:-1]):
            return "The printed instalments do not add up to the stated total."
        return "The instalments add up to the stated total. Count each payment once."
    if shape == "percent":
        return "Check the base for each percentage and the event that makes it payable."
    expected = values.pop() if total else sum(values[1::2])
    shares = values[::2]
    if sum(shares) != 100:
        return "The printed instalment percentages do not add up to 100%."
    if any(p * expected != v * 100 for p, v in zip(shares, values[1::2], strict=True)):
        return (
            "The printed instalment amounts and percentages do not reconcile. Check the schedule."
        )
    return "The percentages and amounts describe the same instalments. Count each payment once."


def _event_end(text: str, start: int, stop: int, next_figure: int | None) -> int | None:
    limit = min(stop, start + 120)
    # Search back from a known price. A comma within a date or an "and"
    # joining parts of a single event cannot by itself end the row.
    split = None
    if next_figure is not None and start < next_figure <= limit:
        split = _INLINE_ROW.search(text, start, next_figure)
        if split:
            limit = split.start()
    for mark in _END.finditer(text, start, limit):
        if mark[0] == "." and (
            _ABBREVIATION.search(text, start, mark.start())
            or _CLOCK_DATE.match(text, mark.start(), limit)
        ):
            continue
        end = mark.end()
        break
    else:
        if not split and limit != len(text):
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
    stop = min(stop, colon + _LIMIT)
    schedule = _schedule(text, start, colon, stop, figures.overlapping(colon + 1, stop))
    return schedule.times if schedule else ()


def _schedule(
    text: str, start: int, colon: int, stop: int, rows: Sequence[tuple[int, int, str]]
) -> _Schedule | None:
    """Use identical row boundaries for the quoted amounts and the time reader."""
    prev = colon + 1
    shape = ""
    times: list[Range] = []
    i = 0
    while i < len(rows):
        left, right, kind = rows[i]
        lead_in = _NEXT_ROW if times else _ROW_START
        if left < prev or not lead_in.fullmatch(text, prev, left):
            break
        if kind not in ("money", "percent") or right > stop:
            return None
        i += 1
        if kind == "percent" and i < len(rows) and _PAIR.fullmatch(text, right, rows[i][0]):
            # "25% ($250) upon delivery" gives one time, not two.
            if rows[i][2] != "money" or not (close := _CLOSE.match(text, rows[i][1], stop)):
                return None
            right, kind = close.end(), "pair"
            i += 1
        if shape and shape != kind:
            return None
        shape = kind
        when = _DUE.match(text, right, stop)
        next_figure = rows[i][0] if i < len(rows) else None
        if not when or not (end := _event_end(text, when.end(), stop, next_figure)):
            return None
        if _ALTERNATIVE.match(text, end, stop):
            return None
        begin = when.start("cue")
        times.append((begin, begin + len(text[begin:end].rstrip(" \t\r\n.;"))))
        prev = end
    if len(times) < 2:
        return None
    if count := _COUNT.search(text, start, colon):
        n = count[1].lower()
        if len(times) != (_NUMBERS.index(n) + 1 if n in _NUMBERS else int(n)):
            return None
    # Do not report a mismatch when one further instalment is visible but
    # the amount reader stopped early or did not return a typed figure.
    gap = _NEXT_ROW.match(text, prev, min(stop, prev + 48))
    if gap and re.match(
        r"(?:\d+(?:\.\d+)?\s*%|[$£€]|[A-Z]{3} +\d)", text[gap.end() : min(stop, gap.end() + 24)]
    ):
        return None
    return _Schedule(shape, tuple(times), prev)


def _instalments(
    text: str,
    norm: Norm,
    colon: int,
    schedule: _Schedule,
    rows: list[Amount],
    amounts: Within[Amount],
) -> PriceList | None:
    """Keep each printed figure and its event together, even if the value is blank."""
    width = 2 if schedule.shape == "pair" else 1
    events: list[Range | None] = [time for time in schedule.times for _ in range(width)]
    entries = rows[: len(events)]
    if any(
        a.start < end and start < a.end
        for a in entries
        for start, end in (*norm.conditions, *norm.exceptions)
    ):
        return None
    currency = entries[-1].currency
    if schedule.shape != "percent" and (
        not currency or any(a.currency != currency for a in entries if a.kind == "fixed")
    ):
        return None
    start = norm.start
    total = None
    leading = amounts.overlapping(norm.action[0] if norm.action else norm.start, colon)
    if leading:
        # "Pay $500 as follows" supplies a total in the lead itself. Never
        # count it as an extra instalment or treat a threshold as a total.
        left, right, charge = leading[0]
        if (
            len(leading) != 1
            or charge.kind != "fixed"
            or not charge.currency
            or (currency and currency != charge.currency)
            or _LIMITED.search(text, norm.start, left)
            or not _PARTS.fullmatch(text, right, colon)
        ):
            return None
        total = charge
    elif currency and (before := _total(text, norm, amounts)):
        start, total = before
        if total.currency != currency:
            return None
    note = _check(entries, total, schedule.shape)
    if total:
        entries.insert(0, total)
        events.insert(0, None)
    return PriceList(
        "instalments",
        (norm.start, colon + 1),
        (start, schedule.end),
        tuple(entries),
        note,
        tuple(events),
    )


def matching_rows(
    graph: ContractGraph, prices: Sequence[Edge], times: Sequence[Span]
) -> list[Span]:
    """Quote a matched instalment once, from its first figure through its payment event.

    Require the event on the edge. Earlier graphs can carry the schedule but
    give no safe way to align the lists of deadlines and amounts by position.
    """
    rows: dict[Span, Span] = {}
    for price in prices:
        if price.rule != "instalments" or not price.evidence:
            continue
        figure = graph.node(price.target).spans[0]
        schedule = price.evidence[-1]
        event = price.attrs.get("payment_time")
        if not (
            isinstance(event, tuple)
            and len(event) == 2
            and all(type(x) is int for x in event)
            and schedule.contains(figure)
            and figure.end <= event[0] < event[1] <= schedule.end
        ):
            continue  # includes a separately printed total
        when = Span(figure.doc, *event)
        if any(when.contains(time) for time in times):
            start = min(figure.start, rows[when].start) if when in rows else figure.start
            rows[when] = Span(figure.doc, start, when.end)
    return sorted(rows.values())
