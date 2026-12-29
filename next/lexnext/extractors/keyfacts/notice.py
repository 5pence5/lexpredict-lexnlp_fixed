# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Read notice windows in the order written, including both ends of a range."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from lexnext import DateValue, DurationValue
from lexnext.extractors.deadlines.quantities import COUNT, RESTATED, read_count

from .scope import speaks_of_another
from .term import NOTICE_LENGTH, Lasting, Times, last_day, lengths_in

_NOTICE: Final = re.compile(
    r"\b(?:notice|notif\w+|advis\w+|inform\w*|notification|non-?renewal|intent\w*|written|terminat\w+|cancel\w*|declin\w+|contrary|exercis\w+)\b",
    re.IGNORECASE,
)
# Ending the contract at any time, and not at the end of a term
_ANY_TIME: Final = re.compile(
    r"\b(?:at\s+any\s+time|for\s+any\s+reason|without\s+cause|(?:event|case)\s+of\s+(?:a\s+|any\s+)?(?:\w+\s+)?(?:breach|default)|for\s+convenience|for\s+any\s+(?:or\s+no\s+)?reason|cancell?ed\s+by\s+(?:either|any))\b",
    re.IGNORECASE,
)
_COUNTED_BACK: Final = re.compile(
    r"\b(?:end|expir\w+|conclusion|anniversary|renewal)\b", re.IGNORECASE
)
# "beginning thirty (30) days prior to the anniversary": the first day to ask, not the last
_OPENS: Final = re.compile(
    r"\b(?:beginning|commencing|starting|opening|at\s+any\s+time\s+within|(?:not?|never)\s+(?:earlier|sooner|more)\s+than)\s+"
    r"(?:(?:on|from|at|the|date|day|that|which|is|a|an|period|of)\s+){0,6}(?:[\w-]+\s*)?[(\[]?$",
    re.IGNORECASE,
)
# "The Insurer shall give 60 days' notice of non-renewal of the policy"
_OF_A_POLICY: Final = re.compile(
    r"\binsurers?\s+(?:shall|will|must|may)\b|\b(?:renewal|cancell?ation|expir\w+|termination)\s+of\s+(?:the|such|any|each)\s+(?:insurance|polic(?:y|ies)|permit|bond|guarantee)\b",
    re.IGNORECASE,
)
_LEAVES: Final = re.compile(r"\b(?:right\s+to|may)\s+(?:terminate|cancel)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class NoticeFind:
    """The lead time for a notice and any reason to withhold a calculated deadline."""

    value: DurationValue | None
    start: int
    end: int
    doubt: str | None = None
    clear: bool = False
    strict: bool = False
    maximum: DurationValue | None = None
    maximum_strict: bool = False

    def attributes(self, end: DateValue | None, *, automatic: bool) -> dict[str, str | bool]:
        """Calculate dates only when the words support a single consistent interval."""
        if self.doubt:
            return {"doubt": self.doubt}
        if self.value is None:
            return {"doubt": _UNSETTLED}
        result: dict[str, str | bool] = {}
        suffix = "" if automatic else "_to_renew"
        if self.clear:
            result["clear_days"] = True
        last = last_day(end, self.value, clear=self.clear)
        if self.strict:
            result["more_than"] = True
            if last is not None:
                last = last - timedelta(days=1) if last > date.min else None
        if self.maximum:
            first = last_day(end, self.maximum, clear=self.clear)
            result["maximum_count"] = str(self.maximum.count)
            if self.maximum_strict:
                result["less_than"] = True
                if first is not None:
                    first = first + timedelta(days=1) if first < date.max else None
            if first and last:
                if first > last:
                    return {"doubt": _IMPOSSIBLE}
                result[f"first_day{suffix}"] = first.isoformat()
        if last:
            result[f"last_day{suffix}"] = last.isoformat()
        return result


_IMPOSSIBLE: Final = "the minimum notice exceeds the available window"
_ALTERNATIVES: Final = "the text gives alternative notice periods"
_UNSETTLED: Final = "the two notice limits do not give a single window"
_DIFFERENT: Final = "the two limits use different units or calendars"
_CONFLICT: Final = "the words and figures disagree about a limit"
_MINIMUM: Final = r"at\s+least|(?:a\s+)?minimum\s+of|not?\s+(?:less|fewer|later)\s+than|not\s+under"
_STRICT: Final = r"(?:more|greater|earlier|sooner|longer)\s+than|in\s+excess\s+of"
_MAXIMUM: Final = (
    r"at\s+most|up\s+to|not\s+before|(?:a\s+)?maximum\s+of"
    r"|not?\s+(?:more|greater|earlier|sooner|longer)\s+than|not\s+in\s+excess\s+of"
)
_BELOW: Final = r"(?:less|later|fewer)\s+than|under"
_LIMIT: Final = rf"(?:{_MINIMUM}|{_STRICT}|{_MAXIMUM}|{_BELOW})"
_LOWER: Final = re.compile(rf"(?:{_MINIMUM}|{_STRICT})", re.I)
_EXCLUSIVE: Final = re.compile(rf"(?:{_STRICT}|{_BELOW})", re.I)
_BOUND: Final = re.compile(rf"\b(?P<bound>{_LIMIT})\s+$", re.I)
_FIRST: Final = (
    rf"(?P<number>{COUNT}{RESTATED}|an?)"
    r"(?:[\s-]{1,3}(?P<kind>(?:(?:business|working|banking|trading|calendar|clear)\s+){0,2})"
    r"(?P<unit>second|minute|hour|day|week|month|quarter|year)s?)?"
)
_PAIR: Final = re.compile(
    rf"\b(?P<left>{_LIMIT})\s+{_FIRST}"
    r"['’]?\s*[,(]?\s*(?P<join>and|nor|or|but)\s+(?:in\s+(?:no|any)\s+event\s+)?"
    rf"(?P<right>{_LIMIT})\s+$",
    re.I,
)
# "Between 30 days and 90 days" gives two durations. The word "before"
# follows only the second, but either one may be the shorter notice.
_RANGE: Final = re.compile(
    rf"\b(?:(?P<between>between)\s+|(?:from\s+)?){_FIRST}"
    r"(?(between)\s+and\s+|(?:\s+(?:to|through)\s+|\s*[-\u2013]\s*))$",
    re.I,
)
_BETWEEN: Final = re.compile(r"\bbetween\s+$", re.I)
_JOINED: Final = re.compile(rf"{_FIRST}\s+and\s+", re.I)
_NUMBER: Final = re.compile(rf"{COUNT}{RESTATED}", re.I)
_WITHIN: Final = re.compile(
    r"\b(?:within|(?:in|during)\s+the\s+(?:last|final))\s+(?:the\s+)?$", re.I
)
_EITHER: Final = re.compile(r"\bor\b", re.I)
_OR: Final = re.compile(r"\bor(?:\s+alternatively|,\s*[^;,.]{1,50},)?\s+$", re.I)


def opens_window(words: str, start: int) -> bool:
    """Return whether the following amount says when notice can begin."""
    a = max(0, start - 80)
    if _OPENS.search(words, a, start) or _WITHIN.search(words, a, start):
        return True
    bound = _BOUND.search(words, a, start)
    return bool(bound and not _LOWER.fullmatch(bound["bound"]))


def _paired(
    pair: re.Match[str],
    words: str,
    offset: int,
    item: Lasting,
    value: DurationValue,
    *,
    labelled: bool,
) -> NoticeFind:
    """Check the two amounts and identify the minimum from the words when labelled."""
    start = offset + pair.start()
    second = _NUMBER.match(words, pair.end(), item.end - offset)
    a, conflict = read_count(pair["number"])
    b, disputed = read_count(second[0]) if second else (None, None)
    doubt = item.doubt
    if conflict is not None or disputed is not None:
        doubt = _CONFLICT
    elif labelled and pair["join"].lower() == "or":
        doubt = _ALTERNATIVES
    elif a is None or b is None:
        doubt = _UNSETTLED
    if doubt or a is None or b is None:
        return NoticeFind(value, start, item.end, doubt)
    if pair["unit"]:
        kind = (pair["kind"] or "").lower().split()
        business = bool({"business", "working", "banking", "trading"}.intersection(kind))
        if (
            pair["unit"].lower() != value.unit
            or business != value.business
            or ("clear" in kind) != item.clear
        ):
            return NoticeFind(value, start, item.end, _DIFFERENT)
    if labelled:
        second_bound = pair["right"]
        if pair["join"].lower() == "nor" and _EXCLUSIVE.fullmatch(second_bound):
            # "Not more than 90 nor less than 30" shares the first negative.
            second_bound = "no " + second_bound
        left = bool(_LOWER.fullmatch(pair["left"]))
        if left == bool(_LOWER.fullmatch(second_bound)):
            return NoticeFind(value, start, item.end, _UNSETTLED)
        low, high = (a, b) if left else (b, a)
        lower = pair["left"] if left else second_bound
        upper = second_bound if left else pair["left"]
        strict = bool(_EXCLUSIVE.fullmatch(lower))
        below = bool(_EXCLUSIVE.fullmatch(upper))
    else:
        low, high = sorted((a, b))
        strict = below = False
    if low > high or (low == high and (strict or below)):
        doubt = _IMPOSSIBLE
    return NoticeFind(
        DurationValue(low, value.unit, value.business),
        start,
        item.end,
        doubt,
        item.clear,
        strict,
        DurationValue(high, value.unit, value.business),
        below,
    )


def _limits(words: str, offset: int, item: Lasting, value: DurationValue) -> NoticeFind | None:
    a, b = item.start - offset, item.end - offset
    if pair := _PAIR.search(words, max(0, a - 200), a):
        return _paired(pair, words, offset, item, value, labelled=True)
    if not item.maximum and (pair := _RANGE.search(words, max(0, a - 160), a)):
        return _paired(pair, words, offset, item, value, labelled=False)
    if not item.maximum and opens_window(words, a):
        return None
    doubt = item.doubt
    if _EITHER.search(words, a, b) or _OR.search(words, max(0, a - 64), a):
        doubt = _ALTERNATIVES
    elif item.maximum:
        first = _NUMBER.match(words, a, b)
        if first and read_count(first[0])[1] is not None:
            doubt = _CONFLICT
        if item.lower_open or item.upper_open:
            return NoticeFind(
                value,
                item.start,
                item.end,
                doubt,
                item.clear,
                item.lower_open,
                item.maximum,
                item.upper_open,
            )
    bound = _BOUND.search(words, max(0, a - 40), a)
    strict = bool(bound and _EXCLUSIVE.fullmatch(bound["bound"]))
    return NoticeFind(value, item.start, item.end, doubt, item.clear, strict, item.maximum)


def read_notice(text: str, start: int, end: int, times: Times, *, own: bool) -> NoticeFind | None:
    """Return how long before a renewal notice must be given, with its position.

    ``own`` says that the sentence is the one about renewal. Elsewhere the notice must
    be counted back from the end of a term.
    """
    words = text[start:end]
    if _NOTICE.search(words) is None or _OF_A_POLICY.search(words):
        return None
    if speaks_of_another(text, start, end):
        return None
    windows = lengths_in(times.windows, start, end)
    for item in (*windows, *lengths_in(times.lengths, start, end)):
        if item.end > end:
            continue
        a, b = item.start - start, item.end - start
        if not NOTICE_LENGTH.match(words, b):
            continue
        back = _COUNTED_BACK.search(words, a, b + 160)
        free = _ANY_TIME.search(words, max(0, a - 160), b + 80)
        anchored = (back and not (free and _LEAVES.search(words, 0, a))) or (own and not free)
        if not anchored:
            continue
        # A duration reader may add "four weeks and 90 days". After "between"
        # those are separate bounds, and their units differ.
        if (
            not item.maximum
            and (lead := _BETWEEN.search(words, max(0, a - 24), a))
            and (first := _JOINED.match(words, a, b))
            and first["unit"]
            and (count := read_count(first["number"])[0]) is not None
        ):
            value = DurationValue(count, first["unit"].lower())
            return NoticeFind(value, start + lead.start(), item.end, _DIFFERENT)
        if item.value is None or item.value.unit in ("hour", "minute", "second"):
            if item.doubt:
                return NoticeFind(None, item.start, item.end, item.doubt)
            continue
        if notice := _limits(words, start, item, item.value):
            return notice
    return None
