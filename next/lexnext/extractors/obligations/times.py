# SPDX-License-Identifier: MIT
"""Recognise complete timing phrases without computing dates or interpreting amounts."""

from __future__ import annotations

from . import lexicon as lx
from .tokens import Token

NUMBERS = lx.word_set(
    "one two three four five six seven eight nine ten twelve fifteen twenty thirty sixty ninety"
)
_FREQUENCIES = lx.word_set("hourly daily weekly monthly quarterly yearly annually semiannually")
_BASIS = _FREQUENCIES | lx.word_set("annual regular ongoing periodic")
_RECURRENCE_START = (
    _FREQUENCIES
    | NUMBERS
    | lx.word_set("once twice each every per at no not more less fewer in for on")
)
UNITS = lx.word_set(
    "day days month months year years week weeks hour hours minute minutes seconds "
    "term period quarter quarters date basis"
)
LENGTHS = UNITS - {"date", "term", "basis", "period"}
_AFTER_EVENT = (
    (lx.BE_FORMS - {"be"})
    | lx.MODALS
    | lx.word_set("has have had does do did fails elects passes expires elapses begins ends")
)
_MONTHS = lx.MONTHS | {m[:3] for m in lx.MONTHS} | {"sept"}
_WEEKDAYS = lx.word_set("monday tuesday wednesday thursday friday saturday sunday")
_ORDINAL = lx.word_set("st nd rd th")
_DAY = lx.word_set(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "thirtieth next last following"
)
_ZONES = lx.word_set("utc gmt bst pst pdt est edt cst cdt mst mdt cet cest")
_REGIONS = lx.word_set("pacific eastern central mountain local london")


def _count_end(toks: list[Token], i: int, b: int) -> int:
    """Pass a count written once or twice, as in 'three (3) times'."""
    if i >= b or not (toks[i].low in NUMBERS or toks[i].low.isdigit()):
        return i
    if (
        i + 3 < b
        and toks[i + 1].low == "("
        and toks[i + 2].low.isdigit()
        and toks[i + 3].low == ")"
    ):
        return i + 4
    return i + 1


def _rate(toks: list[Token], i: int) -> bool:
    """Distinguish '$500 per month' and '(5%) per annum' from 'reports per month'."""
    if i and toks[i - 1].low == ")":
        i -= 1
    if not i:
        return False
    prev = toks[i - 1]
    return (
        prev.text[0].isdigit()
        or prev.low in ("%", "*", "percent", "dollars", "pounds", "euros")
        or (prev.text.isupper() and len(prev.text) == 3 and i >= 2 and toks[i - 2].low[0].isdigit())
    )


def after_frequency(toks: list[Token], i: int) -> bool:
    """Distinguish 'monthly (in arrears)' from 'pay all sums in arrears'."""
    k = i - 1 - (i > 0 and toks[i - 1].low == "(")
    if k < 0:
        return False
    if toks[k].low in _FREQUENCIES:
        return True
    return toks[k].low in LENGTHS and any(
        t.low in ("each", "every", "per") for t in toks[max(0, k - 4) : k]
    )


def _interval(toks: list[Token], k: int, b: int, counted: bool) -> int | None:
    """Find 'each year', 'twice a month' or 'once in any period of six months'."""
    prep = toks[k].low in ("in", "for", "during", "within")
    if prep and k + 1 < b and (counted or toks[k + 1].low == "each"):
        k += 1
    unit = toks[k].low
    article = unit in ("a", "an") or (prep and unit in ("the", "any"))
    if unit not in ("every", "each", "per") and not (counted and article):
        return None
    k += 1
    if counted and k + 1 < b and toks[k].low == "period" and toks[k + 1].low == "of":
        k += 2
    end = _count_end(toks, k, b)
    if end > k:
        k = end + (end < b and toks[end].low == "-")
    elif unit == "every" and k < b and toks[k].low == "other":
        k += 1
    k += k < b and toks[k].low in ("calendar", "business", "working", "fiscal", "contract")
    if k >= b:
        return None
    if article and k + 1 < b and toks[k + 1].low in _AFTER_EVENT:
        return None  # "once a year has passed" is a condition
    if unit in ("every", "each") and (
        toks[k].low in _WEEKDAYS or toks[k].low in ("weekday", "weekend")
    ):
        return k + 1
    if toks[k].low in LENGTHS or (unit == "per" and toks[k].low == "annum"):
        return k + 1 + (k + 1 < b and toks[k + 1].low == "period")
    if counted and prep and toks[k].low in ("term", "period"):
        return k + 1
    return None


def recurrence(toks: list[Token], i: int, b: int) -> int | None:
    """Find the whole frequency limit. 'Not more than once' does not ban the act."""
    if toks[i].low not in _RECURRENCE_START and not toks[i].low.isdigit():
        return None
    k = i
    if toks[k].low == "on":
        k += 1
        if k + 1 < b and toks[k].low == "at" and toks[k + 1].low in ("least", "most"):
            k += 2
        if (
            k + 2 < b
            and toks[k].low in ("a", "an")
            and toks[k + 1].low in _BASIS
            and toks[k + 2].low == "basis"
        ):
            return k + 3
        return None
    if toks[k].low == "at" and k + 1 < b and toks[k + 1].low in ("least", "most"):
        k += 2
    else:
        k += toks[k].low in ("no", "not")
        if k < b and toks[k].low in ("more", "less", "fewer"):
            k += 1
            k += k < b and toks[k].low in ("often", "frequently")
            if k >= b or toks[k].low != "than":
                return None
            k += 1
        elif k > i:
            return None
    if k >= b:
        return None

    limited = k > i
    counted = toks[k].low in ("once", "twice")
    if counted:
        k += 1
    elif (end := _count_end(toks, k, b)) > k:
        if end >= b or (toks[end].low not in ("time", "times") and toks[end].low not in LENGTHS):
            return None
        k = end + 1
        counted = True
    if (
        counted
        and toks[k - 1].low in ("once", "twice", "time", "times")
        and (
            k >= b or toks[k].low in (".", ",", ";") or (limited and toks[k].low in lx.ACTION_VERBS)
        )
    ):
        return k
    if k >= b:
        return None
    if toks[k].low in _FREQUENCIES:
        # "send a monthly statement" describes the object.
        if (
            k == i
            and k + 1 < b
            and toks[k + 1].word
            and not toks[k].low.endswith("annually")
            and toks[k + 1].low not in ("and", "for", "in", "on", "to", "thereafter")
            and not (i and toks[i - 1].low in lx.MODALS and toks[k + 1].low in lx.ACTION_VERBS)
        ):
            return None
        return k + 1

    if i and k == i and (toks[i - 1].low == "of" or (toks[i].low == "per" and _rate(toks, i))):
        return None
    return _interval(toks, k, b, counted)


def _clock(toks: list[Token], i: int, b: int) -> int | None:
    """Find a literal time or 'close of business', including any local time marker."""
    if i >= b:
        return None
    first = toks[i].low
    k = i + 1
    if first in ("noon", "midnight"):
        return k
    if first in ("the", "close", "end"):
        start = i + (first == "the")
        words = [t.low for t in toks[start : min(b, start + 3)]]
        return start + 3 if words in (["close", "of", "business"], ["end", "of", "day"]) else None
    if len(first) > 8 or not first[0].isdecimal():
        return None
    # '11.30 am' is a time, but '11.30' by itself could be a price or a clause.
    dotted = "." in first
    parts = first.split("." if dotted else ":")
    if dotted and (len(parts) != 2 or len(parts[1]) != 2):
        return None
    if not all(len(p) <= 2 and p.isdecimal() for p in parts):
        return None
    if int(parts[0]) > 23 or any(int(p) > 59 for p in parts[1:]):
        return None
    marker = toks[k].low.rstrip(".") if k < b else ""
    if marker in ("am", "pm", "a.m", "p.m"):
        if not 1 <= int(parts[0]) <= 12:
            return None
        k += 1
    elif dotted:
        return None
    elif marker in ("noon", "midnight"):
        k += 1
    elif len(parts) == 1:
        return None
    if k < b and toks[k].low in ("ratio", "scale", "proportion"):
        return None
    if k < b and toks[k].low in _ZONES:
        if (
            toks[k].low in ("gmt", "utc")
            and k + 2 < b
            and toks[k + 1].low in ("+", "-", "\u2212")
            and len(toks[k + 2].low) <= 5
            and toks[k + 2].low.replace(":", "").isdecimal()
        ):
            return k + 3
        return k + 1
    if k < b and toks[k].text == "(":
        for j in range(k + 1, min(k + 7, b)):
            if toks[j].text == ")":
                if toks[j - 1].low == "time" or toks[j - 1].low in _ZONES:
                    return j + 1
                break
    if k + 1 < b and toks[k].low in _REGIONS:
        end = k + 1 + (toks[k + 1].low in ("standard", "daylight"))
        if end < b and toks[end].low == "time":
            return end + 1
    return k


def named_date(toks: list[Token], i: int, b: int) -> int | None:
    """Distinguish 'by the Closing Date' from 'by the Buyer'."""
    if (
        i + 1 < b
        and toks[i].low in ("this", "that", "such")
        and toks[i + 1].low in ("day", "date", "deadline")
        and not (i > 1 and toks[i - 2].low == "as" and toks[i - 1].low == "on")
        and (i + 2 >= b or toks[i + 2].low not in ("as", "of", "when", "which", "that"))
    ):
        return i + 2  # “after that date” keeps the reference to the date in the text.
    k = i + (i < b and toks[i].low == "the")
    if day := _day(toks, k, b):
        return day
    for j in range(k, min(k + 4, b)):
        if toks[j].low in ("date", "deadline"):
            return j + 1
        if not toks[j].cap and toks[j].low not in (
            "due",
            "closing",
            "expiry",
            "expiration",
            "effective",
        ):
            return None
    return None


def _day(toks: list[Token], k: int, b: int) -> int | None:
    """Read a day such as 'the last business day' or 'the 15th day'."""
    if k >= b:
        return None
    if toks[k].low in _DAY:
        k += 1
    elif k + 1 < b and toks[k].low.isdecimal() and toks[k + 1].low in _ORDINAL:
        k += 2
    else:
        return None
    k += k < b and toks[k].low in ("business", "working", "calendar")
    return k + 1 if k < b and (toks[k].low == "day" or toks[k].low in _WEEKDAYS) else None


def _date(toks: list[Token], i: int, b: int) -> int | None:
    """Find the end of an explicit date. Date validation belongs to the deadlines reader."""
    if i >= b:
        return None
    first = toks[i].low
    if (
        i + 4 < b
        and first.isdecimal()
        and toks[i + 1].low in ("/", "-")
        and toks[i + 1].low == toks[i + 3].low
        and toks[i + 2].low.isdecimal()
        and toks[i + 4].low.isdecimal()
        and len(toks[i + 2].low) <= 2
        and {len(first), len(toks[i + 4].low)} in ({1, 4}, {2, 4})
    ):
        return i + 5

    # A weekday can occur alone or before the date. Do not turn the company
    # "Friday Holdings" into a deadline.
    k = i
    if first in ("next", "this") and i + 1 < b and toks[i + 1].low in _WEEKDAYS:
        k += 1
    weekday = None
    if toks[k].low in _WEEKDAYS:
        weekday = k + 1
        if weekday >= b:
            return weekday
        k = weekday + (toks[weekday].low == ",")
        if k == weekday and toks[k].cap and toks[k].low.rstrip(".") not in _MONTHS:
            return None
        if k >= b:
            return weekday
    k += toks[k].low == "the"
    if k >= b:
        return weekday
    word = toks[k].low
    if day := _day(toks, k, b):
        if day < b and toks[day].low in ("after", "before", "following", "prior"):
            return None
        if day + 1 >= b or toks[day].low != "of" or toks[day + 1].low.rstrip(".") not in _MONTHS:
            return day
        k = day + 2
    elif word.rstrip(".") in _MONTHS and k + 1 < b and toks[k + 1].low.isdecimal():
        k += 2
        k += k < b and toks[k].low in _ORDINAL
    elif word.isdecimal() and len(word) <= 2:
        k += 1
        k += k < b and toks[k].low in _ORDINAL
        k += k < b and toks[k].low == "day"
        k += k < b and toks[k].low == "of"
        if k >= b or toks[k].low.rstrip(".") not in _MONTHS:
            return weekday
        k += 1
    else:
        if weekday or word in ("date", "deadline"):
            return weekday
        # Leave 'by the Closing Date specified in section 3' to the open-ended reader.
        end = named_date(toks, i, b)
        if end and end < b and toks[end].low in ("for", "or", "specified", "hereof"):
            return None
        return end
    year = k + (k < b and toks[k].low == ",")
    if year < b and len(toks[year].low) == 4 and toks[year].low.isdecimal():
        return year + 1
    return k


def date_comma(toks: list[Token], k: int) -> bool:
    """Keep both commas inside 'Friday, May 1, 2026'."""
    if k + 1 >= len(toks):
        return False
    if toks[k + 1].text.isdigit() and len(toks[k + 1].text) == 4:
        return True
    if k and (toks[k - 1].low in _WEEKDAYS or toks[k - 1].low.isdecimal()):
        return _date(toks, k + 1, len(toks)) is not None
    return False


def _point(toks: list[Token], i: int, b: int) -> int | None:
    """Take a date and its clock time together in either order."""
    if t := _clock(toks, i, b):
        if t < b and toks[t].low == "on":
            return _date(toks, t + 1, b) or t
        return t
    if d := _date(toks, i, b):
        if d < b and toks[d].low == "at":
            return _clock(toks, d + 1, b) or d
        return d
    return None


def calendar_end(toks: list[Token], i: int, b: int) -> int | None:
    """Find a date, range or list of instalment dates and any repeated interval."""
    between = i > 0 and toks[i - 1].low == "between"
    if between and [t.low for t in toks[i : min(i + 3, b)]] == ["the", "hours", "of"]:
        i += 3
    end = _point(toks, i, b)
    if end is None:
        return None
    first = end
    while end < b:
        j = end + (toks[end].low == ",")
        if j < b and toks[j].low in (
            "to",
            "through",
            "until",
            "or",
            "and",
            "-",
            "\u2013",
            "\u2014",
        ):
            j += 1
        if j == end or not (nxt := _point(toks, j, b)):
            break
        end = nxt
    if between and end == first:
        return None
    j = end + (end < b and toks[end].low in ("of", "for", "in", "on"))
    if j < b and toks[j].low in ("each", "every"):
        return _interval(toks, j, b, False) or end
    return end
