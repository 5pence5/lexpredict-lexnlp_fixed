# SPDX-License-Identifier: MIT
"""Recognise complete timing phrases without computing dates or interpreting amounts."""

from __future__ import annotations

from . import lexicon as lx
from .tokens import Token

NUMBERS = lx.word_set(
    "one two three four five six seven eight nine ten twelve fifteen twenty thirty sixty ninety"
)
_FREQUENCIES = lx.word_set("hourly daily weekly monthly quarterly yearly annually semiannually")
_BASIS = _FREQUENCIES | lx.word_set("annual regular timely ongoing periodic")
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
