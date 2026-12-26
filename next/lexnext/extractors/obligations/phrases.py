# SPDX-License-Identifier: MIT
"""Conditions, exceptions and timing phrases: where they start and where they stop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import lexicon as lx
from .tokens import Token

WHOLE = frozenset(("without consent", "without approval"))
"""Cues that say enough with nothing after them."""

type PhraseKind = Literal["condition", "exception", "timing", "override"]

_CUES_BY_KIND: dict[PhraseKind, str] = {
    "exception": """
        except | unless and until | unless | save as | save for | save where | save that |
        other than as | excluding where | without the prior | without prior | without the
        express | without express | without the written | without written | without the
        specific | without specific | without the consent | without consent | without the
        approval | without approval | without the advance | without its prior | without
        their prior | without first | without obtaining | but not if | only with the prior
    """,
    "condition": """
        if | when | whenever | where | wherever | in the event | in case | in any case where
        | so long as | as long as | for so long as | for as long as | provided that |
        provided , however | provided however | provided | providing that | subject to | to
        the extent | insofar as | conditioned upon | conditional upon | contingent upon | on
        condition that | on the condition that | only if | only when | only with | only upon
        | only after | only to the extent | upon | on request | in the case of | at the
        request | at the reasonable request | following any | in the absence of | assuming |
        should | once | in any legal action | in any action | on the ending | on expiration
        | on expiry | on termination | on the termination | with the prior written | with
        the prior | with prior written | and only if | but only if | in such event | in this
        event | in such case | in such cases | but only to the extent
    """,
    "timing": """
        within | no later than | not later than | by no later than | by not later than |
        no earlier than | not earlier than | no sooner than | not sooner than |
        on or before | on or prior to | prior to | before | at least | not less than |
        no less than | no more than | not more than | no fewer than | not fewer than | after |
        during | until | through | for a period | for the period | for the term | for the
        duration | for the remainder | throughout | at all times | at any time | at any one time |
        at one time | at any and all | at any reasonable time | from time to time |
        at such time | at the time | at the end | at the beginning | promptly |
        immediately | forthwith | as soon as |
        without delay | without undue delay | thereafter | periodically | at once | at the close |
        at the times | at reasonable times | at all reasonable times | for the same |
        upon expiration | concurrently with | simultaneously with | in advance |
        following | from and after | effective | on the date | on the first | on the last |
        on the effective | as of | in advance of | while | for at least | for not less than |
        for a minimum | beginning on | commencing on | starting on | during normal |
        in perpetuity | for a term
    """,
    "override": """
        notwithstanding | for the avoidance of doubt | without limiting | without limitation
        | without prejudice | in accordance with | pursuant to | by way of | for purposes of
        | for the purpose of | as set forth | including | in addition
    """,
}
_CUES = [
    (" ".join(cue.split()), kind) for kind, cues in _CUES_BY_KIND.items() for cue in cues.split("|")
]
_TABLE: dict[str, list[tuple[tuple[str, ...], PhraseKind]]] = {}
for _c, _k in _CUES:
    _ws = tuple(_c.split())
    _TABLE.setdefault(_ws[0], []).append((_ws, _k))
for _v in _TABLE.values():
    _v.sort(key=lambda x: -len(x[0]))

# These are complete on their own and never take the words after them.
CLOSED = {
    "promptly", "immediately", "forthwith", "recurrence", "periodically", "thereafter",
    "from time to time", "at all times", "at any time", "in advance", "without delay",
    "without undue delay", "in perpetuity", "at once", "at any one time", "at one time",
}  # fmt: skip
# A clause opened by one of these ends the act, even when more words follow it.
STARTS_TAIL = frozenset(
    [
        "if", "only if", "unless", "provided that", "provided however", "provided", "in the event",
        "so long as", "as long as", "for so long as", "unless and until", "except",
    ]
)  # fmt: skip
_NUMBERS = frozenset(
    [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twelve",
        "fifteen",
        "twenty",
        "thirty",
        "sixty",
        "ninety",
    ]
)
_FREQUENCIES = lx.word_set("hourly daily weekly monthly quarterly yearly annually semiannually")
_BASIS = _FREQUENCIES | lx.word_set("annual regular timely ongoing periodic")
_RECURRENCE_START = (
    _FREQUENCIES
    | _NUMBERS
    | lx.word_set("once twice each every per at no not more less fewer in for on")
)
_UNITS = frozenset(
    [
        "day",
        "days",
        "month",
        "months",
        "year",
        "years",
        "week",
        "weeks",
        "hour",
        "hours",
        "minute",
        "minutes",
        "seconds",
        "term",
        "period",
        "quarter",
        "quarters",
        "date",
        "basis",
    ]
)


_LENGTHS = _UNITS - {"date", "term", "basis", "period"}


_FINITE = (
    lx.BE_FORMS
    | lx.MODALS
    | frozenset(["has", "have", "had", "does", "do", "did", "fails", "elects"])
)
_AFTER_EVENT = (_FINITE - {"be"}) | lx.word_set("passes expires elapses begins ends")


@dataclass(slots=True)
class Phrase:
    """One phrase, as token positions."""

    kind: PhraseKind
    a: int
    b: int
    cue: str


def _date_at(toks: list[Token], j: int, b: int) -> bool:
    """Distinguish 'by May 1' and 'by the Closing Date' from 'by the Buyer'."""
    if j >= b:
        return False
    first = toks[j].low
    if first in lx.MONTHS:
        return j + 1 < b and toks[j + 1].low.isdigit()
    if first.isdigit() and j + 1 < b:
        if toks[j + 1].low in lx.MONTHS:
            return True
        return (
            j + 4 < b
            and toks[j + 1].low in ("/", "-")
            and toks[j + 1].low == toks[j + 3].low
            and toks[j + 2].low.isdigit()
            and toks[j + 4].low.isdigit()
            and 4 in (len(first), len(toks[j + 4].low))
        )
    j += first == "the"
    for k in range(j, min(j + 4, b)):
        if toks[k].low in ("date", "deadline"):
            return True
        if not toks[k].cap and toks[k].low not in ("due", "closing", "expiry", "expiration"):
            return False
    return False


def _time_amount(toks: list[Token], j: int, b: int) -> bool:
    """Check for a length of time, excluding amounts such as '$500 per month'."""
    for k in range(j, min(b, j + 9)):
        w = toks[k].low.rstrip("'\u2019")
        if w in ("per", "each", "every", "on", "in", "after", "before", "within", "for"):
            break
        if w in _LENGTHS:
            return True
        if w == "second" and k > j and toks[k - 1].low in ("1", "one"):
            return True
        if not toks[k].word and w not in ("(", ")", "-"):
            break
    return False


def _count_end(toks: list[Token], i: int, b: int) -> int:
    """Pass a count written once or twice, as in 'three (3) times'."""
    if i >= b or not (toks[i].low in _NUMBERS or toks[i].low.isdigit()):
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
    if toks[k].low in _LENGTHS or (unit == "per" and toks[k].low == "annum"):
        return k + 1 + (k + 1 < b and toks[k + 1].low == "period")
    if counted and prep and toks[k].low in ("term", "period"):
        return k + 1
    return None


def _recurrence(toks: list[Token], i: int, b: int) -> int | None:
    """Find the whole frequency limit. 'Not more than once' does not ban the act."""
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
        if end >= b or (toks[end].low not in ("time", "times") and toks[end].low not in _LENGTHS):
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


def cue_at(toks: list[Token], i: int, b: int) -> tuple[str, PhraseKind, int] | None:
    """Return the cue phrase starting at token ``i``, with the index after it."""
    low = toks[i].low
    if (low in _RECURRENCE_START or low.isdigit()) and (end := _recurrence(toks, i, b)):
        return "recurrence", "timing", end
    for ws, kind in _TABLE.get(toks[i].low, ()):
        j = i + len(ws)
        if j <= b and all(toks[i + k].low == ws[k] for k in range(len(ws))):
            cue = " ".join(ws)
            return (cue, kind, j) if _really(toks, i, j, b, cue) else None
    if low == "by" and _date_at(toks, i + 1, b):
        return "by", "timing", i + 1
    if (
        low == "for"
        and i + 1 < b
        and (toks[i + 1].text[0].isdigit() or toks[i + 1].low in _NUMBERS)
    ) and _time_amount(toks, i + 1, b):
        return "for a time", "timing", i + 1
    if low == "at" and any(
        t.low in ("request", "discretion")
        and toks[q - 1].low.endswith(("'s", "s'", "written", "its", "reasonable"))
        for q, t in enumerate(toks[i + 1 : min(b, i + 6)], i + 1)
    ):
        return "at a request", "condition", i + 1
    if toks[i].low == "without" and any(
        toks[k].low
        in (
            "consent",
            "approval",
            "authorization",
            "authorisation",
            "permission",
            "authority",
            "agreement",
        )
        for k in range(i + 1, min(b, i + 9))
    ):
        return "without consent", "exception", i + 1
    return None


def _really(toks: list[Token], i: int, j: int, b: int, cue: str) -> bool:
    prev = toks[i - 1].low if i else ""
    nxt = toks[j].low if j < b else ""
    match cue:
        case "throughout":
            return any(t.low in _UNITS for t in toks[j : min(b, j + 4)])
        case "in advance":
            return nxt != "of"
        case "within":
            return any(t.low in _UNITS for t in toks[j : min(b, j + 10)]) or _time_amount(
                toks, j, b
            )
        case "through" | "before" | "following" | "after" | "by":
            if cue == "through":
                return any(
                    t.low in _UNITS or (t.text.isdigit() and len(t.text) == 4)
                    for t in toks[j : min(b, j + 6)]
                )
            if cue == "following":
                return prev not in ("the", "as", "of", "following") and nxt not in (
                    ":",
                    "account",
                    "terms",
                )
            if prev in _LENGTHS:
                return i >= 2 and toks[i - 2].low in ("each", "every")
            return prev not in ("period", "immediately", "or")
        case "at least":
            # "give at least 30 days' notice" keeps the object of "give".
            return _time_amount(toks, j, b) and any(
                t.low in _UNITS for t in toks[j : min(b, j + 9)]
            )
        case (
            "not less than"
            | "no less than"
            | "no more than"
            | "not more than"
            | "no fewer than"
            | "not fewer than"
        ):
            return _time_amount(toks, j, b)
        case "if":
            return nxt not in ("any", ",", ")") or (
                nxt == "any" and j + 1 < b and toks[j + 1].text not in ",.;)"
            )
        case "provided":
            loose = nxt in lx.DETERMINERS or (j < b and toks[j].cap)
            return (
                prev in (",", ";", "(", "and")
                or (
                    loose
                    and prev not in ("be", "is", "are", "as", "were", "was", "has", "have", "had")
                )
            ) and nxt not in ("in", "by", "to", "for", "under", "during", "herein", "hereunder")
        case "where":
            return prev not in ("place", "location", "country", "jurisdiction", "state", "address")
        case "when" | "once" | "should":
            return prev not in ("as", "and", "date", "time") if cue == "when" else bool(nxt)
        case "upon":
            return prev not in (
                "agreed", "based", "rely", "relied", "reliance", "conditioned", "conditional",
                "contingent", "imposed",
                "binding", "served", "depending", "dependent", "effect", "relying", "expand",
                "improve", "infringe", "infringes", "call",
            )  # fmt: skip
        case "effective":
            return nxt in ("as", "upon", "on")
        case "except":
            return True
        case "as of" | "on the date" | "during" | "until":
            return True
        case "immediately" | "promptly":
            return nxt not in {"preceding", "available"}
        case "subject to":
            return prev not in ("be", "is", "are", "and", "being", "made")
        case "from time to time" | "at any time":  # "as may be amended from time to time"
            near = {t.low for t in toks[max(0, i - 6) : i]}
            return not (near & lx.MODALS and near & {"as", "which", "that", "other"})
    return True


def phrases(toks: list[Token], a: int, b: int, front: bool = False) -> list[Phrase]:
    """Every phrase in ``[a, b)``. Phrases do not overlap; a nested cue stays inside its parent."""
    out: list[Phrase] = []
    i = a
    while i < b:
        hit = cue_at(toks, i, b)
        if hit is None:
            i += 1
            continue
        cue, kind, j = hit
        if cue == "upon" and _about_time(toks, j, b):
            kind = "timing"
        end = _end(toks, j, b, cue, kind, front)
        if cue in CLOSED | WHOLE or any(t.low not in ("that", ",") for t in toks[j:end]):
            out.append(Phrase(kind, i, end, cue))
        i = max(end, i + 1)
    return out


def _about_time(toks: list[Token], j: int, b: int) -> bool:
    """Return whether "upon" is followed by a time, as in "upon 60 days' notice"."""
    near = [t.low for t in toks[j : min(b, j + 7)]]
    return any(w.rstrip("'") in ("days", "day", "months", "hours") for w in near) or any(
        w in ("expiration", "expiry") and "termination" not in near[:5] for w in near[:2]
    )


def _end(toks: list[Token], j: int, b: int, cue: str, kind: PhraseKind, front: bool) -> int:
    if cue in CLOSED:
        if cue == "recurrence" and j < b and toks[j].low in ("from", "of"):
            return _end(toks, j + 1, b, "after", "timing", front)
        if (
            j < b
            and toks[j].low in ("upon", "after", "following")
            and cue in ("promptly", "immediately", "forthwith")
        ):
            return _end(toks, j + 1, b, "after", "timing", front)
        return j
    depth = 0
    clause = kind in ("condition", "exception") and cue not in ("upon", "subject to")
    finite = False
    for k in range(j, b):
        t = toks[k]
        finite = finite or t.low in _FINITE or (k > j and t.low.endswith(("ed", "es", "ts")))
        if t.text == ":" and not (k + 1 < b and toks[k + 1].label):
            return k
        if t.text in "([":
            depth += 1
        elif t.text in ")]":
            if depth == 0:
                return k
            depth -= 1
        if depth:
            continue
        if t.text in ".;":
            return k
        if cue == "by" and t.low == "by" and k > j:
            return k  # "paid by 1 May 2026 by the Buyer"
        if (
            k > j + 1
            and not finite
            and t.low in ("a", "an", "all", "any", "the")
            and (toks[k - 1].cap or toks[k - 1].low in lx.THING_NOUNS | _UNITS)
        ):
            return k  # "return, upon termination of this Agreement all copies"
        if t.low == "and" and kind == "timing" and k + 1 < b and cue_at(toks, k + 1, b):
            return k
        if t.text == "," and kind == "override":
            return k
        if t.text == "," and k + 1 < b:
            n = toks[k + 1].low
            other = cue_at(toks, k + 1, b)
            if other and k > j + 1:
                return k
            if (
                clause
                and not front
                and finite
                and not _series(toks, k, b)
                and n not in ("or", "and", "which")
                and not toks[k - 1].low.endswith("ly")
            ):
                return k
            if kind == "timing" and n not in ("or", "and") and not date_comma(toks, k):
                return k
            if clause and cue.startswith("without") and n not in ("or", "which"):
                return k
        if k > j + 1:
            other = cue_at(toks, k, b)
            if other and toks[k - 1].low not in ("or", "and", "than"):
                if other[1] in ("condition", "exception") and other[0] not in (
                    "where",
                    "when",
                    "upon",
                    "subject to",
                ):
                    return k
                if (
                    kind == "timing"
                    and other[1] != "override"
                    and other[0] not in ("following", "after", "during", "prior to")
                ):
                    return k
        if kind == "timing" and t.low in ("to", "and") and k > j + 1:
            n = toks[k + 1].low if k + 1 < b else ""
            if n in lx.ACTION_VERBS and not (
                n in ("notice", "order", "record", "report") and t.low == "and"
            ):
                return k
    return b


def _series(toks: list[Token], k: int, b: int) -> bool:
    """Return whether the comma at ``k`` is one of a series: "bids on, buys, or sells"."""
    if toks[k + 1].low in lx.PREPOSITIONS | lx.DETERMINERS | lx.PRONOUNS:
        return False
    for q in range(k + 1, min(b, k + 7)):
        if toks[q].text in ".;:()" or toks[q].low in lx.MODALS:
            return False
        if toks[q].text == ",":
            return q > k + 1
        if toks[q].low == "or" and q > k + 1:
            return True
    return False


def date_comma(toks: list[Token], k: int) -> bool:
    """Return whether the comma at ``k`` stands before the year of a date."""
    return k + 1 < len(toks) and toks[k + 1].text.isdigit() and len(toks[k + 1].text) == 4
