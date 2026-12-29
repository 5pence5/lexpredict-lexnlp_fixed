# SPDX-License-Identifier: MIT
"""Conditions, exceptions and timing phrases: where they start and where they stop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import lexicon as lx
from .times import (
    LENGTHS,
    NUMBERS,
    UNITS,
    after_frequency,
    calendar_end,
    date_comma,
    named_date,
    recurrence,
)
from .tokens import Token, ends_citation, reference_letter

EVENTS = frozenset(("in such event", "in this event", "in such case", "in such cases"))
REQUESTS = frozenset(("on demand", "on request"))
WHOLE = frozenset(("without consent", "without approval")) | EVENTS | REQUESTS
"""Cues that say enough with nothing after them."""

type PhraseKind = Literal["condition", "exception", "timing", "override"]

PROMPTS = (
    "promptly", "immediately", "forthwith", "at once", "without delay", "without undue delay",
    "without unreasonable delay", "without unnecessary delay", "at the earliest opportunity",
    "at the first opportunity", "at the earliest reasonable opportunity", "in a timely manner",
    "in a timely fashion", "with reasonable dispatch", "with all reasonable dispatch",
    "with reasonable despatch", "with all reasonable despatch", "as expeditiously as possible",
    "as expeditiously as practicable", "as expeditiously as reasonably possible",
    "as expeditiously as reasonably practicable", "as quickly as possible",
    "as quickly as practicable", "on a timely basis",
)  # fmt: skip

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
        | only after | only to the extent | upon | in the case of | at the
        request | at the reasonable request | following any | in the absence of | assuming |
        should | once | in any legal action | in any action | on the ending | on expiration
        | on expiry | on termination | on the termination | with the prior written | with
        the prior | with prior written | and only if | but only if | in such event | in this
        event | in such case | in such cases | but only to the extent
    """,
    "timing": """
        within | no later than | not later than | by no later than | by not later than |
        no earlier than | not earlier than | no sooner than | not sooner than |
        on or before | on or after | on or by | on or prior to | at or before | at or after |
        prior to | before |
        at least | not less than |
        no less than | no more than | not more than | no fewer than | not fewer than | after |
        during | until | through | for a period | for the period | for the term | for the
        duration | for the remainder | throughout | at all times | at any time | at any one time |
        at one time | at any and all | at any reasonable time | from time to time |
        at such time | at the time | at the end | at the beginning | at the outset |
        as soon as | thereafter | periodically | at the close |
        at the times | at reasonable times | at all reasonable times | for the same |
        upon expiration | concurrently with | simultaneously with | in advance | in arrears |
        following | from and after | effective | on the date | on the first | on the last |
        on the day | on the same day | on the business day | on the working day |
        on the effective | as of | in advance of | while | for at least | for at most |
        for not less than | for no less than | for less than | for more than | for up to |
        for no more than | for not more than | for a minimum | for a maximum |
        beginning on | commencing on | starting on | during normal | in perpetuity | for a term |
    """
    + " | ".join(PROMPTS),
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

_NOTICE_SPEED = lx.word_set("prompt immediate timely")
_SEND_NOTICE = lx.word_set("give provide serve send deliver issue furnish")

# Complete on their own, though some can also introduce an event.
CLOSED = {
    *PROMPTS, *_NOTICE_SPEED, "recurrence", "calendar", "periodically", "thereafter",
    "from time to time", "at all times", "at any time", "in advance", "in arrears", "in perpetuity",
    "at any one time", "at one time",
}  # fmt: skip
# A clause opened by one of these ends the act, even when more words follow it.
STARTS_TAIL = frozenset(
    [
        "if", "only if", "unless", "provided that", "provided however", "provided", "in the event",
        "so long as", "as long as", "for so long as", "unless and until", "except",
    ]
)  # fmt: skip
_FINITE = (
    lx.BE_FORMS
    | lx.MODALS
    | frozenset(["has", "have", "had", "does", "do", "did", "fails", "elects"])
)
_WINDOW = lx.word_set("deadline timeline timetable timeframe time-frame time-limit")
TIME_NOUNS = _WINDOW | lx.word_set("time period limit limits frame window")
_SPECIFIED = lx.word_set(
    "prescribed required allowed specified stipulated defined set agreed provided permitted fixed "
    "notified"
)
_AFTER_TIME = _SPECIFIED | lx.word_set("limit limits frame window")
_RECIPIENT = lx.DETERMINERS | lx.PERSON_NOUNS | lx.word_set("us me you them him her it")
_NOTICE_RECIPIENT = _RECIPIENT | lx.word_set("receiving disclosing other affected relevant to")
_AFTER_NOUN = (
    lx.PREPOSITIONS
    | lx.ACTION_VERBS
    | lx.CONJ
    | lx.MODALS
    | lx.word_set("if unless when that thereafter")
)
_DAY_NAMES = lx.word_set("payment delivery settlement review valuation renewal")
_REVIEW_BREAK = lx.PREPOSITIONS | lx.CONJ | lx.MODALS
_REFERENCE = frozenset(("in accordance with", "pursuant to", "as set forth"))
_AFTER_REFERENCE = lx.word_set("shipment delivery completion signing execution achievement")
_LIMIT = frozenset((
    *PROMPTS, "within", "as soon as", "no later than", "not later than", "by",
    "by no later than", "by not later than", "on or before", "at least",
    "not less than", "no less than", "no fewer than", "not fewer than",
))  # fmt: skip


@dataclass(slots=True)
class Phrase:
    """One phrase, as token positions."""

    kind: PhraseKind
    a: int
    b: int
    cue: str


def _noun_ends(toks: list[Token], j: int, b: int) -> bool:
    """Exclude 'within the agreed time zone' and 'on the same day shift'."""
    return j >= b or not toks[j].word or toks[j].low in _AFTER_NOUN


def _time_unit(toks: list[Token], j: int, b: int, *, named: bool = False) -> int | None:
    """Locate the unit in a duration, excluding amounts such as '$500 per month'."""
    for k in range(j, min(b, j + 9)):
        w = toks[k].low.removesuffix("'s").removesuffix("'")
        if w in ("per", "each", "every", "on", "in", "after", "before", "within", "for", "during"):
            break
        if w in LENGTHS or (named and w in UNITS):
            return k
        if named and w in _WINDOW and (_noun_ends(toks, k + 1, b) or toks[k + 1].low in _SPECIFIED):
            return k
        if named and w == "time":
            if k + 1 < b and toks[k + 1].low in _AFTER_TIME:
                return k
            if (
                k + 3 < b
                and toks[k + 1].low == "to"
                and toks[k + 2].low == "be"
                and toks[k + 3].low in _SPECIFIED
            ):
                return k
            if (
                k > j
                and toks[k - 1].low in ("reasonable", "agreed", "permitted", "response")
                and _noun_ends(toks, k + 1, b)
            ):
                return k
        if w == "second" and k > j and toks[k - 1].low in ("1", "one"):
            return k
        # Preserve a redacted number in 'within [***] days' or "upon ___ days' notice".
        if not toks[k].word and w not in ("(", ")", "-", "*") and not w.startswith("_"):
            break
    return None


def _notice(toks: list[Token], unit: int, b: int) -> bool:
    """Recognise 'days prior written notice' with or without the possessive apostrophe."""
    for k in range(unit + 1, min(b, unit + 5)):
        if toks[k].low in ("notice", "notification"):
            return True
        if toks[k].low not in ("prior", "written", "advance", "advanced", "formal", "oral"):
            break
    return False


def _direct_notice(toks: list[Token], i: int, b: int) -> bool:
    """Distinguish 'give the Buyer prompt notice' from 'explain the prompt notice policy'."""
    j = i + 1
    if j < b and toks[j].low in ("written", "oral", "formal", "verbal"):
        j += 1
    if j >= b or toks[j].low not in ("notice", "notification"):
        return False
    if not _noun_ends(toks, j + 1, b) and toks[j + 1].low != "so":
        return False
    for k in range(i - 1, max(-1, i - 9), -1):
        word = toks[k]
        if word.low in _SEND_NOTICE:
            return True
        if not word.word or (not word.cap and word.low not in _NOTICE_RECIPIENT):
            break
    return False


def _time_amount(toks: list[Token], j: int, b: int) -> bool:
    """Keep 'give at least 30 days' notice' or 'pay one month's rent' with the verb."""
    k = _time_unit(toks, j, b)
    return k is not None and "'" not in toks[k].low and not _notice(toks, k, b)


def _giving_notice(toks: list[Token], i: int, b: int) -> int | None:
    """Find the start of a notice period in 'on the giving of 30 days' notice'."""
    if i + 1 >= b or toks[i].low not in ("on", "by", "upon"):
        return None
    if toks[i + 1].low == "giving":
        j = i + 2
    elif [t.low for t in toks[i + 1 : min(b, i + 4)]] == ["the", "giving", "of"]:
        j = i + 4
    else:
        return None
    unit = _time_unit(toks, j, b)
    return j if unit is not None and _notice(toks, unit, b) else None


_NOTICE_WORDS = (
    NUMBERS
    | LENGTHS
    | lx.word_set(
        "at least not no less fewer more than a an prior written advance advanced oral formal "
        "reasonable clear business working calendar banking ( ) - "
        "eleven thirteen fourteen sixteen seventeen eighteen nineteen forty fifty seventy eighty "
        "hundred"
    )
)


def notice_recipient(toks: list[Token], p: Phrase) -> tuple[int, int] | None:
    """Where a recipient may stand in an express notice requirement.

    Accept 'on giving Buyer ten days' notice' and 'upon written notice to Buyer'.
    A recipient in a longer event such as 'upon receipt of notice to Buyer'
    need not be the person to whom the current actor must give notice.
    """
    i, end = p.a, p.b
    if p.kind not in ("condition", "timing"):
        return None
    if toks[i].low in ("immediately", "forthwith", "promptly"):
        i += 1
    if i >= end or toks[i].low not in ("on", "upon", "by", "after"):
        return None
    i += 1
    if i < end and toks[i].low == "first":
        i += 1
    giving = i < end and toks[i].low == "giving"
    if giving:
        i += 1
    elif i + 3 < end and [t.low for t in toks[i : i + 3]] == ["the", "giving", "of"]:
        i += 3
    for notice in range(i, min(end, i + 20)):
        if toks[notice].low not in ("notice", "notification"):
            continue
        # Peel off only the words of the notice requirement before 'notice'.
        k = notice
        while k > i:
            word = toks[k - 1].low.removesuffix("'s").removesuffix("'")
            if word in ("no", "not") and toks[k].low not in ("less", "more", "fewer"):
                return None
            if not (
                word.isdecimal()
                or word in _NOTICE_WORDS
                or ("-" in word and all(w in _NOTICE_WORDS for w in word.split("-")))
            ):
                break
            k -= 1
        if k == i and notice + 2 < end and toks[notice + 1].low == "to":
            return notice + 2, end
        if giving and i < k < notice:
            i += toks[i].low == "to"
            if i < k:
                return i, k
        break
    return None


def _repeated_event(toks: list[Token], j: int, b: int) -> int | None:
    """Keep 'at each Review Point' or 'on each payment date' together before a verb."""
    if j >= b:
        return None
    if toks[j].low in ("each", "every"):
        j += 1
    elif j + 1 < b and toks[j].low == "the" and toks[j + 1].low in ("first", "final", "last"):
        j += 2
    else:
        return None
    for k in range(j, min(j + 4, b - 1)):
        word = toks[k].low
        if (word == "review" and toks[k + 1].low == "point") or (
            word in _DAY_NAMES and toks[k + 1].low == "date"
        ):
            return k + 2 if _noun_ends(toks, k + 2, b) else None
        if not toks[k].word or word in _REVIEW_BREAK:
            break
    return None


def request_end(toks: list[Token], i: int, b: int) -> int | None:
    """Read “on written demand by the Agent” but not “On Demand Services”."""
    if i + 1 >= b or toks[i].low not in ("on", "upon"):
        return None
    k = i + 1 + (toks[i + 1].low == "the")
    k += k < b and toks[k].low in ("written", "first", "reasonable")
    if k < b and toks[k].low in ("request", "demand"):
        j = k + 1
        if j == b or not toks[j].word or toks[j].low in ("by", "from", "of", "either"):
            return j
    return None


def time_reference(toks: list[Token], i: int, b: int) -> bool:
    """Recognise the opening in “at which point the records will be reviewed”."""
    return (
        i >= 0
        and i + 2 < b
        and toks[i].low == "at"
        and toks[i + 1].low == "which"
        and toks[i + 2].low in ("point", "time")
    )


def cue_at(toks: list[Token], i: int, b: int) -> tuple[str, PhraseKind, int] | None:
    """Return the cue phrase starting at token ``i``, with the index after it."""
    low = toks[i].low
    if low == "at" and time_reference(toks, i, b):
        return "calendar", "timing", i + 3
    if low in _NOTICE_SPEED and _direct_notice(toks, i, b):
        return low, "timing", i + 1
    if end := recurrence(toks, i, b):
        return "recurrence", "timing", end
    if low in ("by", "on", "at", "from", "between") and (end := calendar_end(toks, i + 1, b)):
        return "calendar", "timing", end
    if low in ("at", "on") and (end := _repeated_event(toks, i + 1, b)):
        return "calendar", "timing", end
    if low in ("on", "by", "upon") and (j := _giving_notice(toks, i, b)):
        return low, "timing", j
    if low == "on" and (j := request_end(toks, i, b)):
        return f"on {toks[j - 1].low}", "condition", j
    if (
        low in ("on", "by")
        and i + 1 < b
        and (
            toks[i + 1].low in NUMBERS
            or toks[i + 1].low in ("at", "no", "not")
            or toks[i + 1].low.isdecimal()
        )
    ):
        unit = _time_unit(toks, i + 1, b)
        if unit is not None and _notice(toks, unit, b):
            return low, "timing", i + 1
    if i and toks[i - 1].low in ("due", "payable") and (end := calendar_end(toks, i, b)):
        return "calendar", "timing", end
    for ws, kind in _TABLE.get(low, ()):
        j = i + len(ws)
        if j <= b and all(toks[i + k].low == ws[k] for k in range(len(ws))):
            cue = " ".join(ws)
            if not _really(toks, i, j, b, cue):
                return None
            if cue == "on the same day" and (j == b or toks[j].low not in ("as", "when", "that")):
                return ("calendar", "timing", j) if _noun_ends(toks, j, b) else None
            if kind == "timing" and cue not in CLOSED and (end := calendar_end(toks, j, b)):
                return "calendar", "timing", end
            return cue, kind, j
    if low in ("by", "on") and named_date(toks, i + 1, b):
        return low, "timing", i + 1
    if (
        low == "for" and i + 1 < b and (toks[i + 1].text[0].isdigit() or toks[i + 1].low in NUMBERS)
    ) and _time_amount(toks, i + 1, b):
        return "for a time", "timing", i + 1
    if low == "at" and any(
        t.low in ("request", "discretion")
        and (
            toks[q - 1].low.endswith(("'s", "s'", "written", "its", "reasonable"))
            or (
                t.low == "discretion"
                and i > 0
                and (toks[i - 1].label or ("\n" in toks[i - 1].gap and toks[i - 1].low.isdecimal()))
                and q >= i + 3
                and toks[q - 1].low in ("sole", "absolute")
                and toks[q - 2].low.endswith(("'s", "s'", "its"))
            )
        )
        for q, t in enumerate(toks[i + 1 : min(b, i + 8)], i + 1)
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


_AMOUNTS = lx.word_set("sum sums amount amounts balance payment fee fees price proceeds profits")
_DEDUCTIONS = lx.word_set("deductions taxes withholding credits offsets expenses adjustments")


def _net_amount(toks: list[Token], i: int, j: int, b: int) -> bool:
    """Keep the amount in “pay the balance after taxes” distinct from a due date."""
    head = i - 1 - (i > 0 and toks[i - 1].text == ",")
    if head < 0 or toks[head].low not in _AMOUNTS or j >= b or toks[j].low not in _DEDUCTIONS:
        return False
    k = j + 1
    while k + 1 < b and toks[k].low in ("and", "or", ",") and toks[k + 1].low in _DEDUCTIONS:
        k += 2
    return k >= b or toks[k].text in ",.;:"


def _really(toks: list[Token], i: int, j: int, b: int, cue: str) -> bool:
    prev = toks[i - 1].low if i else ""
    nxt = toks[j].low if j < b else ""
    if cue.endswith((" dispatch", " despatch", " opportunity")):
        # The seller may charge reasonable dispatch fees or incur an opportunity cost.
        return (
            _noun_ends(toks, j, b)
            or nxt in lx.DETERMINERS
            or (prev in lx.MODALS and j + 1 < b and toks[j + 1].low in lx.DETERMINERS)
        )
    match cue:
        case "throughout":
            return any(t.low in UNITS for t in toks[j : min(b, j + 4)])
        case "in advance":
            return nxt != "of"
        case "in arrears":
            return after_frequency(toks, i)
        case "within":
            return _time_unit(toks, j, b, named=True) is not None
        case "on the day" | "on the working day" | "on the business day":
            if j + 1 < b and toks[j + 1].low in lx.BE_FORMS:
                return True  # 'on the day payment is made'
            return nxt in (
                "of", "the", "that", "when", "on", "designated", "specified", "fixed",
                "following", "after", "before", "immediately",
            )  # fmt: skip
        case "through" | "before" | "following" | "after" | "by":
            if cue == "after" and _net_amount(toks, i, j, b):
                return False
            if cue == "through":
                return any(
                    t.low in UNITS or (t.text.isdigit() and len(t.text) == 4)
                    for t in toks[j : min(b, j + 6)]
                )
            if cue == "following":
                return prev not in ("the", "as", "of", "following") and nxt not in (
                    ":",
                    "account",
                    "terms",
                )
            if prev in LENGTHS:
                return i >= 2 and toks[i - 2].low in ("each", "every")
            return prev not in ("period", "immediately", "or")
        case (
            "at least"
            | "not less than"
            | "no less than"
            | "no more than"
            | "not more than"
            | "no fewer than"
            | "not fewer than"
            | "for at least"
            | "for at most"
            | "for more than"
            | "for less than"
            | "for up to"
            | "for not more than"
            | "for no more than"
            | "for not less than"
            | "for no less than"
            | "for a minimum"
            | "for a maximum"
        ):
            return _time_amount(toks, j, b)
        case "if":
            if any(t.low == "would" for t in toks[max(0, i - 8) : i]):
                return False  # "more than it would charge if the Buyer had ordered 1,000"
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
            if (
                nxt in ("and", "or")
                and j + 1 < b
                and toks[j + 1].low in lx.ACTION_VERBS | {"otherwise"}
            ):
                return False  # “rely upon and use”, “act upon or otherwise obtain”
            if prev == "demand" and i >= 2 and toks[i - 2].low in ("making", "serving"):
                return False  # “without making demand upon the borrower”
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
        if front and i + 2 < b and toks[i].low == "depending" and toks[i + 1].low == "on":
            hit: tuple[str, PhraseKind, int] | None = "depending on", "condition", i + 2
        else:
            hit = cue_at(toks, i, b)
        if hit is None:
            i += 1
            continue
        cue, kind, j = hit
        if cue == "upon" and _about_time(toks, j, b):
            kind = "timing"
        if (
            kind == "timing"
            and i >= a + 2
            and toks[i - 1].text == ","
            and toks[i - 2].low in _FAILS_TO
            and (resume := _resume_failure(toks, i - 1, b))
        ):
            # A flattened list of grounds may have lost the boundary that
            # introduces this condition. Its period still qualifies a failure,
            # not the remedy at the start of the list.
            i = resume + 1
            continue
        end = _end(toks, j, b, cue, kind, front)
        if cue in CLOSED | WHOLE or any(t.low not in ("that", ",") for t in toks[j:end]):
            out.append(Phrase(kind, i, end, cue))
        i = max(end, i + 1)
    return out


def _about_time(toks: list[Token], j: int, b: int) -> bool:
    """Return whether "upon" is followed by a time, as in "upon 60 days' notice"."""
    near = [t.low for t in toks[j : min(b, j + 7)]]
    unit = _time_unit(toks, j, b)
    event = j + (j < b and toks[j].low == "the")
    if (
        unit is not None
        and event + 1 < unit
        and toks[event].low in _AFTER_REFERENCE
        and toks[event + 1].low == "of"
        and unit + 1 < b
        and toks[unit + 1].word
        and toks[unit + 1].low
        not in lx.PREPOSITIONS | lx.MODALS | lx.DETERMINERS | {"period", "term"}
    ):
        return False  # "upon delivery of the 30-day notice" describes the item
    return unit is not None or any(
        w in ("expiration", "expiry") and "termination" not in near[:5] for w in near[:2]
    )


def _alternative_period(toks: list[Token], start: int, b: int) -> int:
    """Find the closing comma in 'or, if delayed, within 60 days'."""
    for k in range(start, min(b - 1, start + 40)):
        if toks[k].text in ".;:" or toks[k].label:
            break
        if toks[k].text != "," or date_comma(toks, k):
            continue
        j = k + 1
        if calendar_end(toks, j, b):
            return k  # "May 1" is a date, even though "may" also opens a right.
        if toks[j].low in lx.MODALS or toks[j].low in lx.ACTION_VERBS:
            break  # "or, if requested, give 30 days' notice" introduces another act.
        hit = cue_at(toks, j, b)
        if (
            (hit and hit[1] == "timing")
            or _time_amount(toks, j, b)
            or any(t.low == "period" for t in toks[j : min(b, j + 4)])
        ):
            return k
        break
    return 0


def _object_at(toks: list[Token], start: int, b: int) -> bool:
    return toks[start].low in lx.DETERMINERS or any(
        t.low in lx.THING_NOUNS for t in toks[start : min(b, start + 2)]
    )


def _resumes_action(toks: list[Token], k: int, b: int) -> bool:
    """Find the object after 'maintain, subject to the budget, all insurance'."""
    start = k + 1
    if not _object_at(toks, start, b):
        return False
    # Keep "subject to the Budget, the Plan and the Cap, ..." intact.
    joined = False
    for q in range(start, min(k + 12, b - 1)):
        t = toks[q]
        if t.text in ".;:()" or cue_at(toks, q, b):
            break
        if t.text == ",":
            return not (joined and _object_at(toks, q + 1, b))
        joined = joined or t.low in ("and", "or")
    return True


_FAILS_TO = lx.word_set(
    "fail fails failed failing failure refuse refuses refused refusal neglect neglects neglected"
)
_INSERTION = lx.word_set("within after before by despite following upon without notwithstanding")


def _resume_failure(toks: list[Token], k: int, b: int) -> int:
    """Keep 'fails, within ten days, to pay' in one condition.

    The inserted deadline qualifies what was missed. It is not the time for
    exercising the remedy. Require a resumed infinitive with either a closing
    comma or a stated interval in an interrupted 'within' phrase.
    """
    start = k + 1
    start += toks[start].low == "even"
    if start >= b or toks[start].low not in _INSERTION:
        return 0
    interval = False
    for q in range(start + 1, min(start + 36, b - 1)):
        tok = toks[q]
        if tok.text in ".;:()" or tok.label or (tok.low in lx.MODALS and tok.text != "May"):
            return 0
        if tok.low in UNITS or tok.low in TIME_NOUNS:
            interval = True
        if (
            interval
            and toks[start].low == "within"
            and tok.low == "to"
            and toks[q + 1].low in lx.ACTION_VERBS
        ):
            return q
        if tok.text == "," and not date_comma(toks, q):
            if q + 2 < b and toks[q + 1].low == "to" and toks[q + 2].low in lx.ACTION_VERBS:
                return q + 1
            return 0
    return 0


def _terms_end(toks: list[Token], j: int, k: int, b: int, front: bool) -> bool:
    """Return whether what a rule is subject to ends at the comma at ``k``."""
    if front:  # "Subject to clause 4, the total liability in contract, tort or otherwise"
        return j + 2 == k and toks[j].low in _PLACES
    return (  # "maintain, subject to the cap, all insurance until Closing"
        j >= 4
        and toks[j - 3].text == ","
        and toks[j - 4].low in lx.ACTION_VERBS
        and _resumes_action(toks, k, b)
    )


def _extension(toks: list[Token], k: int, b: int, alternative: int) -> int:
    """Keep a failure or an alternative deadline within its own condition."""
    n = toks[k + 1].low
    if toks[k - 1].low in _FAILS_TO:
        return _resume_failure(toks, k, b)
    if toks[k - 1].low == "or" and n == "if":
        return _alternative_period(toks, k + 2, b)
    if alternative and k + 3 < b:
        words = (n, toks[k + 2].low, toks[k + 3].low)
        if words in (("not", "to", "exceed"), ("so", "long", "as")):
            return k + 3
    return 0


def _past_limit(toks: list[Token], k: int, b: int, cue: str) -> bool:
    """Keep a following recipient or method outside the time limit."""
    prev, word = toks[k - 1].low, toks[k].low
    if (
        cue == "within"
        and word == "to"
        and (prev in TIME_NOUNS or prev in LENGTHS)
        and k + 1 < b
        and (toks[k + 1].cap or toks[k + 1].low in _RECIPIENT)
    ):
        return True  # 'send notice within a reasonable time to the Seller'
    if cue == "at the outset" and word == "which":
        return True
    return prev in LENGTHS and word in ("by", "because", "using", "with", "without")


def prompt_anchor(toks: list[Token], j: int, b: int, cue: str) -> int | None:
    """Find the event in 'without delay upon receipt' or 'in a timely manner before payment'."""
    if j >= b or cue not in PROMPTS:
        return None
    if toks[j].low in ("upon", "after", "following"):
        return j + 1
    if cue == "on a timely basis" and toks[j].low == "from":
        return j + 1
    if cue != "immediately":  # 'the price immediately prior to Closing' can be historical
        if toks[j].low == "before":
            return j + 1
        if toks[j].low == "prior" and j + 1 < b and toks[j + 1].low == "to":
            return j + 2
    return None


def _after_reference(toks: list[Token], j: int, k: int, b: int, cue: str) -> bool:
    """Keep 'pursuant to Section 4 by May 1' apart from 'regulations issued after May 1'."""
    on_or = k + 1 < b and toks[k].low == "on" and toks[k + 1].low == "or"
    dated = cue == "calendar" and (toks[k].low in ("by", "no", "not") or on_or)
    event = k + 1 + (k + 1 < b and toks[k + 1].low == "the")
    upon = cue == "upon" and event < b and toks[event].low in _AFTER_REFERENCE
    if cue not in _LIMIT and not dated and not upon:
        return False
    if cue in ("immediately", "promptly") and k + 1 < b and toks[k + 1].low.endswith("ed"):
        return False  # "the agreement promptly signed by the Buyer"
    if toks[k - 1].low == "only":
        k -= 1
    if toks[k - 1].low == "and":
        k -= 1
    if not 2 <= k - j <= 14:
        return False
    # A recipient can follow the reference, as in "to the Buyer no later than ...".
    if toks[k - 1].low in lx.PERSON_NOUNS:
        to = k - 2 - (toks[k - 2].low == "the")
        if to >= j and toks[to].low == "to":
            k = to
    return ends_citation(toks, j, k) or (
        k - j >= 2
        and toks[k - 1].low in ("agreement", "contract", "sentence", "paragraph")
        and toks[k - 2].low in ("the", "this", "such", "foregoing", "preceding")
    )


def _closed_end(toks: list[Token], j: int, b: int, cue: str, front: bool) -> int:
    """Include an event following an otherwise complete time such as 'promptly'."""
    if j >= b:
        return j
    if cue in ("recurrence", "calendar") and toks[j].low in ("from", "of"):
        return _end(toks, j + 1, b, "after", "timing", front)
    if cue == "calendar" and toks[j].low == "on" and named_date(toks, j + 1, b):
        return _end(toks, j + 1, b, "on", "timing", front)
    if cue in PROMPTS:
        if start := _giving_notice(toks, j, b):
            return _end(toks, start, b, "on", "timing", front)
        if event := prompt_anchor(toks, j, b, cue):
            return _end(toks, event, b, "after", "timing", front)
    return j


def _listed_time(toks: list[Token], k: int, b: int) -> bool:
    """Find the next time in 'either — (a) within ten days or (b) by May 1'."""
    label = k + 1
    if label < b and toks[label].text in (":", "—", "\u2013", "-"):
        label += 1
    if label + 1 >= b or not toks[label].label:
        return False
    hit = cue_at(toks, label + 1, b)
    if hit and hit[0] == "if":
        return bool(_alternative_period(toks, hit[2], b))
    return hit is not None and hit[1] == "timing"


def _other_date(toks: list[Token], k: int, b: int) -> int:
    """Keep both events in 'after filing or, if earlier, the date when acceptance occurs'."""
    j = k + 1
    if j < b and toks[j].text == ",":
        j += 1
    if (
        j + 5 < b
        and toks[j].low == "if"
        and toks[j + 1].low in ("earlier", "later")
        and toks[j + 2].text == ","
        and toks[j + 3].low == "the"
        and toks[j + 4].low == "date"
        and toks[j + 5].low in ("when", "of", "on")
    ):
        return j + 5
    return 0


def _after_request(toks: list[Token], k: int, b: int) -> bool:
    """End “on demand by Orla” before a comma, a new condition or a deadline."""
    hit = cue_at(toks, k, b)
    return toks[k].text == "," or bool(hit and hit[1] in ("condition", "timing"))


def _date_event(toks: list[Token], k: int, b: int) -> bool:
    """Keep the subject of “the date the goods are delivered” inside the time phrase."""
    if toks[k - 1].low not in ("date", "day"):
        return False
    for j in range(k + 1, min(b, k + 6)):
        if toks[j].low in ("is", "are", "was", "were"):
            return j > k + 1
        if not toks[j].word or toks[j].low in lx.CONJ | lx.MODALS:
            break
    return False


def _lettered_reference(toks: list[Token], k: int, b: int) -> bool:
    """Keep the label in “sign Annex A” apart from an article in “a revised invoice”."""
    if toks[k].text != "A" or not reference_letter(toks, k):
        return False
    return (
        k + 1 >= b or not toks[k + 1].word or toks[k + 1].low in lx.PREPOSITIONS | lx.CONJ | _FINITE
    )


def _end(toks: list[Token], j: int, b: int, cue: str, kind: PhraseKind, front: bool) -> int:
    if cue in CLOSED:
        return _closed_end(toks, j, b, cue, front)
    if cue in REQUESTS and (j == b or toks[j].low not in ("by", "from", "of")):
        return j
    depth = 0
    clause = kind in ("condition", "exception") and cue not in ("upon", "subject to")
    finite = False
    alternative = 0
    for k in range(j, b):
        if k <= alternative:
            continue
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
        if t.text in ".;" or (cue in REQUESTS and _after_request(toks, k, b)):
            return k
        if (
            (t.low == "either" and (cue in _REFERENCE or cue == "when"))
            or (kind == "timing" and t.low in ("or", "and"))
        ) and _listed_time(toks, k, b):
            return k
        if kind == "timing" and t.low == "or" and (other_date := _other_date(toks, k, b)):
            alternative = other_date
            continue
        if kind == "timing" and k > j and _past_limit(toks, k, b, cue):
            return k  # "extended for up to three years by written agreement"
        if (
            k > j + 1
            and not finite
            and t.low in ("a", "an", "all", "any", "the")
            and not toks[k - 1].label
            and toks[j].low not in lx.PRONOUNS  # "unless it first offers a new loan"
            and (toks[k - 1].cap or toks[k - 1].low in lx.THING_NOUNS | UNITS)
            and not _lettered_reference(toks, k, b)
            and not (kind == "timing" and _date_event(toks, k, b))
        ):
            return k  # "return, upon termination of this Agreement all copies"
        if t.low == "and" and k + 1 < b:
            follows_ref = cue in _REFERENCE and toks[k + 1].low == "within"
            if (kind == "timing" or follows_ref) and cue_at(toks, k + 1, b):
                return k
        if t.text == "," and kind == "override":
            return k
        if t.text == "," and k + 1 < b:
            n = toks[k + 1].low
            other = cue_at(toks, k + 1, b)
            if clause and date_comma(toks, k) and k >= 2 and calendar_end(toks, k - 2, k):
                continue
            if cue == "subject to" and _terms_end(toks, j, k, b, front):
                return k
            if (through := clause and _extension(toks, k, b, alternative)) or (
                (clause or cue == "until") and finite and (through := _aside(toks, k, b))
            ):
                alternative = through
                continue
            if other and (k > j + 1 or (cue == "if" and k == j + 1 and other[1] == "timing")):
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
        if k > j + 1 and (other := cue_at(toks, k, b)):
            if cue in _REFERENCE and _after_reference(toks, j, k, b, other[0]):
                return k
            if toks[k - 1].low not in ("or", "and", "than"):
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
                    and t.low not in ("following", "after", "during", "prior")
                    and not (t.low == "from" and other[0] == "calendar")
                ):
                    return k
        if kind == "timing" and t.low in ("to", "and") and k > j + 1:
            n = toks[k + 1].low if k + 1 < b else ""
            if n in lx.ACTION_VERBS and not (
                n in ("notice", "order", "record", "report") and t.low == "and"
            ):
                return k
    return b


_PLACES = lx.word_set("clause clauses section sections article articles paragraph schedule annex")


def _aside(toks: list[Token], k: int, b: int) -> int:
    """Find the end of the aside in "has decided, by a vote of the Board, to waive the default"."""
    if toks[k + 1].low not in ("in", "by", "after", "under", "with", "at", "and"):
        return 0
    for j in range(k + 2, min(b - 2, k + 16)):
        if toks[j].text in ".;:" or toks[j].low in lx.MODALS:
            return 0
        if toks[j].text == ",":
            to = toks[j + 1].low == "to" and toks[j + 2].low not in lx.DETERMINERS
            return j if to or toks[j + 1].low == "that" else 0
    return 0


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
