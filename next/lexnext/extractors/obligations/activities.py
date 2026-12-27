# SPDX-License-Identifier: MIT
"""Rules expressed by naming the activity before the words of force."""

from __future__ import annotations

from dataclasses import dataclass

from . import lexicon as lx
from .model import NormKind
from .tokens import Token, after_number

# An activity here is the subject of the sentence, not the holder of a duty.
_NOUN = lx.word_set("""
    use disclosure storage dissemination release publication reproduction sale resale transfer
    distribution provision possession removal assignment copying display disposal consumption
    import export installation operation transmission collection sharing destruction delivery
    retention modification duplication manufacture solicitation
""")
_ACTIVITY = lx.word_set("""
    using copying selling sharing sending uploading downloading publishing removing
    storing disclosing distributing transmitting collecting recording displaying filming
    subletting assigning hiring soliciting dumping carrying bringing keeping consuming
    photographing filming trading transferring leasing lending transporting reproducing
    possessing entering discharging operating parking smoking vaping camping hunting
    fishing swimming driving riding cycling grazing eating drinking advertising
""")
_INTRANSITIVE = lx.word_set("parking smoking vaping camping hunting fishing swimming cycling")
_ADJUNCT = lx.word_set(
    "in on at within outside inside near under during after before without and or"
)
_BAN = lx.word_set("prohibited forbidden banned")
_STATUS = _BAN | lx.word_set("permitted allowed")
AUXILIARIES = lx.word_set("is are do does shall must will may can cannot")
_OTHER_CLAUSE = lx.MODALS | lx.word_set(
    "is are was were whether if unless that which who because not no where "
    "hypothetical example examples illustration question sample scenario"
)
_EVENT = _NOUN | _ACTIVITY | lx.word_set("failure delay omission nonpayment nonperformance")
_REPORTED = _OTHER_CLAUSE | lx.word_set("""
    says said believes believed argues argued asserts asserted alleges alleged thinks thought
    states stated ruled decided held found
""")


@dataclass(frozen=True, slots=True)
class Predicate:
    """The end of a phrase such as 'is expressly prohibited' and its polarity."""

    end: int
    kind: NormKind | None


def predicate(toks: list[Token], i: int, b: int) -> Predicate | None:
    """Separate an explicit rule from the possibility of one."""
    modal = toks[i].low
    k = i + 1
    negative = k < b and toks[k].low == "not"
    k += negative
    if modal not in ("is", "are"):
        if k >= b or toks[k].low != "be":
            return None
        k += 1
    qualified = k < b and toks[k].low in ("strictly", "expressly", "absolutely")
    k += qualified
    if k >= b or toks[k].low not in _STATUS:
        return None
    if k + 1 < b and toks[k + 1].low in ("to", "from"):
        return None  # A person is prohibited from doing something.
    denied = toks[k].low in _BAN
    if modal in ("may", "can", "cannot") or (negative and (denied or qualified)):
        # Neither 'may be prohibited' nor 'is not prohibited' grants permission.
        # 'Not expressly permitted' is also weaker than an explicit ban.
        return Predicate(k + 1, None)
    return Predicate(k + 1, "prohibition" if denied or negative else "right")


def _subject_start(toks: list[Token], lo: int, end: int) -> int:
    """Skip clause numbers and short qualifiers before the subject."""
    lo = after_number(toks, lo, end)
    if (
        lo + 2 < end
        and toks[lo + 1].text in (".", ")")
        and (toks[lo].text.isdigit() or (len(toks[lo].text) == 1 and toks[lo].cap))
    ):
        lo += 2
    while lo < end and (toks[lo].label or toks[lo].text in ("•", "-")):
        lo += 1
    # A short heading can introduce a separate sentence on the same line.
    for i in range(lo, min(lo + 8, end)):
        if toks[i].text == ":" and i > lo:
            lo = i + 1
            break
        if not toks[i].text.isupper() or toks[i].low in _OTHER_CLAUSE:
            break
    for i in range(end - 6, lo, -1):
        if toks[i].text == "For" and toks[i - 1].text == "." and toks[i + 2].low == "avoidance":
            lo = i
            break
    if lo + 5 < end and [p.low for p in toks[lo : lo + 5]] == [
        "for",
        "the",
        "avoidance",
        "of",
        "doubt",
    ]:
        lo += 5
        if toks[lo].text == ",":
            lo += 1
    return lo


def activity(toks: list[Token], lo: int, end: int) -> tuple[int, int] | None:
    """Find the subject and the activity, omitting an article only from the latter."""
    start = lo = _subject_start(toks, lo, end)
    if lo < end and toks[lo].low in ("the", "any", "all", "no"):
        lo += 1
    if lo >= end:
        return None
    head = toks[lo].low
    after = toks[lo + 1].low if lo + 1 < end else ""
    if head in _NOUN and after == "of":
        if lo + 2 >= end:
            return None
    elif head not in _ACTIVITY:
        return None
    elif head in _INTRANSITIVE and after and after not in _ADJUNCT:
        return None  # 'Parking passes' are not parking.
    for i in range(lo + 1, end):
        if toks[i].low in _OTHER_CLAUSE:
            return None
    return start, lo


def exclusion(toks: list[Token], i: int, b: int) -> tuple[int, int] | None:
    """Find the verb and end of an express exclusion such as “is not a breach”."""
    if i + 3 >= b or toks[i + 1].low != "not":
        return None
    modal = toks[i].low
    verb, j = i, i + 2
    if modal in ("do", "does", "shall", "will"):
        verb = j
        if toks[j].low == "amount" and toks[j + 1].low == "to":
            j += 1
        elif toks[j].low != "constitute" and not (
            modal in ("shall", "will") and toks[j].low == "be"
        ):
            return None
        j += 1
    elif modal not in ("is", "are"):
        return None  # “may not be a breach” is uncertain.
    if toks[verb].low in ("is", "are", "be"):
        if toks[j].low in ("deemed", "considered"):
            j += 1
            if j + 1 < b and toks[j].low == "to" and toks[j + 1].low in ("be", "constitute"):
                j += 2
        elif j + 1 < b and toks[j].low == "treated" and toks[j + 1].low == "as":
            j += 2
    if j + 1 >= b or toks[j].low != "a" or toks[j + 1].low != "breach":
        return None  # A denial of a *material* breach can still leave a breach.
    end = j + 2
    if (
        end < b
        and toks[end].word
        and toks[end].low not in lx.PREPOSITIONS | lx.SUBORDINATORS | lx.CONJ | {"provided"}
    ):
        return None  # “A reminder is not a breach notice.”
    return verb, end


def excluded_act(toks: list[Token], lo: int, end: int) -> int | None:
    """Check the subject for an event and exclude reported opinions."""
    start = _subject_start(toks, lo, end)
    if not 0 < end - start <= 24:
        return None
    head = toks[start].low
    if not ((head in lx.DETERMINERS and end > start + 1) or head in _EVENT):
        return None
    if any(not t.word or t.low in _REPORTED for t in toks[start:end]):
        return None
    return start
