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
AUXILIARIES = lx.word_set("is are shall must will may can cannot")
_OTHER_CLAUSE = lx.MODALS | lx.word_set(
    "is are was were whether if unless that which who because not no where "
    "hypothetical example examples illustration question sample scenario"
)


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


def activity(toks: list[Token], lo: int, end: int) -> tuple[int, int] | None:
    """Find the subject and the activity, omitting an article only from the latter."""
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
    start = lo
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
