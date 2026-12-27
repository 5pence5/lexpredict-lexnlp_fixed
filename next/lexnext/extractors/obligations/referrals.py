# SPDX-License-Identifier: MIT
"""Separate dispute referrals from naming and cross-references."""

from __future__ import annotations

from . import lexicon as lx
from .records import Subject
from .tokens import Token, after_reference

_ISSUES = lx.word_set("""
    dispute disputes disagreement disagreements controversy controversies matter matters
    claim claims complaint complaints difference differences
""")
_QUALIFIERS = lx.word_set("such unresolved outstanding remaining individual disputed formal")
_DESTINATIONS = lx.word_set("expert mediator arbitrator tribunal court arbitration mediation panel")
_MODIFIERS = lx.word_set("independent qualified single sole binding final professional competent")
_CITATIONS = lx.word_set(
    "law act article clause provision section regulation agreement rules practice"
)


def issue(toks: list[Token], start: int, end: int) -> Subject | None:
    """Find the dispute itself, including restrictions on which disputes qualify."""
    while end > start and toks[end - 1].text == ",":
        end -= 1
    if not 0 < end - start < 100:
        return None
    if toks[start].low in ("if", "when") and end - start >= 5:
        # Even without a comma, “the matter” can begin a new clause after
        # the condition. Do not promote a reported or hypothetical referral.
        if (
            toks[end - 2].low in ("the", "that", "such")
            and toks[end - 1].low in _ISSUES
            and toks[end - 3].low not in ("that", "whether", "if", "when", "or", "and")
            and any(w.low in lx.BE_FORMS for w in toks[start : end - 2])
            and not any(w.low in lx.MODALS for w in toks[start : end - 2])
        ):
            return Subject(end - 2, end, start, False)
        return None
    k = start + (toks[start].low in lx.DETERMINERS)
    if k < end and toks[k].low in _QUALIFIERS:
        k += 1
    if k >= end or toks[k].low not in _ISSUES:
        return None
    if k + 1 < end and toks[k + 1].low not in (
        lx.PREPOSITIONS | {"which", "that", "arising", "relating", "concerning", "between", ","}
    ):
        return None
    if toks[end - 1].low in lx.RELATIVES | lx.PROMISE_VERBS | lx.ACK_VERBS or any(
        w.low in lx.MODALS or w.low in ("if", "whether", ";", ":") for w in toks[k + 1 : end]
    ):
        return None
    return Subject(start, end, start, False, toks[start].low in lx.NEG_DETERMINERS)


def destination(toks: list[Token], k: int, b: int) -> int | None:
    """End of the stated route for resolution, excluding “referred to as ...”."""
    if k >= b or toks[k].low != "to":
        return None
    k += 1
    if k < b and toks[k].low == "and":
        k += 1
        k += k < b and toks[k].low == "finally"
        if (
            k + 1 >= b
            or toks[k].low not in ("resolved", "settled", "decided")
            or toks[k + 1].low not in ("by", "through")
        ):
            return None
        k += 2
    if k < b and toks[k].low in ("the", "a", "an"):
        k += 1
    while k < b and toks[k].low in _MODIFIERS:
        k += 1
    if k >= b:
        return None
    if toks[k].low == "that" and k + 1 < b and toks[k + 1].low == "body":
        k += 1
    elif toks[k].low not in _DESTINATIONS:
        return None
    if k + 1 < b and toks[k + 1].low in _CITATIONS | lx.BE_FORMS | lx.MODALS:
        return None
    return k + 1


def authority(toks: list[Token], end: int, b: int) -> bool:
    """Distinguish an authorised option from a predicted referral."""
    if end < b and toks[end].low == "again":
        end += 1
    if end + 1 < b and toks[end].low == "as" and toks[end + 1].low == "necessary":
        end += 2
    if end < b and toks[end].low == "under":
        end += 1
    elif end + 1 < b and toks[end].low == "pursuant" and toks[end + 1].low == "to":
        end += 2
    else:
        return False
    return after_reference(toks, end, b) > end
