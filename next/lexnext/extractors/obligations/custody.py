# SPDX-License-Identifier: MIT
"""Distinguish custody and disposal from legal status or textual amendments."""

from __future__ import annotations

from . import lexicon as lx
from .phrases import cue_at, time_reference
from .records import Subject, Trigger
from .tokens import Token

_RECORDS = lx.word_set("data information log logs file files record records document documents")
_MONEY = lx.word_set("proceeds funds sum sums balance payment payments deposit deposits money")
_DESCRIPTORS = lx.word_set("""
    personal confidential individual-level identifying sensitive customer client account
    survey contact financial original electronic insurance cash security escrow remaining
""")
_ACCOUNTS = lx.word_set("account accounts escrow trust custody")
_DETERMINATIONS = lx.word_set("invalid void liable unenforceable unlawful illegal")
_AMENDMENTS = lx.word_set("clause section paragraph article schedule definition agreement")


def direct(toks: list[Token], s: Subject) -> bool:
    """Exclude descriptions in a relative clause or an acknowledgment."""
    return not s.relative and (
        s.a == 0
        or toks[s.a - 1].low != "that"
        or (s.a >= 2 and toks[s.a - 2].low in lx.PROMISE_VERBS)
    )


def asset(toks: list[Token], a: int, b: int) -> str | None:
    """Find the object in “contact information for managers”, excluding “rights in data”."""
    for k in range(a, min(a + 6, b)):
        w = toks[k].low
        if w in _RECORDS | _MONEY:
            if k + 1 == b or toks[k + 1].low in ("of", "for", "from", "received", "collected"):
                return w
            break
        if w not in lx.DETERMINERS | _DESCRIPTORS and not w.endswith("'s"):
            break
    return None


def held(toks: list[Token], s: Subject, by_end: int, end: int) -> bool:
    """Require records or a deposit held in an account, excluding a legal determination."""
    item = asset(toks, s.a, s.b)
    if not item or not direct(toks, s):
        return False
    after = [tok.low for tok in toks[by_end : min(end, by_end + 10)]]
    if after[:2] == ["to", "be"] or any(w in _DETERMINATIONS for w in after):
        return False
    return item in _RECORDS or (after[:1] == ["in"] and any(w in _ACCOUNTS for w in after))


def disposal(toks: list[Token], s: Subject, t: Trigger, end: int) -> bool:
    """Require record deletion, with an event or time if the language says “will”."""
    if not direct(toks, s) or s.negative:
        return False
    data = asset(toks, s.a, s.b) in _RECORDS
    pronoun = s.b == s.a + 1 and toks[s.a].low in ("it", "they")
    if not data and not pronoun:
        return False
    after = [tok.low for tok in toks[t.verb + 1 : min(end, t.verb + 6)]]
    if after[:2] == ["and", "replaced"] or (
        after[:1] == ["from"] and _AMENDMENTS.intersection(after)
    ):
        return False
    if data and (t.modal == "shall" or time_reference(toks, s.a - 3, s.a)):
        return True
    if (
        data
        and t.verb + 1 < end
        and (cue := cue_at(toks, t.verb + 1, end))
        and cue[1] in ("condition", "timing")
    ):
        return True
    # In “If the records are no longer needed, they will be deleted” the
    # pronoun describes the records. It does not name the person deleting them.
    a = s.a
    while a > max(0, s.a - 36) and toks[a - 1].text not in ".;:" and not toks[a - 1].label:
        a -= 1
    if a == s.a or not (cue := cue_at(toks, a, s.a)):
        return False
    if data:
        return cue[1] in ("condition", "timing")
    if cue[0] not in ("if", "when"):
        return False
    for j in range(cue[2] + 1, s.a):
        if toks[j].low in lx.BE_FORMS:
            return asset(toks, cue[2], j) in _RECORDS
    return False
