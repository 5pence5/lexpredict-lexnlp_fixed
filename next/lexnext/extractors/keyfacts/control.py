# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading what happens when a party gets a new owner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from .exclusive import names_both
from .values import ChangeOfControlValue

Effect = Literal["ends", "transfer", "allowed", "notice", "payment", "defined", "other"]


@dataclass(frozen=True, slots=True)
class ControlFind:
    """What a sentence says about a new owner, and where its words stand."""

    value: ChangeOfControlValue
    start: int
    end: int


_LONGEST: Final = 2500
_NAMED: Final = re.compile(
    r"\bchanges?\s+(?:of|in)\s+(?:the\s+|its\s+|such\s+)?(?:\w+,?\s+(?:(?:and|or|and/or)\s+)?){0,4}?"
    r"(?:control|ownership)\b(?!\s+(?:system|panel|procedure|process|board|number))"
    r"|\bownership\s+change\b|\bchange-(?:of|in)-control\b"
    r"|\bcontrol\s+of\s+(?:\w+\s+){1,4}?(?:shall\s+)?(?:pass(?:es)?|changes)\b",
    re.IGNORECASE,
)
_SALE: Final = re.compile(
    r"\b(?:merger|merges?|merged|consolidat(?:ion|es?|ed)|amalgamation|"
    r"(?:sale|transfer|disposition|acquire[ds]?|sells?|sold)\s+(?:or\s+(?:other\s+)?\w+\s+)?(?:of\s+)?"
    r"(?:all\s+or\s+)?(?:substantially\s+all|a\s+(?:majority|substantial\s+portion)|"
    r"(?:a\s+)?controlling|(?:its\s+)?(?:voting\s+)?(?:stock|shareholding))|successor\s+to\s+(?:all|substantially\s+all))\b",
    re.IGNORECASE,
)
_ENDS: Final = re.compile(r"\bterminat(?:e|es|ed|ion)\b|\bcancel(?:led)?\b", re.IGNORECASE)
_TRANSFER: Final = re.compile(
    r"\b(?:deemed|constitutes?|considered|treated\s+as|include)\b[^.;]{0,60}?"
    r"\b(?:assign\w*|transfer\w*)\b|\bconsent(?:ed|s)?\b|\bapprov(?:al|ed?)\b",
    re.IGNORECASE,
)
_ALLOWED: Final = re.compile(
    r"\bwithout\s+(?:\w+[’']?s?,?\s+(?:or\s+)?){0,8}?(?:consent|approval)\b"
    r"|\bno\s+(?:such\s+)?consent\b|\bshall\s+not\s+(?:require|be\s+(?:required|deemed))\b"
    r"|\bmay\s+(?:\w+\s+){0,3}?assign\b",
    re.IGNORECASE,
)
_ASSIGNS: Final = re.compile(r"\bassign(?:s|ed|ment)?\b", re.IGNORECASE)
_NOTIFIES: Final = re.compile(
    r"\b(?:shall|will|must|agrees?\s+to)\b[^.;]{0,80}?\b(?:notify|notice|inform)\b", re.IGNORECASE
)
_PAYS: Final = re.compile(
    r"\b(?:pay|payment|payable|vest(?:s|ed|ing)?|accelerat\w+)\b", re.IGNORECASE
)
_DEFINES: Final = re.compile(
    r"[“\"][^”\"]{2,60}[”\"]\s+(?:shall\s+)?(?:means?|has\s+the)\b", re.IGNORECASE
)
_LIST: Final = re.compile(r"\((?:a|i|1)\)|\bfollowing\b", re.IGNORECASE)
_NOT_THIS: Final = re.compile(
    r"\b(?:employ\w*|whereas|warrants?|options?|directors|prospectus|registration\s+statement)\b",
    re.IGNORECASE,
)
_FEWEST: Final = 8


def find_change_of_control(text: str, start: int, end: int) -> ControlFind | None:
    """Return what a sentence says about a new owner."""
    end = min(end, start + _LONGEST)
    named = _NAMED.search(text, start, end)
    words = named or _SALE.search(text, start, end)
    if words is None or len(text[start:end].split()) < _FEWEST:
        return None
    ends = _ENDS.search(text, start, end) is not None
    assigns = _ASSIGNS.search(text, start, end) is not None
    # An exception for mergers in a rule on transfer is left to ``contract.assignment``
    if named is None and (not ends or assigns or _NOT_THIS.search(text, start, end)):
        return None
    effect: Effect = "other"
    if _DEFINES.search(text, start, min(end, start + 200)):
        effect = "defined"
    elif ends and _LIST.search(text, start, end):
        effect = "ends"  # one of several reasons
    elif _ALLOWED.search(text, start, end):
        effect = "allowed"
    elif ends:
        effect = "ends"
    elif _TRANSFER.search(text, start, end):
        effect = "transfer"
    elif _NOTIFIES.search(text, start, end):
        effect = "notice"
    elif _PAYS.search(text, start, end):
        effect = "payment"
    scope = names_both(text, start, end)
    return ControlFind(ChangeOfControlValue(effect, scope), words.start(), words.end())
