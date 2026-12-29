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
_PAPER: Final = (
    r"(?:agreements?|contracts?|leases?|licen[cs]es?|franchises?|appointments?|engagement|"
    r"arrangement|terms?|rights?|addendum|statement\s+of\s+work|orders?|programme?)"
)
# An agreement ends, or someone may end it; not a job, an award of shares or a listing
_ENDS: Final = re.compile(
    rf"\b(?:terminat(?:e|es|ed|ing|ion)|cancel(?:led|lation)?)\b(?:\s+of)?"
    rf"(?:\s+(?!by\b)[^\s.;]+){{0,8}}?\s+[“\"]?{_PAPER}\b"
    rf"|\b{_PAPER}\b[^.;]{{0,80}}?\b(?:terminat(?:e|es|ed|ion)|cancel(?:led)?)\b"
    r"|\b(?:may|shall|will|can|to)\s+(?:\w+\s+){0,3}?(?:terminate|cancel)\b|\bcomes?\s+to\s+an\s+end\b"
    r"|\btermination\s+(?:right|event|by|for|upon|without)\b|\bterminat\w+\W+(?:\([a-z1]+\)|upon|if)",
    re.IGNORECASE,
)
_NO_END: Final = re.compile(
    r"\b(?:shall|will|may)\s+not\s+(?:be\s+)?(?:terminate|cancel)\w*|\bno\s+(?:authority|right)\s+to\s+terminate\b"
    r"|\bunless\s+(?:this|the)\s+\w+\s+(?:is|has\s+been)\s+(?:\w+\s+)?terminated\b"
    r"|\bautomatically\s+(?:be\s+)?cancel\w*|\bforfeit\s+and\s+cancel\b",
    re.IGNORECASE,
)
# "his employment is terminated", "termination of the Merger Agreement": another thing ends
_OTHER_END: Final = re.compile(
    r"\b(?:employment|services?)\s+(?:with\s+[^.;]{0,40}?)?(?:is|are|was|be|has\s+been|shall\s+be)\s+"
    r"(?:\w+\s+)?terminated\b"
    r"|\bterminat\w+\s+(?:of\s+)?(?:\w+[’']?s?\s+){0,4}?(?:employment|service)\b"
    r"|\b(?:covered|qualifying|involuntary)\s+termination\b|\bdate\s+of\s+termination\b"
    r"|\btermination\s+(?:date|for\s+cause)\b"
    r"|\bterminat\w+\s+(?:of\s+)?the\s+(?:merger|purchase|business\s+combination)\s+agreement\b"
    r"|\bmerger\s+agreement\s+(?:(?:is|has\s+been|shall\s+be|shall\s+have\s+been)\s+)?"
    r"(?:\w+ly\s+)?terminate[sd]?\b"
    r"|\bunless\s+(?:sooner\s+|earlier\s+)?terminated\b",
    re.IGNORECASE,
)
# "the Change in Control Severance Agreement", "the Merger Agreement": the name of a paper
_NAME: Final = re.compile(
    r"\s+(?:and\s+\w+\s+)?(?:(?:severance|retention|benefits?|termination)\s+)*"
    r"(?:agreement|plan|policy|sub|structure|consideration|term|act|separation|period|payment)\b"
    r"|,\s+(?:supplemental|retention|severance|bonus)\b",
    re.IGNORECASE,
)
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
# "No change in control shall be allowed without approval"
_FORBIDS: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?no\s+(?:direct\s+|indirect\s+)?change\s+(?:of|in)\b", re.IGNORECASE
)
# "shall not allow a change of control without the Port's approval"
_NOT_WITHOUT: Final = re.compile(
    r"\b(?:shall|may|will|must)\s+not\s+(?!be\b|require\b)[^.;]{0,140}?\bchange\s+(?:of|in)\s+(?:\w+\s+)?control\b[^.;]{0,80}?\bwithout\b",
    re.IGNORECASE,
)
# "a register of holders, with all changes of ownership"
_WRITTEN_DOWN: Final = re.compile(
    r"\b(?:registers?|lists?|records?)\s+of\b[^.;]{0,140}$", re.IGNORECASE
)
# "may terminate this Agreement if you undergo a change of control without our consent"
_IN_ITEM: Final = re.compile(
    r"\b(?:terminate|cancel|comes?\s+to\s+an\s+end)\b[^.;]{0,80}?\b(?:if|where|when|upon|in\s+the\s+event)\b",
    re.IGNORECASE,
)
_ASSIGNS: Final = re.compile(r"\bassign(?:s|ed|ment)?\b", re.IGNORECASE)
_NOTIFIES: Final = re.compile(
    r"\b(?:shall|will|must|agrees?\s+to)\b[^.;]{0,80}?\b(?:notify|notice|inform|report|tell|advise)\b",
    re.IGNORECASE,
)
_PAYS: Final = re.compile(
    r"\b(?:(?:pre|re)?pay|(?:pre|re)?payment|payable|vest(?:s|ed|ing)?|accelerat\w+)\b",
    re.IGNORECASE,
)
_DEFINES: Final = re.compile(
    r"(?:[“\"][^”\"]{2,60}[”\"]|\bchange\s+(?:in|of)\s+control)\s+(?:shall\s+)?"
    r"(?:means?|ha(?:s|ve)\s+the\s+meaning)\b",
    re.IGNORECASE,
)
_LIST: Final = re.compile(r"\((?:a|i|1)\)|\bfollowing\b", re.IGNORECASE)
_NOT_THIS: Final = re.compile(
    r"\b(?:employ\w*|whereas|warrants?|options?|directors|prospectus|registration\s+statement)\b",
    re.IGNORECASE,
)
# "ownership of the horse", "control method", "control of the vessel": a thing, and not a party
_OF_A_THING: Final = re.compile(
    r"\s+(?:of\s+)?(?:(?:the|a|an|any|such|its|this|said|leased)\s+){0,2}(?:\w+\s+)?"
    r"(?:titles?|films?|horses?|animals?|cattle|cars?|vehicles?|vans?|boats?|vessels?|ships?|yachts?|barges?|aircraft|buildings?|houses?|flats?|land|lots?|"
    r"propert(?:y|ies)|premises|equipment|goods|products?|materials?|site|plates?|account|domain|works|units?)\b"
    r"|\s+(?:methods?|measures?|room|station)\b",
    re.IGNORECASE,
)
# "a voluntary liquidation for the purposes of amalgamation": an exception to insolvency
_SOLVENT: Final = re.compile(
    r"\b(?:for\s+(?:the\s+)?purposes?\s+of|by\s+way\s+of|except|other\s+than|not\s+being)\b[^.;]{0,60}?\b(?:amalgamation|reconstruction)\b",
    re.IGNORECASE,
)
_FEWEST: Final = 8


def _first(pattern: re.Pattern[str], text: str, start: int, end: int) -> re.Match[str] | None:
    """Return the first words found that are not part of the name of a paper."""
    for found in pattern.finditer(text, start, end):
        if _NAME.match(text, found.end(), end) is None:
            return found
    return None


def find_change_of_control(text: str, start: int, end: int) -> ControlFind | None:
    """Return what a sentence says about a new owner."""
    end = min(end, start + _LONGEST)
    named = _first(_NAMED, text, start, end)
    words = named or _first(_SALE, text, start, end)
    if named is not None and _OF_A_THING.match(text, named.end(), end):
        return None
    if named is not None and _WRITTEN_DOWN.search(text[start : named.start()]):
        return None
    if named is None and _SOLVENT.search(text, start, end):
        return None
    if words is None or len(text[start:end].split()) < _FEWEST:
        return None
    said = _OTHER_END.sub(lambda m: " " * len(m[0]), text[start:end])
    said = _NO_END.sub(lambda m: " " * len(m[0]), said)
    ends = _ENDS.search(said) is not None
    assigns = _ASSIGNS.search(text, start, end) is not None
    # An exception for mergers in a rule on transfer is left to ``contract.assignment``
    if named is None and (not ends or assigns or _NOT_THIS.search(text, start, end)):
        return None
    effect: Effect = "other"
    if _DEFINES.search(text, start, min(end, start + 200)):
        effect = "defined"
    elif ends and _LIST.search(text, start, end):
        effect = "ends"  # one of several reasons
    elif _FORBIDS.match(text, start, end) or _NOT_WITHOUT.search(text, start, end):
        effect = "transfer"
    elif ends and _IN_ITEM.search(text, start, words.start()):
        effect = "ends"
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
