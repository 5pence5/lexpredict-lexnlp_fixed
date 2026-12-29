# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading which law governs a contract."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from lexnext.extractors.parties.places import PLACE, place_code

from .values import LawValue


@dataclass(frozen=True, slots=True)
class LawFind:
    """One law and where the sentence names it."""

    value: LawValue
    start: int
    end: int
    own: bool
    """Whether the sentence speaks of this contract, and not of an attached one."""


_GOVERNS: Final = re.compile(
    r"\b(?:govern(?:ed|s|ing)?|constru(?:ed|ction|cted)|interpret(?:ed|ation)?|controlled|enforced|"
    r"in\s+accordance|according\s+to|shall\s+apply|proper\s+law|applicable\s+law|"
    r"choice\s+of\s+law)\b",
    re.IGNORECASE,
)
_KIND: Final = (
    r"(?:state|commonwealth|province|republic|kingdom|country|dominion|territory|federal\s+republic|"
    r"special\s+administrative\s+region|principality|sultanate|emirate)"
)
# "the laws of the State of New York", "the laws and judicial decisions of", "legislation of"
_LAWS_OF: Final = re.compile(
    r"\b(?:laws?|legislation|statutes|regulations)\b(?:\s*,?\s*(?:and|or)\s+(?:[a-z]+\s+){0,3}[a-z]+)?"
    r"(?:\s*,?\s*(?:as\s+)?(?:in\s+(?:force|effect)|applicable|applied|prevailing|then\s+in\s+effect)(?:\s+(?:in|within))?)?"
    r"\s+(?:(?:of|in|for)\s+)?"
    rf"(?:the\s+)?(?:internal\s+laws\s+of\s+)?(?P<kind>{_KIND}\s+of\s+)?(?:the\s+)?",
    re.IGNORECASE,
)
_PLACE: Final = re.compile(PLACE, re.IGNORECASE)
_MORE: Final = re.compile(
    rf"\s*(?:,|and|or|,\s*and|&)\s+(?:(?:the\s+)?(?:federal\s+)?laws?\s+of\s+)?(?:the\s+)?(?:{_KIND}\s+of\s+)?(?:the\s+)?",
    re.IGNORECASE,
)
# "English law", "New York law", "PRC Laws"
_LAW_AFTER: Final = re.compile(
    rf"\b(?P<place>{PLACE})\s+(?:(?:state|substantive|internal|domestic|federal|contract)\s+)?laws?\b(?!\s+firm)",
    re.IGNORECASE,
)
_NAME: Final = re.compile(r"[A-Z][\w’'-]+(?:\s+(?:(?:and|of|the)\s+)?[A-Z][\w’'-]+){0,3}")
_BLANK: Final = re.compile(r"[\"“]?(?:\[[^\]\n]{0,40}\]|_{2,}|[●•]|\*{3,})")
# "without regard to the conflict of laws of Delaware": says which rules are left out
_LEFT_OUT: Final = re.compile(
    r"\b(?:conflicts?|choice)\s+of\s+(?:the\s+)?$|\b(?:without\s+(?:regard|reference|giving\s+effect|respect|recourse)|"
    r"notwithstanding|regardless\s+of|irrespective\s+of|excluding|except(?!\s+(?:that|section|as)\b)|other\s+than|rather\s+than|would\s+(?:require|result|cause)|"
    r"application\s+of(?:\s+the)?|any\s+other)\b[^,;]*$",
    re.IGNORECASE,
)
_FORMED: Final = re.compile(
    r"\b(?:organi[sz]ed|incorporated|existing|formed|registered|established|constituted|chartered|qualified|licensed)\b"
    r"[^.;]{0,80}$",
    re.IGNORECASE,
)
_OWN: Final = re.compile(
    r"\bth(?:is|e)\s+(?:[\w&-]+\s+){0,5}?(?:agreement|contract|lease|licen[cs]e|deed|letter|undertaking|amendment|"
    r"guarant(?:ee|y)|terms|plan|order|memorandum|charter)\b|\bhere(?:of|under|to|in|by)\b|\bparties\b",
    re.IGNORECASE,
)
_OTHER_PAPER: Final = re.compile(
    r"\bth(?:is|e)\s+(?:warrant|note|letter|debenture|certificate|quality\s+agreement|side\s+letter)\b",
    re.IGNORECASE,
)
# "shall comply with the laws of Kenya": what somebody must obey, not what governs the contract
_OBEYED: Final = re.compile(
    r"\b(?:compl(?:y|ies|ied|iance)|abide|obey|obser(?:ve|ves|ving|vance)|violat\w+|breach\w*|tax(?:es|ed)?|pa(?:y|id|yable)|"
    r"permitted|required|award|insurance|punish\w*|prosecut\w+)\b[^.;]{0,120}$",
    re.IGNORECASE,
)
_RULES: Final = re.compile(
    r"\b(?:govern\w*|constru\w+|interpret\w*|proper\s+law|applicable\s+law|choice\s+of\s+law|enforced|controlled)\b",
    re.IGNORECASE,
)
# "This Agreement is made in accordance with the laws of Kenya", "The laws of Kenya shall apply"
_SAYS_IT_RULES: Final = re.compile(
    r"(?<!.)\W*in\s+accordance\s+with,?\s+(?:and\s+\w+\s+by\s+)?the\s+laws\b|\b(?:shall|will|do(?:es)?|is|are|to)\s+(?:\w+\s+)?(?:appl(?:y|ies|icable)|prevail|decide)\b(?!\s*:|\s+to\s+the\s+[A-Z])|\bappl(?:y|ies)\b(?!\s*:|\s+to\s+the\s+[A-Z])"
    r"|\b(?:agreement|contract|lease|licen[cs]e|deed|terms|bonds?|notes?|guarantee|obligations|rights|disput\w+|differences|matters|questions|validity|arbitrat\w+|determined|settled|resolved)\b"
    r"[^.;]{0,120}?\b(?:in\s+accordance|according)\b",
    re.IGNORECASE,
)
_WITHIN: Final = {"US": "US-", "CA": "CA-", "AU": "AU-", "GB": "GB-"}
_REACH: Final = 260
"""How far the place may stand from the word that says it governs."""


# '"Applicable Law" means all statutes having the force of law in Kenya'
_DEFINES: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?[\"“](?:\w+\s+)?laws?[\"”]\s+(?:shall\s+)?means?\s+(?:all|any|every)\b",
    re.IGNORECASE,
)


def find_laws(text: str, start: int, end: int) -> list[LawFind]:
    """Return the laws a sentence says govern the contract."""
    if _GOVERNS.search(text, start, end) is None or _DEFINES.match(text, start, end):
        return []
    own = (
        _OWN.search(text, start, end) is not None and _OTHER_PAPER.search(text, start, end) is None
    )
    found: dict[str, LawFind] = {}
    rules = _RULES.search(text, start, end) is not None
    for value, first, last in named_laws(text, start, end):
        before = text[max(start, first - _REACH) : first]
        if _LEFT_OUT.search(before) or _FORMED.search(before) or not _near(text, start, end, first):
            continue
        if not rules and (
            _OBEYED.search(before) or not _SAYS_IT_RULES.search(text, max(start, first - 200), end)
        ):
            continue
        found.setdefault(value.code or value.name or "", LawFind(value, first, last, own))
    return list(found.values())


def is_wider(value: LawValue, others: set[str | None]) -> bool:
    """Tell whether a law is only the country of another: "New York and the United States"."""
    inside = _WITHIN.get(value.code or "")
    return inside is not None and any(code and code.startswith(inside) for code in others)


def _near(text: str, start: int, end: int, at: int) -> bool:
    low, high = max(start, at - _REACH), min(end, at + _REACH)
    return _GOVERNS.search(text, low, high) is not None


def place_in(text: str, start: int, end: int) -> LawValue | None:
    """Return the first place that a sentence on the law names, or the line that follows it."""
    if found := _PLACE.search(text, start, end) or _PLACE.match(text, end + 1):
        return _value(found[0])
    return None


def named_laws(text: str, start: int, end: int) -> Iterator[tuple[LawValue, int, int]]:
    """Yield each law with the position of its place."""
    for match in _LAWS_OF.finditer(text, start, end):
        at = match.end()
        place = _PLACE.match(text, at, end)
        if place is None:
            if blank := _BLANK.match(text, at, end):
                yield LawValue(None), blank.start(), blank.end()
            elif match["kind"] and (name := _NAME.match(text, at, end)):
                yield LawValue(" ".join(name[0].split())), name.start(), name.end()
            continue
        while place is not None:
            yield _value(place[0]), place.start(), place.end()
            more = _MORE.match(text, place.end(), end)
            place = _PLACE.match(text, more.end(), end) if more else None
    for match in _LAW_AFTER.finditer(text, start, end):
        yield _value(match["place"]), match.start("place"), match.end("place")


def _value(words: str) -> LawValue:
    name = " ".join(words.split())
    return LawValue(
        name.title().replace(" Of ", " of ").replace(" And ", " and ")
        if name.isupper() and len(name) > 4
        else name,
        place_code(name),
    )
