"""Tells the courts of the European Union from others of the same name.

Massachusetts calls its parliament the General Court, and Antwerp and Hong Kong have a Court of
First Instance.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from lexnext import ReferenceValue

from ..countries import country_after, country_of

if TYPE_CHECKING:
    from .references import Court

_SHARED: Final = frozenset({"general court", "court of first instance"})
_EUROPE: Final = re.compile(
    r"\bEU\b|\bEuropean\b|\bCourt\s{1,3}of\s{1,3}Justice\b|\bCJEU\b|\bTFEU\b"
    r"|\b[TC][-\u2011][0-9]{1,4}/[0-9]{2}\b"
)
_PARLIAMENT: Final = re.compile(
    r"\b(?:Great\s{1,3}and|Massachusetts|New\s{1,3}Hampshire|Commonwealth(?:['\u2019]s)?)\s{1,3}$"
)
_SEAT: Final = re.compile(
    r"\s{1,3}(?:of|for|in)\s{1,3}(?:the\s{1,3})?(?!Europe|EU\b)[A-Z][\w-]{1,30}"
    r"(?:\s{1,3}(?:(?:of|and)\s{1,3}(?:the\s{1,3})?)?[A-Z][\w-]{1,30}){0,5}"
)
_TERM: Final = re.compile(
    r"\s{0,3}\((?:(?i:the|hereinafter|hereafter|called|or|as)\s{1,3}){0,4}[\"\u201c][^\"\u201d()]{1,40}[\"\u201d]\s?\)$"
)
"""``("Court")`` behind a name gives the court a short name. It is no translation."""


def placed(
    text: str, court: Court, value: ReferenceValue, locale: str
) -> tuple[Court, ReferenceValue] | None:
    """Return the court with its country, or ``None`` where the text names no court."""
    name = " ".join(text[court.start : court.end].split())
    if term := _TERM.search(text, court.start, court.end):
        court = replace(court, end=term.start())
        return court, _of_country(text, court, value, locale)
    if name.lower() not in _SHARED:
        return court, value
    if _PARLIAMENT.search(text, max(0, court.start - 30), court.start):
        return None
    if seat := _SEAT.match(text, court.end):
        court = replace(court, end=seat.end())
        return court, _of_country(text, court, value, locale)
    return (court, value) if _EUROPE.search(text) else None


def _of_country(text: str, court: Court, value: ReferenceValue, locale: str) -> ReferenceValue:
    title = " ".join(text[court.start : court.end].split())
    seat = re.search(r"\s(?:of|for|in)\s", text[court.start : court.end])
    named = country_after(text, court.start + seat.start()) if seat else None
    country = named or country_of(text, locale)
    return ReferenceValue(country, value.form, "unresolved", title=title)
