"""Decide which country's dollar a bare "$" is, when the document does not name the currency."""

from __future__ import annotations

import re
from types import MappingProxyType

__all__ = ["dollar_for"]

_BY_COUNTRY = MappingProxyType(
    {
        "US": "USD",
        "AU": "AUD",
        "NZ": "NZD",
        "CA": "CAD",
        "SG": "SGD",
        "HK": "HKD",
        "JM": "JMD",
        "TT": "TTD",
        "BB": "BBD",
        "BS": "BSD",
        "BZ": "BZD",
        "BM": "BMD",
        "KY": "KYD",
        "FJ": "FJD",
        "GY": "GYD",
        "NA": "NAD",
    }
)
_PLACES = MappingProxyType(
    {
        "AUD": "Australia|New South Wales|Victoria|Queensland|South Australia|Western Australia|"
        "Tasmania|the Northern Territory|the Australian Capital Territory",
        "NZD": "New Zealand",
        "CAD": "Canada|Ontario|British Columbia|Alberta|Qu[eé]bec|Manitoba|Saskatchewan|"
        "Nova Scotia|New Brunswick",
        "SGD": "Singapore",
        "HKD": "Hong Kong",
    }
)
_LAWS = re.compile(
    r"\blaws?\s+(?:in\s+force\s+in|of|applying\s+in|applicable\s+in)\s+"
    r"(?:the\s+)?(?:(?:State|Commonwealth|Province|Republic)\s+of\s+)?(?:"
    + "|".join(f"(?P<{code}>(?:{places}))" for code, places in _PLACES.items())
    + r")\b"
)
_AMERICAN = re.compile(r"\bUnited\s+States\b|\bU\.S\.|\bUS\b")


def dollar_for(locale: str, text: str) -> tuple[str, str]:
    """Return the ISO code for a bare "$", and what it rests on.

    That is "country" when the locale names a country with a dollar, "law" when the governing law
    does, and "assumed" when neither says. The law only counts when the locale names no country,
    as in plain "en".
    """
    parts = locale.replace("_", "-").upper().split("-")[1:]
    country = next((part for part in parts if len(part) == 2), None)
    if country:
        code = _BY_COUNTRY.get(country)
        return (code, "country") if code else ("USD", "assumed")
    codes = {found.lastgroup for found in _LAWS.finditer(text)}
    if len(codes) != 1 or _AMERICAN.search(text):
        return "USD", "assumed"
    return codes.pop() or "USD", "law"
