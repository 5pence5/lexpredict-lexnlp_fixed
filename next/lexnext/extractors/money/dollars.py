"""Decide which country's dollar a bare "$" is, when the document does not name the currency."""

from __future__ import annotations

import re
from collections import Counter
from types import MappingProxyType

from lexnext.scanning import Scanner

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
_STATES = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Hawaii|Idaho"
    r"|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan"
    r"|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New\s+Hampshire|New\s+Jersey"
    r"|New\s+Mexico|New\s+York|North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania"
    r"|Rhode\s+Island|South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|Vermont|Virginia"
    r"|Washington|Wisconsin|Wyoming|District\s+of\s+Columbia|State\s+of\s+Georgia"
)
_AMERICAN = re.compile(r"\bUnited\s+States\b|\bU\.S\.|\bUS\b")
_US_MONEY = re.compile(
    r"(?:\bUS|\bU\.\s?S\.\s?)\$|\b(?:United\s+States|U\.?\s?S\.?|American)\s+(?:dollars?|currency)\b",
    re.IGNORECASE,
)
# "A company incorporated under the laws of Ohio" says nothing about the law of the contract.
_FOUNDED = re.compile(
    r"\b(?:incorporated|organi[sz]ed|existing|formed|established|constituted|registered)\b"
    r"[^.;]{0,30}$"
)
_LAWS = re.compile(
    r"\blaws?\s+(?:in\s+force\s+in|of|applying\s+in|applicable\s+in)\s+"
    r"(?:the\s+)?(?:(?:State|Commonwealth|Province|Republic)\s+of\s+)?(?:"
    + "|".join(f"(?P<{code}>(?:{places}))" for code, places in _PLACES.items())
    + r")\b"
)
_OUR_LAW = re.compile(
    r"\blaws?\s+(?:in\s+force\s+in|of|applying\s+in|applicable\s+in)\s+(?:the\s+)?"
    r"(?:(?:State|Commonwealth)\s+of\s+)?(?:"
    rf"{_STATES}|United\s+States)\b(?!\s+(?:of\s+)?(?:Australia|Mexico))"
)
# What shows where a contract is at home: places, public bodies, addresses and numbers for
# businesses. "US$" and "US dollars" say which money is meant there, not where the contract is from.
_SIGNS = Scanner(
    r"(?<![\w$])(?:"
    r"(?P<AUD>Australian?\b|New\s+South\s+Wales|Queensland|Tasmania|Canberra|Sydney|Melbourne|Brisbane"
    r"|State\s+of\s+Victoria|Victorian\s+Government|(?:NSW|ACN|ABN|Cth|ASIC|Qld)\b"
    r"|[\w.-]{2,40}\.(?:com|gov|org|net|edu)\.au\b)"
    r"|(?P<NZD>New\s+Zealand|Aotearoa|Auckland|Christchurch|NZBN\b|NZX\b"
    r"|[\w.-]{2,40}\.(?:co|govt|org|net|ac)\.nz\b)"
    r"|(?P<CAD>Canad(?:a|ian)\b|Ontario\b|British\s+Columbia|Alberta\b|Qu[eé]bec|Manitoba|Saskatchewan"
    r"|Nova\s+Scotia|New\s+Brunswick|Toronto|Vancouver|Calgary|Ottawa|Montr[eé]al|TSX\b|R\.S\.C\."
    r"|[\w.-]{2,40}\.gc\.ca\b)"
    r"|(?P<SGD>Singaporean|Singapore\b)"
    r"|(?P<HKD>Hong\s+Kong)"
    r"|(?P<JMD>Jamaican?\b)|(?P<TTD>Trinidad)|(?P<BBD>Barbad(?:os|ian)\b)|(?P<FJD>Fiji)"
    r"|(?P<GYD>Guyana)|(?P<NAD>Namibian?\b)|(?P<BZD>Belize\b)"
    rf"|(?P<USD>(?:{_STATES})\b|United\s+States|U\.\s?S\.|USA?\b|C\.F\.R\.|SEC\b|IRS\b"
    r"|Internal\s+Revenue|[A-Z]{2}\s+\d{5}(?:-\d{4})?\b)"
    r")(?!\s{0,3}(?:\$|dollars?\b|currency\b|GAAP\b))",
)
_FEWEST = 3
_CLEAR = 4  # one country needs this many times the signs of every other one
_SHORT = 3000  # characters. In a letter, one sign is enough when nothing speaks against it.


def _laws(text: str) -> set[str]:
    """Return the dollars of the countries whose laws the text names, not counting companies'."""
    return {
        found.lastgroup or "USD"
        for pattern in (_LAWS, _OUR_LAW)
        for found in pattern.finditer(text)
        if not _FOUNDED.search(text, max(0, found.start() - 60), found.start())
    }


def _at_home(text: str, counts: Counter[str]) -> str | None:
    """Return the dollar of the country that a document is plainly from."""
    if not counts:
        return None
    (code, most), *others = counts.most_common(2)
    if others and most < _CLEAR * others[0][1]:
        return None
    return code if most >= _FEWEST or (len(text) < _SHORT and not others) else None


def dollar_for(locale: str, text: str) -> tuple[str, str]:
    """Return the ISO code for a bare "$", and what it rests on.

    That is "country" when the locale names a country with a dollar, "law" when the governing law
    does, "places" when nearly all the places and public bodies named are in one such country, and
    "assumed" when nothing tells. The text only counts when the locale names no country, as in
    plain "en".
    """
    parts = locale.replace("_", "-").upper().split("-")[1:]
    country = next((part for part in parts if len(part) == 2), None)
    if country:
        code = _BY_COUNTRY.get(country)
        return (code, "country") if code else ("USD", "assumed")
    codes = _laws(text)
    signs = Counter(found.lastgroup or "" for found in _SIGNS.finditer(text))
    home = _at_home(text, signs)
    if len(codes) == 1:
        (law,) = codes
        rivals = max((count for code, count in signs.items() if code != law), default=0)
        if home == law or (rivals <= signs[law] and (law == "USD" or not _AMERICAN.search(text))):
            return law, "law"
        return "USD", "assumed"  # the law of one country and the places of another
    if not home or codes or (home != "USD" and _US_MONEY.search(text)):
        return "USD", "assumed"  # "$" beside "US$" may be short for it, or the money of the place
    return home, "places"
