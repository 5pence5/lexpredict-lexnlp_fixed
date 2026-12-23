"""Matching the places in a Business Day definition to built-in calendars."""

from __future__ import annotations

import re
from typing import Final

_US_STATES: Final = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|"
    r"Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|"
    r"Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New\s+Hampshire|New\s+Jersey|"
    r"New\s+Mexico|North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s+Island|"
    r"South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|Vermont|West\s+Virginia|Virginia|"
    r"Washington(?:,?\s+D\.?C\.?)?|Wisconsin|Wyoming"
)
_US_CITIES: Final = (
    r"San\s+Francisco|Los\s+Angeles|San\s+Diego|San\s+Jose|Chicago|Boston|Houston|Dallas|Austin|"
    r"Atlanta|Philadelphia|Pittsburgh|Miami|Orlando|Tampa|Seattle|Denver|Phoenix|Las\s+Vegas|"
    r"Minneapolis|Detroit|Cleveland|Cincinnati|Columbus|Charlotte|Nashville|Memphis|St\.?\s+Louis|"
    r"Kansas\s+City|Salt\s+Lake\s+City|New\s+Orleans|Baltimore|Milwaukee|Indianapolis|Portland"
)
# American and Canadian towns named after a city elsewhere: "Paris, Texas".
_NAMESAKES: Final = r"London|Paris|Athens|Dublin|Rome|Berlin|Vienna|Moscow|Melbourne|Geneva"
_ELSEWHERE: Final = (
    r"New\s+South\s+Wales|Republic\s+of\s+Ireland|Tokyo|Japan|Paris|France|Rome|Italy|Milan|"
    r"Hong\s+Kong|Singapore|China|Beijing|Shanghai|Taiwan|Taipei|Korea|Seoul|India|Mumbai|Sydney|"
    r"Melbourne|Australia|New\s+Zealand|Auckland|Switzerland|Zurich|Geneva|Basel|Sweden|Stockholm|"
    r"Denmark|Copenhagen|Norway|Oslo|Finland|Helsinki|Netherlands|Amsterdam|Belgium|Brussels|"
    r"Luxembourg|Spain|Madrid|Portugal|Lisbon|Ireland|Dublin|Austria|Vienna|Israel|Tel\s+Aviv|Dubai|"
    r"Mexico|Brazil|S[ãa]o\s+Paulo|Argentina|Colombia|Bogot[áa]|Chile|Montr[ée]al|Qu[ée]bec|"
    r"Vancouver|British\s+Columbia|Calgary|Alberta|Canada|Moscow|Russia|Cyprus|Nicosia|Bermuda|"
    r"Cayman\s+Islands|South\s+Africa|Johannesburg|Poland|Warsaw|Greece|Athens|Turkey|Istanbul|"
    r"Malaysia|Kuala\s+Lumpur|Thailand|Bangkok|Philippines|Manila|Indonesia|Jersey|Guernsey|"
    r"Isle\s+of\s+Man|Hamburg|Riyadh|Saudi\s+Arabia|Prague|Puerto\s+Rico|(?:the\s+)?PRC"
)

_ONTARIO: Final = rf"(?:(?:{_NAMESAKES}),\s+Ontario|Toronto(?:,\s+Ontario)?|Ontario)(?:,\s+Canada)?"


def _place(names: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{names})(?!\w)", re.IGNORECASE)


# In order: the first pattern to match a stretch of text claims it, so that "New South Wales"
# is not read as Wales. ``None`` stands for a place without a built-in calendar.
_PLACES: Final[tuple[tuple[str | None, re.Pattern[str]], ...]] = (
    ("US-NYSE", _place(r"New\s+York\s+Stock\s+Exchange|NYSE|Nasdaq")),
    (
        "EU-TARGET",
        re.compile(
            r"\bTARGET\s?2?\b|\bT2\b|\b(?i:Trans-?\s?European\s+Automated\s+Real-?\s?time\s+Gross\s+"
            r"Settlement(?:\s+Express\s+Transfer)?)"
        ),
    ),
    ("GB-ENG", _place(r"Banking\s+and\s+Financial\s+Dealings\s+Act(?:\s+1971)?")),
    ("US-FED", _place(rf"(?:{_NAMESAKES}),\s+(?:{_US_STATES})")),
    ("CA-ON", _place(_ONTARIO)),
    ("GB-NIR", _place(r"Northern\s+Ireland|Belfast")),
    ("US-NY", _place(r"New\s+York(?:,\s+New\s+York|\s+City)?(?:,\s+(?:USA|United\s+States))?")),
    ("US-FED", _place(rf"Federal\s+Reserve|{_US_STATES}|{_US_CITIES}")),
    (None, _place(_ELSEWHERE)),
    ("US-FEDERAL", _place(r"federal\s+(?:(?:legal|public|bank)\s+)?holidays?")),
    ("US-FED", re.compile(r"\b(?i:United\s+States)\b|\bU\.S\.(?:A\.)?|\bUSA?\b")),
    ("GB-ENG", _place(r"London|England(?:\s+and\s+Wales)?|Wales|City\s+of\s+London")),
    ("GB-SCT", _place(r"Scotland|Edinburgh|Glasgow|Scottish")),
    ("DE", _place(r"Germany|Frankfurt(?:\s+am\s+Main)?|Berlin|Munich")),
    ("GB-UK", re.compile(r"\b(?i:United\s+Kingdom)\b|\bU\.K\.|\bUK\b")),
)  # fmt: skip
_CLAIMED: Final = "\x00"
_OTHER_PLACE: Final = re.compile(
    r"\bin\s+(?:the\s+)?(?:(?:city|state|province|country|kingdom)\s+of\s+)?"
    r"(?P<name>[A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+){0,2})"
)
_NOT_A_PLACE: Final = re.compile(
    r"Section|Clause|Article|Schedule|Exhibit|Annex|January|February|March|April|May|June|July|August|"
    r"September|October|November|December|Law|Agreement|Contract|Territory|Company|City|State"
)


_STATE: Final = _place(rf"{_US_STATES}|{_US_CITIES}")


def names_state(words: str) -> bool:
    """Return whether a definition names a state or city whose own holidays are not built in."""
    return _STATE.search(words) is not None


def match_places(words: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the calendar codes a definition calls for, and places without a calendar."""
    codes: list[str] = []
    unknown: list[tuple[int, str]] = []
    rest = words
    for code, pattern in _PLACES:
        for match in list(pattern.finditer(rest)):
            if code is None:
                unknown.append((match.start(), " ".join(match[0].split())))
            elif code not in codes:
                codes.append(code)
        rest = pattern.sub(lambda match: _CLAIMED * len(match[0]), rest)
    if "GB-UK" in codes:
        codes.remove("GB-UK")
        if not any(code.startswith("GB-") for code in codes):
            codes.append("GB-ENG")  # banks in the UK as a whole follow the London market
    if "US-FED" in codes and "US-NY" in codes and not _us_beyond_new_york(words):
        codes.remove("US-FED")  # "New York, USA" is one place
    if not codes and re.search(r"\bfederal\b", words, re.IGNORECASE):
        codes.append("US-FEDERAL")
    unknown += [
        (match.start(), match["name"])
        for match in _OTHER_PLACE.finditer(rest)
        if not _NOT_A_PLACE.match(match["name"])
    ]
    return tuple(codes), tuple(dict.fromkeys(name for _, name in sorted(unknown)))


def _us_beyond_new_york(words: str) -> bool:
    return (
        re.search(rf"\b(?:{_US_STATES}|{_US_CITIES}|Federal\s+Reserve)\b", words, re.IGNORECASE)
        is not None
    )
