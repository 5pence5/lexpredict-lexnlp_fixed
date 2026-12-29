# ruff: noqa: E501
"""Decides whether a document is American, British or of a third country.

"Freedom of Information Act", "FOIA" and "Copyright Act" are laws of both the United States and the
United Kingdom, and "Companies Act" and "Privacy Act" are laws of many more countries. The law that
governs the contract decides. Without such a clause, the country in the locale and the words of the
whole document are weighed.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Literal

from lexnext.scanning import Scanner

type Home = Literal["us", "gb"]
type Land = Literal["us", "gb", "other"]

_STATES = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
    r"Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
    r"Montana|Nebraska|Nevada|New\s{1,3}Hampshire|New\s{1,3}Jersey|New\s{1,3}Mexico|New\s{1,3}York|North\s{1,3}Carolina|"
    r"North\s{1,3}Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s{1,3}Island|South\s{1,3}Carolina|South\s{1,3}Dakota|"
    r"Tennessee|Texas|Utah|Vermont|Virginia|Washington|West\s{1,3}Virginia|Wisconsin|Wyoming|"
    r"District\s{1,3}of\s{1,3}Columbia|Puerto\s{1,3}Rico"
)
_PLACES = {
    "au": "Australia|New South Wales|Queensland|Tasmania|Northern Territory|South Australia|Western Australia",
    "ca": "Canada|Ontario|Alberta|British Columbia|Quebec|Qu\u00e9bec|Manitoba|Saskatchewan|Nova Scotia|New Brunswick",
    "nz": "New Zealand|Aotearoa",
    "ie": "Republic of Ireland|(?<!Northern )(?<!Britain and )Ireland",
    "cd": "Democratic Republic of (?:the )?Congo",
    "cg": "(?<!Democratic )Republic of (?:the )?Congo",
    "ss": "South Sudan",
    "sd": "(?<!South )Sudan",
    "gq": "Equatorial Guinea",
    "gw": "Guinea-Bissau",
    "pg": "Papua New Guinea",
    "gn": "(?<!Equatorial )(?<!New )Guinea(?!-)",
    "je": "(?<!New )Jersey",
    "mx": "(?<!New )Mexico",
}
"""How the places of a country are written, where one name is not enough."""
_COUNTRIES = (
    "India|South Africa|Singapore|Kenya|Ghana|Liberia|Uganda|Zambia|Cyprus|Malta|Philippines|Hong Kong|Malaysia|Nigeria|"
    "Pakistan|Guernsey|Isle of Man|Bermuda|Gibraltar|Cayman Islands|British Virgin Islands|France|Germany|Netherlands|"
    "Switzerland|Luxembourg|Belgium|Spain|Italy|Sweden|Israel|Japan|China|Brazil|Namibia|Botswana|Zimbabwe|Malawi|Tanzania|"
    "Rwanda|Burundi|Ethiopia|Eritrea|Somalia|Sierra Leone|Gambia|Mozambique|Angola|Lesotho|Eswatini|Swaziland|Madagascar|"
    "Mauritius|Seychelles|Cameroon|Senegal|Mauritania|Burkina Faso|Benin|Togo|Gabon|Egypt|Morocco|Tunisia|Algeria|Libya|"
    "Bangladesh|Sri Lanka|Nepal|Bhutan|Maldives|Myanmar|Afghanistan|Iraq|Iran|Kuwait|Qatar|Bahrain|Oman|Yemen|Lebanon|"
    "Saudi Arabia|United Arab Emirates|Kazakhstan|Uzbekistan|Tajikistan|Kyrgyzstan|Turkmenistan|Azerbaijan|Armenia|Mongolia|"
    "Vietnam|Viet Nam|Laos|Cambodia|Thailand|Indonesia|Timor-Leste|Brunei|South Korea|Korea|Taiwan|Fiji|Samoa|Tonga|Vanuatu|"
    "Solomon Islands|Kiribati|Tuvalu|Nauru|Jamaica|Barbados|Trinidad and Tobago|Bahamas|Belize|Guyana|Suriname|Grenada|"
    "Saint Lucia|St\\.? Lucia|Antigua and Barbuda|Haiti|Dominican Republic|Cuba|Honduras|Guatemala|Nicaragua|El Salvador|"
    "Costa Rica|Panama|Colombia|Venezuela|Ecuador|Peru|Bolivia|Paraguay|Uruguay|Argentina|Chile|Portugal|Austria|Denmark|"
    "Norway|Finland|Iceland|Poland|Czech Republic|Slovakia|Slovenia|Hungary|Romania|Bulgaria|Croatia|Serbia|Montenegro|"
    "Bosnia and Herzegovina|Albania|Kosovo|North Macedonia|Moldova|Ukraine|Belarus|Russia|Russian Federation|Estonia|Latvia|"
    "Lithuania|Greece|Turkey|T\u00fcrkiye"
)
"""Names that are also a person's or a state's, such as Jordan, Chad and Georgia, are left out."""


def _spaced(names: str) -> str:
    """Let any blank stand between two words. A look back takes one blank only."""
    parts = re.split(r"(\(\?<![^()]*\))", names)
    return "".join(
        part.replace(" ", r"\s") if part.startswith("(?<!") else part.replace(" ", r"\s{1,3}")
        for part in parts
    )


_NAMED = "|".join(f"(?P<{code}>{_spaced(names)})" for code, names in _PLACES.items())
_THIRD = (
    r"(?:the\s{1,3})?(?:(?:(?:Federal|Democratic|Islamic|Co-?operative|Socialist|People['\u2019]?s|United|Oriental|Arab)\s{1,3}){0,4}"
    r"(?:Republic|Kingdom|Government|Province|Federation|Union)\s{1,3}of\s{1,3}(?:the\s{1,3})?"
    r"(?!Great\s|America\b|England|Scotland|Northern\s{1,3}Ireland)[A-Z][a-z]{2,20}"
    rf"|Victoria|{_spaced('|'.join(_PLACES.values()))}|{_spaced(_COUNTRIES)})"
)
_SIGNS_OF_THIRD = Scanner(
    rf"(?=[ABCDEFGHIJKLMNOPQRSTUVYZ])\b(?:{_NAMED}|(?P<own>{_spaced(_COUNTRIES)}))\b"
)
_ACT_ABROAD = re.compile(
    r"\bAct\s{1,3}(?:\(?No\.?\s?)?[0-9]{1,3}\s{1,3}of\s{1,3}(?:19|20)[0-9]{2}\b"
)
"""South African and Namibian laws carry a number: "Act 85 of 1993"."""
_CLAUSE = Scanner(
    r"(?=[cgisCGIS\u0130\u0131\u017f])(?i:govern(?:ed|s|ing)|constru(?:ed|ction)|interpreted|subject\sto)\b"
)
_CLAUSE_LENGTH = 250
_BEFORE = 40
_LAW_OF = re.compile(
    r"\b(?i:laws?)\s{1,3}(?i:(?:and\s{1,3}\w{1,12}|in\s{1,3}force|applicable)\s{1,3}(?:in\s{1,3})?)?(?i:of|in)\s{1,3}(?i:the\s{1,3})?"
    r"(?i:(?:state|commonwealth)\s{1,3}of\s{1,3})?(?:"
    rf"(?P<us>(?i:{_STATES}|United\s{{1,3}}States))"
    rf"|(?P<other>(?i:{_THIRD}))"
    r"|(?P<gb>(?i:England|Wales|Scotland|Northern\s{1,3}Ireland|United\s{1,3}Kingdom|Great\s{1,3}Britain)|UK))\b"
    rf"|\b(?:(?P<us2>{_STATES}|U\.?S\.?|(?i:federal))|(?P<gb2>English|Scots|Scottish|Northern\s{{1,3}}Irish|UK))"
    r"\s{1,3}(?:[a-z]{2,12}\s{1,3})?(?i:laws?)\b"
    rf"|\b(?i:state\s{{1,3}}of)\s{{1,3}}(?P<us3>(?i:{_STATES}))\b"
)
_SIGNS = re.compile(
    r"(?=[ACDEFHIMNOPRSTUW\u00a3])(?:(?P<us>\bU\.\s?S\.|\bUSA?\b|\bUnited\s{1,3}States\b|\bC\.?F\.?R\b|\bF\.\s?(?:[23]d|4th|Supp)|\bS\.\s?Ct\."
    r"|\b(?:Delaware|New\s{1,3}York|California|Texas|Illinois|Massachusetts|Pennsylvania|Florida|Nevada)\b"
    r"|\bSEC\b|\bSecurities\s{1,3}and\s{1,3}Exchange\s{1,3}Commission\b|\bForm\s{1,3}(?:10-?[KQ]|8-?K|S-[1-8]|20-F)\b"
    r"|\bInternal\s{1,3}Revenue\b|\bIRS\b|\bAct\s{1,3}of\s{1,3}(?:18|19|20)[0-9]{2}\b|\bUniform\s{1,3}Commercial\s{1,3}Code\b)"
    r"|(?P<gb>\b(?:England|(?<!South\s)Wales|Scotland|Northern\s{1,3}Ireland|United\s{1,3}Kingdom|UK|English|Scots|Scottish)\b"
    r"|\b(?:EWHC|EWCA|UKSC|UKHL|UKUT|CSOH|CSIH|HMRC|HM\s{1,3}Revenue)\b|\bAct,?\s{1,3}(?:18|19|20)[0-9]{2}\b"
    r"|\b(?:Regulations|Order|Rules)\s{1,3}(?:19|20)[0-9]{2}\b|\u00a3\s?[0-9]))"
)
_WEAK = re.compile(
    r"\s{0,3}(?:\$|(?i:dollars?|currency|\bGAAP))|(?=.{0,30}\blanguage\b)", re.DOTALL
)
"""After "US" and "English": money and language, which are used the world over."""
_DATED = re.compile(r"(?:Act|Regulations|Order|Rules)\b")
"""An act with its year is a sign of every country with English law."""
_HAD_POUNDS = frozenset({"au", "nz"})
_CLEAR = 3
"""One country needs this many times the signs of the other."""
_LONG = 5000
"""A single sign does not settle a document longer than this. It is often a scanning error."""


def _governing_law(text: str) -> set[Land]:
    found: set[Land] = set()
    done = 0
    for anchor in _CLAUSE.finditer(text):
        # Clauses that overlap are read once, so that repeated words cost no more.
        start, end = max(done, anchor.start() - _BEFORE), anchor.end() + _CLAUSE_LENGTH
        for match in _LAW_OF.finditer(text, start, min(end, len(text))):
            if match["other"]:
                found.add("other")
            else:
                found.add("gb" if match["gb"] or match["gb2"] else "us")
        done = max(done, end - 40)
    return found


def _third(text: str) -> bool:
    """Say whether the words of a document are mostly about one third country."""
    counts: Counter[str] = Counter()
    for match in _SIGNS_OF_THIRD.finditer(text):
        counts[match.lastgroup if match.lastgroup != "own" else " ".join(match[0].split())] += 1  # type: ignore[index]
    if not counts:
        return False
    country, most = max(counts.items(), key=lambda c: (c[1], c[0]))
    if most * 2 < counts.total():
        return False
    others = dated = 0
    for match in _SIGNS.finditer(text):
        if _DATED.match(match[0]):
            dated += 1
        elif (match[0][0] != "\u00a3" or country not in _HAD_POUNDS) and not _WEAK.match(
            text, match.end()
        ):
            others += 1
    if most < _CLEAR and len(text) > _LONG and (others or dated < 2):
        return False
    return most > others * 2


@lru_cache(maxsize=4)
def land(text: str, locale: str = "") -> Land | None:
    """Return the country of a document, ``"other"`` for a third one, or ``None``.

    Args:
        text: The whole document.
        locale: The locale of the run. Its country counts for more than the words, and for less
            than the clause on the governing law.
    """
    governing = _governing_law(text)
    parts = locale.replace("_", "-").split("-")[1:]
    region = next((p.lower() for p in parts if len(p) == 2), "")
    abroad = region not in {"", "us", "gb", "uk"}
    if governing == {"other"} or (abroad and (not governing or "other" in governing)):
        return "other"
    governing.discard("other")
    if len(governing) == 1:
        return "us" if "us" in governing else "gb"
    if not governing and (_ACT_ABROAD.search(text) or _third(text)):
        return "other"
    weighed = _weigh(text)
    if weighed is None and region:
        return "us" if region == "us" else "gb"
    return weighed


def home(text: str, locale: str = "") -> Home | None:
    """Return ``"us"``, ``"gb"``, or ``None`` when the document is of neither or does not say."""
    found = land(text, locale)
    return None if found == "other" else found


def _weigh(text: str) -> Home | None:
    american = british = 0
    for match in _SIGNS.finditer(text):
        if match["us"]:
            american += 1
        else:
            british += 1
    if len(text) > _LONG and american + british == 1:
        return None
    if american > british * _CLEAR:
        return "us"
    return "gb" if british > american * _CLEAR else None
