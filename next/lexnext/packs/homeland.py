"""Decides whether a document is American or British, for names that both countries use.

"Freedom of Information Act", "FOIA" and "Copyright Act" are laws of both countries. The law that
governs the contract decides. Without such a clause, the words of the whole document are weighed.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from lexnext.scanning import Scanner

type Home = Literal["us", "gb"]
type _Country = Literal["us", "gb", "other"]

_STATES = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
    r"Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
    r"Montana|Nebraska|Nevada|New\s{1,3}Hampshire|New\s{1,3}Jersey|New\s{1,3}Mexico|New\s{1,3}York|North\s{1,3}Carolina|"
    r"North\s{1,3}Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s{1,3}Island|South\s{1,3}Carolina|South\s{1,3}Dakota|"
    r"Tennessee|Texas|Utah|Vermont|Virginia|Washington|West\s{1,3}Virginia|Wisconsin|Wyoming|"
    r"District\s{1,3}of\s{1,3}Columbia|Puerto\s{1,3}Rico"
)
_THIRD = (
    r"(?:Northern\s{1,3}Territory|New\s{1,3}South\s{1,3}Wales|Victoria|Queensland|(?:South|Western)\s{1,3}Australia|Australia|"
    r"Tasmania|New\s{1,3}Zealand|Canada|Ontario|Alberta|British\s{1,3}Columbia|Quebec|(?:the\s{1,3})?(?:Republic\s{1,3}of\s{1,3})?"
    r"(?:Ireland|India|South\s{1,3}Africa|Singapore|Kenya|Ghana|Liberia|Uganda|Zambia|Cyprus|Malta|Philippines)|Hong\s{1,3}Kong|Malaysia|"
    r"Nigeria|Pakistan|Jersey|Guernsey|Isle\s{1,3}of\s{1,3}Man|Bermuda|Gibraltar|Cayman\s{1,3}Islands|British\s{1,3}Virgin\s{1,3}Islands|"
    r"France|Germany|Netherlands|Switzerland|Luxembourg|Belgium|Spain|Italy|Sweden|Israel|Japan|China|Brazil|Mexico)"
)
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
    r"|(?P<gb>\b(?:England|Wales|Scotland|Northern\s{1,3}Ireland|United\s{1,3}Kingdom|UK|English|Scots|Scottish)\b"
    r"|\b(?:EWHC|EWCA|UKSC|UKHL|UKUT|CSOH|CSIH|HMRC|HM\s{1,3}Revenue)\b|\bAct,?\s{1,3}(?:18|19|20)[0-9]{2}\b"
    r"|\b(?:Regulations|Order|Rules)\s{1,3}(?:19|20)[0-9]{2}\b|\u00a3\s?[0-9]))"
)
_CLEAR = 3
"""One country needs this many times the signs of the other."""
_LONG = 5000
"""A single sign does not settle a document longer than this. It is often a scanning error."""


def _governing_law(text: str) -> set[_Country]:
    found: set[_Country] = set()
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


@lru_cache(maxsize=2)
def home(text: str) -> Home | None:
    """Return ``"us"``, ``"gb"``, or ``None`` when the document does not settle it."""
    governing = _governing_law(text)
    if governing == {"other"}:
        return None  # a third country
    governing.discard("other")
    if len(governing) == 1:
        return "us" if "us" in governing else "gb"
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
