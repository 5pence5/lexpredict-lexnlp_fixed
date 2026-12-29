# ruff: noqa: E501, PLR0915, SIM102
"""Finds acts, decrees, regulations and constitutions of any country in an English text.

The pack has no list of these laws. It reads a title, a year, a number or a volume of
statutes, and says which country the law seems to be of. It never gives an id.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Final

from lexnext.scanning import Scanner

from ..countries import REGION_TAGS, country_after, country_before, country_of
from ..uk.pinpoints import Item, Pairs, Provision, chain_before, find_provisions
from .titles import CLASS, GENERIC, title_after, title_start, title_words

__all__ = ["Law", "find_laws"]

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
)
_DATE = rf"(?:[0-9]{{1,2}}(?:st|nd|rd|th)?\s{{1,2}}(?:of\s{{1,2}})?{_MONTH},?\s{{1,2}}[12][0-9]{{3}}|{_MONTH}\s{{1,2}}[0-9]{{1,2}},?\s{{1,2}}[12][0-9]{{3}})"
_YEAR = r"(?:1[6-9][0-9]{2}|20[0-9]{2})(?![0-9/]|[.-][0-9])"
_NO = r"(?:[Nn][Oo][.\u00b0]?|[Nn]r\.?|[Nn]\u00b0|\u2116)"

# -- a volume of statutes ------------------------------------------------------------------------

_VOLUMES: Final = {
    "S.O.": "ca-on", "R.S.O.": "ca-on", "S.C.": "ca", "R.S.C.": "ca", "S.B.C.": "ca-bc", "R.S.B.C.": "ca-bc",
    "S.A.": "ca-ab", "R.S.A.": "ca-ab", "S.S.": "ca-sk", "R.S.S.": "ca-sk", "S.M.": "ca-mb", "R.S.M.": "ca-mb",
    "S.N.S.": "ca-ns", "R.S.N.S.": "ca-ns", "S.N.B.": "ca-nb", "R.S.N.B.": "ca-nb", "S.N.L.": "ca-nl", "R.S.N.L.": "ca-nl",
    "S.P.E.I.": "ca-pe", "R.S.P.E.I.": "ca-pe", "R.S.Q.": "ca-qc", "S.Q.": "ca-qc", "C.Q.L.R.": "ca-qc",
    "R.S.Y.": "ca-yt", "S.Y.": "ca-yt", "R.S.N.W.T.": "ca-nt", "S.N.W.T.": "ca-nt",
}  # fmt: skip
_VOLUME_NAMES = "|".join(
    r"\s?".join(rf"{'[O0]' if c == 'O' else c}\." for c in name.split(".") if c)
    + "|"
    + name.replace(".", "")
    for name in sorted(_VOLUMES, key=len, reverse=True)
)
_CHAPTER = (
    r"(?:[Cc]h?(?:ap)?\.?|[Cc]hapter)\s{0,2}(?P<chapter>[0-9]{1,4}[A-Z]?|[A-Z]{1,2}-[0-9]{1,3}(?:\.[0-9]{1,3}){0,3}|[A-Z]\.[0-9]{1,3})(?![0-9])"
    r"(?:\s{0,2}\([0-9](?:st|nd|rd|th)\s{1,2}Supp\.\))?"
)
_VOLUME = (
    rf"(?P<volume>{_VOLUME_NAMES}),?\s{{0,2}}(?P<volume_year>(?:18|19|20)[0-9]{{2}}(?:[-\u2013/][0-9]{{2,4}})?)[,.]?\s{{0,2}}"
    + _CHAPTER
)
_VOLUME_ALONE = Scanner(rf"(?=[RSC])(?<![\w.]){_VOLUME}")
_REVISED = Scanner(
    r"\b(?:Chapter|chapter|Chap\.|Ch\.|c\.)\s{1,2}(?P<chapter>[A-Z]?-?[0-9]{1,4}(?:\.[0-9]{1,3})?[A-Z]?),?\s{1,2}(?:of|in)\s{1,2}(?:the\s{1,2})?"
    r"(?P<title>(?:Revised\s{1,2}Statutes|Consolidated\s{1,2}Statutes|Statutes|Laws|Revised\s{1,2}Laws|Revised\s{1,2}Edition\s{1,2}of\s{1,2}the\s{1,2}Laws)\s{1,2}of\s{1,2}(?:the\s{1,2})?"
    r"(?P<land>[A-Z][a-z]+(?:\s{1,2}(?:and\s{1,2})?[A-Z][a-z]+){0,2}))(?:,?\s{1,2}(?P<year>(?:18|19|20)[0-9]{2}))?"
)

# -- what follows a title --------------------------------------------------------------------------

_YEAR_NEXT = re.compile(
    rf"(?:,?\s{{1,3}}(?:of\s{{1,2}})?(?P<year>{_YEAR})(?:\s{{0,2}}(?:-|\u2013|to|and)\s{{0,2}}(?P<last>{_YEAR}))?"
    rf"|,?\s{{0,3}}\(\s?(?P<year2>{_YEAR})(?:\s{{1,2}}(?P<revision>(?i:revision|revised|rev\.?|amendment|edition)))?\s?\))"
)
_NUMBER_NEXT = re.compile(
    rf"\s{{0,3}},?\s{{0,2}}(?P<open>\(?)\s?(?:(?:the\s{{1,2}})?(?:(?i:consolidated|consolidation)\s{{1,2}})?(?:Act|act|Law|Republic\s{{1,2}}Act)\s{{1,2}})?(?:{_NO}\s{{0,2}})?"
    rf"(?P<number>[0-9]{{1,4}})\s{{1,2}}of\s{{1,2}}(?P<year>{_YEAR}|{_DATE})(?P<close>\s?\))?"
)
_ACT_NUMBER = re.compile(
    rf"\s{{0,3}},?\s{{0,2}}\(\s?(?:(?:Republic\s{{1,2}}|Commonwealth\s{{1,2}})?Act|ACT|Law|LAW|Ordinance|Decree)\s{{1,2}}(?:{_NO}\s{{0,2}})?(?P<number>[0-9]{{1,5}}(?:/[0-9]{{4}})?)\s?\)"
)
_SLASHED = re.compile(
    rf"\s{{1,3}}(?:{_NO}\s{{0,2}})?(?P<number>[0-9]{{1,5}}/(?:19|20)[0-9]{{2}}(?:/[A-Z\u0110]{{1,3}}[A-Z0-9-]{{0,8}})?)(?![0-9/])"
    rf"(?:\s{{1,2}}(?P<coll>Coll\b\.?|Sb\.|Zb\.|Z\.\s?z\.))?(?:\s{{1,2}}(?:of|dated)\s{{1,2}}(?P<date>{_DATE}))?"
)
_IN_BRACKETS = re.compile(r"\s{0,3}\(\s?(?P<number>[0-9]{1,4}/(?:18|19|20)[0-9]{2})\s?\)")
"""``the Finnish Copyright Act (404/1961)``"""
_CAP_NEXT = re.compile(
    r"\s{0,3},?\s{0,2}(?:\(\s?)?(?:Cap\.?|CAP\.?|Chapter|Chap\.)\s{0,2}(?P<chapter>[0-9]{1,4}[A-Z]?)(?![0-9]|,[0-9])"
    r"(?:\s{1,2}(?:of\s{1,2}the\s{1,2}(?:Revised\s{1,2}|Substantive\s{1,2})?(?:Laws|Statutes|Revised\s{1,2}Edition)(?:\s{1,2}of\s{1,2}(?:the\s{1,2})?(?P<land>[A-Z][a-z]+(?:\s{1,2}[A-Z][a-z]+){0,2}))?))?"
    r"(?:,?\s{1,2}(?:R\.?\s?E\.?|Rev(?:ised|\.)?\s{1,2}Ed(?:ition|\.)?)\s{1,2}(?P<year>(?:19|20)[0-9]{2}))?(?:\s?\))?"
)
_VOLUME_NEXT = re.compile(rf"\s{{0,3}},?\s{{0,2}}(?:\(\s?)?{_VOLUME}(?:\s?\))?")
_VOLUME_ONLY = re.compile(
    rf"\s{{0,3}},?\s{{0,2}}(?P<volume>{_VOLUME_NAMES}),?\s{{0,2}}(?P<year>(?:18|19|20)[0-9]{{2}})(?![0-9])"
)
_REGION_NEXT = re.compile(
    rf"\s{{0,3}}\(\s?(?P<tag>{'|'.join(map(re.escape, sorted(REGION_TAGS, key=len, reverse=True)))})\s?\)"
)
_DATE_NEXT = re.compile(
    rf"\s{{0,3}}(?:\(\s?(?P<date>{_DATE})\s?\)|(?:of|dated)\s{{1,2}}(?P<date2>{_DATE})(?:,?\s{{1,2}}{_NO}\s{{0,2}}(?P<number>[0-9]{{1,4}}))?)"
)
_ORIGINAL = re.compile(
    r"[\"\u201d]?\s{0,3}\(\s?[\"\u201c\u2018']?(?:(?P<mark>(?i:in\s{1,2})?(?:Sw(?:edish|e)?|Da(?:nish)?|Dan|No(?:rw(?:egian)?)?|Nw|Fi(?:nnish|n)?|Ger(?:man)?|Dutch|Du|Fr(?:ench)?|It(?:alian)?|Sp(?:anish)?|Pol(?:ish)?|Cz(?:ech)?)[.:]{1,2}\s{0,2})"
    r"(?P<marked>(?:[^()\n]|\([^()\n]{1,30}\)){3,160})"
    r"|(?P<name>(?:[A-Z\u00c0-\u00de]?[a-z\u00df-\u00ff]*(?:wet|lov|lagen|loven|lagarna|laki|gesetz|gesetzbuch|ordnung|verordnung|besluit|wetboek)(?![a-z])|(?:Wet|Besluit|Lov|Lag|Gesetz|B\u00fcrgerliches|Burgerlijk|Loi|Code|Decreto|Ley|Legge|Ustawa|Laki)\s)[^()\n\"\u201d]{0,120}))[\"\u201d\u2019']?\s?\)"
)
_SFS = re.compile(r"\((?P<number>(?:18|19|20)[0-9]{2}:[0-9]{1,4})\)")
_ACT_NO_DATED = re.compile(
    rf"(?i:act|law|decree|order)\s{{1,2}}{_NO}\s{{0,2}}(?P<number>[0-9]{{1,5}})\s{{1,2}}of\s{{1,2}}(?P<date>{_DATE})"
)
_PUBLIC_ACT = re.compile(r"\s(?:P\.\s?A\.|PA)\s[0-9]")
_GAP_TITLE = re.compile(r"\s{0,2}\((?:as\s{1,2}(?:amended|revised)[^()\n]{0,40})\)")

# -- where a law may be named ------------------------------------------------------------------------

_CLASS = Scanner(rf"(?=[ACDELOPRS])(?<![\w-])(?P<class>{CLASS})(?![\w-]|['\u2019]s\s|\.[a-z])")
_OF_MORE = re.compile(
    r"\s{1,3}(?:of|or|and)\s{1,3}(?:God|God\u2019s|[Oo]mission|[Oo]missions|[Tt]error|[Ww]ar|[Vv]iolence|[Dd]efault|[Bb]ankruptcy|[Ii]nsolvency|[Gg]overnment|[Pp]arliament|[Cc]ongress|[Nn]ature|[Cc]onduct|[Pp]ractice|[Ee]thics|Civil\s|Criminal\s)"
)
_CUE_BEFORE = re.compile(
    r"(?i:\b(?:under|pursuant\s{1,3}to|accordance\s{1,3}with|subject\s{1,3}to|terms\s{1,3}of|provisions?\s{1,3}of|by|meaning\s{1,3}of|purposes\s{1,3}of|within|follows?|comply\s{1,3}with|complies\s{1,3}with|requirements\s{1,3}of|by\s{1,3}virtue\s{1,3}of|governed\s{1,3}by)\s{1,3}(?:the\s{1,3})?(?:provisions?\s{1,3}of\s{1,3}(?:the\s{1,3})?)?)$"
)
_THE = re.compile(r"\b[Tt](?:he|HE)\s{1,3}(?:said\s{1,3})?$")
_COURT_CODES = re.compile(
    r"(?i:(?:civil|penal|criminal|commercial|labou?r|tax|customs|mining|electoral|family|investment|administrative)(?:\s{1,3}(?:procedure|offences))?)\Z"
)
_PRIVATE = frozenset(
    [
        "club",
        "house",
        "school",
        "association",
        "staff",
        "members",
        "member",
        "competition",
        "grant",
        "scheme",
        "fund",
        "allotment",
        "stepdown",
        "site",
        "league",
        "company",
        "society",
        "library",
        "ground",
        "game",
        "contest",
        "arbitration",
        "icc",
        "lcia",
        "siac",
        "hkiac",
        "uncitral",
        "tournament",
        "conference",
        "park",
        "playbook",
        "building",
        "committee",
        "board",
        "procedure",
        "internal",
        "examination",
        "award",
        "iee",
        "wiring",
        "bank",
        "harmful",
        "fairness",
        "branding",
        "supplier",
        "dress",
        "ethical",
        "conduct",
        "marketing",
        "advertising",
        "exchange",
        "listing",
        "incoterms",
        "ucp",
        "fifa",
        "tenancy",
        "residents",
    ]
)
"""Words of rules and codes that a private body makes."""
_NOT_ACT = frozenset(["ballet", "play", "supporting", "music", "dance", "circus"])
_MIXED = re.compile(r"[a-z]")

_DECREES = Scanner(
    r"(?=[A-Z])(?<![\w-])(?P<title>(?:(?:Presidential|Royal|Supreme|Legislative|Executive|Ministerial|Federal|Government|Amiri|Emiri|Sultani|Cabinet|Organic|Law|Republic|Commonwealth|Batas|Council\s{1,2}of\s{1,2}Ministers|National|Constitutional|[A-Z][a-z]+)[ \u00a0\n]{1,2})?"
    r"(?:(?:Decree|Law|Act|Ordinance|Regulation|Resolution|Proclamation|Circular|Order|Code)(?:[ -]Law)?))"
    rf"(?:\s{{1,2}}{_NO}\s{{0,2}}(?P<number>[0-9]{{2}}-[0-9]{{2,4}}(?=,?\s{{1,2}}(?:of|dated)\s)|\(?[0-9]{{1,5}}(?:/[0-9]{{2,4}}(?:/[A-Z\u0110]{{1,3}}[A-Z0-9-]{{0,8}})?|/[A-Z]{{2,4}}[A-Z0-9-]{{0,8}})?\)?|[A-Z]{{1,2}}/[0-9]{{1,4}}|[A-Z]-[0-9]{{1,4}})(?![0-9])"
    r"|\s{1,2}(?P<bare>[0-9]{1,5}/(?:19|20)[0-9]{2})(?![0-9/]))"
    rf"(?:\s{{1,2}}(?P<coll>Coll\b\.?|Sb\.|Zb\.))?"
    rf"(?:,?\s{{1,2}}(?:(?:of|dated|for)\s{{1,2}}(?:the\s{{1,2}}year\s{{1,2}})?)(?P<date>{_DATE}|{_YEAR}|[0-9]{{1,2}}/[0-9]{{1,2}}/[0-9]{{4}}(?:\s?H)?\b))?"
)
_LOWER_TITLE = re.compile(
    r"\b[A-Z][a-z]+\s{1,2}(?P<title>[a-z][a-z-]*(?:\s{1,2}(?:\([a-z ]{2,40}\)|[a-z][a-z-]*)){0,8}\s{1,2}act)\s{1,2}\($"
)
"""``the Danish capital markets act (``"""
_STRONG_LEAD = re.compile(
    r"(?:Presidential|Royal|Supreme|Legislative|Amiri|Emiri|Sultani|Republic\s+Act|Commonwealth\s+Act|Batas)"
)
_REPUBLIC_ACT = Scanner(
    rf"(?=R)\bR\.\s?A\.?\s{{1,2}}(?:{_NO}\s{{0,2}})?(?P<number>[0-9]{{4,5}})(?![0-9])"
)
_ONTARIO = Scanner(
    r"(?=[ABOMNS])\b(?:(?:Ontario|Alberta|Manitoba|Saskatchewan|Nova\s{1,2}Scotia|New\s{1,2}Brunswick)\s{1,2}Regulations?|O\.?\s?Reg\.?|B\.?C\.?\s?Reg\.?|Alta\.?\s?Reg\.?|N\.?S\.?\s?Reg\.?)\s{1,2}(?:No\.\s?)?(?P<number>[0-9]{1,4}/[0-9]{2,4})(?![0-9])"
)
_REGULATION_LANDS = {"o": "ca-on", "a": "ca-ab", "m": "ca-mb", "s": "ca-sk", "ns": "ca-ns", "no": "ca-ns", "nb": "ca-nb", "ne": "ca-nb", "b": "ca-bc"}  # fmt: skip
_CONSTITUTION = Scanner(
    r"(?=[C12])(?<![\w-])(?:(?P<year>(?:17|18|19|20)[0-9]{2})\s{1,2})?(?P<title>Constitution|CONSTITUTION)\b(?!\s{1,3}(?:of\s{1,3}(?:the\s{1,3})?(?:Company|Association|Society|Club|Council|Board|Committee|Trust|Union|Fund|Tribunal|Institute|Group)|and\s{1,3}By-?laws)\b)"
)
_CONSTITUTION_REST = re.compile(
    r"(?:\s{1,3}of\s{1,3}(?:the\s{1,3})?(?P<land>(?:(?:Federal|Islamic|Democratic|Socialist|Co-operative|United|People['\u2019]s|State|Commonwealth|Republic|Kingdom)\s{1,3}(?:of\s{1,3}(?:the\s{1,3})?)?){0,5}(?:[A-Z][a-z]+(?:\s{1,3}(?:and\s{1,3})?[A-Z][a-z]+){0,2})))?"
    rf"(?:,?\s{{1,3}}(?:of\s{{1,3}})?(?P<year>{_YEAR}))?(?:\s{{1,3}}\(as\s{{1,3}}amended\))?"
)
_PAR = Scanner(
    r"(?=[Pp\u00a7])(?<![A-Za-z])(?P<unit>[Pp]ar\.|[Pp]aragr\.|\u00a7)\s{0,2}(?P<number>[0-9]{1,4}[a-z]?)(?:\s{0,2}\((?P<part>[0-9]{1,2})\))?\s{1,3}(?:of\s{1,3}(?:the\s{1,3})?)?$"
)
_TO_LAW = re.compile(
    r"(?:\s{0,3}\([^()\n]{1,30}\)){0,3},?\s{1,3}(?i:of|to|in|under|from),?\s{1,3}(?i:the\s{1,3}|that\s{1,3})?(?:(?i:said|same|amended|current)\s{1,3})?(?:[\"\u201c])?$"
)
_LAW_GAP = 60

# -- short names -------------------------------------------------------------------------------------

_SHORT_AFTER = re.compile(
    r"""\s{0,3},?\s{0,2}\((?:as\s{1,2}amended[,;]?\s{1,2})?(?:(?i:hereinafter|hereafter|herein|the|referred\s{1,2}to\s{1,2}as|called|or|,)\s{1,2}){0,5}(?P<open>["\u201c\u2018']?)(?:[Tt]he\s{1,2})?(?P<name>[A-Z][\w&' -]{1,48})["\u201d\u2019']?\s?\)"""
)
_SHORT_BEFORE = re.compile(
    r"""(?:["\u201c\u2018](?:[Tt]he\s{1,2})?(?P<quoted>[A-Z][^"\u201d\u2019\n]{1,48})["\u201d\u2019]|(?:^|\n)\s{0,3}(?P<plain>(?:[A-Z][A-Za-z&]*\s){0,3}(?:Act|Law|Ordinance|Code|Regulations?|Rules)))\s{0,2},?\s{0,2}(?:shall\s{1,2})?(?i:means?|refers\s{1,2}to|is|:|=)\s{0,2}:?\s{0,2}(?:the\s{1,2}|The\s{1,2})?(?:[A-Z][a-z]+\s{1,2}){0,2}$"""
)
_NAME_FITS = re.compile(
    r"(?:[A-Z][A-Za-z&]*[A-Z]{1,8}|.*\b(?:Acts?|Law|Code|Ordinance|Regulations?|Rules|Decree))\Z"
)


@dataclass(slots=True)
class Law:
    """A law named in the text, or one provision of it."""

    start: int
    end: int
    title: str
    jurisdiction: str
    rule: str
    form: str = "full"
    year: str | None = None
    date: str | None = None
    fields: dict[str, str] = field(default_factory=dict)
    pinpoint: Pairs = ()
    antecedent: int | None = None
    score: float = 0.7
    source: int = -1
    """Where the name of the law begins, without its provisions."""


def _volume_name(words: str) -> str:
    """Return "R.S.O." for "RSO" and for a scan of it with a zero."""
    name = "".join(words.split()).replace("0", "O")
    return name if "." in name else "".join(f"{letter}." for letter in name)


def _collect(text: str, end: int, law: Law) -> int:
    """Read years, numbers, chapters and regions after a title into ``law``. Return the end."""
    for _ in range(6):
        if skip := _GAP_TITLE.match(text, end):
            tail = skip.end()
            if _NUMBER_NEXT.match(text, tail) or _VOLUME_NEXT.match(text, tail):
                end = tail
        if (m := _VOLUME_NEXT.match(text, end)) and "volume" not in law.fields:
            name = _volume_name(m["volume"])
            law.fields |= {"volume": f"{name} {m['volume_year']}", "chapter": m["chapter"]}
            law.jurisdiction = _VOLUMES[name]
            law.year = law.year or m["volume_year"][:4]
        elif (m := _VOLUME_ONLY.match(text, end)) and "volume" not in law.fields:
            name = _volume_name(m["volume"])
            law.fields["volume"], law.jurisdiction = f"{name} {m['year']}", _VOLUMES[name]
            law.year = law.year or m["year"]
        elif (m := _NUMBER_NEXT.match(text, end)) and "number" not in law.fields:
            if m["open"] and not m["close"]:
                break
            law.fields["number"] = m["number"]
            law.year = m["year"][-4:]
            if m["close"] and not m["open"]:
                end = m.start("close")
                continue
        elif (m := _YEAR_NEXT.match(text, end)) and law.year is None:
            if _PUBLIC_ACT.match(text, m.end()):
                break  # "the Urban Cooperation Act, 1967 P.A. 7" gives a year and a number
            law.year = m["year"] or m["year2"]
            if m["last"]:
                law.fields["to"] = m["last"]
            if m["revision"]:
                law.fields["revision"] = law.year
        elif (m := _ACT_NUMBER.match(text, end)) and "number" not in law.fields:
            law.fields["number"] = m["number"]
        elif (m := _IN_BRACKETS.match(text, end)) and "number" not in law.fields:
            law.fields["number"], law.year = m["number"], m["number"][-4:]
        elif (m := _SLASHED.match(text, end)) and "number" not in law.fields:
            law.fields["number"] = m["number"]
            law.year = law.year or m["number"].split("/")[1]
            _of_collection(law, m["coll"])
        elif (m := _CAP_NEXT.match(text, end)) and "chapter" not in law.fields:
            law.fields["chapter"] = m["chapter"]
            if m["year"]:
                law.fields["revision"] = m["year"]
            if m["land"]:
                law.jurisdiction = _named(m["land"]) or law.jurisdiction
        elif (m := _REGION_NEXT.match(text, end)) and "region" not in law.fields:
            law.fields["region"] = m["tag"]
            law.jurisdiction = REGION_TAGS[m["tag"]]
        elif (m := _ORIGINAL.match(text, end)) and "original" not in law.fields:
            _original(law, m)
        elif (m := _DATE_NEXT.match(text, end)) and law.date is None and law.year is None:
            law.date = iso_date(m["date"] or m["date2"])
            law.year = law.date[:4] if law.date else None
            if m["number"]:
                law.fields["number"] = m["number"]
        else:
            break
        end = m.end()
    law.fields.pop("region", None)
    return end


def _of_collection(law: Law, coll: str | None) -> None:
    if coll:
        law.fields["collection"] = "Coll."
        if law.jurisdiction not in ("cz", "sk"):
            law.jurisdiction = "cz"


_MARKS = {"sw": "se", "da": "dk", "no": "no", "nw": "no", "fi": "fi", "ge": "de", "du": "nl", "fr": "fr", "it": "it", "sp": "es", "po": "pl", "cz": "cz"}  # fmt: skip
_ENDINGS = (("wet", "nl"), ("besluit", "nl"), ("wetboek", "nl"), ("gesetz", "de"), ("gesetzbuch", "de"), ("ordnung", "de"), ("loven", "no"), ("lagen", "se"), ("laki", "fi"))  # fmt: skip


def _original(law: Law, m: re.Match[str]) -> None:
    """Read the name of a law in its own language."""
    name = " ".join((m["marked"] or m["name"]).split()).strip("\"\u201c\u201d'\u2018\u2019")
    law.fields["original"] = name
    if m["mark"]:
        code = _MARKS.get(re.sub(r"(?i)^in\s+", "", m["mark"]).strip()[:2].lower())
        if code and not law.jurisdiction.startswith(code):
            law.jurisdiction = code
    elif not law.jurisdiction or law.jurisdiction in ("gb", "us"):
        first = name.split()[0].lower()
        law.jurisdiction = next((c for e, c in _ENDINGS if first.endswith(e)), law.jurisdiction)
    if sfs := _SFS.search(name):
        law.fields["number"], law.year = sfs["number"], sfs["number"][:4]
    elif numbered := _ACT_NO_DATED.search(name):
        law.fields["number"] = numbered["number"]
        law.date = iso_date(numbered["date"])
        law.year = numbered["date"][-4:]


_MONTHS = {
    name: number
    for number, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        1,
    )
}


def iso_date(words: str) -> str | None:
    """Return "24 April 2019" as "2019-04-24"."""
    month = re.search(_MONTH, words)
    numbers = re.findall(r"[0-9]+", words)
    if month is None or len(numbers) != 2 or not 1 <= int(numbers[0]) <= 31:
        return None
    return f"{numbers[1]}-{_MONTHS[month[0]]:02}-{int(numbers[0]):02}"


_INDIAN = re.compile(
    r"\b(?:(?P<american>American)\s{1,3})?Indian(?:['\u2019]s)?\s{1,3}(?:the\s{1,3})?$"
)
_INDIA = re.compile(r"\bINDIA\b|\bIndia\b")
_TRIBES = re.compile(r"\bTrib(?:es?|al)\b")
_OF_INDIA = re.compile(
    r"(?:Arbitration|Boilers|Companies|Contract|Copyright|Easements|Electricity|Evidence|Factories|Forest|Income[ -]Tax|"
    r"Partnership|Patents|Penal|Ports|Railways|Registration|Sale\s{1,3}of\s{1,3}Goods|Stamp|Succession|Telegraph|Trade\s{1,3}Marks|Trusts)\b"
)
"""How the best known acts go on that begin with "Indian" and are of India."""


def _land_before(text: str, start: int, country: str) -> str | None:
    """Return the country named right before ``start``.

    In the United States and Canada "Indian" is about the first peoples: "the Indian Act".
    """
    code = country_before(text, start)
    if code != "in" or not (indian := _INDIAN.search(text, max(0, start - 50), start)):
        return code
    if indian["american"]:
        return "us"
    here = country[:2] in ("us", "ca") or (not country and _TRIBES.search(text))
    if here and not _INDIA.search(text) and not _OF_INDIA.match(text, start):
        return country
    return code


_FIRM = re.compile(
    r"\s{1,3}(?:(?:HK|UK|USA|US|Asia|Europe|Holdings?|Group|International|Global|Services|Solutions|Software|Systems|"
    r"Technolog(?:y|ies)|Capital|Partners|Consulting|\([A-Z][A-Za-z. ]{1,20}\)),?\s{1,3}){0,2}"
    r"(?:Ltd|LTD|Limited(?!\s{1,3}(?:Liability|Partner))|Inc|INC|LLC|L\.L\.C|LLP|L\.L\.P|PLC|Plc|plc|Corp|GmbH|Pty|Pte|Pvt|Sdn|AB|Oy|BV|B\.V|N\.V|S\.A|S\.r\.l|SpA|S\.p\.A)(?!\w)"
    r"|\s{0,3},\s{0,3}(?:Ltd|LTD|Inc|INC|LLC|L\.L\.C|LLP|L\.L\.P|PLC|Plc|plc|Corp)(?!\w)"
)
"""The end of a company's name: "Harbour Act Ltd"."""


def _named(words: str) -> str | None:
    return country_after(f" of {words}", 0)


def _is_law(text: str, law: Law, word: str, words: list[str], end: int, country: str) -> bool:
    """Judge by the title, what follows it and the words before whether this is a law."""
    plain = [w for w in words if w not in {"and", "of", "the", "for", "to", "in", "on", "or", "by"}]
    if not plain or not any(len(w) > 2 for w in plain) or _NOT_ACT & set(plain):
        return False
    cls = word.lower().rstrip("s")
    numbered = law.fields.keys() & {"number", "chapter", "volume", "original"}
    region = law.jurisdiction != country
    if numbered:
        return True
    informative = [w for w in plain if w not in GENERIC]
    if cls in {"act", "ordinance"}:
        if law.year:
            return bool(informative) or len(plain) > 1 or plain[0] not in _JUST_ANY
        if text[end : end + 1] in {'"', "\u201d"} and text[law.start - 1 : law.start] in {
            '"',
            "\u201c",
        }:
            return False  # a term that is defined here
        if _OF_MORE.match(text, end):
            return False
        capitals = len(plain) == 1 and text[law.start : law.start + 2].isupper()
        return bool(informative) and not capitals
    if _PRIVATE & set(plain) and not region:
        return False
    sectioned = _reaches_provision(text, law.start)
    if "revision" in law.fields:
        return bool(informative)
    if law.year or law.date:
        return (bool(informative) and (len(plain) > 1 or sectioned)) or (bool(plain) and region)
    if cls in {"regulation", "rule"} and country not in ("us", "gb", ""):
        # A house or a club has rules too, but seldom with such a title and a cue before it.
        cue = sectioned or _CUE_BEFORE.search(text, max(0, law.start - 90), law.start)
        return bool(cue and informative and len(plain) >= _LONG_TITLE)
    if cls == "law" and words[-1] == "national" and country.startswith("au"):
        return bool(informative)  # "the Heavy Vehicle National Law"
    if cls in {"code", "law"} and word[-1] != "s":
        title = " ".join(words)
        return bool(
            (sectioned and (informative or region or _COURT_CODES.match(title)))
            or (
                cls == "code"
                and _COURT_CODES.match(title)
                and (region or country not in ("us", ""))
            )
            or (region and _CUE_BEFORE.search(text, max(0, law.start - 90), law.start))
        )
    return False


_LONG_TITLE = 4
_JUST_ANY = frozenset(
    [
        "this",
        "that",
        "such",
        "said",
        "same",
        "any",
        "new",
        "old",
        "first",
        "second",
        "third",
        "final",
        "last",
        "every",
        "each",
        "other",
        "no",
        "one",
        "two",
    ]
)
_SECTION_BEFORE = re.compile(
    r"(?i:\b(?:sections?|articles?|art\.|arts\.|ss?\.|parts?|chapter|par\.|paragraphs?|\u00a7{1,2}))\s{0,3}[0-9IVXL][0-9A-Za-z.()\s,and-]{0,50}\s(?:of|to|in|under)\s{1,3}(?:the\s{1,3})?(?:[A-Z][a-z]+\s{1,3}){0,2}$"
)


def _reaches_provision(text: str, start: int) -> bool:
    return _SECTION_BEFORE.search(text, max(0, start - 90), start) is not None


def _titled(text: str, country: str) -> Iterator[Law]:
    done = 0
    firms: set[str] = set()
    for match in _CLASS.finditer(text):
        if match.start() < done:
            continue
        word = match["class"]
        start = title_start(text, match.start())
        end = match.end()
        law = Law(match.start() if start is None else start, end, "", country, "title")
        if start is not None and country_before(text, match.start()):
            named = _ONLY_COUNTRY.fullmatch(text, start, match.start())
            if named and (head := title_after(text, end)) != end:
                end = head  # "the Swedish Act on Limitations"
        if start is not None:
            law.jurisdiction = (
                _land_before(text, start, country) or _inside(text, start, end, country) or country
            )
        else:
            law.jurisdiction = _land_before(text, end - len(word), country) or country
            head = title_after(text, end)
            if head == end:
                continue
            end = head
        title_end = end
        end = _collect(text, end, law)
        title = " ".join(text[law.start : title_end].split())
        if _FIRM.match(text, end):
            firms.add(title)
            continue
        if title in firms and not (law.year or law.fields):
            continue
        words = title_words(title)
        if start is None:
            if not (law.year or law.fields or law.jurisdiction != country):
                continue
            if word.lower() not in {"act", "regulations", "law", "decree", "ordinance", "rules"}:
                continue
            if word[0] == "R" and not (law.date or law.fields):
                continue
            if any(ch.isdigit() for ch in title) or len(words) < 3:
                continue
        else:
            if law.jurisdiction == country and (after := country_after(text, end)):
                law.jurisdiction = after
                law.fields["named"] = ""
            is_named = law.fields.pop("named", None) is not None
            if not is_named and not _is_law(text, law, word, words[:-1], title_end, country):
                continue
            if is_named and not [w for w in words[:-1] if w not in _JUST_ANY and w not in _NOT_ACT]:
                continue
            if (
                is_named
                and word.lower().rstrip("s") in {"law", "regulation", "rule"}
                and not ([w for w in words[:-1] if w not in GENERIC] or law.year)
            ):
                continue
        law.title, law.end = title, end
        if word.endswith(("s", "S")) and law.year is None and word[:3].lower() == "act":
            continue  # "the Companies Acts" are several
        if not (law.year or law.fields) and _MEANS.match(text, end):
            continue  # a term, and the law follows
        law.score = 0.8 if law.year or law.fields else 0.6
        done = end
        yield law


_ONLY_COUNTRY = re.compile(r"[A-Z][a-z]+\s{1,3}(?:[A-Z][a-z]+\s{1,3})?")
_MEANS = re.compile(
    r"[\"\u201d\u2019']?\s{0,2}(?:shall\s{1,2}mean|means?|refers\s{1,2}to|has\s{1,2}the\s{1,2}(?:same\s{1,2})?meaning)\b"
)


def _inside(text: str, start: int, end: int, country: str) -> str | None:
    """Return the country in the first words of a title: "Canada Health Act"."""
    words = list(re.finditer(r"\S+", text[start:end]))
    for count in (3, 2, 1):
        if count >= len(words):
            continue
        after = start + words[count].start()
        if code := country_before(text[start:after], after - start):
            if code == "in":
                code = _land_before(text, after, country) or code
            return None if words[count][0].lower() == "language" else code
    return None


def _numbered(text: str, country: str) -> Iterator[Law]:
    for m in _DECREES.finditer(text):
        title, date = " ".join(m["title"].split()), m["date"]
        last = title.split()[-1]
        number = (m["number"] or m["bare"]).strip("()")
        plain = number.isdigit()
        strong = _STRONG_LEAD.match(title) is not None
        if not (
            strong
            or m["coll"]
            or (plain and date)
            or (not plain and last not in {"Order", "Circular", "Code", "Resolution"})
            or number.count("/") == 2
        ):
            continue
        if last in {"Order", "Circular", "Resolution"} and not strong and number.count("/") != 2:
            if not (date and title != last):
                continue
        if re.match(r"(?:This|The|That|Purchase|Work|Change|Task|Delivery|Board|Such)\b", title):
            if title.startswith(
                ("This", "That", "Such", "Purchase", "Work", "Change", "Task", "Delivery", "Board")
            ):
                continue
        start, end = m.span()
        if title.startswith("The "):
            start, title = start + 4, title[4:]
        law = Law(
            start,
            end,
            f"{title} No. {number}",
            _land_before(text, start, country) or country,
            "number",
        )
        law.fields["number"] = number
        if date:
            law.date = iso_date(date)
            law.year = date[-4:] if date[-4:].isdigit() and "H" not in date else None
        elif found := re.search(r"/((?:19|20)[0-9]{2})", number):
            law.year = found[1]
        _of_collection(law, m["coll"])
        if title == "Republic Act" or title.startswith("Batas"):
            law.jurisdiction = "ph"
        elif re.search(r"/(?:QH[0-9]|ND-CP|N\u0110-CP|TT-)", number):
            law.jurisdiction = "vn"
        elif law.jurisdiction == country and (after := country_after(text, end)):
            law.jurisdiction = after
        law.end = _tail(text, end)
        law.score = 0.85
        if text[start - 1 : start] == "(" and (
            spelled := _LOWER_TITLE.search(text, max(0, start - 120), start)
        ):
            law.start, law.title = spelled.start(), " ".join(spelled["title"].split())
            law.jurisdiction = (
                _land_before(text, spelled.start("title"), country) or law.jurisdiction
            )
            law.end += text[law.end : law.end + 1] == ")"
        yield law
    if country not in ("us", "gb"):
        for m in _REPUBLIC_ACT.finditer(text):
            yield Law(
                *m.span(),
                f"Republic Act No. {m['number']}",
                "ph",
                "number",
                fields={"number": m["number"]},
                score=0.85,
            )
    for m in _ONTARIO.finditer(text):
        name = re.sub(r"[\W_]", "", m[0]).lower()
        code = next(
            c
            for k, c in sorted(_REGULATION_LANDS.items(), key=lambda i: -len(i[0]))
            if name.startswith(k)
        )
        yield Law(
            *m.span(),
            " ".join(m[0].split()),
            code,
            "number",
            fields={"number": m["number"]},
            score=0.9,
        )
    for m in _VOLUME_ALONE.finditer(text):
        name = _volume_name(m["volume"])
        if "." not in m["volume"] and not _VOLUMES[name].startswith(
            country.partition("-")[0] or "-"
        ):
            continue
        yield Law(
            *m.span(),
            " ".join(m[0].split()),
            _VOLUMES[name],
            "volume",
            year=m["volume_year"][:4],
            fields={"volume": f"{name} {m['volume_year']}", "chapter": m["chapter"]},
            score=0.85,
        )
    for m in _REVISED.finditer(text):
        land = _named(m["land"])
        if land and not land.startswith("us"):
            yield Law(
                *m.span(),
                " ".join(m["title"].split()),
                land,
                "volume",
                year=m["year"],
                fields={"chapter": m["chapter"]},
                score=0.9,
            )


def _tail(text: str, end: int) -> int:
    """Take in the subject of a law that only has a number: "Coll., on Health Services"."""
    comma = re.compile(r",\s{1,2}(?=on\s)").match(text, end)
    at = comma.end() - 1 if comma else end
    head = title_after(text, at)
    return end if head == at or not re.compile(r"\s{0,2}on\b").match(text, at) else head


def _constitutions(text: str, country: str) -> Iterator[Law]:
    for m in _CONSTITUTION.finditer(text):
        rest = _CONSTITUTION_REST.match(text, m.end())
        land = _named(rest["land"]) if rest and rest["land"] else None
        end = rest.end() if rest and (land or not rest["land"]) else m.end()
        before = _land_before(text, m.start(), country)
        sectioned = _reaches_provision(text, m.start())
        code = land or before or country
        after = _CONSTITUTION_ARTICLE.match(text, end)
        dated = bool(rest and rest["year"] and after)
        if not (land or before or ((sectioned or dated) and code)) or code.startswith(("us", "gb")):
            continue
        year = m["year"] or (rest["year"] if rest and end > m.end() else None)
        title = " ".join(text[m.start() : end].split())
        law = Law(m.start(), end, title, code, "constitution", year=year, score=0.85)
        if after and not sectioned:
            law.end = after.end()
            law.pinpoint = ((after["unit"].lower(), after["number"]),)
        yield law


_LOCAL_CODE = Scanner(
    r"(?=[A-Z])\b(?P<title>[A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2}\s(?:County|City|Municipal|Town|Township)\sCode)"
    r"(?:,?\s(?P<unit>Title|Chapter|Section|Sections|\u00a7)\s?(?P<number>[0-9]{1,4}[A-Z]?(?:[.-][0-9]{1,4}[A-Z]?){0,3}))?(?![\w-])"
)
_ENTITLED = Scanner(
    r"(?=A)\bAct\b[^.;:\"\u201c]{0,80}\b(?:en)?titled,?\s{1,2}(?:as\s{1,2}follows:?\s{1,2})?[\"\u201c](?P<title>An\s{1,2}Act\s[^\"\u201c\u201d]{8,400})[\"\u201d]"
)
_APPROVED = re.compile(rf"[^.;\"\u201c]{{0,60}}?\b(?P<year>{_YEAR})")


def _american(text: str) -> Iterator[Law]:
    """Yield codes of counties and towns, and acts that are cited by their opening words."""
    for m in _LOCAL_CODE.finditer(text):
        if m["unit"] is None and not _reaches_provision(text, m.start()):
            continue
        law = Law(*m.span(), " ".join(m["title"].split()), "us", "local")
        if m["unit"]:
            unit = "section" if m["unit"][0] in "S\u00a7" else m["unit"].lower()
            law.pinpoint = ((unit, m["number"]),)
        yield law
    for m in _ENTITLED.finditer(text):
        year = _APPROVED.match(text, m.end())
        title = " ".join(m["title"].split()).rstrip(",.")
        yield Law(*m.span(), title, "us", "entitled", year=year["year"] if year else None)


_CONSTITUTION_ARTICLE = re.compile(
    r",?\s{1,2}(?P<unit>Article|Section|Chapter)\s{1,2}(?P<number>[0-9]{1,3}|[IVXLC]{1,7})(?![\w.])"
)
"""``the Constitution 2010 Article 43``"""


def _longest(found: list[Law]) -> list[Law]:
    found.sort(key=lambda x: (x.start - x.end, x.start))
    kept: list[Law] = []
    starts: list[int] = []
    for law in found:
        at = bisect_right(starts, law.start)
        if at and kept[at - 1].end > law.start:
            continue
        if at < len(kept) and kept[at].start < law.end:
            continue
        starts.insert(at, law.start)
        kept.insert(at, law)
    return kept


def find_laws(text: str, locale: str = "") -> list[Law]:
    """List the laws and their provisions, in order and without overlaps."""
    country = country_of(text, locale)
    found = [*_titled(text, country), *_numbered(text, country), *_constitutions(text, country)]
    if country == "us":
        found += _american(text)
    laws = _longest(found)
    laws = _with_short_names(text, laws)
    if not laws:
        return []
    return list(_with_provisions(text, laws))


def _with_short_names(text: str, laws: list[Law]) -> list[Law]:
    """Add later mentions by a name that the text gives a law."""
    names: dict[str, Law] = {}
    for law in laws:
        given = []
        if m := _SHORT_AFTER.match(text, law.end):
            given.append((m["name"].strip(), bool(m["open"])))
        if m := _SHORT_BEFORE.search(text, max(0, law.start - 90), law.start):
            given.append(((m["quoted"] or m["plain"]).strip(), True))
        for name, quoted in given:
            if _NAME_FITS.match(name) and (quoted or name.isupper()):
                names.setdefault(name, law)
        if law.year or law.fields:
            bare = law.title
            if len(bare.split()) > 1:
                names.setdefault(bare, law)
    if not names:
        return laws
    spelled = "|".join(
        (
            r"(?<=the )"
            if name
            in {"Act", "Law", "Code", "Rules", "Regulations", "Ordinance", "Decree", "Regulation"}
            else ""
        )
        + re.escape(name).replace(r"\ ", r"\s{1,3}")
        for name in sorted(names, key=lambda n: (-len(n), n))[:60]
    )
    firsts = "".join(sorted({re.escape(name[0]) for name in names}))
    pattern = re.compile(rf"(?=[{firsts}])(?<![\w-])(?:{spelled})(?![\w-])")
    starts = [law.start for law in laws]
    more: list[Law] = []
    for m in pattern.finditer(text):
        source = names.get(" ".join(m[0].split()))
        at = bisect_right(starts, m.start())
        if source is None or m.start() < source.start:
            continue
        if at and laws[at - 1].end > m.start():
            law = laws[at - 1]
            if law is not source and law.start == m.start() and not (law.year or law.fields):
                _refer(law, source)
            continue
        given_at = _SHORT_AFTER.match(text, source.end)
        if given_at and m.start() - source.end < _LAW_GAP and m.start() <= given_at.end():
            continue  # where the name is given
        short = Law(m.start(), m.end(), source.title, source.jurisdiction, "short")
        _refer(short, source)
        more.append(short)
    return sorted([*laws, *more], key=lambda x: x.start)


def _refer(law: Law, source: Law) -> None:
    law.form, law.rule, law.antecedent = "short", "short", source.start
    law.title, law.jurisdiction, law.year = source.title, source.jurisdiction, source.year
    law.fields, law.date, law.score = dict(source.fields), source.date, 0.7


def _with_provisions(text: str, laws: list[Law]) -> Iterator[Law]:
    provisions: list[Provision] = find_provisions(text)
    ends = [p.end for p in provisions]
    stop = 0
    for law in laws:
        law.source = law.start
        items: list[Item] = []
        at = bisect_right(ends, law.start) - 1
        if at >= 0 and law.start - ends[at] <= _LAW_GAP and provisions[at].start >= stop:
            gap = text[ends[at] : law.start]
            if _TO_LAW.fullmatch(gap) or _TO_LAW.fullmatch(_without_country(gap)):
                items = chain_before(text, provisions, at, stop)
        if not items and (m := _PAR.search(text, max(stop, law.start - 30), law.start)):
            unit = "section" if m["unit"] == "\u00a7" else "paragraph"
            path: Pairs = (
                (unit, m["number"]),
                *((("subsection", m["part"]),) if m["part"] else ()),
            )
            items = [Item(m.start(), m.end(), path)]
        if law.rule == "constitution":
            items = _nested(text, items)
        stop = law.end
        if not items:
            yield law
            continue
        for number, item in enumerate(items):
            last = number == len(items) - 1
            part = replace(
                law,
                start=item.start,
                end=law.end if last else item.end,
                pinpoint=tuple(p for p in item.path if p[1]),
            )
            part.fields = dict(law.fields)
            if item.range_with:
                part.fields["range_with"] = item.range_with
            yield part


def _nested(text: str, items: list[Item]) -> list[Item]:
    """Join the two levels of "Article XIII, Section 3 of the Constitution"."""
    if len(items) == 2 and items[0].path[0][0] == "article" and items[1].path[0][0] == "section":
        if text[items[0].end : items[1].start].strip() == ",":
            return [Item(items[0].start, items[1].end, (*items[0].path, *items[1].path))]
    return items


def _without_country(gap: str) -> str:
    """Drop "Danish" from "of the Danish ", so that a provision reaches its law."""
    found = re.search(r"(?:[A-Z][a-z]+\s{1,3}){1,3}$", gap)
    if found and country_before(gap, len(gap)):
        return gap[: found.start()]
    return gap
