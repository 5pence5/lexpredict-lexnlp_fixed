# ruff: noqa: E501
"""Finds references to UK Acts, Measures, statutory instruments and court rules."""

from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import Final

from lexnext import (
    Candidate,
    Context,
    ExtractorSpec,
    LazyResource,
    Link,
    ReferenceValue,
    TextView,
)
from lexnext.scanning import Scanner

from ..countries import country_of
from ..homeland import Land, land
from .layout import closed_up, latest_date
from .pinpoints import (
    BEFORE_WORK,
    Item,
    Pairs,
    Provision,
    after_work,
    chain_after,
    chain_before,
    find_provisions,
    url_path,
)
from .titles import TITLES, TOKEN, TitleTable, normalise, normalise_title

SITE = "https://www.legislation.gov.uk/"
_MAX_TITLE_WORDS = 60
_WINDOW = 500

# -- numbers ------------------------------------------------------------------------------------

_NO = r"(?:/|\s{0,2},?\s{0,2}[Nn]os?\.?\s{0,2})"
_SI = Scanner(
    r"(?<![A-Za-z.])(?P<kind>S\.?\s?S\.?\s?I\.?|W\.?\s?S\.?\s?I\.?|S\.?\s?I\.?|S\.?\s?R\.?\s?(?:&|and)\s?O\.?"
    r"|S\.?\s?R\.?(?:\s?\(N\.?\s?I\.?\))?)"
    r"\s{0,2}(?P<year>(?:19|20)[0-9]{2})\s{0,2}" + _NO + r"\s{0,2}(?P<number>[0-9]{1,4})(?![0-9])"
    r"(?P<series>(?:\s{0,2}\((?:W|C|N\.?\s?I|L|S|Cy)\.?\s?[0-9]{1,4}\)){0,3})"
)
_SI_WORDS = Scanner(
    r"(?<![A-Za-z.])(?:Statutory\s{1,2}Instruments?\s{1,2}(?:[Nn]o\.?\s{0,2})?(?P<year>(?:19|20)[0-9]{2})\s?(?:/|[Nn]o\.?)\s?(?P<number>[0-9]{1,4})"
    r"|(?:Statutory\s{1,2}Instrument|S\.?\s?I\.?)\s{1,2}[Nn]o\.?\s{0,2}(?P<number2>[0-9]{1,4})\s?/\s?(?P<year2>(?:19|20)[0-9]{2}))(?![0-9])"
    r"(?P<welsh>\s{0,2}\((?:W|Cy)\.?\s?[0-9]{1,4}\))?"
)
_NEXT_INSTRUMENT = re.compile(
    r"\s{0,2}(?:,(?:\s{1,2}and)?|and|or)\s{1,2}(?:(?P<year>(?:19|20)[0-9]{2})/(?P<number>[0-9]{1,4})(?![0-9/])"
    r"|(?P<bare>[0-9]{3,4})(?=[,;.)]|\s{1,2}and\b|\s*$))"
)
_STOCK = re.compile(r"\b(?i:batch|lot|item|model|ref|box|part|unit)\b\.?\s{1,2}$")
_MEASURE = Scanner(
    r"(?=[12])(?<![0-9])(?P<year>(?:19|20)[0-9]{2})\s{1,2}Measure\s{1,2}No\.?\s{0,2}(?P<number>[0-9]{1,2})(?![0-9])"
)
_LATER_NUMBER = re.compile(
    r"\s{0,2}[(\[]?\s?[Nn]o\.?\s{0,2}(?P<number>[0-9]{1,4})(?![0-9])"
    r"(?:\s{0,2}\((?:N\.?\s?I|W|C)\.?\s?[0-9]{1,3}\))?[)\]]?"
)
_CHAPTER = Scanner(
    r"(?=[12])(?<![0-9/])(?P<year>1[2-9][0-9]{2}|20[0-9]{2})\s{1,2}(?P<kind>c(?:h|ap)?\.?|asp|anaw|asc|nawm|dsc|dccc)"
    r"\s{0,2}(?P<number>[0-9]{1,3})(?![0-9])(?P<ni>\s{0,2}\(N\.?\s?I\.?\))?"
)
_REGNAL = Scanner(
    r"(?=[0-9])(?<![0-9])(?P<session>[0-9]{1,2}(?:\s?(?:&|and|-|,)\s?[0-9]{1,2}){0,2})\s{1,2}"
    r"(?P<monarch>Vict|Geo|Edw|Eliz|Will(?:iam)?\.?\s?(?:&|and)\s?Mar(?:y)?|Will|Anne?|Cha|Car|Ja|Jac|Hen|Ric)\.?"
    r"\s{0,2}(?P<which>[1-8]|II|IV|VI{0,2}|III|I)?\.?"
    r"(?:,?\s{0,2}(?:sess|st|stat)\.?\s?(?P<part>[1-3]))?"
    r",?\s{0,2}(?:c|ch|cap)\.?\s{0,2}(?P<number>[0-9]{1,3})(?![0-9])"
)
_ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6", "VII": "7"}
_LATER_CHAPTER = Scanner(
    r"\s{0,2}[(\[]\s?(?P<kind>chapter|c(?:h|ap)?\.?|asp|anaw|asc|nawm)\s{0,2}(?P<number>[0-9]{1,3})"
    r"(?P<ni>\s?\(N\.?\s?I\.?\))?\s?[)\]]"
)
_CHAPTER_TYPES = {
    "asp": "asp",
    "anaw": "anaw",
    "dccc": "anaw",
    "asc": "asc",
    "dsc": "asc",
    "nawm": "mwa",
}

# -- titles -------------------------------------------------------------------------------------

_YEAR = Scanner(
    r"(?<![0-9A-Za-z/.\-])(?:1[2-9][0-9]{2}|20[0-9]{2})(?![0-9/]|\.[0-9]{3}|\.[0-9]{1,2}[.0-9])"
)
_NEXT_YEAR = Scanner(r"(?:1[2-9][0-9]{2}|20[0-9]{2})(?![0-9/])")
_MORE_YEARS = re.compile(
    r"(?:\s{0,2},\s{0,2}(?:and\s{1,2})?|\s{1,2}(?i:and|to|or|&)\s{1,2}|\s?[-\u2013]\s?)"
)
_FALLBACK_WORDS = frozenset({"act", "measure", "regulations", "order", "rules", "scheme"})
_CONNECTORS = frozenset(
    {"and", "of", "the", "for", "to", "in", "on", "etc", "by", "with", "from", "or", "other", "at"}
)
_NOT_FIRST = frozenset(
    [
        "the",
        "this",
        "that",
        "these",
        "those",
        "under",
        "in",
        "by",
        "see",
        "and",
        "or",
        "any",
        "each",
        "such",
        "per",
        "pursuant",
        "section",
        "sections",
        "schedule",
        "part",
        "chapter",
        "regulation",
        "article",
        "rule",
        "paragraph",
        "of",
        "to",
        "for",
        "where",
        "if",
        "when",
        "as",
        "an",
        "a",
        "on",
        "no",
        "said",
        "its",
        "relevant",
        "whereas",
        "although",
        "unless",
        "both",
    ]
)
_COUNTRIES = (
    r"(?:Cth|NSW|Vic|Qld|WA|SA|Tas|ACT|NT|NZ|Ir|Irl|BVI|US|USA|U\.S\.|the\s{1,2}United\s{1,2}States|(?:the\s{1,2})?Republic|"
    r"(?:the\s{1,2}Republic\s{1,2}of\s{1,2})?(?:Ireland|India|South\s{1,2}Africa|Singapore|Zambia|Kenya|Ghana|Malta|Cyprus)|"
    r"Australia|Canada|(?:the\s{1,2})?Northern\s{1,2}Territory|Western\s{1,2}Australia|South\s{1,2}Australia|New\s{1,2}Zealand|Malaysia|Nigeria|Pakistan|Bangladesh|Sri\s{1,2}Lanka|Uganda|Tanzania|Zimbabwe|"
    r"Botswana|Namibia|Jamaica|Barbados|Trinidad(?:\s{1,2}and\s{1,2}Tobago)?|(?:the\s{1,2})?Bahamas|Belize|Bermuda|Mauritius|"
    r"Gibraltar|Jersey|Guernsey|(?:the\s{1,2})?Isle\s{1,2}of\s{1,2}Man|(?:the\s{1,2})?Cayman(?:\s{1,2}Islands)?|"
    r"(?:the\s{1,2})?British\s{1,2}Virgin\s{1,2}Islands|Hong\s{1,2}Kong|Papua\s{1,2}New\s{1,2}Guinea|Fiji|Queensland|"
    r"New\s{1,2}South\s{1,2}Wales|Victoria|Tasmania|Ontario|Alberta|British\s{1,2}Columbia|Quebec)"
)
_FOREIGN = re.compile(
    rf"\s{{0,2}}(?:\({_COUNTRIES}\)|(?:\([^()\n]{{0,40}}\)\s{{0,2}})?of\s{{1,2}}{_COUNTRIES}\b)"
)
_FOREIGN_BEFORE = re.compile(
    rf"(?:\b(?:Irish|Australian|Canadian|Indian|Singaporean|Malaysian|Bermudian|Zambian|Kenyan|Nigerian|"
    rf"Ghanaian|Pakistani|Maltese|Cypriot|Manx|Jamaican|South\s{{1,2}}African|American|Federal|{_COUNTRIES[3:-1]}))"
    r"(?:['\u2019]s)?\s{1,3}(?:the\s{1,3})?$"
)

# -- short forms --------------------------------------------------------------------------------

_CLASS_WORDS = r"Acts?|Measure|Orders?|Regulations|Rules|Scheme|Code"
_QUOTED = re.compile(
    r"""\s{0,2},?\s{0,2}[(\[][^()"\u201c\u2018'\[\]]{0,60}["\u201c\u2018'](?:the\s{1,2})?(?P<name>[^"\u201d\u2019'()]{2,60})["\u201d\u2019'][^()]{0,60}[)\]]"""
)
_BARE = re.compile(
    r"\s{0,2}\((?:the\s{1,2})?(?P<name>[A-Z][A-Za-z]{1,10}(?:\s(?:19|20)[0-9]{2})?)\)"
)
_MEANS = re.compile(
    r"""["\u201c\u2018'](?:the\s{1,2})?(?P<name>[^"\u201d\u2019']{2,60})["\u201d\u2019']\s{0,2}(?:means|refers\sto|shall\smean|:|=|\u2013|\u2014|-)"""
    r"""\s{0,2}:?\s{0,2}(?:(?i:part|section|schedule|chapter)s?\s[^"\u201c;.]{1,40}\s(?:of|to)\s{1,2})?(?:the\s{1,2})?$"""
)
_MEANS_BARE = re.compile(
    r"(?:^|\n)\s{0,3}(?P<name>(?:[A-Z][A-Za-z&]*|[12][0-9]{3})(?:\s(?:[A-Z][A-Za-z&]*|of|and|[12][0-9]{3})){0,6})\s{1,3}means:?\s{1,3}(?:the\s{1,3}|The\s{1,3})?$"
)
"""A definition without quotation marks, alone at the start of its line."""
_MEANS_TABLE = re.compile(
    r"""(?:^|\n)\s{0,3}["\u201c\u2018']?(?:[Tt]he\s{1,2})?(?P<name>(?:[A-Z][A-Za-z&]*\s){0,3}(?:Acts?|Regulations|Rules|Order)|[A-Z][A-Za-z&]*[A-Z](?:\s[12][0-9]{3})?)["\u201d\u2019']?(?:\s{0,2}[:\u2013\u2014-])?\s{1,3}(?:is\s{1,3})?(?:[Tt]he\s{1,3})?$"""
)
"""A definition laid out as a table: the term, then the law."""
_CALLED = re.compile(
    r"\s{0,2},?\s{0,2}\((?:herein(?:after)?\s{1,2})?(?:called|referred\s{1,2}to\s{1,2}as|known\s{1,2}as|defined\s{1,2}as)\s{1,2}(?:the\s{1,2})?(?P<name>[A-Z][A-Za-z0-9 ]{1,40})\)"
)
"""A short name in brackets that has no quotation marks."""
_NAME_MEANS = re.compile(
    r"\b((?:[A-Z][A-Za-z]{1,20}\s{1,2}(?:(?:and|of)\s{1,2})?){1,6}(?:Act|Regulations))\s{1,2}means\b"
)
_SEVERAL = re.compile(r"\bActs$")
_AND_ALSO = re.compile(
    r"\s{0,3}(?:\([^()\n]{1,40}\)\s{0,3})?[,;]?\s{0,3}(?:(?:and|or|&)\s{1,3})?(?:the\s{1,3})?"
)
_CORRUPTION = Scanner(
    r"\b(?:Prevention\s{1,2}of\s{1,2}Corruption\s{1,2}Acts?,?\s{1,2}1889\s?(?:to|and|-|\u2013)\s?1916"
    r"|1889\s?(?:to|-|\u2013)\s?1916\s{1,2}Acts)\b"
)
_CORRUPTION_TITLES = (
    "public bodies corrupt practices act 1889",
    "prevention of corruption act 1906",
    "prevention of corruption act 1916",
)
"""The three Acts share one name by law, and many public contracts still use it."""
_MANY_LAWS = re.compile(r"\b(?:Acts|Laws|Legislation|Requirements)$")
_ANY_QUOTED = Scanner(
    r"""["\u201c\u2018](?:the\s{1,2})?(?P<name>[A-Z][^"\u201d\u2019\n]{1,40})["\u201d\u2019]"""
)
_CLASS_NAME = re.compile(rf"\b(?:{_CLASS_WORDS})\b")
_YEAR_SHORT = Scanner(
    r"\b[Tt]he\s{1,2}(?P<name>(?P<year>(?:1[2-9]|20)[0-9]{2})\s{1,2}(?P<class>Act|Measure|Order|Regulations|Rules))\b"
)
_BACK = Scanner(
    r"\b(?:[Tt]hat|[Tt]hose|(?:[Tt]he\s{1,2})?[Ss]aid)\s{1,2}(?P<class>Act|Measure|Order|Regulations|Rules)\b(?!\s[12])"
)
_PROVISION_OF_ACT = Scanner(
    r"[0-9)A-Z]\s{1,3}(?:of|to|in|under)\s{1,3}the\s{1,3}(?P<act>Act)\b(?!\s{1,2}[12])"
)
_WORD = re.compile(r"[A-Za-z0-9]+")
_DATED = re.compile(r",?\s{1,2}[12][0-9]")
_DATED_LATER = re.compile(
    r"\s{0,2}(?:\([^()\n]{1,40}\)\s{0,2}){0,2},?\s{0,2}(?:of\s{1,2})?[12][0-9]{3}"
)
_DEFINED_HERE = re.compile(r"\s{1,2}means\b")
_LAW_WORD = Scanner(r"(?<=[A-Za-z.,)][ \n\u00a0])(?:Acts?|Regulations)(?![A-Za-z0-9])")
_GENERAL = re.compile(r"\bGeneral\s{1,3}$")
_LEAST_STEM = 3
_MOST_CANDIDATES = 6
_LONGER_TITLE = re.compile(
    r"\s{1,2}(?:\([A-Z][^()\n]{2,90}(?:\([^()\n]{1,40}\)[^()\n]{0,40})?\)\s{1,2}){1,3}(?:[A-Z][a-z]+\s{1,2}){0,3}(?:Orders?|Regulations|Rules|Scheme)\s{1,2}(?:19|20)[0-9]{2}\b"
)
_BACK_REACH = 3000
_RELATIVE_REACH = 1500
_RELATIVE_CLASS = {
    "regulation": "Regulations",
    "rule": "Rules",
    "order": "Rules",
    "article": "Regulation",
}
_RELATIVE_UNITS = frozenset(
    {"section", "subsection", "regulation", "rule", "part", "order", "article"}
)
_OTHER_ARTICLES = Scanner(
    r"(?=[EDTCAa(])(?:\bEU\s{1,2}GDPR\b|\((?:EU|EC|EEC)\)|\bDirective\b|\bTreat(?:y|ies)\b|\bConvention\b|\bTFEU\b|(?i:\barticles\s{1,2}of\s{1,2}association\b))"
)
"""Other texts with articles, to which a bare "Article 6" could belong."""
_ORDER_THEN_RULE = re.compile(r"\s{0,3},?\s{1,3}")
_OWN_SECTIONS = Scanner(
    r"\b(?:[Tt]his|THIS)\s{1,3}(?i:agreement|contract|deed|lease|plan|policy|guarantee|note|indenture|undertaking|document|charter)\b"
    r"|\b[Ss]ections?\s{1,3}[0-9][0-9.()a-z]{0,12}\s{1,3}(?:above|below|hereof)\b"
    r"|[a-z,]\s{1,3}Sections?\s{1,3}[0-9]|\bSection\s{1,3}[0-9]{1,3}\.[0-9]"
)
"""Shows that a bare "section 3" can be a clause of the document itself."""
_FOLLOWED = re.compile(
    r"\s{0,3}(?:of|to|in|under)\s{1,3}(?:the|this|that|any|each|such|an?|its|[A-Z])\b"
)
_SHARED_NICKNAME = Scanner(
    r"(?<![A-Za-z0-9])(?:F[Oo]IA|F[Oo]I\(A\))(?![A-Za-z0-9])(?!\s{1,2}[12][0-9]{3})"
)
_SCOTTISH = re.compile(
    r"\blaws?\s{1,3}of\s{1,3}Scotland\b|\bScots\s{1,3}[Ll]aw\b|\bScottish\s{1,3}[Ll]aw\b|\bF[Oo]I(?:SA|\(S\)A)\b"
    r"|\bFreedom\s{1,2}of\s{1,2}Information\s{1,2}\(Scotland\)"
)
_SCOTTISH_INFORMATION = re.compile(
    r"\bF[Oo]I(?:SA|\(S\)A)\b|\bFreedom\s{1,2}of\s{1,2}Information\s{1,2}\(Scotland\)"
)
_BRITISH_INFORMATION = re.compile(r"\bF[Oo]IA\b|\bFreedom\s{1,2}of\s{1,2}Information\s{1,2}Act\b")
_EIR = re.compile(r"(?<![A-Za-z0-9])EIRs?(?![A-Za-z0-9])(?!\s{1,2}[12][0-9]{3})")
_INFORMATION = re.compile(
    r"\bF[Oo]I(?:S?A|\([AS]\))|\bFreedom\s{1,2}of\s{1,2}Information\b|\bEnvironmental\s{1,2}Information\b"
)
_AMERICAN_AFTER = re.compile(
    r"\s{0,2}(?:[,(\u2013\u2014]\s{0,2}){0,2}(?:codified\s(?:at|in)\s|see\s)?[0-9]{1,2}\s{0,2}U\.?\s?S\.?\s?C"
)
"""A citation of the United States Code settles whose law was named before it."""
_OTHER_LAW = re.compile(r"\s(?:of\s(?:the\s)?)?[A-Z][A-Za-z]*[A-Z]{2,6}(?![A-Za-z])")
_HEADING = re.compile(r"(?:^|\n)\s{0,3}$")
_ACT_TYPES = frozenset(
    [
        "ukpga",
        "asp",
        "nia",
        "anaw",
        "asc",
        "mwa",
        "apni",
        "mnia",
        "ukcm",
        "aep",
        "aosp",
        "aip",
        "apgb",
        "ukla",
        "gbla",
    ]
)
_IN_SCHEDULE = frozenset({"paragraph", "part", "chapter"})
_RULE_BOOK = re.compile(
    r"\bProcedure\b.{0,90}\bRules\b|\bRules of (?:the (?:Supreme )?Court|Court|Procedure)\b|\bCourts? Rules\b"
    r"|\bCourt\b.{0,30} Rules\b|\bInsolvency\b.{0,60}\bRules\b|\bOrdinary Cause\b|\bTribunal\b.{0,60} Rules\b"
    r"|\bCourt of Protection Rules\b"
)
"""Titles of the rules that courts and tribunals work by."""
_WITH_ORDERS = frozenset({"uksi/1965/1776", "uksi/1981/1687", "nisr/1980/346", "nisr/1981/225"})
"""Rules that are divided into Orders."""
_WITH_PARTS = frozenset({"uksi/1998/3132", "uksi/2010/2955"})
_NEEDS_RULE = frozenset({"RSC", "CCR", "OCR", "RCS"})
"""Short names that count only next to a rule or an Order."""
_BARE_RULE = re.compile(
    r"\s{0,2},?\s{0,2}(?:(?:rr?|[Rr]ules?)\.?\s{0,2})?(?P<number>[0-9]{1,2}[A-Z]?(?:\.[0-9]{1,3}[A-Z]{0,2})?)(?![0-9A-Za-z/]|\.[0-9])"
)
_LIST_REACH = 120

SCORES = {
    "title-and-number": 1.0,
    "title": 0.95,
    "title-near": 0.7,
    "number": 0.95,
    "nickname": 0.85,
    "defined": 0.9,
    "year-short": 0.8,
    "undated": 0.85,
    "relative": 0.5,
    "back-reference": 0.7,
    "without-year": 0.7,
    "undefined-act": 0.5,
    "foreign": 0.0,
}
"""Order of trust between rules. These are not probabilities."""


@dataclass(slots=True)
class _Mention:
    """One place where a law is named, before its provisions are attached."""

    start: int
    end: int
    rule: str
    works: tuple[str, ...]
    form: str = "full"
    title: str | None = None
    year: str | None = None
    antecedent: _Mention | None = None
    key: str = ""


@dataclass(frozen=True, slots=True)
class _Nicknames:
    pattern: re.Pattern[str]
    optional: dict[str, str]
    required: dict[str, list[str]]
    fixed: dict[str, tuple[str, str]]
    principal: dict[str, tuple[str, ...]]
    """The titles that an Act named without its year can mean, newest first."""


BRITISH = Scanner(
    r"\b(?:(?i:England|Scotland|Wales|Northern Ireland|United Kingdom)|UK|English|Scottish|EWHC|EWCA|UKSC|UKHL|"
    r"CSOH|CSIH|NIQB|NIKB|Senior Courts|UKEAT|ICR|IRLR|WLR|All ER|HMRC)\b"
)
"""Words that show that a document has to do with the United Kingdom."""
_RULE_AFTER = re.compile(
    r",?\s{1,2}(?:(?:rr?|[Rr]ules?|Ord(?:ers?)?|Parts?|Pt|PD|ss?|[Ss]ections?|regs?|[Rr]egulations?|Sch|Schedule)\b\.?\s{0,2}[0-9]"
    r"|[0-9]{1,2}\.[0-9])"
)
_RULE_BEFORE = re.compile(
    r"\b(?:rr?|[Rr]ules?|Ord(?:er)?|PD|[Pp]ractice\s{1,2}[Dd]irections?|Parts?|ss?|[Ss]ections?|regs?|[Rr]egulations?)\b\.?\s{0,2}[0-9][0-9.()a-zA-Z]{0,14}\s{1,2}"
    r"(?:(?:of|to)\s{1,2}(?:the\s{1,2})?)?$"
)
_CRIMINAL_RULES = (2005, 2010, 2011, 2012, 2013, 2014, 2015, 2020, 2025)
_TODAYS_CRIMINAL_RULES = f"Criminal Procedure Rules {_CRIMINAL_RULES[-1]}"
_NO_RIVAL = frozenset(
    [
        "TUPE",
        "TULRCA",
        "TULR(C)A",
        "UCTA",
        "ICTA",
        "ITEPA",
        "RIDDOR",
        "ITTOIA",
        "TOLATA",
        "TLATA",
        "HGCRA",
        "FOISA",
        "FOI(S)A",
        "FoISA",
        "FoI(S)A",
        "LASPO",
        "PECR",
    ]
)
"""Short names that mean nothing else, in any country."""
_NOT_COURT_RULES = re.compile(
    r"\s?[0-9]{2,4}/[0-9]|-[0-9]|\s{1,2}(?!Parts?\b|Practice\b|Rules?\b|PD)[A-Z][a-z]"
)
_DIRECTION_NEXT = re.compile(r"\s{1,2}(?:PD|Practice\s{1,2}Direction)\s?[0-9]")
_RESUSCITATION = re.compile(
    r"(?i:cardiopulmonary|conflict\s{1,2}prevention|resuscitat|first\s{1,2}aid|defibrillat)"
)


def _load_nicknames() -> _Nicknames:
    raw = json.loads(files(__package__).joinpath("data", "nicknames.json").read_text("utf-8"))
    names = sorted((*raw["optional_year"], *raw["fixed"]), key=len, reverse=True)
    dated = sorted(raw["required_year"], key=len, reverse=True)
    letters = "".join(sorted({re.escape(name[0]) for name in (*names, *dated)}))
    pattern = re.compile(
        rf"(?=[{letters}])(?<![A-Za-z0-9])(?:(?P<free>{'|'.join(map(re.escape, names))})(?:\s{{1,2}}(?P<year>(?:19|20)[0-9]{{2}}))?"
        rf"|(?P<dated>{'|'.join(map(re.escape, dated))})\s{{1,2}}(?P<must>(?:18|19|20)[0-9]{{2}}))(?![A-Za-z0-9/])"
    )
    return _Nicknames(
        pattern,
        raw["optional_year"],
        raw["required_year"],
        {name: (path, title) for name, (path, title) in raw["fixed"].items()},
        {
            normalise_title(name): tuple(f"{name} {year}" for year in years)
            for name, years in raw["principal"].items()
        },
    )


_UNKNOWN_LAW = re.compile(
    r"(?<![A-Za-z0-9\[(])(?:[A-Z][A-Za-z]{0,3}[A-Z]{1,5}"
    r"(?:\s{1,2}(?:18|19|20)[0-9]{2}|(?=,?\s(?:sections?|ss?\b|regs?\b|regulations?|art\b|articles?)\.?\s?[0-9]))"
    r"|U\.?\s?S\.?\s?C(?:ode)?\b\.?"
    r"|(?:[A-Z][A-Za-z]{1,20}\s{1,2}){1,4}(?:Code|Act)\b(?:\s{1,2}of\s{1,2}[12][0-9]{3})?)"
    r"(?![A-Za-z0-9])(?!,?\s{1,2}[12][0-9]{3})"
)
"""Laws this pack does not know. They stop "section 5" from attaching to a law named before."""
_NICKNAMES = LazyResource(_load_nicknames)


def jurisdiction_of(path: str) -> str:
    """Return the jurisdiction whose legislature or minister made the law at a path."""
    kind = path.partition("/")[0]
    if kind in {"asp", "ssi", "aosp"}:
        return "gb-sct"
    if kind in {"nia", "apni", "mnia", "nisi", "nisr", "nisro", "aip"}:
        return "gb-nir"
    if kind in {"anaw", "asc", "mwa", "wsi"}:
        return "gb-wls"
    return "gb-eaw" if kind in {"ukcm", "ukci", "aep"} else "gb"


# -- finding works ------------------------------------------------------------------------------


def _si_paths(match: re.Match[str], table: TitleTable) -> tuple[str, ...]:
    letters = re.sub(r"[^A-Z]", "", match["kind"].upper().replace("AND", ""))
    year, number = match["year"], match["number"]
    if letters == "SSI":
        return (f"ssi/{year}/{number}",)
    if letters == "SRO":
        return (f"uksro/{year}/{number}",)
    if letters.startswith("SR"):
        return (f"nisr/{year}/{number}",)
    series = re.sub(r"[^A-Z(]", "", (match["series"] or "").upper())
    if letters == "WSI" or "(W" in series:
        return (f"wsi/{year}/{number}",)
    if "(NI" in series:
        return (f"nisi/{year}/{number}",)
    return (_instrument_path(year, number, table),)


def _instrument_path(year: str, number: str, table: TitleTable) -> str:
    """Return the path of an S.I., which is filed apart when it is Welsh or for N.I."""
    for kind in ("wsi", "nisi"):
        if table.get(f"{kind}/{year}/{number}"):
            return f"{kind}/{year}/{number}"
    return f"uksi/{year}/{number}"


def _chapter_paths(
    kind: str, year: str, number: str, ni: bool, table: TitleTable
) -> tuple[str, ...]:
    code = _CHAPTER_TYPES.get(kind)
    if code:
        return (f"{code}/{year}/{number}",)
    if ni:
        return (
            (f"nia/{year}/{number}",)
            if int(year) >= 2000
            else table.by_number("apni", year, number)
        )
    if int(year) >= 1963:
        path = f"ukpga/{year}/{number}"
        # A Northern Ireland Act cited without "(N.I.)" shows when Westminster has no such chapter.
        return (path,) if table.get(path) else table.by_number("apni", year, number) or (path,)
    for code in ("ukpga", "apgb", "aep", "apni"):
        found = table.by_number(code, year, number)
        if found:
            return found
    return ()


def _regnal_paths(match: re.Match[str], table: TitleTable) -> tuple[str, ...]:
    monarch = match["monarch"].rstrip(".")
    if "Mar" in monarch:
        monarch = "WillandMar"
    monarch = {"Anne": "Ann", "Jac": "Ja", "Car": "Cha"}.get(monarch, monarch)
    monarch += _ROMAN.get(match["which"] or "", match["which"] or "")
    endings = [f"{word}{match['part']}" for word in ("Sess", "St", "st")] if match["part"] else [""]
    session = "-".join(re.findall(r"[0-9]+", match["session"]))
    # "12, 13 & 14 Geo. 6" is filed as 12-13-14, and "1 & 2 Vict." as 1-2.
    paths = (
        f"{kind}/{monarch}{ending}/{session}/{match['number']}"
        for kind in ("ukpga", "apgb", "aep")
        for ending in endings
    )
    return tuple(p for p in paths if table.get(p))


def _more_instruments(text: str, first: re.Match[str], table: TitleTable) -> Iterator[_Mention]:
    """Read the rest of "S.I. 2008/2848, 2011/1043, 2053 and 2012/1659"."""
    if first["series"] or "/" not in first[0]:
        return
    series = _si_paths(first, table)[0].partition("/")[0]
    year, end = first["year"], first.end()
    while match := _NEXT_INSTRUMENT.match(text, end):
        year = match["year"] or year
        number = match["number"] or match["bare"]
        path = f"{series}/{year}/{number}"
        if series in {"uksi", "wsi", "nisi"}:
            path = _instrument_path(year, number, table)
        start = match.start("year") if match["year"] else match.start("bare")
        yield _Mention(start, match.end(), "number", (path,), year=year)
        end = match.end()


def _numbers(text: str, table: TitleTable) -> Iterator[_Mention]:
    for match in _SI.finditer(text):
        paths = _si_paths(match, table)
        yield _Mention(match.start(), match.end(), "number", paths, year=match["year"])
        yield from _more_instruments(text, match, table)
    for match in _SI_WORDS.finditer(text):
        year, number = match["year"] or match["year2"], match["number"] or match["number2"]
        path = f"wsi/{year}/{number}" if match["welsh"] else _instrument_path(year, number, table)
        yield _Mention(match.start(), match.end(), "number", (path,), year=year)
    for match in _MEASURE.finditer(text):
        path = f"ukcm/{match['year']}/{match['number']}"
        yield _Mention(match.start(), match.end(), "number", (path,), year=match["year"])
    for match in _CHAPTER.finditer(text):
        if _STOCK.search(text, max(0, match.start() - 12), match.start()):
            continue
        paths = _chapter_paths(
            match["kind"], match["year"], match["number"], bool(match["ni"]), table
        )
        if paths:
            yield _Mention(match.start(), match.end(), "number", paths, year=match["year"])
    for match in _REGNAL.finditer(text):
        known = _regnal_paths(match, table)
        if known:
            yield _Mention(match.start(), match.end(), "number", known)


def _words_before(text: str, end: int) -> list[tuple[int, str, str]]:
    """Return (position, word, normalised word) for the words before ``end``."""
    low = max(0, end - _WINDOW)
    words = [(m.start(), m[0], normalise(m[0])) for m in TOKEN.finditer(text, low, end)]
    if low and words and not text[low - 1].isspace():
        del words[0]
    return words[-_MAX_TITLE_WORDS:]


def _lookup(
    words: list[tuple[int, str, str]], tail: str, table: TitleTable
) -> tuple[int, tuple[str, ...]] | None:
    """Find the longest title that ends with these words and ``tail``."""
    best = None
    norm = tail
    for start, word, reduced in reversed(words):
        if not reduced:
            continue
        norm = f"{reduced} {norm}"
        bare = word.lstrip("(\"'\u201c\u2018[")
        if bare[:1].isupper() or bare[:1].isdigit():
            paths = table.by_title(norm)
            if paths:
                best = (start + len(word) - len(bare), paths)
    return best


def _guess_start(words: list[tuple[int, str, str]]) -> int | None:
    """Return where a title that is not in the table seems to start."""
    best = None
    depth = 0
    for index in range(len(words) - 2, -1, -1):
        start, word, reduced = words[index]
        depth += word.count(")") - word.count("(")
        bare = word.lstrip("(\"'\u201c\u2018[")
        if word[-1] in ".;:" and reduced not in {"no", "etc"}:
            break
        if depth > 0:
            continue
        if bare[:1].isupper() and reduced not in _NOT_FIRST:
            if not word.startswith("("):
                best = start + len(word) - len(bare)
            if bare != word and not word.startswith("("):
                break
        elif reduced not in _CONNECTORS:
            break
    return best


def _titles(text: str, table: TitleTable) -> Iterator[_Mention]:
    for match in _CORRUPTION.finditer(text):
        works = tuple(p for t in _CORRUPTION_TITLES for p in table.by_title(t))
        yield _Mention(
            match.start(),
            match.end(),
            "title",
            works,
            title="Prevention of Corruption Acts 1889 to 1916",
        )
    done = 0
    for match in _YEAR.finditer(text):
        if match.start() < done:
            continue
        words = _words_before(text, match.start())
        if not words:
            continue
        last = words[-1][2]
        year = match[0]
        if last == "acts":
            words[-1] = (*words[-1][:2], "act")
            found = _lookup(words, year, table)
            if found:
                yield _Mention(found[0], match.end(), "title", found[1], year=year)
                done = match.end()
                while (gap := _MORE_YEARS.match(text, done)) and (
                    more := _NEXT_YEAR.match(text, gap.end())
                ):
                    again = _lookup(words, more[0], table)
                    if not again:
                        break
                    yield _Mention(more.start(), more.end(), "title", again[1], year=more[0])
                    done = more.end()
            continue
        if last not in table.last_words and last not in _FALLBACK_WORDS:
            continue
        if text[words[-1][0] :].startswith(('"', "\u201c")):
            continue
        found = _lookup(words, year, table)
        if found and _torn(text, found[0], match.start()):
            continue
        if found and _LONGER_TITLE.match(text, match.end()):
            continue  # "the Financial Services and Markets Act 2000 (X) Order 2001" is the Order
        if found:
            foreign = _is_foreign(text, found[0], match)
            rule = "foreign" if foreign else "title"
            yield _Mention(found[0], match.end(), rule, () if foreign else found[1], year=year)
        elif last in _FALLBACK_WORDS and words[-1][1][:1].isupper():
            start = _guess_start(words)
            if start is not None:
                near: tuple[str, ...] = ()
                if last in {"act", "regulations", "order"} and not _is_foreign(text, start, match):
                    near = table.by_loose_title(normalise_title(text[start : match.end()]))
                rule = "title-near" if near else "title-unknown"
                yield _Mention(start, match.end(), rule, near, year=year)


def _torn(text: str, start: int, end: int) -> bool:
    """Say whether a title begins inside brackets: "(Prevention and Control of Pollution) Act 1974"."""
    return text.count(")", start, end) > text.count("(", start, end)


def _is_foreign_name(text: str, start: int, end: int) -> bool:
    return bool(
        _FOREIGN.match(text, end) or _FOREIGN_BEFORE.search(text, max(0, start - 45), start)
    )


def _is_foreign(text: str, start: int, year: re.Match[str]) -> bool:
    """Say whether the words around a title give it to another country."""
    return _is_foreign_name(text, start, year.end())


def _editions(text: str) -> list[str]:
    """Return the Criminal Procedure Rules at the latest date in the text.

    New Rules start in the middle of a year, so a document of that year can mean either.
    """
    year = latest_date(text)
    past = [e for e in _CRIMINAL_RULES if year is None or e <= year] or [_CRIMINAL_RULES[-1]]
    meant = past[-2:] if past[-1] == year else past[-1:]
    return [f"Criminal Procedure Rules {edition}" for edition in reversed(meant)]


def _nicknames(
    text: str, table: TitleTable, defined: set[str], country: Land | None
) -> Iterator[_Mention]:
    """Find well-known short names, except those that the document defines itself."""
    names = _NICKNAMES.get()
    years: dict[str, set[str]] = {}
    for given in re.finditer(
        r"\b(Criminal Procedure Rules|Data Protection Act)\s((?:19|20)[0-9]{2})\b", text
    ):
        years.setdefault(given[1], set()).add(given[2])
    british = country == "gb" or (country is None and BRITISH.search(text) is not None)
    for match in names.pattern.finditer(text):
        name = match["free"]
        written = " ".join(match[0].split())
        if written in defined or name in defined:
            continue
        if (
            name
            and country == "other"
            and name not in names.fixed
            and name not in _NO_RIVAL
            and not _called_british(text, match.start(), match.end("free"))
        ):
            continue
        doubtful = name and name.isupper() and name not in _NO_RIVAL
        if name in _NEEDS_RULE or (doubtful and not (match["year"] or british)):
            # "FSMA" is an American Act too, and "CPR" is many things.
            low, end = max(0, match.start() - 45), match.end()
            if not (_RULE_AFTER.match(text, end) or _RULE_BEFORE.search(text, low, match.start())):
                continue
        if name == "CPR" and (
            _NOT_COURT_RULES.match(text, match.end())
            or _RESUSCITATION.search(text, max(0, match.start() - 2000), match.end() + 2000)
        ):
            continue
        if name in {"CPR", "FPR", "CrimPR"} and _DIRECTION_NEXT.match(text, match.end()):
            continue
        if name == "Bill of Rights" and not _REGNAL.match(text, match.end() + 2):
            continue  # other countries have one too
        if name in names.fixed:
            path, title = names.fixed[name]
            yield _Mention(match.start(), match.end("free"), "nickname", (path,), "named", title)
            continue
        if name:
            title = names.optional[name]
            if not match["year"] and (own := years.get(title[:-5])) and len(own) == 1:
                title = title[:-4] + min(own)  # the document gives the year elsewhere
            if match["year"] and match["year"] != title[-4:]:
                title = title[:-4] + match["year"]
            titles = [title]
            if title == _TODAYS_CRIMINAL_RULES and not match["year"]:
                titles = _editions(text)
        else:
            titles = [f"{stem} {match['must']}" for stem in names.required[match["dated"]]]
        paths = tuple(dict.fromkeys(p for t in titles for p in table.by_title(normalise_title(t))))
        rule = "nickname" if paths else "foreign"
        year = match["year"] or match["must"] or titles[0][-4:]
        yield _Mention(match.start(), match.end(), rule, paths, "named", year=year)


def _merge_number(text: str, title: _Mention, number: _Mention) -> _Mention | None:
    """Join "the X Regulations 1998 (SI 1998/1833)" into one mention."""
    gap = text[title.end : number.start]
    opened = gap.strip(" ,\n\t\r")
    if len(gap) > 4 or opened not in {"", "(", "["}:
        return None
    end = number.end
    if opened:
        closing = re.compile(r"[^()\[\]]{0,40}[)\]]").match(text, end)
        if closing is None:
            return None
        end = closing.end()
    if not title.works:
        works = number.works
    else:
        works = tuple(w for w in title.works if w in number.works)
        if not works:
            works = tuple(dict.fromkeys((*title.works, *number.works)))
    return replace(title, end=end, rule="title-and-number", works=works)


@dataclass(frozen=True, slots=True)
class _Scottish:
    """Says what a document shows about Scotland. It is read once for the whole document."""

    here: bool
    information: bool
    """Only the Scottish freedom of information law is named."""

    @classmethod
    def of(cls, text: str) -> _Scottish:
        apart = _SCOTTISH_INFORMATION.search(text) and not _BRITISH_INFORMATION.search(text)
        return cls(_SCOTTISH.search(text) is not None, bool(apart))

    def add(self, norm: str, paths: tuple[str, ...], table: TitleTable) -> tuple[str, ...]:
        """Add the Scottish law of the same name, or prefer it, where the document is Scottish.

        "The Environmental Information Regulations" next to "FOISA" are those of Scotland.
        """
        name, _, word = norm.rpartition(" ")
        ours = table.by_stem(f"{name} scotland {word}")[:1] if self.here and paths else ()
        if "information" in name and self.information and ours:
            return ours
        return tuple(dict.fromkeys((*paths, *ours)))


def _claim_shared(
    text: str, kept: list[_Mention], table: TitleTable, defined: set[str], country: Land | None
) -> list[_Mention]:
    """Add "FOIA" where the document is British. The United States has an Act of the same name."""
    if country != "gb":
        return kept
    spans = [(m.start, m.end) for m in kept]
    paths = table.by_title("freedom of information act 2000")
    added = [
        _Mention(m.start(), m.end(), "nickname", paths, "named", year="2000")
        for m in _SHARED_NICKNAME.finditer(text)
        if m[0] not in defined and not _AMERICAN_AFTER.match(text, m.end())
    ]
    if _INFORMATION.search(text):
        paths = table.by_title("environmental information regulations 2004")
        paths = _Scottish.of(text).add("environmental information regulations", paths, table)
        added += [
            _Mention(m.start(), m.end(), "nickname", paths, "named", year="2004")
            for m in _EIR.finditer(text)
            if m[0] not in defined and paths
        ]
    return sorted((*kept, *(m for m in added if not _overlaps(spans, m))), key=lambda m: m.start)


_BRITISH_TITLES = re.compile(
    r"\b(?:Bribery|Modern Slavery|Unfair Contract Terms|Financial Services and Markets|Insolvency|Employment Rights"
    r"|Law of Property|Misrepresentation|Senior Courts|Contracts \(Rights of Third Parties\))\b"
    r"|\b(?:Companies Act 2006|Arbitration Act 1996|Interpretation Act 1978)\b"
    r"|\((?:England|Scotland|Wales|Northern Ireland|United Kingdom)\b|\bEtc\b"
)
"""Titles with their year that point to the United Kingdom, wherever the document is from."""
_BRITISH_BEFORE = re.compile(
    r"\b(?:UK|U\.K\.|English|British|United\s{1,3}Kingdom|England|Scottish)(?:['\u2019]s)?\s{1,3}(?:the\s{1,3})?$"
)
_BRITISH_AFTER = re.compile(
    r"\s{0,3}(?:\((?:the\s{1,3})?(?:UK|U\.K\.|GB|United\s{1,3}Kingdom|England)\b"
    r"|,?\s{0,3}(?:of|in)\s{1,3}(?:the\s{1,3})?(?:UK|U\.K\.|United\s{1,3}Kingdom|England|Great\s{1,3}Britain)\b)"
)
_BRITISH_NAMED = re.compile(
    r"\b(?:UK|U\.K\.|English|British|United\s{1,3}Kingdom|England|Scottish|GB|Great\s{1,3}Britain)"
)
_NOT_NAMING = frozenset(
    [
        "act",
        "acts",
        "measure",
        "regulation",
        "regulations",
        "order",
        "orders",
        "rules",
        "code",
        "with",
        "compliance",
        "applicable",
        "current",
        "british",
        "english",
        "scottish",
        "uk",
        "also",
        "both",
        "comply",
        "amended",
        "new",
        "northern",
        "kingdom",
        "ireland",
        "britain",
        "england",
    ]
)
_WORD_BEFORE = re.compile(
    r"(?P<word>[A-Z][A-Za-z\u2019'-]*)\s{1,3}(?:(?:and|of|&)\s{1,3}(?:the\s{1,3})?)?$"
)


def _called_british(text: str, start: int, end: int) -> bool:
    """Say whether the words around a law name its country: "the UK Bribery Act"."""
    return (
        _BRITISH_BEFORE.search(text, max(0, start - 40), start) is not None
        or _BRITISH_AFTER.match(text, end) is not None
    )


def _unsettled(text: str, mentions: list[_Mention]) -> frozenset[str]:
    """Return the laws that a document of a third country may not mean.

    Ireland has a Data Protection Act 2018 too. Only the number, a title that no other country has,
    or the words around the name show that the British law is meant.
    """
    named: set[str] = set()
    settled: set[str] = set()
    for mention in mentions:
        if not mention.works or mention.rule == "foreign" or mention.form != "full":
            continue
        named.update(mention.works)
        if (
            mention.rule in {"number", "title-and-number"}
            or _BRITISH_TITLES.search(mention.title or "")
            or _called_british(text, mention.start, mention.end)
        ):
            settled.update(mention.works)
    return frozenset(named - settled)


_ENGLISH_LAW: Final = frozenset(
    [
        "ag",
        "au",
        "bb",
        "bd",
        "bm",
        "bs",
        "bw",
        "bz",
        "ca",
        "cy",
        "dm",
        "fj",
        "gd",
        "gh",
        "gi",
        "gm",
        "gy",
        "hk",
        "ie",
        "in",
        "jm",
        "ke",
        "ki",
        "ky",
        "lc",
        "lk",
        "ls",
        "mt",
        "mu",
        "mw",
        "my",
        "na",
        "ng",
        "nr",
        "nz",
        "pg",
        "pk",
        "sb",
        "sc",
        "sg",
        "sl",
        "sz",
        "to",
        "tt",
        "tv",
        "tz",
        "ug",
        "vg",
        "vu",
        "ws",
        "za",
        "zm",
        "zw",
    ]
)
"""Countries whose own acts are named in the same way: "the Arbitration Act 1996" of New Zealand."""
_ONLY_BRITISH: Final = re.compile(
    r"\b(?:Companies\s{1,3}Act\s{1,3}2006|Bribery\s{1,3}Act\s{1,3}2010|Modern\s{1,3}Slavery\s{1,3}Act\s{1,3}2015"
    r"|Unfair\s{1,3}Contract\s{1,3}Terms\s{1,3}Act\s{1,3}1977|Financial\s{1,3}Services\s{1,3}and\s{1,3}Markets"
    r"|Contracts\s{1,3}\(Rights\s{1,3}of\s{1,3}Third\s{1,3}Parties\)\s{1,3}Act,?\s{1,3}1999|Law\s{1,3}of\s{1,3}Property"
    r"|Senior\s{1,3}Courts|Interpretation\s{1,3}Act\s{1,3}1978|Insolvency\s{1,3}Act\s{1,3}1986|Misrepresentation\s{1,3}Act\s{1,3}1967)\b"
    r"|\((?:England|Scotland|Wales|Northern\s{1,3}Ireland|United\s{1,3}Kingdom)\b|\bEtc\b"
)
"""Acts that contracts name everywhere, and that no other country has with that year."""
_IN_LONDON: Final = re.compile(r"\b(?:London|LMAA|LCIA|English|England)\b")
_LONDON_REACH = 160


def _own_acts(text: str, mentions: list[_Mention], locale: str) -> list[_Mention]:
    """Leave out dated acts that a country with English law may well mean as its own."""
    if country_of(text, locale).partition("-")[0] not in _ENGLISH_LAW:
        return mentions
    kept = {
        work
        for m in mentions
        for work in m.works
        if m.rule in {"number", "title-and-number"}
        or _called_british(text, m.start, m.end)
        or _ONLY_BRITISH.search(m.title or "")
        or _IN_LONDON.search(text, max(0, m.start - _LONDON_REACH), m.end + _LONDON_REACH)
    }
    for m in mentions:
        if m.works and m.rule != "foreign" and not kept.intersection(m.works):
            m.rule, m.works = "foreign", ()  # "that Act" must not jump over it to an earlier one
    return mentions


def _goes_on_before(text: str, start: int) -> bool:
    """Say whether a name is the end of a longer one: "Minimum Wages Act" is no Wages Act."""
    before = _WORD_BEFORE.search(text, max(0, start - 40), start)
    if before is None:
        return False
    word = before["word"]
    return not (word.isupper() or word.lower() in _NOT_NAMING or word.lower() in _NOT_FIRST)


_BRITISH_ALONE = re.compile(
    r"\b(?:Bribery|Employment\s{1,2}Rights|Unfair\s{1,2}Contract\s{1,2}Terms|Misrepresentation"
    r"|Contracts\s{1,2}\(Rights\s{1,2}of\s{1,2}Third\s{1,2}Parties\))\s{1,2}Act\b"
)


def _country(text: str, locale: str) -> Land | None:
    """Return the country of a document. Some Acts exist in the United Kingdom alone."""
    return land(text, locale) or ("gb" if _BRITISH_ALONE.search(text) else None)


def _full_mentions(text: str, table: TitleTable, country: Land | None) -> list[_Mention]:
    """Return the mentions that stand on their own, in order and without overlaps."""
    known = [*_titles(text, table), *_numbers(text, table)]
    defined = {" ".join(m["name"].split()) for m in _ANY_QUOTED.finditer(text)}
    for mention in known:
        bare = _BARE.match(text, mention.end)
        if bare:
            defined.add(" ".join(bare["name"].split()))
    found = [*known, *_nicknames(text, table, defined, country)]
    # Longest first at the same place, so that a title beats a nickname inside it.
    found.sort(key=lambda m: (m.start, -m.end, not m.works))
    kept: list[_Mention] = []
    for mention in found:
        while kept and mention.start < kept[-1].end and mention.end - mention.start > (
            kept[-1].end - kept[-1].start
        ):  # fmt: skip
            kept.pop()
        if kept and mention.start < kept[-1].end:
            continue
        if (
            kept
            and mention.rule == "number"
            and (kept[-1].rule.startswith("title") or kept[-1].rule == "nickname")
        ):
            merged = _merge_number(text, kept[-1], mention)
            if merged:
                kept[-1] = merged
                continue
        kept.append(mention)
    kept = _claim_shared(text, kept, table, defined, country)
    named = {w for m in kept if m.rule.startswith("title") and len(m.works) == 1 for w in m.works}
    result = []
    for mention in kept:
        if mention.rule == "nickname" and len(mention.works) > 1:
            # "CA 1989" is the Children Act where the document names that Act in full.
            meant = tuple(w for w in mention.works if w in named)
            mention.works = meant if len(meant) == 1 else mention.works
        if mention.rule.startswith("title") and mention.year:
            chapter = _LATER_CHAPTER.match(text, mention.end)
            if chapter:
                paths = _chapter_paths(
                    chapter["kind"], mention.year, chapter["number"], bool(chapter["ni"]), table
                )
                works = tuple(w for w in mention.works if w in paths)
                if not works:
                    # "Finance Act 2003 (c. 40)": one of the two is a slip, so offer both.
                    works = tuple(dict.fromkeys((*mention.works, *paths)))
                mention = replace(  # noqa: PLW2901
                    mention, end=chapter.end(), rule="title-and-number", works=works
                )
        later = _LATER_NUMBER.match(text, mention.end)
        if later and mention.rule.startswith("title") and mention.works:
            works = tuple(
                w for w in mention.works if w.endswith(f"/{mention.year}/{later['number']}")
            )
            if works:
                mention = replace(  # noqa: PLW2901
                    mention, end=later.end(), rule="title-and-number", works=works
                )
        # An unknown title without a number is a foreign law, a purchase order or a slip. It is
        # not reported, but "that Act" must not jump over it to an earlier one.
        if mention.rule == "title-unknown":
            mention.rule = "foreign"
        if mention.title is None:
            work = table.get(mention.works[0]) if len(mention.works) == 1 else None
            if work and work.title:
                mention.title = work.title
            elif mention.rule.startswith(("title", "foreign")):
                spelled = text[mention.start : mention.end].partition("(c")[0]
                cut = spelled.find(mention.year or "\0", 1)
                mention.title = " ".join(spelled[: cut + 4 if cut > 0 else None].split())
        result.append(mention)
    return result


# -- short forms --------------------------------------------------------------------------------


def _initials(title: str) -> str:
    return "".join(w[0] for w in re.findall(r"[A-Za-z]+", title) if w[0].isupper())


def _is_name_for(name: str, mention: _Mention) -> bool:
    """Say whether a defined term names the law itself, not a concept from it."""
    if _MANY_LAWS.search(name):
        return False  # "Information Acts" means several, and this is only the first
    if _CLASS_NAME.search(name):
        return True
    letters = "".join(c for c in name if c.isalpha())
    if sum(c.isupper() for c in letters) < 2 or " " in name.strip(" 0123456789"):
        return False
    initials = _initials(mention.title or "?")
    if letters[0].upper() == initials[:1]:
        return True
    rest = iter(initials)  # "TA" for the Income and Corporation Taxes Act
    return letters.isupper() and all(letter in rest for letter in letters)


def _together(text: str, full: list[_Mention], first: int) -> _Mention | None:
    """Join the Acts in '"Railways Acts" means the Railways Act 1993 and the Railways Act 2005'."""
    members = [full[first]]
    for mention in full[first + 1 : first + _MOST_CANDIDATES]:
        if not _AND_ALSO.fullmatch(text, members[-1].end, mention.start):
            break
        members.append(mention)
    if len(members) == 1 or any(not m.works or m.rule == "foreign" for m in members):
        return None
    works = tuple(dict.fromkeys(w for m in members for w in m.works))
    return _Mention(members[0].start, members[-1].end, "defined", works)


def _aliases(text: str, full: list[_Mention]) -> list[tuple[str, int, _Mention]]:
    """Return (name, where it starts to apply, mention) for each defined short name."""
    found = []
    for index, mention in enumerate(full):
        before = _MEANS.search(text, max(0, mention.start - 100), mention.start)
        # "Act" means the Companies Act 2006, but "director" does not mean the Act.
        if before is None:
            before = _MEANS_BARE.search(text, max(0, mention.start - 100), mention.start)
        if before is None:
            before = _MEANS_TABLE.search(text, max(0, mention.start - 60), mention.start)
        if before and _SEVERAL.search(before["name"]):
            group = _together(text, full, index)
            if group:
                found.append((" ".join(before["name"].split()), -1, group))
                continue
        if before and _is_name_for(before["name"], mention):
            found.append((" ".join(before["name"].split()), -1, mention))
            continue
        limit = full[index + 1].start if index + 1 < len(full) else len(text)
        after = _QUOTED.match(text, mention.end)
        if after is None:
            after = _CALLED.match(text, mention.end)
        bare = None if after else _BARE.match(text, mention.end)
        after = after or bare
        if after and after.end() <= limit and _is_name_for(after["name"], mention):
            found.append((" ".join(after["name"].split()), after.end(), mention))
    defined = {name for name, _, _ in found} | {m["name"] for m in _ANY_QUOTED.finditer(text)}
    for name, stems in _NICKNAMES.get().required.items():
        # "s 98 ERA" after "the Employment Rights Act 1996". Two letters could mean anything.
        if len(name) > 2 and name not in defined:
            found += [
                (name, mention.end, mention)
                for mention in full
                if mention.works and (mention.title or "").rpartition(" ")[0] in stems
            ]
    return found


def _same_class(mention: _Mention, word: str) -> bool:
    if not mention.works:
        return bool(mention.title and re.search(rf"\b{word}\b", mention.title))
    is_act = mention.works[0].partition("/")[0] in _ACT_TYPES
    if word in {"Act", "Measure"}:
        return is_act
    return not is_act and (mention.title is None or word in mention.title or word == "Order")


def _undated(text: str, full: list[_Mention]) -> Iterator[_Mention]:
    """Find "the Insolvency Act" after "the Insolvency Act 1986"."""
    stems: dict[str, list[_Mention]] = {}
    for mention in full:
        title = mention.title or ""
        if mention.works and mention.year and title.endswith(f" {mention.year}"):
            stem = title[:-5]
            known = stems.setdefault(stem, [])
            if stem.count(" ") and all(m.works != mention.works for m in known):
                known.append(mention)
    for match in _find_names(text, stems):
        if _DATED.match(text, match.end()) or _AMERICAN_AFTER.match(text, match.end()):
            continue
        known = [m for m in stems[" ".join(match[0].split())] if m.start < match.start()]
        if known:
            works = tuple(dict.fromkeys(w for m in known for w in m.works))
            yield _Mention(
                match.start(), match.end(), "undated", works, "short",
                known[-1].title, known[-1].year, known[0] if len(known) == 1 else None,
            )  # fmt: skip


def _works_of_name(
    norm: str, principal: dict[str, tuple[str, ...]], table: TitleTable
) -> tuple[str, ...]:
    """Return the laws that a name without a year can mean, those in force if there are any."""
    if norm in principal:
        return tuple(p for t in principal[norm] for p in table.by_title(normalise_title(t)))
    works = table.by_stem(norm)
    return tuple(p for p in works if (w := table.get(p)) and not w.ended) or works


def _without_year(
    text: str, full: list[_Mention], table: TitleTable, defined: set[str]
) -> Iterator[_Mention]:
    """Find "the Data Protection Act" in a British document that never gives the year.

    More than one Act can fit. Then all of them are candidates.
    """
    principal = _NICKNAMES.get().principal
    scottish = _Scottish.of(text)
    dated: dict[str, dict[tuple[str, ...], _Mention]] = {}
    foreign = set()
    for mention in full:
        if mention.rule == "foreign" and mention.title and mention.year:
            foreign.add(normalise_title(mention.title.partition(mention.year)[0]))
        if mention.title and mention.works and mention.year:
            stem = normalise_title(mention.title.removesuffix(mention.year))
            dated.setdefault(stem, {}).setdefault(mention.works, mention)
    for match in _LAW_WORD.finditer(text):
        if _DATED_LATER.match(text, match.end()) or _AMERICAN_AFTER.match(text, match.end()):
            continue
        words = _words_before(text, match.start())
        tail = normalise(match[0].removesuffix("s") if match[0] == "Acts" else match[0])
        best: tuple[int, str] | None = None
        norm = tail
        for start, word, reduced in reversed(words):
            if word[-1] in ".;:" and reduced not in {"no", "etc"}:
                break
            if not reduced:
                continue
            norm = f"{reduced} {norm}"
            bare = word.lstrip("(\"'\u201c\u2018[")
            if bare[:1].isupper() and (norm in dated or norm in principal or table.by_stem(norm)):
                best = (start + len(word) - len(bare), norm)
        if best is None:
            continue
        start, norm = best
        if _GENERAL.search(text, max(0, start - 12), start):
            continue  # "General Data Protection Regulations" is a slip for the EU's Regulation
        name = " ".join(text[start : match.end()].split())
        if (
            norm in foreign
            or name in defined
            or _DEFINED_HERE.match(text, match.end())
            or (norm not in dated and _goes_on_before(text, start))
            or _is_foreign_name(text, start, match.end())
        ):
            continue
        if len(norm.split(" ")) < _LEAST_STEM and match[0] == "Regulations":
            continue
        only: _Mention | None = None
        if norm in dated:
            works = tuple(dict.fromkeys(w for key in dated[norm] for w in key))
            only = next(iter(dated[norm].values())) if len(dated[norm]) == 1 else None
        else:
            works = scottish.add(norm, _works_of_name(norm, principal, table), table)
        if match[0] == "Acts" and norm not in dated:
            works = tuple(dict.fromkeys((*works, *table.by_stem(norm))))
        elif not works or len(works) > _MOST_CANDIDATES:
            continue
        yield _Mention(
            start, match.end(), "without-year", works, "short",
            name if len(works) > 1 else None, only.year if only else None, only,
        )  # fmt: skip


def _find_names(text: str, names: Iterable[str]) -> Iterator[re.Match[str]]:
    """Find any of many names. The cost does not grow with how many there are."""
    by_first: dict[str, list[str]] = {}
    for name in names:
        first = _WORD.search(name)
        if first and first.start() == 0:
            by_first.setdefault(first[0], []).append(name)
    patterns = {
        first: re.compile(
            "(?:"
            + "|".join(
                re.escape(n).replace(r"\ ", r"\s{1,2}")
                for n in sorted(group, key=len, reverse=True)
            )
            + ")(?![A-Za-z0-9])"
        )
        for first, group in by_first.items()
    }
    if not patterns:
        return
    letters = "".join(sorted({first[0] for first in patterns}))
    for word in re.finditer(rf"(?=[{letters}])(?<![A-Za-z0-9]){_WORD.pattern}", text):
        pattern = patterns.get(word[0])
        match = pattern.match(text, word.start()) if pattern else None
        if match:
            yield match


def _short_mentions(text: str, full: list[_Mention]) -> list[_Mention]:
    found: list[_Mention] = []
    by_name: dict[str, tuple[list[int], list[_Mention]]] = {}
    for name, since, mention in _aliases(text, full):
        starts, targets = by_name.setdefault(name, ([], []))
        # A definitions clause covers the whole document, so the first one also looks back.
        starts.append(since if since >= 0 else (mention.start if starts else 0))
        targets.append(mention)
    for match in _find_names(text, by_name):
        name = " ".join(match[0].split())
        starts, targets = by_name[name]
        index = bisect_right(starts, match.start()) - 1
        if index < 0:
            continue
        if _CLASS_NAME.fullmatch(name):
            lead = text[max(0, match.start() - 5) : match.start()]
            follow = text[match.end() : match.end() + 6]
            if not re.search(r"\b(?i:the)\s{1,2}$", lead) or re.match(r"\s(?:of\s)?[12]\d", follow):
                continue
        target = targets[index]
        rule = "foreign" if target.rule == "foreign" else "defined"
        found.append(
            _Mention(match.start(), match.end(), rule, target.works, "short",
                     target.title, target.year, target)
        )  # fmt: skip
    found.extend(_undated(text, full))
    seen: dict[str, dict[tuple[str, ...], _Mention]] = {}
    for mention in full:
        if mention.year and mention.works:
            seen.setdefault(mention.year, {}).setdefault(mention.works, mention)
    for match in _YEAR_SHORT.finditer(text):
        choices = [
            m for m in seen.get(match["year"], {}).values() if _same_class(m, match["class"])
        ]
        earlier = [m for m in choices if m.start < match.start()] or choices
        if not earlier:
            found.append(
                _Mention(match.start("name"), match.end(), "foreign", (), "short",
                         year=match["year"])
            )  # fmt: skip
            continue
        works = tuple(dict.fromkeys(w for m in earlier for w in m.works))
        only = earlier[0] if len(earlier) == 1 else None
        found.append(
            _Mention(match.start("name"), match.end(), "year-short", works, "short",
                     only.title if only else None, match["year"], only)
        )  # fmt: skip
    return found


def _unknown_laws(text: str, _: list[_Mention]) -> list[_Mention]:
    """Find laws this pack cannot name, so that nothing is attached across them."""
    return [_Mention(m.start(), m.end(), "foreign", ()) for m in _UNKNOWN_LAW.finditer(text)]


def _blocks(mention: _Mention, word: str) -> bool:
    """Say whether an unknown law could be the one that "that Act" means."""
    if mention.rule != "foreign":
        return False
    return mention.title is None or re.search(rf"\b{word}\b", mention.title) is not None


def _back_references(text: str, mentions: list[_Mention]) -> list[_Mention]:
    """Resolve "that Act" to the law of that class named last."""
    starts = [m.start for m in mentions]
    found = []
    for match in _BACK.finditer(text):
        for index in range(bisect_left(starts, match.start()) - 1, -1, -1):
            mention = mentions[index]
            if match.start() - mention.end > _BACK_REACH or _blocks(mention, match["class"]):
                break
            if _same_class(mention, match["class"]):
                target = mention.antecedent or mention
                found.append(
                    _Mention(match.start(), match.end(), "back-reference", mention.works, "short",
                             mention.title, mention.year, target)
                )  # fmt: skip
                break
    return found


def _undefined_act(text: str, mentions: list[_Mention]) -> list[_Mention]:
    """Resolve "section 5 of the Act" to the last Act named, if nothing defines "the Act"."""
    if re.search(r"""["\u201c\u2018'](?:the\s{1,2})?Act["\u201d\u2019']""", text):
        return []
    starts = [m.start for m in mentions]
    found = []
    for match in _PROVISION_OF_ACT.finditer(text):
        for index in range(bisect_left(starts, match.start("act")) - 1, -1, -1):
            mention = mentions[index]
            if match.start() - mention.end > _RELATIVE_REACH or _blocks(mention, "Act"):
                break
            if _same_class(mention, "Act"):
                found.append(
                    _Mention(*match.span("act"), "undefined-act", mention.works, "short",
                             mention.title, mention.year, mention.antecedent or mention)
                )  # fmt: skip
                break
    return found


def _all_mentions(text: str, table: TitleTable, country: Land | None) -> list[_Mention]:
    """Return every mention in order, without overlaps. Full references win."""
    mentions = _full_mentions(text, table, country)

    def undated(text: str, mentions: list[_Mention]) -> list[_Mention]:
        if country != "gb" and _BRITISH_NAMED.search(text) is None:
            return []
        defined = {" ".join(m["name"].split()) for m in _ANY_QUOTED.finditer(text)}
        defined |= {" ".join(m[1].split()) for m in _NAME_MEANS.finditer(text)}
        found = list(_without_year(text, mentions, table, defined))
        # Elsewhere "the Companies Act" is that country's own, but "the UK Companies Act" is not.
        return [m for m in found if country == "gb" or _called_british(text, m.start, m.end)]

    for step in (_short_mentions, undated, _unknown_laws, _back_references, _undefined_act):
        taken = [(m.start, m.end) for m in mentions]
        added: list[_Mention] = []
        for mention in sorted(step(text, mentions), key=lambda m: (m.start, -m.end)):
            if not _overlaps(taken, mention) and not (added and mention.start < added[-1].end):
                added.append(mention)
        mentions = sorted((*mentions, *added), key=lambda m: m.start)
    return mentions


# -- putting it together ------------------------------------------------------------------------


def _link(work: str, path: Pairs) -> str:
    """Return the closest page that the site is known to have."""
    if work.partition("/")[0] in {"aep", "aosp", "aip", "apgb"}:
        path = ()  # old Acts number their sections in several ways
    elif path and path[0][0] == "schedule" and len(path) > 1 and path[1][0] not in _IN_SCHEDULE:
        path = path[:1]
    return f"{SITE}{work}/{url_path(path)}".rstrip("/")


def _value(
    mention: _Mention, item: Item | None, table: TitleTable, unsettled: frozenset[str]
) -> ReferenceValue:
    path = item.path if item else ()
    works = mention.works
    tail = url_path(path)
    ids = tuple(f"ukleg:{w}/{tail}" if tail else f"ukleg:{w}" for w in works)
    fields: dict[str, str] = {}
    if item and item.range_with:
        fields["range_with"] = item.range_with
    if works and unsettled.issuperset(works):
        return ReferenceValue(
            jurisdiction="",
            form=mention.form,  # type: ignore[arg-type]
            status="ambiguous",
            pinpoint=path,
            candidates=ids,
            title=mention.title,
            date=mention.year,
            fields=tuple(fields.items()),
        )
    if len(works) == 1:
        work = table.get(works[0])
        if work and work.ended:
            fields["ended"] = "true"
        if work and "/" in works[0].partition("/")[2].rpartition("/")[0]:
            fields["calendar_year"] = work.year or ""
        return ReferenceValue(
            jurisdiction=jurisdiction_of(works[0]),
            form=mention.form,  # type: ignore[arg-type]
            id=ids[0],
            work_id=f"ukleg:{works[0]}",
            pinpoint=path,
            title=mention.title,
            date=work.year if work else mention.year,
            url=_link(works[0], path),
            fields=tuple(fields.items()),
        )
    return ReferenceValue(
        jurisdiction="gb",
        form=mention.form,  # type: ignore[arg-type]
        status="ambiguous" if works else "unresolved",
        pinpoint=path,
        candidates=ids,
        title=mention.title,
        date=mention.year,
        fields=tuple(fields.items()),
    )


def _provisions_after(
    text: str, provisions: list[Provision], starts: list[int], mention: _Mention, stop: int
) -> list[Item]:
    if mention.form in {"named", "short"} and _is_rule_book(mention):
        rule = _BARE_RULE.match(text, mention.end)
        if rule:
            # "CPR 3.4(2)(a), 3.9 and 24.2"
            unit = "rule" if "." in rule["number"] else "part"
            begin = rule.start("number")
            found = find_provisions(f"{unit} {text[begin : min(begin + _LIST_REACH, stop)]}")
            shift = begin - len(unit) - 1
            items = [i for i in after_work(found[0]) if _same_style(i, unit)]
            return [replace(i, start=i.start + shift, end=i.end + shift) for i in items]
    index = bisect_left(starts, mention.end)
    if index == len(provisions):
        return []
    provision = provisions[index]
    gap = text[mention.end : provision.start]
    if len(gap) > 4 or gap.strip(" ,\n\t\r(\u00a0") or ("\n" in gap and "," not in gap):
        return []
    if not provision.items:
        return []
    # "under the 2006 Act, section 5 of this Agreement" is a clause of the agreement.
    if re.match(
        r"\s{1,3}(?:of|to|in|above|below|shall|will)\b", text[provision.end : provision.end + 10]
    ):
        return []
    # "the Bribery Act 2010 and s 7 LGA 1972": the section belongs to what follows.
    if re.match(r"\s[A-Z]{2,6}\s(?:19|20)[0-9]{2}", text[provision.end : provision.end + 14]):
        return []
    return chain_after(text, provisions, index, stop)


def _same_style(item: Item, unit: str) -> bool:
    """Drop the "2" of "CPR 3.4 and 2 other rules", which is no rule number."""
    return unit != "rule" or "." in item.path[0][1]


def _is_rule_book(mention: _Mention) -> bool:
    """Say whether a law holds the rules of a court or tribunal."""
    return bool(mention.works) and (
        mention.works[0] in _WITH_PARTS
        or mention.works[0] in _WITH_ORDERS
        or _RULE_BOOK.search(mention.title or "") is not None
    )


class UKLegislation:
    """Finds UK legislation and links each reference to legislation.gov.uk."""

    spec = ExtractorSpec(
        id="uk.legislation",
        version="1.2.0",
        kinds=frozenset({"citation.legislation", "citation.rule"}),
        locales=frozenset({"en"}),
        relations=frozenset({"citation.antecedent"}),
    )

    def load(self) -> None:
        """Read the data files now, so that the first document is not slow."""
        TITLES.get()
        _NICKNAMES.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Yield one candidate for each provision, or for each law named without one."""
        closed = closed_up(view.text)
        return closed.restore(self._find(closed.text, context.locale))

    def _find(self, text: str, locale: str) -> Iterator[Candidate]:
        table = TITLES.get()
        country = _country(text, locale)
        mentions = _all_mentions(text, table, country)
        if country == "other":
            mentions = _own_acts(text, mentions, locale)
        unsettled = _unsettled(text, mentions) if country == "other" else frozenset[str]()
        provisions = _outside(find_provisions(text), mentions)
        starts = [p.start for p in provisions]
        ends = [p.end for p in provisions]
        used = 0
        spans: list[tuple[int, int]] = []
        last: list[Pairs] = []
        for number, mention in enumerate(mentions):
            if mention.rule != "foreign":
                mention.key = f"m{number}"
        for number, mention in enumerate(mentions):
            following = mentions[number + 1].start if number + 1 < len(mentions) else len(text)
            items = self._attached(text, provisions, ends, mention, used)
            start = items[0].start if items else mention.start
            end = mention.end
            if not items:
                items = _provisions_after(text, provisions, starts, mention, following)
                end = items[-1].end if items else end
                if items:
                    items[0] = replace(items[0], start=start)
            elif items:
                items[-1] = replace(items[-1], end=end)
            used = end
            spans.append((start, end))
            last.append(items[-1].path if items else ())
            if mention.rule != "foreign":
                yield from self._emit(mention, items, start, end, table, unsettled)
        yield from self._relative(text, provisions, mentions, spans, last, table, unsettled)

    @staticmethod
    def _attached(
        text: str, provisions: list[Provision], ends: list[int], mention: _Mention, used: int
    ) -> list[Item]:
        index = bisect_right(ends, mention.start) - 1
        if index < 0 or provisions[index].start < used:
            return []
        if not BEFORE_WORK.fullmatch(text, provisions[index].end, mention.start):
            return []
        return chain_before(text, provisions, index, used)

    @staticmethod
    def _emit(
        mention: _Mention,
        items: list[Item],
        start: int,
        end: int,
        table: TitleTable,
        unsettled: frozenset[str],
    ) -> Iterator[Candidate]:
        links: tuple[Link, ...] = ()
        if mention.antecedent and mention.antecedent.key and mention.antecedent is not mention:
            links = (Link(kind="citation.antecedent", key=mention.antecedent.key),)
        kind = "citation.legislation"
        if _is_rule_book(mention):
            kind = "citation.rule"
        score = SCORES[mention.rule]
        for index, item in enumerate(items or [Item(start, end, ())]):
            yield Candidate(
                kind=kind,
                start=item.start,
                end=item.end,
                value=_value(mention, item, table, unsettled),
                raw_score=score
                if len(mention.works) == 1 and mention.works[0] not in unsettled
                else min(score, 0.4),
                rule_id=mention.rule,
                key=mention.key or None if index == 0 else None,
                links=links,
            )

    def _relative(
        self,
        text: str,
        provisions: list[Provision],
        mentions: list[_Mention],
        spans: list[tuple[int, int]],
        last: list[Pairs],
        table: TitleTable,
        unsettled: frozenset[str],
    ) -> Iterator[Candidate]:
        """Attach "section 175" on its own to the law named shortly before it."""
        # A contract has sections of its own, but hardly ever regulations.
        own = _OWN_SECTIONS.search(text) is not None
        articles = _OTHER_ARTICLES.search(text) is None
        starts = [m.start for m in mentions]
        for nth, provision in enumerate(provisions):
            if provision.unit not in _RELATIVE_UNITS or not provision.items:
                continue
            if provision.unit == "article" and not articles:
                continue
            if own and provision.unit not in {"regulation", "rule"}:
                continue
            if _joined(text, provisions, nth) or not _stands_alone(text, provision, spans):
                continue
            before = provisions[nth - 1] if nth and _joined(text, provisions, nth - 1) else None
            index = bisect_left(starts, provision.start) - 1
            near: list[int] = []
            while index >= 0 and provision.start - mentions[index].end <= _RELATIVE_REACH:
                mention = mentions[index]
                if _blocks(mention, _RELATIVE_CLASS.get(provision.unit, "Act")):
                    break
                if (
                    mention.works
                    and _unit_fits(provision.unit, mention)
                    and all(mentions[n].works != mention.works for n in near)
                ):
                    near.append(index)
                index -= 1
            if not near:
                continue
            mention = mentions[near[0]]
            parent: Pairs = ()
            if provision.unit == "subsection":
                # "Subsection (3)" continues the section named last, whatever else is in reach.
                near = near[:1]
                parent = last[near[0]][:1]
                if not parent or parent[0][0] != "section":
                    continue
            only = len(near) == 1
            target = replace(
                mention,
                rule="relative",
                form="relative",
                works=tuple(dict.fromkeys(w for n in near for w in mentions[n].works)),
                title=mention.title if only else None,
                year=mention.year if only else None,
                antecedent=(mention.antecedent or mention) if only else None,
                key="",
            )
            begin = provision.start
            if before is not None:
                parent = after_work(before)[0].path
            items = after_work(provision, parent)
            if before is not None:
                begin = before.start
                items[0] = replace(items[0], start=begin)
            last[near[0]] = items[0].path
            yield from self._emit(target, items, begin, provision.end, table, unsettled)


def _joined(text: str, provisions: list[Provision], index: int) -> bool:
    """Say whether an Order is read together with the rule after it: "Order 14, rule 1"."""
    if index + 1 >= len(provisions):
        return False
    order, rule = provisions[index], provisions[index + 1]
    return (
        order.unit == "order"
        and rule.unit == "rule"
        and len(order.items) == 1
        and _ORDER_THEN_RULE.fullmatch(text, order.end, rule.start) is not None
    )


def _stands_alone(text: str, provision: Provision, spans: list[tuple[int, int]]) -> bool:
    """Say whether a provision is neither part of a reference nor followed by its own law."""
    place = bisect_right(spans, (provision.start, 1 << 60)) - 1
    if place >= 0 and spans[place][1] > provision.start:
        return False
    if place + 1 < len(spans) and spans[place + 1][0] < provision.end:
        return False
    return not (
        _OTHER_LAW.match(text, provision.end)
        or _FOLLOWED.match(text, provision.end)
        or _HEADING.search(text, max(0, provision.start - 3), provision.start)
    )


def _unit_fits(unit: str, mention: _Mention) -> bool:
    kind = mention.works[0].partition("/")[0]
    if unit == "part":
        return mention.works[0] in _WITH_PARTS
    if unit == "order":
        return mention.works[0] in _WITH_ORDERS
    if unit in {"section", "subsection"}:
        return kind in _ACT_TYPES
    if unit == "rule":
        return _is_rule_book(mention)
    if unit == "article":
        return kind == "eur"
    return kind not in _ACT_TYPES and kind != "eur" and not _is_rule_book(mention)


def _overlaps(taken: list[tuple[int, int]], mention: _Mention) -> bool:
    index = bisect_right(taken, (mention.start, 1 << 60)) - 1
    if index >= 0 and taken[index][1] > mention.start:
        return True
    return index + 1 < len(taken) and taken[index + 1][0] < mention.end


def _outside(provisions: list[Provision], mentions: list[_Mention]) -> list[Provision]:
    """Drop provisions inside a title, such as "Part 2" in an Order's name."""
    spans = [(m.start, m.end) for m in mentions]
    kept = []
    for provision in provisions:
        index = bisect_right(spans, (provision.start, 1 << 60)) - 1
        if index < 0 or spans[index][1] <= provision.start:
            kept.append(provision)
    return kept
