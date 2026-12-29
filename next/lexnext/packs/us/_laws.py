# ruff: noqa: E501, PLR0915, RUF001
"""Statutes, regulations, court rules and constitutions."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from lexnext.scanning import Scanner

from ..homeland import land
from ..shorts import other_meanings
from ..world.titles import title_start
from ._data import (
    STATE_NAMES,
    Law,
    NamedRule,
    act_sections,
    cfr,
    home_forms,
    laws,
    laws_at,
    name_key,
    named_rules,
    squash,
    state_code,
    state_codes,
    state_forms,
    ucc_section,
    usc,
)
from ._ref import Item, Ref, read_sections, section_pinpoint
from ._rules import NUMBER, NUMBER_NEXT, RuleForm, rule_forms

_S = r"[\s\xa0]"
_MARKS = rf"(?:(?:§{{1,2}}|[Ss]ec(?:tion|tions|s)?\b\.?|SECTIONS?|SEC\.|[Pp]arts?\b|[Pp]t\.|¶|\(S\)){_S}*){{0,2}}"

_CODE = re.compile(
    rf"(?=[Tt\d])(?<![\w.$§-])(?:[Tt]itle\s+)?(?P<title>\d{{1,2}}(?:\s?[Aa](?:pp?\.)?)?),?{_S}{{1,3}}(?:of\s+the\s+)?(?:"
    rf"(?P<usc>U\.?\s?S\.?\s?C(?:\.\s?[AS]|[AS])?\b\.?(?:\s?(?:Ann|App)\.)?|United\s+States\s+Code(?:\s+Annotated)?|U\.\s?S\.\s+Code|US\s+Code)"
    rf"|(?P<cfr>C\.?\s?F\.?\s?R\b\.?|Code\s+of\s+Federal\s+Regulations))"
    rf",?{_S}*(?P<mark>{_MARKS})(?=\d)"
)
_TITLE_OF = re.compile(
    r"\s*,?\s*(?:of|,)\s*[Tt]itle\s+(?P<title>\d{1,2})(?:\s*,?\s*(?:of\s+the\s+)?(?P<code>United\s+States\s+Code|U\.\s?S\.\s?C(?:ode|\.)?|Code\s+of\s+Federal\s+Regulations|C\.F\.R\.))?"
)
_PUBLIC_LAW = re.compile(
    r"\b(?:Pub(?:lic|\.)?\s*L(?:aw|\.)?|P\.\s?L\.)\s*(?:Nos?\.\s*)?(?P<congress>\d{2,3})\s?[-–‑]\s?(?P<law>\d{1,4})\b"
    r"(?:,?\s*(?:(?:div(?:ision|\.)\s*[A-Z]+|tit(?:le|\.)\s*[IVXLC]+),?\s*)*(?P<mark>§§?\s*|[Ss]ec(?:tions?|\.)\s*)(?=\d))?"
)
_STAT = re.compile(
    r"(?<![\w.$§-])(?P<volume>\d{1,3})\s+Stat\.?\s*(?:at\s+)?(?:\(\d\)\s*)?(?P<page>\d{1,4}[A-Z]?(?:-\d+)?)\b"
)
_FED_REG = re.compile(
    r"(?<![\w.$§-])(?P<volume>\d{1,3})\s+(?:Fed\.?\s?Reg\.?|F\.\s?R\.(?!\s?D)|FR|Federal\s+Register)\s*(?:at\s+)?(?P<page>\d{1,3},\d{3}|\d{1,6})\b"
)
_ORDER = re.compile(
    r"\b(?:Executive\s+Order|Exec\.\s+Order|E\.\s?O\.)\s*(?:Nos?\.\s*)?(?P<number>1?\d,?\d{3}(?:-[A-Z])?)\b"
)

_GUIDELINES = re.compile(
    r"\b(?:U\.?\s?S\.?\s?S\.?\s?G\.?|(?:U(?:nited\s+States|\.\s?S\.)\s+)?Sentencing\s+Guidelines(?:\s+Manual)?)\s*(?:§§?|[Ss]ections?)\s*"
    r"(?P<number>\d[A-Z]\d{1,2}\.\d{1,2})(?P<subs>(?:\([A-Za-z0-9]{1,3}\))*)"
)
#: What every session law holds: "ch. 27", "c. 12".
_SESSION_CHAPTER = Scanner(r"(?=[Cc])(?:[Cc]h(?:apter|ap\.|\.)|[Cc]\.)\s*\d")
_SESSION = re.compile(
    r"(?=[A-Zc])(?:(?P<words>(?:\b(?:[A-Z][A-Za-z]{1,12}\.?\s|(?:[A-Z]\.\s?){1,2})){0,2})(?:(?:Private|Public|Session|Pub\.|Priv\.|Sess\.|Gen\.)\s+)?\b(?:Laws?|L\.|Acts?|Stats\.)\s*(?:of\s+)?(?P<year>1[789]\d\d|20\d\d),?\s*(?:[Cc]h(?:apter|ap\.|\.)|[Cc]\.)\s*(?P<chapter>\d{1,4})\b"
    r"|\b[Cc]h(?:apter|ap\.|\.)\s*(?P<chapter2>\d{1,4})\s*,?\s*(?:of\s+(?:the\s+)?)?(?P<words2>(?:\b[A-Z][A-Za-z]{1,12}\.?\s){0,2}?)(?:(?:Private|Public|Session|General|Special|Local)\s+)?(?:Laws?|Acts?)\s*,?\s*(?:of\s+(?:[A-Z][a-z]+\s*,?\s+(?:of\s+)?)?)?(?P<year2>1[789]\d\d|20\d\d)\b)"
)
_ROMAN = "X{0,2}(?:IX|IV|V?I{0,3})"
_ORDINALS = [
    "First",
    "Second",
    "Third",
    "Fourth",
    "Fifth",
    "Sixth",
    "Seventh",
    "Eighth",
    "Ninth",
    "Tenth",
    "Eleventh",
    "Twelfth",
    "Thirteenth",
    "Fourteenth",
    "Fifteenth",
    "Sixteenth",
    "Seventeenth",
    "Eighteenth",
    "Nineteenth",
    "Twentieth",
    "Twenty-First",
    "Twenty-Second",
    "Twenty-Third",
    "Twenty-Fourth",
    "Twenty-Fifth",
    "Twenty-Sixth",
    "Twenty-Seventh",
]
_AMENDMENT = re.compile(
    r"\bAmendments?\b(?!\s+(?:to\s+(?!the\s+(?:United\s+States|U\.S\.|US|[Ff]ederal)\s+Constitution)"
    r"(?:the\s+|this\s+|that\s+|such\s+)?[A-Z]|and Restated|No\b))"
    r"(?:\s+to\s+the\s+(?:United\s+States|U\.S\.|US|[Ff]ederal)\s+Constitution\b)?"
)
_WHICH = re.compile(
    rf"\b(?P<which>{'|'.join(sorted(_ORDINALS, key=len, reverse=True))}|\d{{1,2}}(?:st|nd|rd|d|th))\s+$"
)
_CONSTITUTION = re.compile(
    r"Const(?:itution|\.)?,?\s*(?:of\s+[A-Z]\w+,?\s*)?"
    rf"(?P<unit>[Aa]rt(?:icle|s)?\b\.?|[Aa]mend(?:ment|ts?|s)?\b\.?|A[mr]n?dts?\b\.?)\s*(?P<number>{_ROMAN}|\d{{1,2}})\b(?P<rest>(?:\s*,\s*(?:§§?|[Ss]ec(?:tion|\.)?|[Cc]l(?:ause|\.)?|[Pp]ar\.)\s*\d{{1,3}}(?:\([a-z0-9]\))*)*)"
)
_WHO = re.compile(
    r"(?:\b(?:U\.\s?S\.|United States|US|(?:[A-Z][a-z]{1,6}\.\s?|[A-Z]\.\s?){1,2}))\s?$"
)
_ARTICLE = re.compile(
    r"\bArt(?:icle|\.)\s+(?P<number>VII|VI|IV|V|I{1,3})\b(?P<rest>(?:\s*,\s*(?:§§?|[Ss]ec(?:tion|\.)?|[Cc]l(?:ause|\.)?)\s*\d{1,2})*)(?!\s+(?:of|to)\s+(?!the\s+(?:United|Const|U\.)))"
)
_STEP = re.compile(r"(§§?|[Ss]ec(?:tion|\.)?|[Cc]l(?:ause|\.)?|[Pp]ar\.)\s*(\d{1,3})")

_RULE_SETS = {
    "civil": ("Civil", "civil procedure|civ p|r civ p|frcp|civil rules"),
    "crim": ("Crim", "criminal procedure|crim p|frcrp|criminal rules"),
    "evid": ("Evid", "evidence|evid|fre"),
    "app": ("App", "appellate procedure|app p|frap"),
    "bankr": ("Bankr", "bankruptcy procedure|bankr p|frbp|bankruptcy rules"),
}
_FEDERAL_SET = Scanner(
    r"(?:\bFed(?:eral|\.)?\s?R(?:ules?|\.)?\s?(?:of\s+)?(?P<short>Civ(?:il|\.)?|Crim(?:inal|\.)?|Evid(?:ence|\.)?|App(?:ellate|\.)?|Bankr(?:uptcy|\.)?)"
    r"\s?(?:P(?:rocedure|roc\.|\.)?)?|\b(?P<letters>FRCP|FRCrP|FRE|FRAP|FRBP)\b|\bF\.\s?R\.\s?(?P<dotted>C\.\s?P|E|A\.\s?P|Cr\.\s?P)\b\.?)"
)
_SET_NAME = re.compile(
    r"\s*,?\s*(?:of\s+the\s+|of\s+)?(?P<name>(?P<where>Federal|F(?:ed|\.)\.?|[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)?\s*(?:Rules|R\.)\s*(?:of\s+)?(?P<short>Civ(?:il|\.)|Crim(?:inal|\.)|Evid(?:ence|\.)|App(?:ellate|\.)|Bankr(?:uptcy|\.))\s*(?:P(?:rocedure|roc\.|\.))?)"
)
_FILING = re.compile(r"\s*\.?(?:\d\s*)?\.?(?:Stat|Stmt)(?:s|ements?)?\b")
_KIND_BEFORE = re.compile(r"\b(Trial|Civil|Criminal|Evidence|Evidentiary|Appellate|Bankruptcy)\s+$")
_BEFORE_SET = re.compile(r"\s*,?\s*(?:\(\s*|of\s+(?:the\s+)?)?")
_RULE = Scanner(r"\b(?:Rules?|RULES?)[\s\xa0]*(?=\d|[A-Z]\d{2})")
_COURT_RULE_NUMBER = re.compile(r"\d{1,2}(?:\.\d{1,2})?|[1-9]\d{3}|\d{3}|1\d{3}-\d")

_REGULATION = Scanner(
    r"\bREG(?:ULATION)?\s+[A-Z][A-Z-]{0,3}\b|\bReg(?:ulations?|\.)\s+(?P<letter>[A-Z](?:[-‑–]?(?:[A-Z]{1,3}|[0-9]))?)\b(?![.']\w|[I]{0,2}/\d)"
)
_MORE_LETTERS = re.compile(
    r"\s*,?\s*(?:,|and|or)\s*(?P<letter>[B-HJ-Z]{1,2})\b(?![.'’&-]?\w|\.\w|\s[A-Z])"
)
_OF_REGULATION = Scanner(
    r"\s+(?:of|under)\s+(?:the\s+SEC['’]s\s+)?(?P<name>Regulation\s+[A-Z]{1,2}(?:[-‑–][A-Z])?)\b"
)
_BARE_CFR = re.compile(r"(?=[§2])(?<![\w.§$/-])(?:§\s?)?(?=2[3-7]\d\.\d{1,3}[a-z]{1,2}\d?-\d)")
_SCHEDULE_ITEM = Scanner(
    r"\bItems?\s+(?P<item>\d{1,2})(?P<subs>(?:\([a-z0-9]{1,3}\))*)\s+(?:of|to|in)\s+(?:the\s+)?Schedule\s+(?P<name>14A|14C|13D|13G|TO|13E-3|14D-9)\b"
)
_SCHEDULES = {
    "14A": "14a-101",
    "14C": "14c-101",
    "13D": "13d-101",
    "13G": "13d-102",
    "TO": "14d-100",
    "13E-3": "13e-100",
    "14D-9": "14d-101",
}
_ITEM = Scanner(r"\bItems?\s+(?=\d{3,4})")
_TREASURY = re.compile(
    r"\b(?:(?:Final|Temporary|Proposed|Temp\.|Prop\.)\s+)?(?:United\s+States\s+|U\.S\.\s+)?Treas(?:ury|\.)\s*(?:Department\s+)?Reg(?:ulations?|s?\.)?\s*,?\s*(?:§§?\s*|[Ss]ec(?:tions?|\.)\s*)?(?=\d)"
)
_FAR = re.compile(
    r"\b(?P<which>DFARS?|FAR|GSAR|HHSAR|NFS)\s+(?:(?:[Cc]lauses?|[Ss]ubparts?|[Pp]arts?|§)\s*)?(?=\d{1,4}\.\d)"
)
_FAR_ALONE = Scanner(
    r"\b(?:FAR|DFARS)\b(?=\s+(?:and|or|clauses?|provisions?|requirements?|regulations?|[Ss]upplement|flow)\b|[.,;)])"
)
_RULE_END = Scanner(
    r"\b(?:Rules?|Regulations?|Guides?|Standards|Programs?|Manual|Supplement|List)\b(?!\s+[A-Z0-9][A-Z0-9-]*\b)"
)
_FAR_START = {
    "FAR": (1, 99),
    "DFAR": (201, 299),
    "DFARS": (201, 299),
    "HHSAR": (301, 399),
    "GSAR": (501, 599),
    "NFS": (1801, 1899),
}

_ANCHOR = Scanner(
    r"(?=[ASas§])(?:§§?[\s\xa0]*|\b(?:[Ss]ections?|[Ss]ecs?\.|SECTIONS?|SEC\.)[\s\xa0]+(?=\d)|\b[Ss]ections?(?=\d{1,5}[A-Za-z]{0,3}\()|\b(?:[Aa]rt(?:icles?|s?\.))\s+(?=\d))"
)
_OF = re.compile(
    r"\s*(?:,?\s*as\s+amended,?|,?\s*respectively,?)?\s*(?:,\s*)?(?:of\s+(?:[Tt]itle|[Ss]ubtitle|[Pp]art|[Cc]hapter)\s+(?:[IVXLC]+|[A-Z]|\d{1,3})\s+)?(?:(?:of|under|to|in|promulgated\s+under|or\s+any\s+successor\s+provision\s+of)\s+)?(?:the\s+|said\s+|such\s+|that\s+)?(?P<extra>(?:United\s+States|U\.S\.|[Ff]ederal|amended|applicable|current)\s+)?",
    re.IGNORECASE,
)
_UNDER = re.compile(
    r"\s*,?\s*(?:(?:promulgated|issued|adopted|as\s+promulgated)\s+)?(?:by\s+the\s+(?:SEC|Commission)\s+)?(?:under|of|pursuant\s+to)\s+(?:the\s+|such\s+)?(?P<extra>(?:United\s+States|U\.S\.|[Ff]ederal)\s+)?",
    re.IGNORECASE,
)
_INNER = re.compile(
    r"(?P<whole>\b(?:[Ss]ub(?:section|division|paragraph)|[Ss]ubd\.|[Pp]ara(?:graph|\.)|[Cc]lause)s?\s+(?P<label>\(?[A-Za-z0-9]{1,3}\)?(?:\([A-Za-z0-9]{1,3}\))*)\s+of\s+(?:the\s+)?)$"
)
_WORDS = Scanner(
    r"(?:\b(?P<unit>[Tt]itle|[Ss]ubtitle|[Cc]hapter|[Aa]rticle|[Pp]art|[Ss]ubchapter)\s+(?P<number>[IVXLC]+|[A-Z](?=\sof)|\d{1,3}[A-Z]?)\b(?:\s+of\s+[Tt]itle\s+(?P<title>\d{1,3}[A-Z]?)\b)?)"
)

_LAW_END = Scanner(
    r"\b(?:Acts?|ACTS?|Codes?|CODES?|Laws?|LAWS?|Amendments|AMENDMENTS|Statutes|STATUTES|Restatement)\b(?:\s+(?:of|OF)\s+(?:1[789]|20)\d\d\b|,?\s+for\s+Fiscal\s+Years?\s+\d{4}(?:\s+and\s+\d{4})?|,\s+(?:19|20)\d\d\b)?(?:\s+of\s+(?:the\s+State\s+of\s+)?[A-Z][a-z]+\b)?"
)
_POSTAL = re.compile(r"[A-Z]{2}(?=\s)")
_FULL_NAMES = {code: name for name, code in STATE_NAMES.items()}
_LAW_START = re.compile(r"[^\s,;()\[\]“”\"—'‘’][^\s,;()\[\]“”\"—]*")
_ACRONYM = re.compile(
    r"\b(?:[A-Z]{3,6}|Sarbanes-Oxley|Dodd-Frank|Gramm-Leach-Bliley|Hart-Scott-Rodino)\b"
)
_ACRONYMS = frozenset(
    [
        "ERISA",
        "HIPAA",
        "HITECH",
        "FCPA",
        "COBRA",
        "FMLA",
        "FLSA",
        "RICO",
        "CERCLA",
        "RCRA",
        "FDCA",
        "FFDCA",
        "TSCA",
        "NEPA",
        "FERPA",
        "COPPA",
        "GLBA",
        "FCRA",
        "TILA",
        "RESPA",
        "ECOA",
        "FDCPA",
        "TCPA",
        "ADEA",
        "NLRA",
        "LMRA",
        "LMRDA",
        "FISA",
        "PSLRA",
        "SLUSA",
        "CAFA",
        "DMCA",
        "USERRA",
        "FIRREA",
        "FATCA",
        "FIRPTA",
        "EMTALA",
        "DGCL",
        "CCPA",
        "CPRA",
        "AEDPA",
        "PLRA",
        "IDEA",
        "FOIA",
        "VAWA",
        "IGRA",
        "FIFRA",
        "FTCA",
        "IRC",
        "GINA",
        "OSHA",
        "SSA",
        "FICA",
        "FUTA",
        "DRULPA",
        "ULPA",
        "UCC",
        "UCMJ",
        "FACTA",
        "CFAA",
        "ECPA",
        "INA",
        "APA",
        "ADA",
        "SOX",
        "ACA",
        "Sarbanes-Oxley",
        "Dodd-Frank",
        "Gramm-Leach-Bliley",
        "Hart-Scott-Rodino",
    ]
)
#: Short forms that also mean something else. They need a section, or a definition in the text.
_UNSURE = frozenset(
    [
        "IDEA",
        "INA",
        "APA",
        "ADA",
        "SOX",
        "ACA",
        "FICA",
        "FUTA",
        "FISA",
        "OSHA",
        "GINA",
        "IRC",
        "UCMJ",
        "ULPA",
        "ECPA",
        "CPRA",
        "SSA",
    ]
)
_DEFINED_AFTER = re.compile(
    r"[^();]{0,90}?\(\s*(?:[^()“”\"']{0,40}?)(?:the|The|such|as)?\s*[“\"'‘]+\s*(?P<alias>[A-Z0-9][^“”\"'’‘()]{1,48}?)\s*[”\"'’]+"
)
_DEFINED_BEFORE = re.compile(
    r"[“\"]\s*(?P<alias>[A-Z0-9][^“”\"()]{1,48}?)\s*[”\"]\s*(?:shall\s+|will\s+)?(?:means?|refers?\s+to|is\s+defined\s+as|has\s+the\s+meaning)\b[\s:,]*(?:the\s+)?(?:(?:United\s+States|U\.\s?S\.|[Ff]ederal)\s+)?$"
)
_LAW_ALIAS = re.compile(
    r"\b(?:Acts?|ACT|Codes?|CODE|Laws?|Statutes?|Rules|Regulations?|Amendments)\b|^[A-Z][A-Z&.-]{1,9}$"
)
_NOT_LAW_ALIAS = re.compile(
    r"\b(?:Agreement|Company|Party|Parties|Effective|Date|Plan|Section|Order|Affiliate|Claims?)\b"
)
_NAME_THEN_CITE = re.compile(
    r"(?P<name>[A-Z][\w’'&.-]*(?:\s+(?:(?:of|and|the|for|in|to|on|&)\s+)*[A-Z][\w’'&-]*){0,12}\s+(?:Act|Law|Statute|Code)(?:\s+of\s+\d{4})?)(?:,?\s+as\s+amended)?,?\s*[(\[]?$"
)
_OFFERING = Scanner(
    r"\b(?:[Rr]egistration\s+[Ss]tatement|Rule\s+(?:144A?|158|424|430A)\s+under\s+the\s+Act|Securities\s+Exchange\s+Act)\b"
)
#: Names of acts that both the United States and the United Kingdom have.
_SHARED = frozenset(
    [
        "foia",
        "freedom of information act",
        "copyright act",
        "bankruptcy act",
        "clean air act",
        "patent act",
        "patents act",
    ]
)
_WORLD_KNOWN = re.compile(
    r"\b(?:FCPA|FATCA|FIRPTA|ERISA|HIPAA|DMCA|CCPA|COPPA|GLBA|Sarbanes|Dodd|Gramm|Hart-Scott|Foreign\s+Corrupt|USA\s+PATRIOT"
    r"|Foreign\s+Account\s+Tax|Securities\s+Exchange\s+Act|Internal\s+Revenue\s+Code|Uniform\s+Commercial\s+Code"
    r"|Bankruptcy\s+Code|Foreign\s+Sovereign|Trust\s+Indenture|Digital\s+Millennium|Trading\s+with\s+the\s+Enemy"
    r"|International\s+Emergency\s+Economic)\b"
)
"""American laws that contracts all over the world name, and that no other country has."""
_WITH_YEAR = re.compile(r"\bof\s+(?:1[789]|20)\d\d$")
_AMERICAN_AFTER = re.compile(
    r"\s*(?:,?\s*(?:of|in)\s+(?:the\s+)?|\(\s*(?:the\s+)?)(?:United\s+States|U\.\s?S\.|USA?\b)"
)
_AMERICAN_BEFORE = re.compile(
    r"\b(?:United\s+States|U\.\s?S\.|USA?|American?|Federal)(?:['\u2019]s?)?\s+(?:[Ff]ederal\s+)?$"
)
_NUMBER_OF_YEAR = re.compile(r",?\s+(?:\(?No\.?\s*)?\d{1,3}\s+of\s+(?:19|20)\d\d\b")
_US_CODE_NEXT = re.compile(r"[^.;]{0,30}?\d+\s*U\.?\s?S\.?\s?C")
_BRITISH_YEAR = re.compile(r"\s(?P<year>(?:1[6-9]|20)\d\d)\b(?!-\d)")
_AMERICAN = Scanner(r"U\.\s?S\.|United\s+States|C\.F\.R|\bDelaware\b|\bNew\s+York\b")
_CHAIN = re.compile(
    r"(?:\s*,?\s*(?:and/or|and|or|,)\s*(?:[Ss]ections?|SECTIONS?|§§?|[Tt]itle|TITLE|[Pp]art|[Ss]ubtitle|[Cc]hapter)\s*"
    r"(?:\d[\w.-]*|[IVXLC]+\b)(?:\([A-Za-z0-9]{1,4}\))*)+"
)
_BACK = re.compile(
    r"\s*(?P<said>of\s+(?:said|such|that)\s+(?:Act|Code|Law|Statute)\b)|\s*,?\s*(?:thereof|thereunder)\b"
)
_CONTRACT = re.compile(r"\b(?:Agreement|Lease|Indenture|Plan|Note|Contract|Guaranty)\b")
_WHOLE_TITLE = Scanner(
    r"\b[Tt]itle\s+(?P<title>\d{1,2}),?\s+(?:of\s+)?(?:the\s+)?(?:United\s+States\s+Code|U\.\s?S\.\s?C(?:ode\b|\.))"
)
_LAND = re.compile(
    r"\s*,?\s*(?:(?:in|of)\s+)?(?:Township\b|Twp\b|TIN\b|T\.?\s?\d+\s?[NS]?\b|Block\s+\d|Range\b)"
)
_IN_EFFECT = re.compile(
    r"\s*,?\s*(?:as\s+)?(?:the\s+same\s+(?:may\s*,?\s*)?|may\s*,?\s*)?(?:(?:from\s+time\s+to\s+time|at\s+any\s+time)\s*,?\s*)?(?:be\s+)?(?:enacted\s+and\s+|amended\s+and\s+|then\s+)?(?:adopted\s+and\s+)?(?:in\s+(?:full\s+force\s+and\s+)?effect(?:\s+from\s+time\s+to\s+time)?|as\s+enacted|as\s+adopted)\s+in\s+the\s+(?:State|Commonwealth)\s+of\s+(?P<state>[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)"
)
_SAME = re.compile(r"\b(?:the|such|said|The|Such|THE)\s+$")
_NEAR = 24
_HOME_AFTER = re.compile(r"(?P<name>[A-Z][\w.]*(?:\s(?:(?:of|and|&)\s)?[A-Z][\w.]*){0,5})")
_HOME_BEFORE = re.compile(
    r"(?P<name>\b[A-Z][\w.]*(?:,?\s(?:(?:of|and|&)\s)?[A-Z][\w.]*){0,5}),?[\s\xa0]*$"
)
_NEXT_SECTION = re.compile(r"\s*,?\s*(?:§|(?:[Ss]ections?|[Aa]rt(?:icles?|s?\.))\s\d)")
_CODE_SECTION = re.compile(r"\s+(?:[Ss]ections?\s|§§?\s?)\s*\d{2,4}[A-Z]?\b(?!\.\d)")
_PART_OF_NAME = re.compile(
    r"\b(?!(?:Under|See|The|Any|With|Pursuant|Of|To|In|By|And|Or|Per)\s)[A-Z][\w.&’']*\s+$"
)

_ISLANDS = {
    "gu": re.compile(r"\bGuam\b|\bG\.?C\.?A\.\s*§|\bGCA\s*§"),
    "mp": re.compile(r"\bNorthern\s+Mariana\b|\bCNMI\b"),
}
_CONGRESS_NOW = 60
"""Federal laws are cited by the number of the Congress since the 60th, in 1907."""
_COMMENCING = Scanner(
    r"\b(?P<unit>Title|Chapter|Article|Part|Division)\s(?P<number>\d{1,3}(?:\.\d{1,3})?|[IVX]{1,5})\s\(commencing\swith\s(?:Section|§)\s?(?P<section>\d{1,6}(?:\.\d{1,3})?)\)"
    r"(?:,?\sof\s(?:Title|Chapter|Article|Part|Division)\s[\dIVX.]{1,6}){0,4},?\sof\sthe\s(?:California\s)?(?P<name>[A-Z][a-z]+(?:\s(?:and\s)?[A-Z][a-z]+){0,3})\sCode\b"
)
"""Only California writes "Title 7 (commencing with Section 92) of the Penal Code"."""
_STATE_AMENDMENT = Scanner(
    r"\bArticles?\s(?P<number>\d{1,3}|[IVXLC]{1,7})\sof\sthe\s(?:Articles\sof\s)?Amendments?\s(?:to|of)\sthe\s(?:Constitution\sof\s(?:the\s(?:Commonwealth|State)\sof\s)?(?P<after>[A-Z][a-z]+)|(?P<before>[A-Z][a-z]+)(?:\sState)?\sConstitution)\b"
)
_FAR_PART = Scanner(r"\bFAR\s(?:[Pp]art|PART)\s(?P<part>[1-9]\d?)\b(?!\.\d)")
_SHORT_FORM = 4
"""Codes with fewer letters, such as OS and AS, are words and labels too."""
_MICHIGAN_ACT = Scanner(
    r"(?<![\w.])(?P<year>(?:18|19|20)\d\d)\s(?:P\.\s?A\.|PA)\s(?P<number>[1-9]\d{0,2})\b(?![-/.]\d)"
)
_WASHINGTON = Scanner(
    r"\b(?P<unit>[Cc]hapters?|CHAPTERS?|[Tt]itles?|TITLES?)\s(?P<number>\d{1,2}[A-Z]?(?:[.-]\d{1,3}[A-Z]?)?)\s(?P<code>RCW|WAC)\b"
)
_CODE_FIRST = Scanner(
    r"\b(?P<name>Government|Vehicle|Labor|Education|Civil|Penal|Public Contract|Public Resources"
    r"|Health and Safety|Business and Professions|Revenue and Taxation|Water|Corporations)\sCode\s(?=(?:[Ss]ections?|§§?)\s?\d)"
)
"""``Government Code Sections 53243 and 53244``. California cites its codes in this way."""
_CALIFORNIA = re.compile(r"\b(?:California|Cal\.|Calif\.|CA\s9\d{4})")
_CALIFORNIA_ALONE = re.compile(r"[1-9]\d{3,4}\b(?!-)")
"""Texas has a Government Code too, whose sections are written 552.001."""
_ESIGN = Scanner(r"\bE-?SIGN\s+Act\b(?:\s+of\s+2000\b)?")
_OTHER_CODES = re.compile(r"\bTex(?:as|\.)")
_BARE = re.compile(r"[^\w]")
_NATIONAL = {
    "15:77a": "230",
    "15:78a": "240",
    "15:80a-1": "270",
    "15:80b-1": "275",
    "15:77aaa": "260",
}
_OLD_BANKRUPTCY = "/us/act/1898-07-01/ch541"
#: Where the subchapters that contracts name begin.
_SUBCHAPTERS = {
    "C": "301",
    "F": "501",
    "J": "641",
    "K": "701",
    "L": "801",
    "M": "851",
    "N": "861",
    "S": "1361",
}
_FAMOUS = {
    "1981": "42",
    "1982": "42",
    "1983": "42",
    "1985": "42",
    "1986": "42",
    "1988": "42",
    "2254": "28",
    "2255": "28",
    "1292": "28",
    "1331": "28",
    "1332": "28",
    "1404": "28",
    "1441": "28",
    "1447": "28",
}


@dataclass(slots=True, eq=False)
class LawMention:
    """The name of an act or code in the text."""

    start: int
    end: int
    laws: tuple[Law, ...]
    rule: str
    score: float
    used: bool = False


def _names_state(words: str) -> bool:
    """Whether the name of a state code says which state."""
    key = name_key(words)
    return any(re.search(rf"\b{s}\b", key) for s in STATE_NAMES) or bool(
        state_code(words.split(maxsplit=1)[0])
    )


_PLAIN_NEXT = frozenset(
    [
        "Section",
        "Sections",
        "Title",
        "Titles",
        "Rule",
        "Rules",
        "Article",
        "Chapter",
        "Part",
        "Subtitle",
        "Regulations",
        "Compliance",
    ]
)


def _is_label(text: str, mention: LawMention) -> bool:
    """Return a mention that names itself or something else: ``"ERISA" means``, ``ERISA Affiliate``."""
    before, after = (
        text[max(0, mention.start - 2) : mention.start],
        text[mention.end : mention.end + 24],
    )
    if (
        before[-1:] in ("“", '"', "‘", "'", "(")
        and before != "''"
        and after[:1] in ("”", '"', "’", "'", ")")
    ):
        return True
    follows = re.match(r" ([A-Z][a-z]+(?!\w| Act\b))", after)
    if (
        follows
        and mention.rule == "act.name"
        and follows[1] in ("Notification", "Notice", "Statement")
    ):
        return False
    return bool(follows and follows[1] not in _PLAIN_NEXT)


class Laws:
    """All references to written law in one text."""

    def __init__(self, text: str, *, opinion: bool, home: str = "", locale: str = "") -> None:
        self.land = None if opinion else land(text, locale)
        self.region = locale.replace("_", "-").rpartition("-")[2].lower()
        self.others = other_meanings(text)
        self.home = home
        self.text = text
        self.opinion = opinion
        self.refs: list[Ref] = []
        self.enacted: str | None = None
        self.taken: list[tuple[int, int]] = []
        self.spans: list[tuple[int, int]] = []
        self.mentions: list[LawMention] = []
        self.foreign: set[str] = set()
        self.unclear: set[int] = set()
        self.defined: dict[str, tuple[Law, ...]] = {}
        self._codes()
        self._numbered()
        self._constitutions()
        self._names()
        self._state_numbers()
        self._definitions()
        self._aliases()
        self._agency_rules()
        self._court_rules()
        self._sections()
        self._whole_acts()
        self._codes_of_states()
        self._bare()
        for ref in self.refs:
            if (
                self.enacted
                and (ref.work_id or "").endswith("us-ucc")
                and "enacted_in" not in ref.fields
            ):
                self._enacted(ref, self.enacted)
        self.refs.sort(key=lambda r: (r.start, -r.end))

    # -- helpers

    def _free(self, start: int, end: int) -> bool:
        i = bisect_right(self.taken, (start, 1 << 60))
        if i and self.taken[i - 1][1] > start:
            return False
        return i == len(self.taken) or self.taken[i][0] >= end

    def _put(self, ref: Ref) -> bool:
        while ref.end > ref.start and self.text[ref.end - 1].isspace():
            ref.end -= 1
        if (
            (ref.work_id or "").endswith("us-ucc")
            and len(ref.jurisdiction) > 2
            and "enacted_in" not in ref.fields
        ):
            self._enacted(ref, ref.jurisdiction)
        if not self._free(ref.start, ref.end):
            return False
        self.taken.insert(bisect_left(self.taken, (ref.start, ref.end)), (ref.start, ref.end))
        ref.reach = ref.end
        self.refs.append(ref)
        return True

    def _usc_ref(
        self, start: int, end: int, title: str, item: Item, rule: str, form: str = "full"
    ) -> Ref:
        ref = Ref(start, end, "legislation", rule, form=form)
        fill_usc(ref, title, item.number, item.subs)
        return ref

    def _cfr_ref(self, start: int, end: int, title: str, item: Item, rule: str) -> Ref:
        ref = Ref(start, end, "legislation", rule)
        fill_cfr(ref, title, item.number, item.subs)
        return ref

    # -- US Code and CFR

    def _codes(self) -> None:
        text = self.text
        for m in _CODE.finditer(text):
            items = read_sections(text, m.end())
            if not items:
                continue
            title = re.sub(r"\W|pp?$", "", m["title"]).lower().replace("ap", "a")
            federal = m["usc"] is not None
            for i, item in enumerate(_split(items, title) if federal else items):
                start = m.start() if i == 0 else item.start
                if federal and i and not item.relative and item.number not in usc().get(title, {}):
                    break
                make = self._usc_ref if federal else self._cfr_ref
                ref = make(
                    start,
                    _et_seq(text, item.end),
                    title,
                    item,
                    "usc.cite" if federal else "cfr.cite",
                )
                if i and not item.relative and item.joined in ("-", "through", "to", "thru"):
                    ref.fields["range"] = "end"
                if federal and "exists" in ref.fields:
                    ref.raw_score = 0.9
                self._put(ref)

    def _island(self) -> str:
        """Return the territory whose public laws "P.L. 31-07" means, or an empty string."""
        region = self.region if self.region in ("gu", "mp") else ""
        named = [code for code, pattern in _ISLANDS.items() if pattern.search(self.text)]
        return f"us-{region or named[0]}" if region or len(named) == 1 else ""

    def _numbered(self) -> None:
        text = self.text
        island = self._island()
        for m in (
            _PUBLIC_LAW.finditer(text) if "Pub" in text or "P.L" in text or "P. L" in text else ()
        ):
            if island and int(m["congress"]) < _CONGRESS_NOW:
                ref = Ref(m.start(), m.end("law"), "legislation", "public_law", jurisdiction=island)
                ref.status, ref.title = "unresolved", f"P.L. {m['congress']}-{m['law']}"
                self._put(ref)
                continue
            work = f"/us/pl/{m['congress']}/{m['law']}"
            url = (
                f"https://www.govinfo.gov/link/plaw/{m['congress']}/public/{m['law']}"
                if int(m["congress"]) > 103
                else None
            )
            items = read_sections(text, m.end()) if m["mark"] else []
            end = m.end("law")
            for i, item in enumerate(items):
                ref = Ref(
                    m.start() if not i else item.start,
                    item.end,
                    "legislation",
                    "public_law.section",
                )
                self._act_section(ref, (Law("", work, "us", "", "", ""),), item)
                ref.url = ref.url or url
                self._put(ref)
            if not items:
                ref = Ref(m.start(), end, "legislation", "public_law", url=url)
                ref.id = ref.work_id = f"uslm:{work}"
                self._put(ref)
        for m in _STAT.finditer(text) if "Stat" in text else ():
            ref = Ref(m.start(), m.end(), "legislation", "stat")
            ref.id = ref.work_id = f"uslm:/us/stat/{m['volume']}/{m['page']}"
            if int(m["volume"]) > 64:
                ref.url = f"https://www.govinfo.gov/link/statute/{m['volume']}/{m['page']}"
            self._put(ref)
        for m in (
            _FED_REG.finditer(text)
            if "Reg" in text or "FR" in text or "F.R" in text or "F. R" in text
            else ()
        ):
            page = m["page"].replace(",", "")
            ref = Ref(m.start(), m.end(), "legislation", "fed_reg")
            ref.id = ref.work_id = f"uslm:/us/fr/{m['volume']}/{page}"
            ref.url = f"https://www.govinfo.gov/link/fr/{m['volume']}/{page}"
            self._put(ref)
        for m in (
            _GUIDELINES.finditer(text)
            if "Guidelines" in text or "S.G" in text or "S. G" in text
            else ()
        ):
            ref = Ref(m.start(), m.end(), "rule", "sentencing_guideline")
            subs = tuple(re.findall(r"\(([^()]+)\)", m["subs"]))
            ref.work_id = "uslm:/us/ussg"
            ref.id = f"{ref.work_id}/s{m['number']}" + "".join(f"/{s}" for s in subs)
            ref.pinpoint = section_pinpoint(m["number"], subs)
            ref.title = "United States Sentencing Guidelines"
            self._put(ref)
        for m in _SESSION.finditer(text) if _SESSION_CHAPTER.search(text) else ():
            year = m["year"] or m["year2"]
            chapter = m["chapter"] or m["chapter2"]
            words = (m["words"] or m["words2"] or "").split()
            place = next(
                (p for i in range(len(words)) if (p := state_code(" ".join(words[i:])))), None
            )
            if words and not place and words[-1] not in ("Session", "Public", "The", "See"):
                continue  # "Revenue Act of 1926, c. 27"
            place = place or self.home or None
            ref = Ref(m.start(), m.end(), "legislation", "session_law", jurisdiction=place or "us")
            ref.pinpoint = (("chapter", chapter),)
            ref.date = year
            if place:
                ref.work_id = ref.id = f"usstate:{place}-laws/{year}/ch{chapter}"
            else:
                ref.status, ref.raw_score = "unresolved", 0.7
            self._put(ref)
        for m in (
            _ORDER.finditer(text) if "Order" in text or "E.O" in text or "E. O" in text else ()
        ):
            ref = Ref(m.start(), m.end(), "legislation", "executive_order")
            ref.id = ref.work_id = f"uslm:/us/eo/{m['number'].replace(',', '').lower()}"
            self._put(ref)

    # -- constitutions

    def _constitutions(self) -> None:
        text = self.text
        for m in _CONSTITUTION.finditer(text):
            before = _WHO.search(text, max(0, m.start() - 16), m.start())
            who = before[0].strip() if before else ""
            place = "us" if not who or squash(who) in ("us", "unitedstates") else state_code(who)
            number = _roman(m["number"])
            if not place or not number:
                continue
            unit = "article" if m["unit"].lower().startswith("art") else "amendment"
            self._constitution(
                before.start() if before else m.start(),
                m.end(),
                place,
                unit,
                number,
                m["rest"] or "",
            )
        if not self.opinion and "Constitution" not in text:
            return
        for m in _AMENDMENT.finditer(text):
            ordinal = _WHICH.search(text, max(0, m.start() - 24), m.start())
            if not ordinal:
                continue
            which = ordinal["which"]
            number = (
                _ORDINALS.index(which) + 1 if which in _ORDINALS else int(re.sub(r"\D", "", which))
            )
            self._constitution(ordinal.start(), m.end(), "us", "amendment", number, "")
        for m in _ARTICLE.finditer(text):
            if self.opinion or "onstitution" in text[m.end() : m.end() + 40]:
                self._constitution(
                    m.start(), m.end(), "us", "article", _roman(m["number"]), m["rest"]
                )

    def _constitution(
        self, start: int, end: int, place: str, unit: str, number: int, rest: str
    ) -> None:
        steps = [("section" if s[0][0] in "§sS" else "clause", s[1]) for s in _STEP.findall(rest)]
        ref = Ref(start, end, "legislation", "constitution", jurisdiction=place)
        ref.work_id = "uslm:/us/const" if place == "us" else f"usstate:{place}-const"
        ref.pinpoint = ((unit, str(number)), *steps)
        ref.id = ref.work_id + f"/{unit}/{number}" + "".join(f"/{u}/{n}" for u, n in steps)
        ref.title = (
            "Constitution of the United States"
            if place == "us"
            else state_codes()[f"{place}-const"].name
        )
        if place == "us":
            ref.url = (
                "https://www.archives.gov/founding-docs/constitution-transcript"
                if unit == "article"
                else None
            )
        self._put(ref)

    # -- names of acts and codes

    def _names(self) -> None:
        text = self.text
        table = laws()
        for m in _LAW_END.finditer(text):
            found = self._longest(m, table)
            if found and self._foreign_name(found, m.end()):
                continue
            if found:
                start, end, hits = found
                if name_key(text[start:end]) == "pension protection act":
                    hits = table["pension protection act of 2006"]  # not that of 1987
                if not self.opinion and hits[0].id == _OLD_BANKRUPTCY:
                    number = re.search(
                        r"\b(\d{1,4})[\w()]*\s+of\s+(?:the\s+)?$", text[:start][-40:]
                    )
                    if not number or number[1] in usc().get("11", {}):
                        hits = laws()["bankruptcy code"]  # the act of 1898 ended in 1979
                self._mention(start, end, hits, "act.name", 0.97)
        for m in _ACRONYM.finditer(text):
            if m[0] in self.others:
                continue
            if m[0] not in _ACRONYMS or (m[0] == "UCC" and text[m.end() : m.end() + 1] in "-–‑"):
                continue
            if named := table.get(name_key(m[0])):
                hits = named
                self._mention(
                    m.start(),
                    m.end(),
                    hits,
                    "act.acronym" if m[0] not in _UNSURE else "act.unsure",
                    0.95,
                )
        for m in _ESIGN.finditer(text):
            esign = table["electronic signatures in global and national commerce act"]
            self._mention(m.start(), m.end(), esign, "act.name", 0.97)
        self._cited_names()
        self._numbered_names()
        if self.land == "other":
            self.mentions = [x for x in self.mentions if self._means_ours(x)]
        shared = [x for x in self.mentions if name_key(text[x.start : x.end]) in _SHARED]
        if shared and not self.opinion and self.land != "us":
            unclear = [x for x in shared if not _US_CODE_NEXT.match(text, x.end)]
            if self.land == "gb":
                self.mentions = [x for x in self.mentions if x not in unclear]
            else:
                self.unclear = {x.start for x in unclear if x.laws[0].id.endswith("/s552")}
        if self.foreign:
            british = not _AMERICAN.search(text)
            self.mentions = [
                x
                for x in self.mentions
                if text[x.start : x.end] not in self.foreign
                and not (british and x.laws[0].place == "us")
            ]
        self.mentions.sort(key=lambda x: (x.start, -x.end))
        kept: list[LawMention] = []
        for mention in self.mentions:
            if kept and mention.start < kept[-1].end:
                continue
            kept.append(mention)
        self.mentions = kept

    def _means_ours(self, mention: LawMention) -> bool:
        """Say whether a document of a third country names an American law.

        Most countries with English law have a Privacy Act and an Income Tax Act of their own.
        """
        if any(law.place != "us" for law in mention.laws):
            return True
        text, words = self.text, self.text[mention.start : mention.end]
        if _AMERICAN_BEFORE.search(text, max(0, mention.start - 40), mention.start):
            return True
        whole = title_start(text, mention.start + words.rindex(" ") + 1) if " " in words else None
        if whole is not None and re.search(r"[A-Z][a-z]", text[whole : mention.start]):
            return False  # the end of "the Insolvency and Bankruptcy Code"
        return bool(
            mention.rule == "act.cited"
            or _WORLD_KNOWN.search(words)
            or _WITH_YEAR.search(words)
            or _US_CODE_NEXT.match(text, mention.end)
            or _AMERICAN_AFTER.match(text, mention.end)
        )

    def _foreign_name(self, found: tuple[int, int, tuple[Law, ...]], end: int) -> bool:
        """``Freedom of Information Act 2000``: a year without "of" that is not the year of our act."""
        start, stop, hits = found
        year = _BRITISH_YEAR.match(self.text, end)
        if stop == end and _NUMBER_OF_YEAR.match(self.text, end):
            return True  # the Arbitration Act 42 of 1965 is South African
        if stop != end or not year or year["year"] in {law.year for law in hits}:
            return False
        self.foreign.add(self.text[start:stop])
        if alias := _DEFINED_AFTER.match(self.text, year.end()):
            self.foreign.add(alias["alias"])
        if alias := _DEFINED_BEFORE.search(self.text, max(0, start - 120), start):
            self.foreign.add(alias["alias"])
        return True

    def _numbered_names(self) -> None:
        """``Intellectual Property Bankruptcy Protection Act, Public Law 100-506``."""
        for ref in self.refs:
            if ref.rule_id != "public_law" or not ref.work_id:
                continue
            m = _NAME_THEN_CITE.search(self.text, max(0, ref.start - 140), ref.start)
            if m and not any(
                x.start < m.end("name") and x.end > m.start("name") for x in self.mentions
            ):
                law = Law(m["name"], ref.work_id.removeprefix("uslm:"), "us", "", "", "")
                self._mention(m.start("name"), m.end("name"), (law,), "act.cited", 0.9)

    def _cited_names(self) -> None:
        """Take the word of the text for ``Stark Law (42 U.S.C. § 1395nn)``."""
        for ref in self.refs:
            if ref.rule_id != "usc.cite" or not ref.work_id:
                continue
            m = _NAME_THEN_CITE.search(self.text, max(0, ref.start - 140), ref.start)
            if not m:
                continue
            place = ref.id.split("/usc/t")[1].replace("/s", ":", 1) if ref.id else ""
            title = place.partition(":")[0]
            known = [x for x in self.mentions if x.end == m.end("name")]
            if known:
                mention = known[-1]
                bases = {law.base.partition("/")[0] for law in mention.laws}
                if place.partition("/")[0] in bases or any(
                    b.startswith(f"{title}:") for b in bases
                ):
                    continue
                law = mention.laws[0]
                if len(mention.laws) > 1 or not law.base:
                    mention.laws = (law._replace(base=place),)
                continue
            name = re.sub(r"\s+", " ", m["name"])
            same = laws_at().get(place)
            self._mention(
                m.start("name"),
                m.end("name"),
                (same or Law(name, f"/us/usc/t{title}", "us", place, "", ""),),
                "act.cited",
                0.9,
            )

    def _mention(
        self, start: int, end: int, hits: tuple[Law, ...], rule: str, score: float
    ) -> None:
        self.mentions.append(LawMention(start, end, hits, rule, score))

    def _longest(
        self, m: re.Match[str], table: dict[str, tuple[Law, ...]]
    ) -> tuple[int, int, tuple[Law, ...]] | None:
        text = self.text
        low = max(0, m.start() - 150)
        cut = max(text.rfind(c, low, m.start()) for c in ';:“”"()[]')
        gap = text.rfind("\n\n", low, m.start())
        low = max(low, cut + 1, gap + 1)
        starts = [w.start() for w in _LAW_START.finditer(text, low, m.start())]
        ends = [m.end()]
        for part in (
            r"\s+of\s+(?:the\s+State\s+of\s+)?[A-Z][a-z]+$",
            r"(?:\s+of|,|,?\s+for\s+Fiscal\s+Years?(?:\s+\d{4}\s+and)?)\s+(?:1[789]|20)\d\d$",
        ):
            shorter = re.sub(part, "", text[m.start() : ends[-1]])
            if m.start() + len(shorter) < ends[-1]:
                ends.append(m.start() + len(shorter))
        for end in ends:
            tail = name_key(text[m.start() : end])
            best = None
            for start in reversed(starts[-22:]):
                head = text[start]
                tail = name_key(text[start : _word_end(text, start)]) + " " + tail
                tail = tail.strip()
                if postal := _POSTAL.match(text, start):
                    full = _FULL_NAMES.get(postal[0].lower(), "")
                    rest = tail.partition(" ")[2]
                    swap = re.sub(r"law$", "act", rest) if rest.endswith("law") else rest
                    for key in (f"{full} {rest}", f"{full} {swap}") if full else ():
                        if key in table:
                            best = start, end, table[key]
                if (head.isupper() or head.isdigit()) and tail in table:
                    best = start, end, table[tail]
            if best and not _cut_off(text, best[0], low):
                return best
        return None

    # -- definitions inside the text

    def _definitions(self) -> None:
        text = self.text
        for mention in self.mentions:
            after = _DEFINED_AFTER.match(text, mention.end)
            other = next((x for x in self.mentions if x.start >= mention.end), None)
            if after and not (other and other.start < after.start("alias") - 1):
                self._define(after["alias"], mention.laws)
            before = _DEFINED_BEFORE.search(text, max(0, mention.start - 120), mention.start)
            if before:
                self._define(before["alias"], mention.laws)
        for ref in self.refs:
            if (
                ref.rule_id == "state.section"
                and ref.id
                and (m := _DEFINED_AFTER.match(text, ref.end))
            ):
                code, _, place = ref.id.removeprefix("usstate:").partition("/")
                number = (
                    place.replace("s", "", 1)
                    if place[0] == "s"
                    else place.replace("/s", "/", 1)[1:]
                )
                self._define(
                    m["alias"], (Law(ref.title or "", code, ref.jurisdiction, number, "", ""),)
                )
            if ref.rule_id != "usc.cite":
                continue
            before = _DEFINED_BEFORE.search(text, max(0, ref.start - 120), ref.start)
            after = _DEFINED_AFTER.match(text, ref.end)
            for m in (before, after):
                if (
                    m
                    and re.search(r"\b(?:Act|Code|Law)\b", m["alias"])
                    and m["alias"] not in self.defined
                ):
                    number = dict(ref.pinpoint).get("section", "")
                    title = (ref.work_id or "").rsplit("/t", 1)[-1]
                    base = f"{title}:{number}"
                    same = [law for x in self.mentions for law in x.laws if law.base == base]
                    if same:
                        self._define(m["alias"], tuple(dict.fromkeys(same)))

    def _define(self, alias: str, hits: tuple[Law, ...]) -> None:
        alias = re.sub(r"\s+", " ", alias).strip(" ,.")
        if not _LAW_ALIAS.search(alias) or _NOT_LAW_ALIAS.search(alias):
            return
        self.defined.setdefault(alias, hits)

    def _aliases(self) -> None:
        text = self.text
        defaults: dict[str, tuple[Law, ...]] = {}
        if not self.opinion:
            if self.land != "other" and "Code" not in self.others:
                defaults["Code"] = laws()["internal revenue code"]
            if _OFFERING.search(text):  # the usual meaning in a securities document
                defaults["Act"] = laws()["securities act of 1933"]
        names = {**defaults, **self.defined}
        if not names:
            return
        busy = [(x.start, x.end) for x in self.mentions]
        pattern = Scanner(
            r"\b(?:"
            + "|".join(
                r"\s+".join(map(re.escape, a.split())) for a in sorted(names, key=len, reverse=True)
            )
            + r")(?![\w-])"
        )
        for m in pattern.finditer(text):
            alias = re.sub(r"\s+", " ", m[0])
            i = bisect_right(busy, (m.start(), 1 << 60))
            if (i and busy[i - 1][1] > m.start()) or (i < len(busy) and busy[i][0] < m.end()):
                if i and busy[i - 1] == (m.start(), m.end()) and alias in self.defined:
                    self.mentions[i - 1].laws = names[alias]
                continue
            if re.search(r"[“\"'‘]\s?$", text[max(0, m.start() - 2) : m.start()]):
                continue
            coded = alias == "Code" and _CODE_SECTION.match(text, m.end())
            if coded and _PART_OF_NAME.search(text, max(0, m.start() - 30), m.start()):
                continue
            generic = not coded and alias in (
                "Act",
                "Code",
                "Law",
                "Statute",
                "Rules",
                "Regulations",
            )
            if generic and not _SAME.search(text, max(0, m.start() - _NEAR), m.start()):
                continue
            if generic and re.match(
                r"\s+(?:of|for|on)\s+(?:the\s+)?[A-Z][a-z]", text[m.end() : m.end() + 24]
            ):
                continue
            known = alias in self.defined
            if (
                not known
                and alias == "Act"
                and re.match(r"\s+of\s+(?:God|War|Bankruptcy)|s\b", text[m.end() : m.end() + 12])
            ):
                continue
            self._mention(
                m.start(),
                m.end(),
                names[alias],
                "act.defined" if known else "act.assumed",
                0.95 if known else 0.7,
            )
        self.mentions.sort(key=lambda x: (x.start, -x.end))

    def _mention_at(self, pos: int) -> LawMention | None:
        i = bisect_left(self.mentions, pos, key=lambda x: x.start)
        if i < len(self.mentions) and self.mentions[i].start == pos:
            return self.mentions[i]
        return None

    def _named_after(self, pos: int, pattern: re.Pattern[str]) -> LawMention | None:
        """Return the law named after ``of the`` or ``under the``."""
        m = pattern.match(self.text, pos)
        if not m or m.end() == pos:
            return None
        inside = self._mention_at(m.start("extra")) if m["extra"] else None
        return inside or self._mention_at(m.end())

    def _mention_ending(self, pos: int, gap: int = 3) -> LawMention | None:
        i = bisect_left(self.mentions, pos, key=lambda x: x.start)
        if i and 0 <= pos - self.mentions[i - 1].end <= gap:
            between = self.text[self.mentions[i - 1].end : pos]
            if not between.strip(" ,\n\xa0"):
                return self.mentions[i - 1]
        return None

    # -- agency rules

    def _agency_rules(self) -> None:
        text = self.text
        named = named_rules()
        for m in _TREASURY.finditer(text) if "Treas" in text else ():
            self._cfr_list(m.start(), m.end(), "26", "rule.treasury")
        for m in _FAR.finditer(text) if any(w in text for w in _FAR_START) else ():
            if m["which"] in self.others or "\t" in m[0] or "|" in m[0]:
                continue
            low, high = _FAR_START[m["which"]]
            for i, item in enumerate(read_sections(text, m.end())):
                if low <= int(re.match(r"\d+", item.number)[0]) <= high:  # type: ignore[index]
                    self._put(
                        self._cfr_ref(
                            m.start() if not i else item.start, item.end, "48", item, "rule.far"
                        )
                    )
        for m in _ITEM.finditer(text):
            items = read_sections(text, m.end())
            if not items:
                continue
            under = re.compile(
                r"\s*(?:of|under|to|in)\s+(?:the\s+SEC['’]s\s+)?(Reg(?:ulation|\.)\s+(?:S[-‑–]K|S[-‑–]B|M[-‑–]A|AB|S[-‑–]T|S[-‑–]X))"
            ).match(text, items[-1].end)
            if under:
                rule = named.get(name_key(under[1].replace("Reg.", "Regulation")))
                if rule:
                    end = self._through(under.end())
                    for i, item in enumerate(items):
                        last = i == len(items) - 1
                        part = (
                            "229"
                            if rule.name in ("Regulation M-A", "Regulation AB")
                            else rule.place
                        )
                        full = Item(
                            item.start, item.end, f"{part}.{item.number}", item.subs, item.joined
                        )
                        self._put(
                            self._cfr_ref(
                                m.start() if not i else item.start,
                                end if last else item.end,
                                rule.title,
                                full,
                                "rule.item",
                            )
                        )
        for m in _FAR_ALONE.finditer(text) if not self.opinion else ():
            if m[0] in self.others or (self.land == "other" and "Acquisition" not in text):
                continue
            ref = Ref(m.start(), m.end(), "legislation", "rule.far", form="named")
            chapter = "1" if m[0] == "FAR" else "2"
            ref.work_id = "uslm:/us/cfr/t48"
            ref.id = f"{ref.work_id}/ch{chapter}"
            ref.pinpoint = (("chapter", chapter),)
            ref.title = {
                "1": "Federal Acquisition Regulation",
                "2": "Defense Federal Acquisition Regulation Supplement",
            }[chapter]
            self._put(ref)
        for m in _SCHEDULE_ITEM.finditer(text):
            subs = tuple(re.findall(r"\(([^()]+)\)", m["subs"]))
            place = Item(m.start(), m.end(), f"240.{_SCHEDULES[m['name']]}", (), "")
            ref = self._cfr_ref(m.start(), m.end(), "17", place, "rule.schedule")
            ref.pinpoint = (*ref.pinpoint, ("item", m["item"] + "".join(f"({s})" for s in subs)))
            ref.fields["item"] = m["item"] + "".join(f"({s})" for s in subs)
            self._put(ref)
        for m in _RULE.finditer(text):
            self._agency_rule(m)
        for m in _BARE_CFR.finditer(text):
            self._cfr_list(m.start(), m.end(), "17", "cfr.bare")
        for m in _REGULATION.finditer(text):
            if text[m.start() - 1 : m.start()] in ("“", '"') and text[m.end() : m.end() + 1] in (
                "”",
                '"',
            ):
                continue
            name = re.sub(r"^Reg(?:\.|ulations)", "Regulation", m[0])
            rule = named.get(name_key(name))
            if not rule or (len(name) < 13 and not self._bank_or_sec(m)):
                continue
            ref = Ref(
                m.start(), self._through(m.end()), "legislation", "rule.regulation", form="named"
            )
            fill_cfr_place(ref, rule.title, rule.place, rule.name)
            self._put(ref)
            end = m.end()
            while more := _MORE_LETTERS.match(text, end):
                end = more.end()
                other = named.get(name_key(f"Regulation {more['letter']}"))
                if other is None:
                    break
                ref = Ref(more.start("letter"), end, "legislation", "rule.regulation", form="named")
                fill_cfr_place(ref, other.title, other.place, other.name)
                self._put(ref)
        for start, end, rule in self._named_regulations():
            ref = Ref(start, end, "legislation", "rule.named", form="named")
            fill_cfr_place(ref, rule.title, rule.place, rule.name)
            self._put(ref)

    def _named_regulations(self) -> list[tuple[int, int, NamedRule]]:
        """``Volcker Rule``, ``Export Administration Regulations``."""
        text = self.text
        named = named_rules()
        found = []
        for m in _RULE_END.finditer(text):
            starts = [
                w.start() for w in _LAW_START.finditer(text, max(0, m.start() - 110), m.start())
            ]
            key = name_key(m[0])
            best = None
            for start in reversed(starts[-11:]):
                key = f"{name_key(text[start : _word_end(text, start)])} {key}".strip()
                rule = named.get(key)
                if (
                    rule
                    and rule.unit != "Rule"
                    and not rule.name.endswith("Act")
                    and text[start].isupper()
                ):
                    best = start, m.end(), rule
            if best:
                found.append(best)
        return found

    def _bank_or_sec(self, m: re.Match[str]) -> bool:
        near = self.text[max(0, m.start() - 200) : m.end() + 200]
        return (
            bool(
                re.search(
                    r"Securities|Exchange|Federal Reserve|FRB|Board of Governors|SEC\b|margin|C\.F\.R|CFPB|Consumer",
                    near,
                )
            )
            or "Reserve" in self.text
            or "Securities" in self.text
        )

    def _through(self, end: int) -> int:
        """Include ``promulgated under the Exchange Act``."""
        if mention := self._named_after(end, _UNDER):
            mention.used = True
            return mention.end
        return end

    def _cfr_list(self, start: int, pos: int, title: str, rule: str) -> None:
        for i, item in enumerate(read_sections(self.text, pos)):
            if "." not in item.number and i:
                break
            self._put(self._cfr_ref(start if not i else item.start, item.end, title, item, rule))

    def _agency_rule(self, m: re.Match[str]) -> None:
        text = self.text
        items = read_sections(text, m.end())
        if not items:
            return
        part = None
        end = items[-1].end
        if (within := _OF_REGULATION.match(text, end)) and (
            rule := named_rules().get(name_key(within["name"]))
        ):
            home = rule.place.partition(".")[0].removeprefix("p")
            if f"{home}.{items[0].number}" in cfr()["17"]:
                part, end = home, within.end()
        if mention := self._named_after(end, _UNDER):
            part = part or next(
                (_NATIONAL[law.base] for law in mention.laws if law.base in _NATIONAL), None
            )
            if part:
                end = mention.end
                mention.used = True
        table = cfr()["17"]
        for i, item in enumerate(items):
            last = i == len(items) - 1
            options = [part] if part else ["240", "270", "275", "230", "242", "260"]
            place = next((p for p in options if f"{p}.{item.number}" in table), None)
            sure = part is not None or bool(
                re.search(r"\d[a-z]{1,2}\d?-\d|^144A$|^1[04]b-5", item.number)
            )
            if not sure:
                reach = 300 if self.opinion else 3000
                around = text[max(0, m.start() - reach) : items[-1].end + reach]
                sure = (
                    bool(
                        re.fullmatch(
                            r"144|145|158|405|415|424|430[ABC]?|433|462|501|502|503|504|506|701|90[1-5]|14[45]A?",
                            item.number,
                        )
                    )
                    and "Securities" in around
                    and not re.search(r"Evid|Fed\. R\.", around)
                )
            if not sure or (not place and not part):
                if i == 0:
                    return
                continue
            full = Item(
                item.start, item.end, f"{place or part}.{item.number}", item.subs, item.joined
            )
            ref = self._cfr_ref(
                m.start() if not i else item.start,
                end if last else item.end,
                "17",
                full,
                "rule.sec",
            )
            if part is None:
                ref.raw_score = 0.93
            self._put(ref)

    # -- court rules

    def _court_rules(self) -> None:
        text = self.text
        sets: list[tuple[int, str]] = []
        loose = [
            (m.start(), m.end(), "Bankr")
            for m in re.finditer(r"(?<!Local )\bBankruptcy\s+Rules\b", text)
        ]
        for m in _FEDERAL_SET.finditer(text):
            which = _rule_set(m["short"] or m["letters"] or m["dotted"])
            sets.append((m.start(), which))
            loose.append((m.start(), m.end(), which))
            number = re.compile(r"\.?\s*(?:Rules?\s+)?(?=\d)").match(text, m.end())
            before = re.search(r"\bRules?\s+$", text[max(0, m.start() - 7) : m.start()])
            if number and not before:
                self._rule_list(m.start(), number.end(), "us", which, None, "court_rule.cite")
        local: list[tuple[int, str, str]] = []  # position, state, set
        endings: dict[int, RuleForm] = {}
        for form in rule_forms(text, state_code, opinion=self.opinion):
            place = self._rule_state(form.places)
            endings[form.start] = form
            if place:
                local.append((form.start, place, form.which))
            if form.before and (gap := NUMBER_NEXT.match(text, form.end)):
                self._state_rules(form.start, gap.end(), form.places, form.which, None)
        self._bare_rules(sets, local, endings)
        for start, end, which in loose:
            ref = Ref(start, end, "rule", "court_rule.set", form="named")
            ref.work_id = ref.id = f"uslm:/us/usc/t{_RULE_TITLES[which]}/courtRules/{which}"
            self._put(ref)

    def _rule_state(self, places: tuple[str, ...]) -> str | None:
        """Return the state meant by letters that several states use."""
        if len(places) == 1:
            return f"us-{places[0]}"
        if self.home in [f"us-{p}" for p in places]:
            return self.home
        names = {v: k for k, v in STATE_NAMES.items()}
        named = [p for p in places if re.search(rf"\b{names[p]}\b", self.text, re.I)]
        return f"us-{named[0]}" if len(named) == 1 else None

    def _state_rules(
        self, start: int, pos: int, places: tuple[str, ...], which: str, end: int | None
    ) -> None:
        place = self._rule_state(places)
        items = read_sections(self.text, pos)
        if not items and (m := NUMBER.match(self.text, pos)):
            subs = tuple(re.findall(r"\(([^()]+)\)", m["subs"]))
            items = [Item(m.start(), m.end(), m["num"], subs, "")]
        rule = "court_rule.state"
        self._put_rules(start, items, place or "us", which if place else "", end, rule)
        if place is None:
            for ref in self.refs[-len(items) :]:
                if ref.rule_id == rule and ref.id is None:
                    ref.status = "ambiguous"
                    tail = "/".join(dict(ref.pinpoint).values())
                    ref.candidates = tuple(
                        f"usrules:us-{p}/{which.lower()}/rule{tail}" for p in places
                    )

    def _bare_rules(
        self,
        sets: list[tuple[int, str]],
        local: list[tuple[int, str, str]],
        endings: dict[int, RuleForm],
    ) -> None:
        """``Rule 56(c)``, with the set named after it, or somewhere else, or nowhere."""
        text = self.text
        cited = {
            (dict(r.pinpoint).get("rule"), r.jurisdiction): (r.work_id or "").rsplit("/", 1)[-1]
            for r in self.refs
            if r.kind == "rule" and r.jurisdiction != "us" and r.work_id
        }
        for m in _RULE.finditer(text):
            items = read_sections(text, m.end())
            if not items and self.opinion and (odd := NUMBER.match(text, m.end())):
                subs = tuple(re.findall(r"\(([^()]+)\)", odd["subs"]))
                items = [Item(odd.start(), odd.end(), odd["num"], subs, "")]
            if not items or not self._free(m.start(), items[0].end):
                continue
            if _FILING.match(text, items[-1].end):
                continue
            gap = _BEFORE_SET.match(text, items[-1].end)
            if gap and (form := endings.get(gap.end())):
                self._state_rules(m.start(), m.end(), form.places, form.which, form.end)
                continue
            named = _SET_NAME.match(text, items[-1].end)
            if named:
                where = named["where"] or "Federal"
                place = (
                    "us"
                    if where.startswith("F") and not where.startswith("Fl")
                    else state_code(where)
                )
                if place:
                    which = _rule_set(named["short"])
                    if place == "us":
                        sets.append((m.start(), which))
                    self._rule_list(m.start(), m.end(), place, which, named.end(), "court_rule.of")
                    continue
            own = re.compile(r"\s+of\s+(?:this|the\s+Supreme)\s+Court(?:['’]s\s+[Rr]ules)?").match(
                text, items[-1].end
            )
            if own:
                self._rule_list(m.start(), m.end(), "us", "Court", own.end(), "court_rule.of")
                continue
            if self.opinion:
                number = items[0].number
                if kind := _KIND_BEFORE.search(text, max(0, m.start() - 14), m.start()):
                    which = "Trial" if kind[1] == "Trial" else _rule_set(kind[1])
                    place = next((p for (_, p) in cited), None) or (local[0][1] if local else "")
                    place = self.home or place or ("" if which == "Trial" else "us")
                    if place:
                        self._put_rules(kind.start(), items, place, which, None, "court_rule.kind")
                        continue
                again = next(((p, w) for (n, p), w in cited.items() if n == number), None)
                if again is None and local and not sets:
                    near = [x for x in local if x[0] < m.start()] or local
                    again = near[-1][1:]
                if again is None and not sets and self.home:
                    again = (self.home, "")
                if again:
                    self._put_rules(m.start(), items, again[0], again[1], None, "court_rule.bare")
                    continue
                known = sorted({s for _, s in sets})
                if (
                    re.match(
                        r"(?:12\(b\)|9\(b\)|56|23\(|11\(b\)|60\(b\)|8\(a\)|26\(|45\b|50\b|59\(e\)|15\([acd]\))",
                        text[m.end() : m.end() + 7],
                    )
                    and "Civil" not in known
                    and "Crim" not in known
                ):
                    known = [*known, "Civil"]
                fits = [s for s in known if _rule_exists(s, items[0].number)]
                earlier = [s for p, s in sets if p < m.start() and s in fits]
                which = earlier[-1] if earlier else fits[0] if len(fits) == 1 else ""
                self._rule_list(m.start(), m.end(), "us", which, None, "court_rule.bare")

    def _rule_list(
        self, start: int, pos: int, place: str, which: str, end: int | None, rule: str
    ) -> None:
        items = [
            i
            for i in read_sections(self.text, pos)
            if i.relative or _COURT_RULE_NUMBER.fullmatch(i.number)
        ]
        self._put_rules(start, items, place, which, end, rule)

    def _put_rules(
        self, start: int, items: list[Item], place: str, which: str, end: int | None, rule: str
    ) -> None:
        again = (
            i for i in range(1, len(items)) if "ule" in self.text[items[i - 1].end : items[i].start]
        )
        items = items[: next(again, None)]  # "Rule 56" after "Fed. R. Evid. 403 and" is read alone
        for i, item in enumerate(items):
            last = i == len(items) - 1
            ref = Ref(
                start if not i else item.start,
                end if last and end else item.end,
                "rule",
                rule,
                jurisdiction=place,
            )
            ref.pinpoint = (("rule", item.number), *section_pinpoint("", item.subs)[1:])
            tail = f"rule{item.number}" + "".join(f"/{s}" for s in item.subs)
            if not which:
                ref.status, ref.raw_score = "unresolved", 0.8
            elif place == "us" and which == "Court":
                ref.work_id = "uslm:/us/courtRules/Supreme"
            elif place == "us":
                ref.work_id = f"uslm:/us/usc/t{_RULE_TITLES[which]}/courtRules/{which}"
                heading = (
                    usc().get(_RULE_TITLES[which], {}).get(f"courtRules/{which}/rule{item.number}")
                )
                ref.title = heading[2] if heading else None
                if heading is None:
                    ref.fields["exists"] = "false"
            else:
                ref.work_id = f"usrules:{place}/{which.lower()}"
            if ref.work_id:
                ref.id = f"{ref.work_id}/{tail}"
            if rule == "court_rule.bare":
                ref.raw_score = 0.85 if which else 0.7
            self._put(ref)

    # -- sections of acts and state codes

    def _sections(self) -> None:
        text = self.text
        for m in _ANCHOR.finditer(text):
            items = read_sections(text, m.end())
            if not items or not self._free(m.start(), items[0].end):
                continue
            if _LAND.match(text, items[-1].end):
                continue
            start = m.start()
            if inner := _INNER.search(text, max(0, start - 50), start):
                subs = tuple(re.findall(r"[A-Za-z0-9]+", inner["label"]))
                first = items[0]
                items[0] = Item(
                    first.start, first.end, first.number, (*first.subs, *subs), first.joined
                )
                start = inner.start()
            article = text[m.start()] in "Aa"
            cut = next((i for i, item in enumerate(items) if item.joined[:1] == ";"), 0)
            if cut and self._before(start, items[:cut]):  # "Penal Code, § 1; section 2 of ..."
                continue
            if self._after(start, items, article=article) or self._before(start, items):
                continue
        for m in _WORDS.finditer(text):
            mention = self._named_after(m.end(), _OF)
            if mention and self._free(m.start(), mention.end):
                self._division(m, mention)

    def _division(self, m: re.Match[str], mention: LawMention) -> None:
        """``Title IV of ERISA``, ``Article 9 of the UCC``, ``Chapter 11 of the Bankruptcy Code``."""
        law = mention.laws[0]
        ref = Ref(
            m.start(),
            mention.end,
            "legislation",
            "act.division",
            form="named",
            jurisdiction=law.place,
        )
        unit, number = m["unit"].lower(), m["number"]
        self._whole(ref, mention)
        if ref.work_id is None:
            return
        short = {
            "title": "t",
            "subtitle": "st",
            "chapter": "ch",
            "subchapter": "sch",
            "part": "pt",
            "article": "a",
        }[unit]
        ref.id = f"{ref.work_id}{'/t' + m['title'] if m['title'] else ''}/{short}{number}"
        ref.pinpoint = (("title", m["title"]), (unit, number)) if m["title"] else ((unit, number),)
        ref.fields.pop("starts_at", None)
        if law.id[0] == "/" and unit == "title" and (value := _roman(number)):
            for first in (
                f"{value}001",
                f"{value}01",
            ):  # titles usually number their sections this way
                if places := act_sections().find(law.id, first, ()):
                    ref.fields["starts_at"] = places[0].split("/")[0]
                    break
        if law.id == "/us/usc/t26" and unit == "subchapter" and number in _SUBCHAPTERS:
            ref.fields["starts_at"] = f"26:{_SUBCHAPTERS[number]}"
        self._effect(ref)
        mention.used = True
        self._put(ref)

    def _after(self, start: int, items: list[Item], *, article: bool) -> bool:
        """``section 10(b) of the Exchange Act``, ``section 1542 of the California Civil Code``."""
        text = self.text
        end = items[-1].end
        if title := _TITLE_OF.match(text, end):
            code = title["code"] or ""
            number = title["title"]
            known = usc().get(number, {})
            if code or items[0].number in known:
                for i, item in enumerate(items):
                    make = self._cfr_ref if "eg" in code or "F" in code else self._usc_ref
                    last = i == len(items) - 1
                    self._put(
                        make(
                            start if not i else item.start,
                            title.end() if last else item.end,
                            number,
                            item,
                            "usc.of_title",
                        )
                    )
                return True
        if back := _BACK.match(text, end):
            i = bisect_left(self.mentions, start, key=lambda x: x.start)
            for earlier in reversed(self.mentions[max(0, i - 1) : i]):
                gap = text[earlier.end : start]
                if len(gap) < 400 and not _CONTRACT.search(gap):
                    stop = back.end() if back["said"] else end
                    return self._put_sections(start, items, stop, earlier)
            return False
        if chain := _CHAIN.match(text, end):
            chained = self._named_after(chain.end(), _OF)
            if chained and not article and self._put_sections(start, items, end, chained):
                return True
        of = _OF.match(text, _et_seq(text, end))
        if not of or of.end() == end:
            return False
        mention = self._named_after(_et_seq(text, end), _OF)
        if mention and not article:
            if self._put_sections(start, items, mention.end, mention):
                return True
            for law in mention.laws:
                if part := _NATIONAL.get(law.base):  # noqa: SIM102
                    if any(f"{part}.{i.number}" in cfr()["17"] for i in items):
                        for i, item in enumerate(items):
                            full = Item(
                                item.start,
                                item.end,
                                f"{part}.{item.number}",
                                item.subs,
                                item.joined,
                            )
                            stop = mention.end if i == len(items) - 1 else item.end
                            self._put(
                                self._cfr_ref(
                                    start if not i else item.start, stop, "17", full, "rule.sec"
                                )
                            )
                        mention.used = True
                        return True
            return self._put_sections(start, items, mention.end, mention, force=True)
        form = self._state_form_at(of.end())
        if form and not re.search(r"\w", of[0]) and _NEXT_SECTION.match(text, form[0]):
            return False  # "Evid. Code, § 352, Code Civ. Proc., § 1021.5"
        if form and not (article and form[1] == ("us-ucc",)):
            return self._put_state(start, items, form[0], None, form[1])
        if re.search(r"\w", of[0]) and (
            found := self._home_form(items, _HOME_AFTER.match(text, of.end()))
        ):
            return self._put_state(start, items, found[1], None, found[2])
        return False

    def _home_form(
        self, items: list[Item], m: re.Match[str] | None
    ) -> tuple[int, int, tuple[str, ...]] | None:
        """``Penal Code`` in an opinion that cites the reports of California: start, end, codes."""
        if not m or not self.opinion or not self.home:
            return None
        table = home_forms(self.home)
        words = list(re.finditer(r"[^\s,]+", m["name"]))
        first = range(len(words)) if m.re is _HOME_BEFORE else range(1)
        for i in first:
            for j in range(len(words), i, -1):
                if m.re is _HOME_BEFORE and j < len(words):
                    break
                key = squash("".join(w[0] for w in words[i:j]))
                codes = tuple(
                    c
                    for c in table.get(key, ())
                    if state_codes()[c].pattern.fullmatch(items[0].number)
                )
                plain = key in ("code", "codeann")
                if codes and not (plain and not re.search(r"\d[-.:]\d", items[0].number)):
                    start = m.start("name")
                    return start + words[i].start(), start + words[j - 1].end(), codes
        return None

    def _before(self, start: int, items: list[Item]) -> bool:
        """``ERISA § 406``, ``Cal. Civ. Code § 1542``, ``8 Del. C. § 262``."""
        if form := self._state_form_before(start):
            begin, codes, title = form
            return self._put_state(begin, items, items[-1].end, title, codes)
        mention = self._mention_ending(start)
        if mention:
            return self._put_sections(mention.start, items, items[-1].end, mention, force=True)
        if self.home and self.opinion:
            low = max(0, start - 60)
            before = _HOME_BEFORE.search(self.text[low:start])
            if found := self._home_form(items, before):
                return self._put_state(low + found[0], items, items[-1].end, None, found[2])
        return False

    def _put_sections(
        self, start: int, items: list[Item], end: int, mention: LawMention, *, force: bool = False
    ) -> bool:
        refs = []
        good = False
        for i, item in enumerate(items):
            last = i == len(items) - 1
            ref = Ref(
                start if not i else item.start,
                end if last else item.end,
                "legislation",
                mention.rule.replace("act.", "act.section_"),
                form="named",
            )
            good |= self._act_section(ref, mention.laws, item)
            ref.raw_score = min(ref.raw_score, mention.score)
            refs.append(ref)
        if mention.rule == "act.assumed" and not good:
            return False
        if not good and not force:
            return False
        if start < mention.start:
            self._effect(refs[-1])
        placed = [self._put(ref) for ref in refs]
        if any(placed):
            mention.used = True
        return any(placed)

    def _act_section(self, ref: Ref, options: tuple[Law, ...], item: Item) -> bool:
        """Say where a section of an act is codified. True when that is known."""
        law = options[0]
        ref.jurisdiction = law.place
        if law.id[0] != "/":
            return self._state_act_section(ref, options, item)
        places: dict[str, Law] = {}
        for option in options:
            if option.id[0] != "/":
                continue
            if option.id.startswith("/us/usc/t") and option.id.count("/") == 3:
                title = option.id.split("/t")[1]
                if item.number in usc().get(title, {}):
                    places.setdefault(
                        f"{title}:{item.number}" + "".join(f"/{s}" for s in item.subs), option
                    )
                    continue
            for place in act_sections().find(option.id, item.number, item.subs):
                places.setdefault(place, option)
        ref.fields["act_section"] = item.number + "".join(f"({s})" for s in item.subs)
        if not places and law.id == "/us/pl/95/598" and item.number in usc()["11"]:
            places[f"11:{item.number}" + "".join(f"/{s}" for s in item.subs)] = law
        if not places and law.id.startswith("/us/usc/"):
            code_title = law.id.split("/")[3][1:]
            if item.number in usc().get(code_title, {}):  # "section 1964 of RICO"
                places[f"{code_title}:{item.number}" + "".join(f"/{s}" for s in item.subs)] = law
        if not places:
            ref.title = law.name or None
            ref.work_id = f"uslm:{law.id}"
            ref.id = f"uslm:{law.id}/s{item.number}" + "".join(f"/{s}" for s in item.subs)
            ref.pinpoint = section_pinpoint(item.number, item.subs)
            ref.raw_score = 0.8
            if len({o.id for o in options}) > 1:
                ref.status, ref.id, ref.work_id = "ambiguous", None, None
                ref.candidates = tuple(
                    dict.fromkeys(f"uslm:{o.id}/s{item.number}" for o in options)
                )
            return False
        if len(places) > 1:
            roots = {p.split("/")[0] for p in places}
            if len(roots) == 1:
                root = next(iter(roots))
                places = {root: next(iter(places.values()))}
            else:
                notes = {p: v for p, v in places.items() if not p.endswith("/note")}
                live = {p: v for p, v in notes.items() if not _status(p)}
                places = live or notes or places
        if len(places) > 2 and len({o.id for o in options}) == 1:
            first = next(iter(places))
            ref.title = law.name
            ref.work_id = f"uslm:{law.id}"
            ref.id = f"uslm:{law.id}/s{item.number}" + "".join(f"/{s}" for s in item.subs)
            ref.pinpoint = section_pinpoint(item.number, item.subs)
            ref.fields["starts_at"] = first.split("/")[0]
            ref.raw_score = 0.85
            return True
        if len(places) > 1:
            ref.status = "ambiguous"
            ref.candidates = tuple(usc_id(p) for p in places)
            ref.raw_score = 0.6
            ref.title = law.name
            return True
        place, chosen = next(iter(places.items()))
        base, *subs = place.split("/")
        title, _, section = base.partition(":")
        note = subs[-1:] == ["note"]
        fill_usc(ref, title, section, tuple(subs[:-1] if note else subs))
        if note and ref.id:
            ref.id += "/note"
            ref.fields["note"] = "true"
        ref.fields["act"] = chosen.name
        ref.fields["act_id"] = f"uslm:{chosen.id}"
        return True

    def _state_act_section(self, ref: Ref, options: tuple[Law, ...], item: Item) -> bool:
        law = options[0]
        number = item.number
        if law.transform and "{" in law.transform:
            if m := re.search(r"\{n\+(\d+)\}", law.transform):
                lead = re.match(r"\d+", number)
                number = law.transform.replace(
                    m[0], str(int(lead[0]) + int(m[1])) + number[lead.end() :] if lead else number
                )
            else:
                number = law.transform.replace("{n}", number)
        title, _, section = number.rpartition("/")
        fill_state(ref, law.id, title or None, section, item.subs)
        ref.fields["act"] = law.name
        if len({o.id for o in options}) > 1:
            ref.status, ref.candidates = (
                "ambiguous",
                tuple(dict.fromkeys(f"usstate:{o.id}" for o in options)),
            )
            ref.id = ref.work_id = None
        return True

    def _effect(self, ref: Ref) -> None:
        """``UCC as in effect in the State of New York``."""
        if (ref.work_id or "").endswith("us-ucc") and (m := _IN_EFFECT.match(self.text, ref.end)):
            place = state_code(m["state"])
            if place:
                ref.end = m.end()
                self._enacted(ref, place)
                self.enacted = place

    def _enacted(self, ref: Ref, place: str) -> None:
        """Where a state keeps this part of the Uniform Commercial Code."""
        pin = dict(ref.pinpoint)
        section = pin.get("section") or (f"{pin['article']}-101" if "article" in pin else "1-101")
        ref.fields["enacted_in"] = place
        if found := ucc_section(place, section):
            code, number = found
            title, _, rest = number.rpartition("/")
            ref.fields["enacted_as"] = (
                f"usstate:{code}" + (f"/t{title}" if title else "") + f"/s{rest}"
            )

    # -- state codes

    def _state_form_before(self, pos: int) -> tuple[int, tuple[str, ...], str | None] | None:
        """Return a state code that ends right before ``pos``: start, codes, title."""
        text = self.text
        low = max(0, pos - 90)
        segment = text[low:pos]
        middle = _MIDDLE.search(segment)
        title = None
        stop = len(segment.rstrip(" ,\n\xa0(["))
        if middle and middle.start():
            title = middle["title"]
            stop = middle.start()
        table = state_forms()
        words = list(re.finditer(r"[^\s,]+", segment[:stop]))
        best = None
        key = ""
        for word in reversed(words[-9:]):
            key = squash(word[0]) + key
            if key in table and (word[0][0].isupper() or word[0][0] == "("):
                best = word.start()
                codes = table[key]
        if best is None:
            return None
        written = segment[best:stop]
        if (
            len(squash(written)) < _SHORT_FORM
            and (  # "(as | - Section 7.12", "OS\t0.655"
                "\t" in segment[best:]
                or "\n" in segment[best:]
                or (not written[-1:].isupper() and "." not in written)
            )
        ):
            return None
        if title is None and (
            lead := re.search(r"\b(?P<title>\d{1,4}[A-Z]?(?:\.\d+)?)\s+$", segment[:best])
        ):
            needs = any("{title}" in state_codes()[c].cite for c in codes)
            if needs:
                title, best = lead["title"], lead.start()
        return low + best, codes, title

    def _state_form_at(self, pos: int) -> tuple[int, tuple[str, ...]] | None:
        """Return a state code that starts at ``pos``: end, codes."""
        table = state_forms()
        key = ""
        best = None
        if not self.text[pos : pos + 1].isupper():
            return None
        for i, word in enumerate(re.finditer(r"[^\s,;()]+,?", self.text[pos : pos + 110])):
            if i > 12:
                break
            added = squash(word[0])
            key += added
            if added and key in table:
                best = pos + word.end() - (word[0][-1] == ","), table[key]
        if (
            best
            and self.text[best[0] - 1] == "."
            and not re.search(r"[A-Za-z]\.[A-Za-z]?\.?$", self.text[pos : best[0]])
        ):
            best = (
                best[0]
                - (
                    1
                    if self.text[best[0] - 2].islower()
                    and len(self.text[pos : best[0]].split()[-1]) > 6
                    else 0
                ),
                best[1],
            )
        return best

    def _put_state(
        self, start: int, items: list[Item], end: int, title: str | None, codes: tuple[str, ...]
    ) -> bool:
        table = state_codes()
        fits = [c for c in codes if table[c].pattern.fullmatch(items[0].number) or c == "us-ucc"]
        if len(fits) > 1 and title is None:
            fits = [c for c in fits if "{title}" not in table[c].cite] or fits
        if len(fits) > 1:
            fits = self._home(fits)
        elif not fits and len(codes) == 1:
            fits = list(codes)
        if not fits:
            return False
        done = False
        for i, item in enumerate(items):
            last = i == len(items) - 1
            ref = Ref(
                start if not i else item.start,
                end if last else item.end,
                "legislation",
                "state.section",
                jurisdiction=table[fits[0]].place,
            )
            number, own = item.number, title
            if i and item.joined in ("to", "-", "through") and number.isdigit():
                lead = re.match(r".*[:.-]", items[0].number)
                number = (lead[0] if lead else "") + number
            if own is None and ":" in number and "{title}" in table[fits[0]].cite:
                own, _, number = number.partition(":")
            fill_state(ref, fits[0], own, number, item.subs)
            if len(fits) > 1:
                ref.status, ref.id, ref.work_id = "ambiguous", None, None
                ref.candidates = tuple(f"usstate:{c}" for c in fits)
                ref.raw_score = 0.6
            elif own is None and "{title}" in table[fits[0]].cite:
                ref.fields["missing"] = "title"
            done |= self._put(ref)
        return done

    def _home(self, codes: list[str]) -> list[str]:
        """Return the codes of the state this text is about, when one stands out."""
        names = {v: k for k, v in STATE_NAMES.items()}
        counts = {c: len(re.findall(names.get(c[3:5], "\0"), self.text, re.I)) for c in codes}
        top = max(counts.values())
        best = [c for c in codes if counts[c] == top]
        return best if top else codes

    def _state_numbers(self) -> None:
        """Codes cited without a section sign: ``RCW 7.56.010``, ``35 ILCS 200/21-75``."""
        text = self.text
        for m in _INNER_NUMBER.finditer(text):
            if not self._free(m.start(), m.end()):
                continue
            form = self._state_form_before(m.start())
            if not form or text[form[0] : m.start()].strip()[-1:] in ",;":
                continue
            begin, codes, title = form
            table = state_codes()
            items = read_sections(text, m.start())
            if not items:
                continue
            number = re.sub(r"[.,:]+$", "", m[0])
            pattern_fits = [c for c in codes if table[c].pattern.fullmatch(number)]
            if not pattern_fits:
                continue
            if "/" in number:
                head, _, rest = number.partition("/")
                sub = re.compile(r"(?:\([a-z0-9-]{1,5}\))*").match(text, m.start() + len(number))
                subs = tuple(re.findall(r"\(([^()]+)\)", sub[0])) if sub else ()
                items = [Item(m.start(), sub.end() if sub else m.end(), number, subs, "")]
                del head, rest
            elif items[0].number != number:
                items = [Item(m.start(), m.start() + len(number), number, (), "")]
            self._put_state(begin, items, items[-1].end, title, tuple(pattern_fits))

    def _codes_of_states(self) -> None:
        """``1979 P.A. 12``, ``Chapter 59.12 RCW`` and ``Government Code Section 53243``."""
        text = self.text
        for m in _MICHIGAN_ACT.finditer(text):
            title = f"{m['year']} PA {m['number']}"
            ref = Ref(m.start(), m.end(), "legislation", "act.michigan", jurisdiction="us-mi")
            ref.status, ref.title, ref.date = "unresolved", title, m["year"]
            self._put(ref)
        for m in _WASHINGTON.finditer(text):
            code = "us-wa-rcw" if m["code"] == "RCW" else "us-wa-admin"
            unit = m["unit"].lower().rstrip("s")
            ref = Ref(m.start(), m.end(), "legislation", "state.division", jurisdiction="us-wa")
            ref.work_id, ref.title = f"usstate:{code}", state_codes()[code].name
            ref.id = f"{ref.work_id}/{'ch' if unit == 'chapter' else 't'}{m['number']}"
            ref.pinpoint = ((unit, m["number"]),)
            self._put(ref)
        for m in _COMMENCING.finditer(text):
            codes = self._state_form_at_name(f"California {m['name']} Code")
            if codes:
                ref = Ref(m.start(), m.end(), "legislation", "state.division", jurisdiction="us-ca")
                ref.work_id, ref.title = f"usstate:{codes[0]}", state_codes()[codes[0]].name
                ref.id = ref.work_id
                ref.pinpoint = ((m["unit"].lower(), m["number"]),)
                ref.fields["starts_at"] = m["section"]
                self._put(ref)
        for m in _STATE_AMENDMENT.finditer(text):
            place = state_code(m["after"] or m["before"])
            number = m["number"] if m["number"].isdigit() else str(_roman(m["number"]))
            if place and f"{place}-const" in state_codes():
                self._constitution(m.start(), m.end(), place, "amendment", int(number), "")
        for m in _FAR_PART.finditer(text) if "FAR" not in self.others else ():
            ref = Ref(m.start(), m.end(), "legislation", "rule.far", form="named")
            ref.work_id, ref.title = "uslm:/us/cfr/t48", "Federal Acquisition Regulation"
            ref.id = f"{ref.work_id}/pt{m['part']}"
            ref.pinpoint = (("part", m["part"]),)
            self._put(ref)
        if self.land == "other" or _OTHER_CODES.search(text):
            return
        at_home = _CALIFORNIA.search(text) is not None
        for m in _CODE_FIRST.finditer(text):
            before = _PART_OF_NAME.search(text, max(0, m.start() - 30), m.start())
            anchor = _ANCHOR.match(text, m.end())
            if before or not anchor or not self._free(m.start(), anchor.end()):
                continue
            alone = m["name"] == "Government" and _CALIFORNIA_ALONE.match(text, anchor.end())
            found = self._state_form_at_name(f"California {m['name']} Code")
            items = read_sections(text, anchor.end())
            if items and found and (at_home or alone):
                self._put_state(m.start(), items, items[-1].end, None, found)

    @staticmethod
    def _state_form_at_name(name: str) -> tuple[str, ...]:
        return state_forms().get(squash(name), ())

    # -- acts without a section

    def _whole(self, ref: Ref, mention: LawMention) -> None:
        options = mention.laws
        options = tuple(o for o in options if o.whole_code) or options
        law = options[0]
        ref.title = law.name
        ref.jurisdiction = law.place
        prefix = "uslm:" if law.id[0] == "/" else "usstate:"
        roots = {
            "/".join(o.id.split("/")[:5]) if o.id.startswith(("/us/pl", "/us/act")) else o.id
            for o in options
        }
        if len(roots) > 1:
            ref.status = "ambiguous"
            ref.candidates = tuple(dict.fromkeys(prefix + o.id for o in options))
            ref.raw_score = 0.6
            return
        ref.work_id = prefix + law.id
        ref.id = ref.work_id
        if law.id[0] != "/" and law.base:
            ref.id = f"{ref.work_id}/{law.base}"
        base = next((o.base for o in options if o.base), "")
        if base and not law.whole_code:
            ref.fields["starts_at"] = base
        if law.year:
            ref.date = law.year
        if law.place == "us" and base:
            title, _, section = base.partition(":")
            ref.url = usc_url(title, section)

    def _whole_acts(self) -> None:
        text = self.text
        for m in _WHOLE_TITLE.finditer(text):
            if m["title"] in usc():
                ref = Ref(m.start(), m.end(), "legislation", "usc.title")
                ref.work_id = ref.id = f"uslm:/us/usc/t{m['title']}"
                ref.pinpoint = (("title", m["title"]),)
                self._put(ref)
        for mention in self.mentions:
            if mention.used or (
                mention.rule == "act.unsure"
                and text[mention.start : mention.end] not in self.defined
                and self.opinion
            ):
                continue
            if mention.rule == "act.unsure" and len(mention.laws) > 1:
                continue
            law = mention.laws[0]
            words = text[mention.start : mention.end]
            if (
                law.whole_code
                and law.place != "us"
                and mention.rule == "act.name"
                and not _names_state(words)
            ):
                continue
            if _is_label(text, mention):
                continue
            ref = Ref(
                mention.start,
                mention.end,
                "legislation",
                mention.rule,
                form="named",
                raw_score=mention.score,
            )
            self._whole(ref, mention)
            self._effect(ref)
            if mention.start in self.unclear and ref.id:
                ref.status, ref.raw_score = "ambiguous", 0.6
                ref.candidates = (ref.id, "ukleg:ukpga/2000/36")
                ref.id = ref.work_id = None
            self._put(ref)

    # -- sections without a law

    def _bare(self) -> None:
        """``§ 1983`` and ``section 362(d)``, tied to a law the text cites elsewhere."""
        text = self.text
        known: dict[str, list[Ref]] = {}
        for ref in self.refs:
            pin = dict(ref.pinpoint)
            if "section" in pin and ref.id:
                known.setdefault(pin["section"], []).append(ref)
                if own := ref.fields.get("act_section"):
                    known.setdefault(own.partition("(")[0], []).append(ref)
        titles = {
            (r.work_id or "").rsplit("/t", 1)[-1] for r in self.refs if r.rule_id.startswith("usc")
        }
        if not self.opinion:
            self._tax()
            return
        foreign: set[str] = set()
        for m in _ANCHOR.finditer(text):
            if text[m.start()] in "Aa":
                continue
            items = read_sections(text, m.end())
            if not items or not self._free(m.start(), items[0].end):
                continue
            if _LAND.match(text, items[-1].end):
                foreign.add(items[-1].number)
                continue
            if (
                items[0].number not in known
                and "Restatement" in text[max(0, m.start() - 160) : m.start()]
            ):
                foreign.update(i.number for i in items)
                continue
            if text[m.start()] == "§" and _secondary(text, m.start()):
                foreign.update(i.number for i in items)
                continue
            if items[0].number in foreign and items[0].number not in known:
                continue
            of_act = re.compile(
                r"\s+of\s+(?:the|this|that|such|said)\s+(?:Act|Code|statute|regulations?|[Oo]rdinance)\b"
            ).match(text, items[-1].end)
            for i, item in enumerate(items):
                start = m.start() if not i else item.start
                last = i == len(items) - 1
                end = of_act.end() if of_act and last else item.end
                ref = Ref(start, end, "legislation", "section.bare", form="relative")
                source = known.get(item.number, [])
                near = max(
                    (r for r in source),
                    key=lambda r: (r.start < start, -abs(r.start - start)),
                    default=None,
                )
                if near is not None:
                    same_act = near.fields.get("act_section", "").partition("(")[
                        0
                    ] == item.number and item.number not in (dict(near.pinpoint).get("section"),)
                    copy_section(ref, near, item, act=same_act)
                    ref.raw_score = 0.9
                elif item.number in _FAMOUS and _FAMOUS[item.number] in (
                    titles or {_FAMOUS[item.number]}
                ):
                    fill_usc(ref, _FAMOUS[item.number], item.number, item.subs)
                    ref.raw_score = 0.85
                elif not self._recent(ref, item, of_act is not None):
                    ref.status, ref.raw_score = "unresolved", 0.6
                    ref.pinpoint = section_pinpoint(item.number, item.subs)
                self._put(ref)

    def _tax(self) -> None:
        """``Section 409A`` in a contract: numbers so distinctive that nobody names the Code."""
        for m in _TAX_SECTION.finditer(self.text):
            items = read_sections(self.text, m.end())
            if items and not re.match(
                r"\s+(?:of|to)\s+(?:this|the)\s+(?:Agreement|Plan|Lease)",
                self.text[items[-1].end : items[-1].end + 30],
            ):
                self._put(
                    self._usc_ref(
                        m.start(), items[0].end, "26", items[0], "section.tax", "relative"
                    )
                )

        for m in _SUBCHAPTER.finditer(self.text):
            ref = Ref(m.start(), m.end(), "legislation", "section.tax", form="relative")
            ref.work_id = "uslm:/us/usc/t26"
            ref.id = f"{ref.work_id}/sch{m[1]}"
            ref.pinpoint = (("subchapter", m[1]),)
            ref.fields["starts_at"] = f"26:{_SUBCHAPTERS[m[1]]}"
            self._put(ref)
        for m in _BARE_TAX.finditer(self.text):
            item = Item(m.start(), m.end(), m[0], (), "")
            self._put(self._usc_ref(m.start(), m.end(), "26", item, "section.tax", "relative"))

    def _recent(self, ref: Ref, item: Item, of_act: bool) -> bool:
        """Return the last act named before, if it has such a section."""
        if not of_act:
            return False
        i = bisect_left(self.mentions, ref.start, key=lambda x: x.start)
        for mention in reversed(self.mentions[max(0, i - 6) : i]):
            if not mention.laws[0].whole_code and self._act_section(ref, mention.laws, item):
                ref.raw_score = 0.75
                ref.rule_id = "section.recent_act"
                return True
        ref.fields.clear()
        ref.id = ref.work_id = ref.title = ref.url = None
        ref.candidates = ()
        return False


_TAX_SECTION = Scanner(
    r"\b[Ss]ections?\s+(?=(?:409A|280G|4999|4980[BDH]|457A|162\(m\)|83\(b\)|401\(k\)|501\(c\)\(3\)|338\(h\)\(10\)|1445|7872)(?!\w))"
)
_BARE_TAX = Scanner(r"(?<![\w.§$-])(?:409A|280G|162\(m\))(?![\w-])")
_SUBCHAPTER = Scanner(
    r"\b[Ss]ubchapter\s+([MSK])\b(?=\)|\s+(?:or|of\s+the\s+Code|status|corporation|election)|[,;.])"
)
_SOURCE = re.compile(r"(?P<word>[A-Z][\w.'’-]*|\d{4}|\))[,.]?\s*(?:\([^()]{1,30}\)\s*)?$")
_LEADS = frozenset(
    [
        "See",
        "Under",
        "Cf",
        "Cf.",
        "In",
        "But",
        "And",
        "While",
        "Although",
        "Because",
        "Since",
        "By",
        "With",
        "That",
        "If",
        "When",
        "As",
        "Where",
        "Although",
        "Both",
        "Thus",
        "Accordingly",
        "Sec",
        "U.S.C.",
    ]
)


def _secondary(text: str, pos: int) -> bool:
    """Whether a section sign follows a treatise: ``Wigmore, § 192``."""
    m = _SOURCE.search(text, max(0, pos - 40), pos)
    if not m or m["word"].rstrip(".,") in _LEADS or m["word"] in _LEADS:
        return False
    before = text[max(0, pos - 120) : pos]
    return m["word"][0].isalpha() or bool(
        re.search(r"Restatement|Procedure|Jur\.|C\.\s?J\.\s?S|Law of|Treatise", before)
    )


_MIDDLE = re.compile(
    r",?\s*(?:[Tt]it(?:le|\.)|[Cc]h(?:apter|ap\.|\.)|[Cc]\.|[Aa]rt(?:icle|\.))\s*(?P<title>\d{1,3}[A-Z]{0,2}(?:\.\d+)?|[IVXLC]+),?\s*$"
)
_INNER_NUMBER = re.compile(
    r"(?=[\d])(?<=[A-Za-z.\s])(?<!\$)\b(?:(?:(?<=CPLR\s)|(?<=C\.P\.L\.R\.\s)|(?<=SCPA\s))\d{3,4}\b(?!-)|\d{1,4}[A-Z]?(?:\.\d{1,2})?[-.:/]\d[\w.:/-]*\w)"
)


_MAY_PRECEDE = frozenset(
    [
        "the",
        "of",
        "and",
        "or",
        "under",
        "see",
        "in",
        "by",
        "to",
        "federal",
        "united",
        "states",
        "us",
        "u.s.",
        "s.u.",
        "a",
        "an",
        "that",
        "for",
        "with",
        "violates",
        "violating",
        "per",
        "cf.",
        "e.g.",
        "but",
        "section",
        "both",
        "like",
        "unlike",
        "since",
        "because",
        "if",
        "when",
        "while",
        "although",
        "as",
        "our",
        "pursuant",
        "where",
        "thus",
        "how",
        "what",
        "which",
        "any",
        "such",
        "said",
    ]
)


def _cut_off(text: str, start: int, low: int) -> bool:
    """Whether the match is only the end of a longer, unknown name."""
    m = re.search(r"([^\s]+) $", text[max(low, start - 30) : start])
    joined = re.search(r"\b([A-Z][a-z]+)\s+(?:and|&)\s+$", text[max(low, start - 30) : start])
    if (
        joined
        and re.match(r"[A-Z][a-z]+\s+Act\b", text[start : start + 30])
        and joined[1] not in ("Act", "Acts", "Code", "Law", "Laws", "Regulations", "Rules")
    ):
        return True  # "Health and Safety Act" is no SAFETY Act
    if not m or (m[1][-1] in ',;:.)”"' and m[1].lower() not in ("u.s.",)):
        return False
    if m[1].lower() in STATE_NAMES:
        return True
    return m[1][0].isupper() and m[1].lower() not in _MAY_PRECEDE and not m[1].isupper()


def _word_end(text: str, start: int) -> int:
    m = _LAW_START.match(text, start)
    return m.end() if m else start + 1


_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman(text: str) -> int:
    if text.isdigit():
        return int(text)
    if not text or set(text) - set(_ROMAN_VALUES):
        return 0
    total = 0
    for ch, after in zip(text, f"{text[1:]} ", strict=True):
        value = _ROMAN_VALUES[ch]
        total += -value if _ROMAN_VALUES.get(after, 0) > value else value
    return total


_ET_SEQ = re.compile(r",?\s*(?:et\.?\s*seq\b\.?|ET\s+SEQ\b\.?)")


def _et_seq(text: str, end: int) -> int:
    m = _ET_SEQ.match(text, end)
    return m.end() if m else end


def _split(items: list[Item], title: str) -> list[Item]:
    """Turn ``323-325`` into a range when no section has that number."""
    table = usc().get(title, {})
    out: list[Item] = []
    for item in items:
        head, dash, tail = item.number.rpartition("-")
        if item.number not in table and dash and head in table and tail in table:
            out.append(Item(item.start, item.end, head, item.subs, item.joined))
        else:
            out.append(item)
    return out


_RULE_TITLES = {"Civil": "28a", "Evid": "28a", "App": "28a", "Crim": "18a", "Bankr": "11a"}


def _rule_set(text: str) -> str:
    key = squash(text)
    if key.startswith("crim") or key in ("frcrp", "crp"):
        return "Crim"
    if key.startswith("ev") or key in ("fre", "e"):
        return "Evid"
    if key.startswith("app") or key in ("frap", "ap"):
        return "App"
    if key.startswith("bank") or key == "frbp":
        return "Bankr"
    return "Civil"


def _rule_exists(which: str, number: str) -> bool:
    return f"courtRules/{which}/rule{number}" in usc().get(_RULE_TITLES.get(which, ""), {})


def _status(place: str) -> str:
    title, _, section = place.split("/", maxsplit=1)[0].partition(":")
    row = usc().get(title, {}).get(section)
    return row[0] if row else "unknown"


# --- filling in the answer --------------------------------------------------


def usc_url(title: str, section: str) -> str | None:
    """Return the official page of a section."""
    if "/" in section or not title or title.endswith("a"):
        return None
    return f"https://uscode.house.gov/us/usc/t{title}/s{section}/"


def usc_id(place: str) -> str:
    """``15:78j/b`` to ``uslm:/us/usc/t15/s78j/b``."""
    title, _, rest = place.partition(":")
    return f"uslm:/us/usc/t{title}/s{rest}"


def fill_usc(ref: Ref, title: str, section: str, subs: tuple[str, ...]) -> None:
    """Point a reference at a section of the US Code."""
    row = usc().get(title, {}).get(section)
    ref.jurisdiction = "us"
    ref.work_id = f"uslm:/us/usc/t{title}"
    ref.id = f"{ref.work_id}/s{section}" + "".join(f"/{s}" for s in subs)
    ref.pinpoint = section_pinpoint(section, subs)
    if row is None:
        ref.fields["exists"] = "false"
        return
    status, target, heading = row
    ref.title = heading or None
    ref.url = usc_url(title, section)
    if status:
        ref.fields["status"] = status
    if target:
        ref.fields["now"] = usc_id(target)


def fill_cfr(ref: Ref, title: str, number: str, subs: tuple[str, ...]) -> None:
    """Point a reference at a section or part of the CFR."""
    table = cfr().get(title, {})
    ref.jurisdiction = "us"
    ref.work_id = f"uslm:/us/cfr/t{title}"
    if "." in number:
        kept = 0  # "1.401(a)-1" style numbers keep their letters
        ref.id = f"{ref.work_id}/s{number}" + "".join(f"/{s}" for s in subs[kept:])
        ref.pinpoint = section_pinpoint(number, subs)
        if number in table:
            ref.url = f"https://www.ecfr.gov/current/title-{title}/section-{number}"
        elif table:
            ref.fields["exists"] = "false"
        part = number.partition(".")[0]
        ref.title = table.get(f"p{part}") or None
    else:
        ref.id = f"{ref.work_id}/pt{number}"
        ref.pinpoint = (("part", number),)
        ref.title = table.get(f"p{number}") or None
        if f"p{number}" in table:
            ref.url = f"https://www.ecfr.gov/current/title-{title}/part-{number}"


def fill_cfr_place(ref: Ref, title: str, place: str, name: str) -> None:
    """Point a named regulation at its part of the CFR."""
    first = place.split("..", maxsplit=1)[0]
    fill_cfr(ref, title, first, ())
    ref.title = name
    if ".." in place:
        ref.fields["through"] = place.split("..")[1]


def fill_state(ref: Ref, code: str, title: str | None, number: str, subs: tuple[str, ...]) -> None:
    """Point a reference at a section of a state code."""
    row = state_codes().get(code)
    if row is None:
        return
    ref.jurisdiction = row.place
    ref.work_id = f"usstate:{code}"
    where = f"/t{title}" if title else ""
    ref.id = f"{ref.work_id}{where}/s{number}" + "".join(f"/{s}" for s in subs)
    pin = section_pinpoint(number, subs)
    ref.pinpoint = (("title", title), *pin) if title else pin
    ref.title = row.name
    if row.url and ("{title}" not in row.url or title):
        ref.url = _fill_url(row.url, title or "", number)


def _fill_url(template: str, title: str, number: str) -> str | None:
    parts = number.split("-" if "-" in number else ":" if ":" in number else ".")
    out = template.replace("{section}", number).replace("{title}", title)
    for m in re.finditer(r"\{(\d)(?::(\d+))?\}", template):
        i = int(m[1]) - 1
        if i >= len(parts):
            return None
        part = parts[i]
        if m[2]:
            lead = re.match(r"\d*", part)
            digits = lead[0] if lead else ""
            part = digits.zfill(int(m[2])) + part[len(digits) :]
        out = out.replace(m[0], part)
    return out


def copy_section(ref: Ref, source: Ref, item: Item, *, act: bool) -> None:
    """Take the law of an earlier reference and this one's own subdivisions."""
    ref.jurisdiction, ref.work_id = source.jurisdiction, source.work_id
    ref.title, ref.url, ref.antecedent = source.title, source.url, source
    ref.fields = {
        k: v for k, v in source.fields.items() if k in ("act", "act_id", "status", "now", "exists")
    }
    section = dict(source.pinpoint).get("section", item.number)
    title = dict(source.pinpoint).get("title")
    root = (source.id or "").split(f"/s{section}")[0] + f"/s{section}"
    if act:
        ref.fields["act_section"] = item.number + "".join(f"({s})" for s in item.subs)
    ref.id = root + "".join(f"/{s}" for s in item.subs)
    pin = section_pinpoint(section, item.subs)
    ref.pinpoint = (("title", title), *pin) if title else pin
