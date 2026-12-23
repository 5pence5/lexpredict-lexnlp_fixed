"""Identifier and personal data extraction for English.

This module finds numbers and codes that name a person, an account, a security or a filing,
validates them, and says why each one was accepted.

Confidence:
  * high: a label next to the value names its type and nothing contradicts it, or the form
    itself can hardly be anything else (an e-mail address, an IBAN whose check digits pass,
    an international phone number).
  * medium: the form is typical and valid but no label is next to it, or the label is
    indirect (a table heading, a general word such as "account").
  * low: the check digit failed, the number breaks an allocation rule, the type cannot be
    decided, or the form alone is weak evidence.

Check:
  * passed or failed: the type has a check digit.
  * none: the type has no check digit, so a mistyped value cannot be noticed.

A passed check digit does not mean that the number was ever issued.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from bisect import bisect_left
from collections.abc import Callable, Collection, Generator
from datetime import date
from functools import cache
from typing import Any, NamedTuple

import phonenumbers
import regex as re
from stdnum import bic, figi, iban, isin, lei, luhn, numdb
from stdnum.gb import sedol
from stdnum.us import ein, rtn

from lexnlp.extract.common.annotations.identifier_annotation import IdentifierAnnotation
from lexnlp.extract.en.cusip import is_cusip_valid

PASSED, FAILED, NO_CHECK = "passed", "failed", "none"
CONFIDENCE_LEVELS = ("low", "medium", "high")

# "tin" is a US taxpayer number that may be an SSN, an ITIN or an EIN.
PERSONAL_TYPES = (
    "ssn",
    "itin",
    "tin",
    "partial_ssn",
    "bank_account",
    "partial_account",
    "iban",
    "payment_card",
    "passport",
    "date_of_birth",
    "email",
    "phone",
)
IDENTIFIER_TYPES = PERSONAL_TYPES + (
    "ein",
    "routing_number",
    "bic",
    "cusip",
    "isin",
    "sedol",
    "lei",
    "figi",
    "us_patent",
    "us_patent_application",
    "us_patent_publication",
    "us_trademark_serial",
    "us_trademark_registration",
    "us_copyright_registration",
)

# Hyphen, soft hyphen, non-breaking hyphen, en dash and their relatives.
DASH = r"[\-\u00AD\u2010-\u2015\u2212]"
SPACE = r"[^\S\n]"
LINE_BREAK = rf"{SPACE}{{0,8}}\n{SPACE}{{0,8}}"
DASH_JOIN = rf"{DASH}(?:{LINE_BREAK})?"
ANY_JOIN = rf"(?:{SPACE}?{DASH}(?:{LINE_BREAK}|{SPACE})?|{LINE_BREAK}|{SPACE})"
NUMBER_START = r"(?<![\w$€£¥+*@#]|\d[.,/]|[\-\u2010-\u2015\u2212])"
NUMBER_END = r"(?![\w%*@#]|[.,/]\d|[\-\u00AD\u2010-\u2015\u2212]\w)"

NUMBER_WORD = r"(?:\s{0,3}(?:(?:numbers?|codes?|address)\b|(?:no\s(?=s\.)s|nos?|num)\b\.?|\#s?))"
LABELS = (
    # Numbers that only look like identifiers.
    (
        "other",
        rf"(?:purchase\s+orders?|(?-i:P\.?O\.?)|orders?|invoices?|tracking|dockets?|cases?|claims?|polic(?:y|ies)|parts?|"
        rf"models?|items?|(?-i:SKU|UPC|ISBN|ISSN|NHS|NPI|FIPS|SIC|NAICS)|files?|ref(?:erence|\.)?|tickets?|lots?|"
        rf"permits?|licen[sc]es?|sections?|sec\.|§§?|articles?|chapters?|forms?|versions?|zip|box|project|"
        rf"batch|contract|release|"
        rf"(?:european|japanese|canadian|chinese|german|french|british|u\.?k\.?|korean|australian|foreign|(?-i:EP|JP))"
        rf"\s{{1,3}}pat(?:ents?|\.))"
        rf"{NUMBER_WORD}?",
    ),
    ("ssn", rf"(?:SSNs?|S\.S\.N\.?|SS(?=\s?\#)|soc(?:ial|\.)\s{{0,3}}sec(?:urity|\.)){NUMBER_WORD}?"),
    ("itin", rf"(?:ITINs?|individual\s{{1,3}}tax(?:payer)?\s{{1,3}}(?:identification|i\.?d\.?)){NUMBER_WORD}?"),
    (
        "ein",
        rf"(?:F?EINs?|F?\.?E\.I\.N\.?|(?-i:I\.?R\.?S\.?)(?=\s?\#|\s{{1,3}}(?:no|num|identification|i\.?d\b))(?:\s{{1,3}}(?:identification|i\.?d\b\.?))?|"
        rf"(?:I\.?R\.?S\.?\s{{1,3}})?employer(?:['’]s)?\s{{1,3}}(?:identification|i\.?d\b\.?)|"
        rf"fed(?:eral|\.)\s{{1,3}}(?:tax(?:payer)?\s{{1,3}})?(?:identification|i\.?d\b\.?)){NUMBER_WORD}?",
    ),
    ("tin", rf"(?:(?-i:TINs?)|tax(?:payer)?(?:['’]s)?\s{{1,3}}(?:identification|i\.?d\b\.?)){NUMBER_WORD}?"),
    ("iban", rf"(?:IBANs?|international\s{{1,3}}bank\s{{1,3}}account){NUMBER_WORD}?"),
    (
        "routing_number",
        rf"(?:(?:(?-i:ABA|RTN)\s?/?\s?)?(?:bank\s{{1,3}})?(?:transit\s?/?\s?routing|routing(?:\s?(?:/|and|&)?\s?transit)?|"
        rf"transit(?=\s{{0,3}}(?:no|num|\#)))|(?-i:ABA|RTN)){NUMBER_WORD}?",
    ),
    (
        "bic",
        rf"(?:(?-i:SWIFT|S\.W\.I\.F\.T\.)(?:\s?[/\-]\s?(?-i:BIC))?|(?-i:BIC)(?:\s?[/\-]\s?(?-i:SWIFT))?|"
        rf"swift(?=\s{{1,3}}(?:code|no|num))|"
        rf"bank\s{{1,3}}identifier\s{{1,3}}code){NUMBER_WORD}?",
    ),
    (
        "bank_account",
        rf"(?:(?:bank|checking|savings|deposit|beneficiary|brokerage)\s{{1,3}})?(?:accounts?|accts?\b\.?|a/c|(?-i:DDA)){NUMBER_WORD}?",
    ),
    (
        "payment_card",
        rf"(?:visa|master\s?card|amex|american\s{{1,3}}express|(?:(?:credit|debit|payment|charge|discover)\s{{1,3}})?(?<!\bID\s)cards?)"
        rf"{NUMBER_WORD}?",
    ),
    ("passport", rf"passports?{NUMBER_WORD}?"),
    (
        "date_of_birth",
        r"(?:date\s{1,3}of\s{1,3}birth|birth\s?date|D\.?O\.?B\b\.?|born\s{1,3}in\s{1,3}[^\d;.\n]{1,40}?\s{1,3}on|born(?:\s{1,3}on)?)",
    ),
    (
        "phone",
        rf"(?:tel(?:ephone|efax|ecop(?:y|ier)|\.)?|(?:cell|mobile)?\s?phones?|fax|facsimile|cell|mobile){NUMBER_WORD}?",
    ),
    ("email", r"e-?mails?"),
    ("cusip", rf"(?:CUSIPs?|(?-i:CINS|PPN)|private\s{{1,3}}placement\s{{1,3}}number){NUMBER_WORD}?"),
    ("isin", rf"(?:ISINs?|international\s{{1,3}}securities\s{{1,3}}identification){NUMBER_WORD}?"),
    ("sedol", rf"SEDOLs?{NUMBER_WORD}?"),
    ("lei", rf"(?:(?-i:LEIs?)|legal\s{{1,3}}entity\s{{1,3}}identifiers?){NUMBER_WORD}?"),
    ("figi", rf"(?:FIGIs?|financial\s{{1,3}}instrument\s{{1,3}}global\s{{1,3}}identifiers?){NUMBER_WORD}?"),
    ("us_patent_publication", rf"(?:publication|pub\.){NUMBER_WORD}"),
    (
        "application",
        rf"(?:(?:applications?|appl?n?\.)(?:\s{{1,3}}ser(?:ial|\.))?|ser(?:ial|\.)|s/n){NUMBER_WORD}?",
    ),
    ("registration", rf"(?:registrations?|regs?\.){NUMBER_WORD}"),
    (
        "us_patent",
        rf"(?:(?:u\.?\s?s\.?|united\s{{1,3}}states)\s{{0,3}}(?:(?:design|plant|reissue|utility)\s{{1,3}})?pat(?:ents?|\.)"
        rf"{NUMBER_WORD}?|pat(?:ents?|\.)(?:{NUMBER_WORD}|(?=\s?:)))",
    ),
)
RE_LABEL = re.compile(
    r"(?<![\w])(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in LABELS) + r")(?!\w)", re.IGNORECASE
)
# A label may stand for several types; the value then decides.
LABEL_TYPES = {
    "application": ("us_patent_application", "us_trademark_serial", "us_patent_publication"),
    "registration": ("us_copyright_registration", "us_trademark_registration"),
    "us_patent": ("us_patent", "us_patent_application"),
    "us_patent_publication": ("us_patent_publication",),
    "bank_account": ("partial_account", "bank_account"),
    "payment_card": ("payment_card", "partial_account"),
    "ssn": ("partial_ssn", "ssn"),
}
RE_LABEL_UNION = re.compile(r"\s?(?:/|,?\s{0,3}\b(?:or|and)\b)\s{0,3}", re.IGNORECASE)

# What may stand between a label and its value.
RE_TIGHT_GAP = re.compile(
    r"(?:[\s:;=.,(\[\"“”'‘’_|†)\]]{1,40}|[\-–—]\s|\#(?=\s?\w)|\*{1,2}(?=\s)|"
    r"\b(?:is|was|are|were|being|of|for|the|as|follows|numbers?|numbered|no|nos|id|it|its|"
    r"ending|ends|with|in|at|bank|last|four|4(?=\s+digits)|digits)\b){0,14}+",
    re.IGNORECASE,
)
LOOSE_GAP = 80
RE_GAP_BREAK = re.compile(r";|\n\s*\n|(?<=[a-z\d)\"”]{2})[.!?]\s+[A-Z\d]|[$€£¥]")
RE_GAP_END = re.compile(r"(?:[:(\[#=\"“]|\b(?:is|was|are|were|number|no\.?|of|as)|,)\s{0,3}$", re.IGNORECASE)
RE_TRAILING_LABEL = re.compile(r"\s{0,8}(?:\([^()\d]{0,120}\)\s{0,40})?\(\s?(?:the\s+)?[\"“]?")
RE_LIST = re.compile(r"\s{0,3}(?:[,;/&]\s{0,3}\.?(?:(?:and|or)\s{1,3})?|\b(?:and|or)\s{1,3})", re.IGNORECASE)
RE_UNIT = re.compile(
    r"\s{1,3}(?:(?:additional|authorized|issued|outstanding|new|common|preferred|ordinary|restricted)\s{1,3}){0,2}"
    r"(?:shares?|units?|dollars?|percent|votes?|warrants?|options?|bonds?|notes?|miles?|feet|acres|people|persons|"
    r"employees|holders|records?|items?|copies|pages?|times|days?|years?|months?|hours?|barrels|tons|gallons)\b",
    re.IGNORECASE,
)

RE_PERSON_LAYOUT = re.compile(rf"{NUMBER_START}\d{{3}}(?P<join>{ANY_JOIN})\d{{2}}{ANY_JOIN}\d{{4}}{NUMBER_END}")
RE_EMPLOYER_LAYOUT = re.compile(rf"{NUMBER_START}\d{{2}}(?P<join>{ANY_JOIN})\d{{7}}{NUMBER_END}")
RE_NINE_DIGITS = re.compile(rf"{NUMBER_START}(?:\d{{9}}|\d(?:{SPACE}\d){{8}}){NUMBER_END}")
# "123-45-6789,12-3456789" is a line of a CSV file.
DASHED_START = NUMBER_START.replace("[.,/]", "[./]")
DASHED_END = NUMBER_END.replace("[.,/]", "[./]")
RE_PERSON_DASHED = re.compile(rf"{DASHED_START}\d{{3}}{DASH_JOIN}\d{{2}}{DASH_JOIN}\d{{4}}{DASHED_END}")
RE_EMPLOYER_DASHED = re.compile(rf"{DASHED_START}\d{{2}}{DASH_JOIN}\d{{7}}{DASHED_END}")

RE_CARD = re.compile(
    rf"{NUMBER_START}(?:\d{{4}}(?:(?:{DASH_JOIN}|{SPACE}(?:\n)?|\n)\d{{4}}){{3}}|"
    rf"\d{{4}}(?:{DASH_JOIN}|{SPACE})\d{{6}}(?:{DASH_JOIN}|{SPACE})\d{{4,5}}|\d{{13,19}}){NUMBER_END}"
)
# Issuer prefixes and the lengths they are used with.
RE_CARD_ISSUER = re.compile(
    r"4(?:\d{12}|\d{15}|\d{18})|5[1-5]\d{14}|2(?:22[1-9]|2[3-9]\d|[3-6]\d\d|7[01]\d|720)\d{12}|3[47]\d{13}|"
    r"3(?:0[0-5]|[68]\d)\d{11}|(?:6011|64[4-9]\d|65\d\d|62\d\d)\d{12,15}|35(?:2[89]|[3-8]\d)\d{12,15}"
)

RE_ACCOUNT = re.compile(
    rf"(?:[A-Z]{{1,4}}{DASH}?)?(?:\d{{4}}(?:{SPACE}\d{{4}}){{1,3}}{SPACE}\d{{1,4}}|\d+(?:{DASH}\d+){{0,5}}){NUMBER_END}"
)
RE_BANK_CONTEXT = re.compile(
    r"\b(?:bank|checking|savings|deposit|beneficiary|routing|wire|ABA|SWIFT|IBAN)\b", re.IGNORECASE
)
RE_PASSPORT = re.compile(rf"(?=(?:[A-Z]*+\d){{5}})[A-Z\d]{{6,9}}{NUMBER_END}")
RE_BIC = re.compile(r"[A-Z]{6}[A-Z\d]{2}(?:[A-Z\d]{3})?(?!\w)")

MASK = r"[xX*•●#]"
RE_PARTIAL_SSN = re.compile(
    rf"(?<![\w*•●#]){MASK}{{3}}(?P<join>{ANY_JOIN})?{MASK}{{2}}{ANY_JOIN}?(?P<digits>\d{{4}}){NUMBER_END}"
)
RE_PARTIAL_ACCOUNT = re.compile(
    rf"(?<![\w*•●#]){MASK}{{2,20}}(?:(?:{SPACE}?{DASH}{SPACE}?|{SPACE}){MASK}{{1,6}}){{0,4}}(?:{DASH}|{SPACE})?(?P<digits>\d{{2,6}})"
    rf"{NUMBER_END}"
)
RE_PARTIAL_CARD = re.compile(rf"(?:{MASK}{{4}}(?:{DASH}|{SPACE})?){{3}}\d{{4}}")
RE_LAST_FOUR = re.compile(r"\b(?:ending|ends|last\s{1,3}(?:four|4))\b", re.IGNORECASE)
RE_FOUR_DIGITS = re.compile(rf"\d{{4}}{NUMBER_END}")

MONTHS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1
    )
}
MONTH = r"(?P<month_name>(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6})\.?"
RE_BIRTH_DATE = re.compile(
    rf"(?:(?P<year>\d{{4}})(?P<s>[\-/.])(?P<month>\d{{1,2}})(?P=s)(?P<day>\d{{1,2}})|"
    rf"(?P<first>\d{{1,2}})\s?(?P<s>[\-–/.])\s?(?P<second>\d{{1,2}})\s?(?P=s)\s?(?P<year>\d{{4}}|\d\d)|"
    rf"{MONTH}\s{{1,3}}(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s{{1,3}}(?P<year>\d{{4}})|"
    rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s{{1,3}}(?:of\s{{1,3}})?{MONTH},?\s{{1,3}}(?P<year>\d{{4}}))(?![\w/]|[\-.]\d)",
    re.IGNORECASE,
)

RE_EMAIL = re.compile(
    r"(?<![\w.%+\-'])[A-Za-z0-9_](?:[\w.%+\-']{0,62}[\w%+\-])?@(?:[A-Za-z0-9\-]{1,63}\.){1,8}[A-Za-z]{2,24}(?![\w@\-])"
)
PHONE_JOIN = r"(?:\s{0,2}[\-–.\u2010-\u2012]\s{0,2}|\s)"
RE_US_PHONE_FORM = re.compile(
    rf"(?<![\w\-.+$]|\d[(/)])(?:(?:\+|00|011{PHONE_JOIN}?)?1{PHONE_JOIN})?"
    rf"(?:\([2-9]\d\d\)\s{{0,2}}(?:[\-–]\s?)?|[2-9]\d\d(?P<join>{PHONE_JOIN}|/\s?))[2-9]\d\d{PHONE_JOIN}\d{{4}}"
    r"(?![\w]|[\-–.,\u2010-\u2012]\d)"
)
RE_BARE_PHONE = re.compile(rf"1?[2-9]\d\d[2-9]\d{{6}}{NUMBER_END}")
RE_FOREIGN_PHONE = re.compile(
    r"(?<![\w+])(?:\+|011[\s\-])\s?[1-9]\d{0,3}(?:[^\S\n]?\(0?\d{0,4}\))?(?:[\s.\-–()\u2010-\u2012]{0,2}\d){5,14}(?!\w|,\d)"
)
RE_EXTENSION = re.compile(r",?\s{0,2}(?:ext(?:ension|\.)?|x)\s{0,2}(\d{1,6})(?!\w)", re.IGNORECASE)

RE_CODE_JOIN = re.compile(ANY_JOIN)
RE_IBAN_START = re.compile(r"(?<![\w\-])[A-Z]{2}\d{2}(?=[\s\-]?[A-Z\d])")
RE_CODE_TOKEN = re.compile(r"(?<![\w$€£¥+*@#.,/\-–])[A-Z\d][A-Z\d*@#]{5,18}\d(?![\w%*@#]|[.,/\-–]\w)")
RE_CUSIP_FORM = re.compile(r"(?:\d{3}|[A-HJ-NP-Y]\d\d|\d\d[A-Z])[\dA-Z]{2}[\dA-Z*@#]{3}\d")
# Text taken from a PDF may lack a space: "CUSIP No. 037833100Maturity Date"
RE_TOKEN_END = re.compile(r"(?<=\d)(?=[A-Z][a-z]{2})|(?![\w*@#%]|[.,/]\d|[\-–]\w)")

# Series codes from MPEP 503, plus 19, which follows 18.
PATENT_SERIES = frozenset([f"{n:02d}" for n in range(1, 20)] + ["29", "35", "60", "61", "62", "63", "90", "95", "96"])
# Series codes from TMEP 401.02.
TRADEMARK_SERIES = frozenset(
    ["50", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "85", "86", "87", "88", "90", "97", "98", "99"]
)
RE_APPLICATION = re.compile(
    rf"(?<![\w/.,$\-])(?P<series>\d\d)(?:(?P<slash>\s?/\s?)(?P<serial>\d{{3}}(?P<comma>,{SPACE}?)?\d{{3}})|"
    rf"(?P<serial>\d{{6}})){NUMBER_END}"
)
RE_PUBLICATION = re.compile(
    rf"(?<![\w/])(?P<country>US{SPACE}?)?(?P<year>20\d\d)(?P<slash>{SPACE}?/{SPACE}?)?(?P<serial>\d{{7}})"
    rf"(?P<kind>{SPACE}?A[1-9])?{NUMBER_END}"
)
RE_PATENT = re.compile(
    rf"(?P<country>US{SPACE}?)?(?P<prefix>D|RE|PP|H|T|AI)?(?:{SPACE}(?=\d))?"
    rf"(?P<digits>\d{{1,3}}(?:,(?:{LINE_BREAK})?\d{{3}}){{1,2}}|\d{{4,8}})(?P<kind>{SPACE}?[ABCEPS][1-9])?{NUMBER_END}"
)
RE_PATENT_WITH_KIND = re.compile(r"(?<![\w\-])US[^\S\n]?(?:\d{1,2},\d{3},\d{3}|\d{7,8})[^\S\n]?B[12](?!\w)")
RE_TRADEMARK_REGISTRATION = re.compile(rf"(?:\d{{1,3}}(?:,\d{{3}}){{1,2}}|\d{{6,7}}){NUMBER_END}")
RE_COPYRIGHT = re.compile(
    rf"(?<!\w)(?P<prefix>(?:TX|VA|PA|SR)[uU]?|PRE)(?:{SPACE}|{DASH})?"
    rf"(?:(?P<digits>(?:\d{{1,2}}{DASH})?\d{{3}}{DASH}\d{{3}})|(?P<digits>\d{{6,10}})){NUMBER_END}"
)
RE_MARK_CONTEXT = re.compile(
    r"\b(?P<mark>(?:trade|service\s?)?marks?|TM)\b|\b(?P<patent>patents?|pat\.|reexamination|provisional)",
    re.IGNORECASE,
)
IP_CONTEXT = 120
# What shows that a "Registration No." is one of a mark if no word says so
RE_MARK_SIGN = re.compile(r"[®™]|(?<![\d/])7\d/\d{3},?\d{3}(?!\d)")
MARK_SIGN_CONTEXT = 250
# A cell of a table that holds a granted patent or a registered mark. The commas set it apart from other numbers.
RE_IP_CELL = re.compile(
    r"(?m)^[^\S\n]*(?:US[^\S\n]?)?(?P<number>(?:[1-9]|1\d),\d{3},\d{3}|D[^\S\n]?\d{3},\d{3}|RE[^\S\n]?\d\d,\d{3})"
    r"(?:[^\S\n]?B[12])?[^\S\n]*(?:$|\t|\||[^\S\n]{2})"
)
IP_TABLE_LENGTH = 6000

RE_SHORT_ROUTING = re.compile(rf"\d{{8}}{NUMBER_END}")
# A row of a table of marks: "85093664  4024965" or "77/776,061  3,655,937"
RE_MARK_ROW = re.compile(
    rf"(?<![\w/.,$\-])(?P<series>\d\d)(?:/\d{{3}},?\d{{3}}|\d{{6}})[\s|]{{1,40}}(?P<number>\d,\d{{3}},\d{{3}}|\d{{7}}){NUMBER_END}"
)
RE_MARK_TABLE = re.compile(
    r"\b(?:trade|service\s?)marks?\b.{0,300}?\b(?:serial|application|registration|reg\.)\s|"
    r"\b(?:serial|application|registration|reg\.)\s.{0,300}?\b(?:trade|service\s?)marks?\b",
    re.IGNORECASE | re.DOTALL,
)

TABLE_TYPES = ("cusip", "isin", "sedol", "lei", "figi", "routing_number")


class Hit(NamedTuple):
    kind: str
    start: int
    end: int
    value: str
    check: str = NO_CHECK
    confidence: str = "high"
    context: str = ""
    reason: str = ""


class Label(NamedTuple):
    name: str
    start: int
    end: int
    text: str


def _digits(text: str) -> str:
    return "".join(c for c in text if c in "0123456789")


def _ssn_problem(digits: str) -> str:
    if digits[0] == "9" or digits[:3] in ("000", "666"):
        return f"area {digits[:3]} is never assigned"
    if digits[3:5] == "00" or digits[5:] == "0000":
        return "an all-zero group or serial is never assigned"
    return ""


def _itin_problem(digits: str) -> str:
    # https://www.irs.gov/irm/part3/irm_03-021-263r
    group = int(digits[3:5])
    if digits[0] == "9" and (50 <= group <= 65 or 70 <= group <= 88 or 90 <= group <= 92 or 94 <= group <= 99):
        return ""
    return f"{digits[:3]}-{digits[3:5]} is outside the ITIN ranges"


def _ein_problem(digits: str) -> str:
    return "" if ein.is_valid(digits) else f"prefix {digits[:2]} is not used by the IRS"


TAX_NUMBERS: dict[str, Callable[[str], str]] = {"ssn": _ssn_problem, "itin": _itin_problem, "ein": _ein_problem}


def _tax_value(kind: str, digits: str) -> str:
    if kind == "ein":
        return f"{digits[:2]}-{digits[2:]}"
    return digits if kind == "tin" else f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"


def _parse_tax_number(text: str, pos: int, wanted: Collection[str]) -> Hit | None:
    """
    Read a nine-digit taxpayer number. The way it is grouped limits the types it can have.
    """
    if match := RE_PERSON_LAYOUT.match(text, pos):
        possible = ["ssn", "itin"]
    elif match := RE_EMPLOYER_LAYOUT.match(text, pos):
        possible = ["ein"]
    elif match := RE_NINE_DIGITS.match(text, pos):
        possible = ["ssn", "itin", "ein"]
    else:
        return None
    digits = _digits(match.group())
    named = [kind for kind in possible if kind in wanted]
    if not named:
        return None
    valid = [kind for kind in named if not TAX_NUMBERS[kind](digits)]
    if len(valid) == 1:
        return Hit(valid[0], *match.span(), _tax_value(valid[0], digits))
    if valid:
        reason = f"may be any of: {', '.join(valid)}"
        return Hit("tin", *match.span(), digits, confidence="low", reason=reason)
    problem = TAX_NUMBERS[named[0]](digits)
    if named[0] in ("ssn", "itin"):
        other = "itin" if named[0] == "ssn" else "ssn"
        if not TAX_NUMBERS[other](digits):
            return Hit(other, *match.span(), _tax_value(other, digits), confidence="medium", reason=problem)
    return Hit(named[0], *match.span(), _tax_value(named[0], digits), confidence="low", reason=problem)


def _read_code(text: str, pos: int, length: int) -> tuple[int, str, bool] | None:
    """
    Read a code of the given length that may be split into groups: end, code, whether it is in one piece.
    """
    chars = []
    joins = 0
    while len(chars) < length:
        if pos >= len(text):
            return None
        char = text[pos]
        if char.isascii() and (char.isalnum() or char in "*@#"):
            chars.append(char)
            pos += 1
            continue
        match = RE_CODE_JOIN.match(text, pos) if chars else None
        if not match or joins == 8:
            return None
        joins += 1
        pos = match.end()
    if not RE_TOKEN_END.match(text, pos):
        return None
    code = "".join(chars)
    if joins and code != code.upper():
        return None
    return pos, code.upper(), not joins


def _is_routing_number(code: str) -> bool:
    return code.isdigit() and rtn.is_valid(code)


def _is_isin(code: str) -> bool:
    return isin.is_valid(code) and (code[:2] not in ("US", "CA") or is_cusip_valid(code[2:11]))


# Type: length, form, validity.
CODES: dict[str, tuple[int, re.Pattern, Callable[[str], bool]]] = {
    "routing_number": (9, re.compile(r"\d{9}"), _is_routing_number),
    "cusip": (9, re.compile(r"(?=(?:[^\d]*+\d){3})[\dA-Z*@#]{8}\d"), is_cusip_valid),
    "isin": (12, re.compile(r"[A-Z]{2}[\dA-Z]{9}\d"), _is_isin),
    "sedol": (7, re.compile(r"(?:\d|[B-DF-HJ-NP-TV-Z])[\dB-DF-HJ-NP-TV-Z]{5}\d"), sedol.is_valid),
    "lei": (20, re.compile(r"[\dA-Z]{18}\d\d"), lei.is_valid),
    "figi": (12, re.compile(r"[B-DF-HJ-NP-TV-Z]{2}G[\dB-DF-HJ-NP-TV-Z]{8}\d"), figi.is_valid),
}


def _routing_problem(code: str) -> str:
    prefix = int(code[:2])
    if prefix <= 12 or 21 <= prefix <= 32 or 61 <= prefix <= 72 or prefix == 80:
        return ""
    return f"prefix {code[:2]} is not used for routing numbers"


def _parse_code(kind: str, text: str, pos: int) -> Hit | None:
    length, form, is_valid = CODES[kind]
    if kind == "routing_number" and (short := RE_SHORT_ROUTING.match(text, pos)) and is_valid("0" + short.group()):
        reason = "a spreadsheet may have dropped the zero in front"
        return Hit(kind, *short.span(), "0" + short.group(), PASSED, "medium", reason=reason)
    read = _read_code(text, pos, length)
    if not read or not form.fullmatch(read[1]):
        return None
    end, code, whole = read
    if not is_valid(code):
        # Groups that do not add up to a valid code may be unrelated numbers.
        if not whole:
            return None
        reason = "the check digit does not match"
        if kind == "isin" and isin.is_valid(code):
            reason = "the check digit of the CUSIP inside does not match"
        return Hit(kind, pos, end, code, FAILED, "low", reason=reason)
    if kind == "routing_number" and (problem := _routing_problem(code)):
        return Hit(kind, pos, end, code, PASSED, "low", reason=problem)
    return Hit(kind, pos, end, code, PASSED)


@cache
def _iban_length(country: str) -> int:
    info = numdb.get("iban").info(country)[0][1]
    return 4 + sum(int(n) for n in re.findall(r"(\d+)!", info["bban"])) if info.get("bban") else 0


def _parse_iban(text: str, pos: int) -> Hit | None:
    if not RE_IBAN_START.match(text, pos):
        return None
    length = _iban_length(text[pos : pos + 2])
    read = _read_code(text, pos, length) if length else None
    if not read:
        return None
    end, code, whole = read
    if iban.is_valid(code, check_country=False):
        return Hit("iban", pos, end, code, PASSED)
    if whole or re.fullmatch(r"(?:\w{4}\s)+\w{1,4}", text[pos:end]):
        return Hit("iban", pos, end, code, FAILED, "low", reason="the check digits do not match")
    return None


def _parse_card(text: str, pos: int) -> Hit | None:
    match = RE_CARD.match(text, pos)
    if not match:
        return None
    digits = _digits(match.group())
    if not luhn.is_valid(digits):
        return Hit("payment_card", *match.span(), digits, FAILED, "low", reason="the check digit does not match")
    if not RE_CARD_ISSUER.fullmatch(digits):
        return Hit("payment_card", *match.span(), digits, PASSED, "low", reason="unknown issuer prefix")
    return Hit("payment_card", *match.span(), digits, PASSED)


def _parse_account(text: str, pos: int) -> Hit | None:
    match = RE_ACCOUNT.match(text, pos)
    if not match or not 4 <= len(_digits(match.group())) <= 20:
        return None
    value = re.sub(rf"{DASH}|\s", "", match.group())
    if RE_BANK_CONTEXT.search(text, max(0, pos - 200), match.end() + 100):
        return Hit("bank_account", *match.span(), value)
    return Hit("bank_account", *match.span(), value, confidence="medium", reason="may be another kind of account")


def _parse_passport(text: str, pos: int) -> Hit | None:
    match = RE_PASSPORT.match(text, pos)
    return Hit("passport", *match.span(), match.group()) if match else None


def _parse_bic(text: str, pos: int) -> Hit | None:
    match = RE_BIC.match(text, pos)
    return Hit("bic", *match.span(), match.group()) if match and bic.is_valid(match.group()) else None


def _parse_birth_date(text: str, pos: int) -> Hit | None:
    match = RE_BIRTH_DATE.match(text, pos)
    if not match:
        return None
    today = date.today()
    year = int(match["year"])
    if len(match["year"]) == 2:
        year += 2000 if year <= today.year % 100 else 1900
    reason = ""
    if match["first"]:
        # American order, unless the first number cannot be a month.
        month, day = int(match["first"]), int(match["second"])
        if month > 12:
            month, day = day, month
        elif day <= 12 and month != day:
            reason = "read in the order month, day"
    else:
        month = MONTHS[match["month_name"][:3].lower()] if match["month_name"] else int(match["month"])
        day = int(match["day"])
    try:
        value = date(year, month, day)
    except ValueError:
        return None
    if value > today:
        return None
    return Hit("date_of_birth", *match.span(), value.isoformat(), reason=reason)


def _parse_partial_ssn(text: str, pos: int) -> Hit | None:
    match = RE_PARTIAL_SSN.match(text, pos)
    return Hit("partial_ssn", *match.span(), f"***-**-{match['digits']}") if match else None


def _parse_partial_account(text: str, pos: int) -> Hit | None:
    match = RE_PARTIAL_ACCOUNT.match(text, pos)
    return Hit("partial_account", *match.span(), f"****{match['digits']}") if match else None


def _phone_value(number: phonenumbers.PhoneNumber) -> str:
    return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)


def _valid_phone(text: str, region: str | None) -> phonenumbers.PhoneNumber | None:
    try:
        number = phonenumbers.parse(text, region)
    except phonenumbers.NumberParseException:
        return None
    return number if phonenumbers.is_valid_number(number) else None


def _with_extension(text: str, hit: Hit) -> Hit:
    match = RE_EXTENSION.match(text, hit.end)
    return hit._replace(end=match.end(), value=f"{hit.value};ext={match[1]}") if match else hit


def _parse_us_phone(text: str, pos: int, labelled: bool = True) -> Hit | None:
    match = RE_US_PHONE_FORM.match(text, pos) or (RE_BARE_PHONE.match(text, pos) if labelled else None)
    if not match:
        return None
    number = _valid_phone(_digits(match.group())[-10:], "US")
    if number:
        return _with_extension(text, Hit("phone", *match.span(), _phone_value(number)))
    if not labelled:
        return None
    value = "+1" + _digits(match.group())[-10:]
    reason = "not a number in use"
    return _with_extension(text, Hit("phone", *match.span(), value, confidence="low", reason=reason))


def _parse_foreign_phone(text: str, pos: int) -> Hit | None:
    match = RE_FOREIGN_PHONE.match(text, pos)
    if not match:
        return None
    # Unrelated numbers may follow, above all on the next line.
    found = match.group()
    ends = [m.start() for m in re.finditer(r"(?<=\d)[^\d]+(?=\d)", found)] + [len(found)]
    first_line = found.find("\n") if "\n" in found else len(found)
    ends.sort(key=lambda end: (end > first_line, -end))
    for end in ends:
        candidate = found[:end]
        number = _valid_phone("+" + candidate[4:] if candidate.startswith("011") else candidate, None)
        if number:
            return _with_extension(text, Hit("phone", pos, pos + end, _phone_value(number)))
    return None


def _parse_phone(text: str, pos: int) -> Hit | None:
    return _parse_us_phone(text, pos) or _parse_foreign_phone(text, pos)


def _ip_context(text: str, pos: int) -> str:
    kind = ""
    for match in RE_MARK_CONTEXT.finditer(text, max(0, pos - IP_CONTEXT), pos):
        kind = match.lastgroup
    return kind


def _parse_application(text: str, pos: int, labelled: bool = True) -> Hit | None:
    match = RE_APPLICATION.match(text, pos)
    if not match or not (labelled or match["comma"]):
        return None
    series = match["series"]
    context = _ip_context(text, pos)
    is_patent = series in PATENT_SERIES
    is_mark = series in TRADEMARK_SERIES
    if (is_patent and is_mark) or not match["slash"]:
        # Eight digits without a slash may be the serial number of a machine.
        is_patent = is_patent and context == "patent"
        is_mark = is_mark and context == "mark"
    if is_patent == is_mark:
        return None
    kind = "us_patent_application" if is_patent else "us_trademark_serial"
    return Hit(kind, *match.span(), f"{series}/{_digits(match['serial'])}")


def _parse_publication(text: str, pos: int) -> Hit | None:
    match = RE_PUBLICATION.match(text, pos)
    if not match:
        return None
    kind = (match["kind"] or "").strip()
    return Hit("us_patent_publication", *match.span(), f"US{match['year']}{match['serial']}{kind}")


def _parse_patent(text: str, pos: int) -> Hit | None:
    match = RE_PATENT.match(text, pos)
    if not match:
        return None
    digits = _digits(match["digits"])
    # Numbers with a prefix run up to seven digits, utility patents up to eight.
    if len(digits) > (7 if match["prefix"] else 8):
        return None
    kind = (match["kind"] or "").strip()
    return Hit("us_patent", *match.span(), f"US{match['prefix'] or ''}{digits}{kind}")


def _parse_trademark_registration(text: str, pos: int) -> Hit | None:
    match = RE_TRADEMARK_REGISTRATION.match(text, pos)
    if not match:
        return None
    # "Reg. No. 1,234,567 for the mark ACME"
    after = RE_MARK_CONTEXT.search(text, match.end(), match.end() + 40)
    context = _ip_context(text, pos)
    if context != "mark" and not (after and after["mark"]):
        around = max(0, pos - MARK_SIGN_CONTEXT), match.end() + MARK_SIGN_CONTEXT
        if context or not RE_MARK_SIGN.search(text, *around):
            return None
    return Hit("us_trademark_registration", *match.span(), _digits(match.group()))


def _parse_copyright(text: str, pos: int) -> Hit | None:
    match = RE_COPYRIGHT.match(text, pos)
    if not match:
        return None
    # The Copyright Office pads the number to twelve characters.
    prefix = match["prefix"].upper()
    digits = _digits(match["digits"])
    if len(prefix) + len(digits) > 12:
        return None
    return Hit("us_copyright_registration", *match.span(), prefix + digits.zfill(12 - len(prefix)))


PARSERS: dict[str, Callable[[str, int], Hit | None]] = {
    "iban": _parse_iban,
    "bic": _parse_bic,
    "payment_card": _parse_card,
    "bank_account": _parse_account,
    "partial_account": _parse_partial_account,
    "partial_ssn": _parse_partial_ssn,
    "passport": _parse_passport,
    "date_of_birth": _parse_birth_date,
    "phone": _parse_phone,
    "us_patent": _parse_patent,
    "us_patent_application": _parse_application,
    "us_trademark_serial": _parse_application,
    "us_patent_publication": _parse_publication,
    "us_trademark_registration": _parse_trademark_registration,
    "us_copyright_registration": _parse_copyright,
}
# These are read only right after the label, because almost any word or number would fit.
TIGHT_TYPES = frozenset(
    ("bic", "bank_account", "passport", "date_of_birth", "us_patent", "us_trademark_registration", "partial_account")
)


def _parse(kinds: Collection[str], text: str, pos: int) -> Hit | None:
    for kind in kinds:
        if kind in CODES:
            hit = _parse_code(kind, text, pos)
        elif kind in PARSERS:
            hit = PARSERS[kind](text, pos)
        else:
            continue
        if hit:
            return hit
    wanted = set(kinds)
    if "tin" in wanted:
        wanted.update(TAX_NUMBERS)
    wanted.intersection_update(TAX_NUMBERS)
    return _parse_tax_number(text, pos, [k for k in TAX_NUMBERS if k in wanted]) if wanted else None


def _is_count(text: str, start: int, end: int) -> bool:
    """
    Tell whether plain digits are an amount of something: "500000000 shares".
    """
    return text[start:end].replace(",", "").isdigit() and RE_UNIT.match(text, end) is not None


def _get_labels(text: str) -> list[Label]:
    return [Label(m.lastgroup, *m.span(), m.group()) for m in RE_LABEL.finditer(text)]


def _tight_end(text: str, label: Label) -> int:
    return RE_TIGHT_GAP.match(text, label.end).end()


def _loose_start(text: str, start: int, limit: int) -> int | None:
    """
    Find the first word with a digit that belongs to the same clause as the label.
    """
    pos = start
    while pos < limit and text[pos] not in "0123456789":
        pos += 1
    if pos == limit:
        return None
    while pos > start and (text[pos - 1].isalnum() or text[pos - 1] in "+(*@"):
        pos -= 1
    gap = text[start:pos]
    if RE_GAP_BREAK.search(text, start, pos + 1) or gap.count("\n") > 2:
        return None
    return pos


def _labelled_hits(text: str, labels: list[Label]) -> Generator[Hit]:
    for i, label in enumerate(labels):
        if label.name in ("other", "email"):
            continue
        kinds = list(LABEL_TYPES.get(label.name, (label.name,)))
        # "SSN or EIN: 123456789"
        j = i
        while j and labels[j - 1].name in TAX_LABELS and label.name in TAX_LABELS:
            if not RE_LABEL_UNION.fullmatch(text, labels[j - 1].end, labels[j].start):
                break
            j -= 1
            kinds.append(labels[j].name)

        tight = _tight_end(text, label)
        if j == i and i and RE_LABEL_UNION.fullmatch(text, labels[i - 1].end, label.start):
            # "routing number and account number are 021000021 and 1234567890"
            before = labels[i - 1]
            first = _parse(LABEL_TYPES.get(before.name, (before.name,)), text, tight)
            separator = RE_LIST.match(text, first.end) if first else None
            second = _parse(kinds, text, separator.end()) if separator else None
            if second:
                yield _explain(first, before)
                yield _explain(second, label)
                continue
        hit = _last_four(text, label, tight) or _parse(kinds, text, tight)
        if hit and hit.kind == "bank_account" and not _names_number(text, label, tight):
            hit = None
        if not hit:
            limit = min(len(text), label.end + LOOSE_GAP)
            if i + 1 < len(labels):
                limit = min(limit, labels[i + 1].start)
            pos = _loose_start(text, label.end, limit)
            loose = [kind for kind in kinds if kind not in TIGHT_TYPES]
            hit = _parse(loose, text, pos) if pos is not None and pos != tight else None
            if hit and text[hit.start : hit.end].isalnum() and not RE_GAP_END.search(text, label.end, pos):
                hit = None
        if not hit or _is_count(text, hit.start, hit.end):
            continue
        yield _explain(hit, label)

        while match := RE_LIST.match(text, hit.end):
            following = _parse([hit.kind], text, match.end())
            if not following or following.kind != hit.kind or _is_count(text, following.start, following.end):
                break
            hit = following
            yield _explain(hit, label)


TAX_LABELS = frozenset(("ssn", "itin", "ein", "tin"))


def _explain(hit: Hit, label: Label) -> Hit:
    reason = f"labelled {' '.join(label.text.split())!r}"
    if hit.check == PASSED:
        reason += ", check digit passed"
    if hit.reason:
        reason += f"; {hit.reason}"
    return hit._replace(context=label.text, reason=reason)


def _names_number(text: str, label: Label, tight: int) -> bool:
    if label.text.lower().endswith("address"):
        return False
    if re.search(rf"{NUMBER_WORD}$", label.text, re.IGNORECASE):
        return True
    if re.search(r"[:#]|\bno\b", text[label.end : tight], re.IGNORECASE):
        return True
    # "wire to ABA 021000021, acct 55-123-9"
    return RE_BANK_CONTEXT.search(text, max(0, label.start - 200), label.end) is not None


def _last_four(text: str, label: Label, tight: int) -> Hit | None:
    if label.name not in ("ssn", "bank_account", "payment_card"):
        return None
    match = RE_FOUR_DIGITS.match(text, tight)
    if not match or not RE_LAST_FOUR.search(text, max(0, label.start - 40), tight):
        return None
    if label.name == "ssn":
        return Hit("partial_ssn", *match.span(), f"***-**-{match.group()}")
    return Hit("partial_account", *match.span(), f"****{match.group()}")


def _trailing_label(text: str, end: int, labels_by_start: dict[int, Label]) -> Label | None:
    """
    Find the label of "12-3456789 (I.R.S. Employer Identification No.)".
    """
    match = RE_TRAILING_LABEL.match(text, end)
    return labels_by_start.get(match.end()) if match else None


def _is_trailing(text: str, label: Label) -> bool:
    """Tell if a label stands in brackets that close right after it."""
    before = text[max(0, label.start - 60) : label.start]
    return text[label.end : label.end + 1] == ")" and before.rfind("(") > before.rfind(")")


def _unlabelled_hits(text: str, labels: list[Label]) -> Generator[Hit]:
    """
    Find values whose form is telling enough without a label before them.
    """
    labels_by_start = {label.start: label for label in labels}
    # Numbers right after "Order No." and the like.
    # "1-9712 (Commission File Number) 62-1147325" has the label behind its number.
    excluded = {_tight_end(text, label) for label in labels if label.name == "other" and not _is_trailing(text, label)}

    def tax_hits(pattern: re.Pattern, kinds: list[str]) -> Generator[Hit]:
        for match in pattern.finditer(text):
            if match.start() in excluded:
                continue
            digits = _digits(match.group())
            label = _trailing_label(text, match.end(), labels_by_start)
            for kind in kinds:
                if TAX_NUMBERS[kind](digits):
                    continue
                hit = Hit(kind, *match.span(), _tax_value(kind, digits))
                if label and label.name in (kind, "tin"):
                    yield _explain(hit, label)
                elif kind == "ein":
                    yield hit._replace(confidence="low", reason="written like an EIN, prefix in use")
                else:
                    yield hit._replace(confidence="medium", reason=f"written like an {kind.upper()}, ranges valid")

    yield from tax_hits(RE_PERSON_DASHED, ["ssn", "itin"])
    yield from tax_hits(RE_EMPLOYER_DASHED, ["ein"])

    for match in RE_CODE_TOKEN.finditer(text):
        if match.start() in excluded:
            continue
        token = match.group()
        label = _trailing_label(text, match.end(), labels_by_start)
        if label and not _is_count(text, *match.span()):
            hit = _parse(LABEL_TYPES.get(label.name, (label.name,)), text, match.start())
            if hit and hit.end == match.end() and hit.kind != "bank_account":
                yield _explain(hit, label)
                continue
        for kind in ("isin", "figi", "lei", "cusip"):
            length, form, is_valid = CODES[kind]
            if len(token) != length or not form.fullmatch(token) or not is_valid(token):
                continue
            # A mistyped FIGI may pass as an ISIN of Barbados.
            if kind == "isin" and token.startswith("BBG"):
                continue
            # "PROVISIONS30" is a line of a table of contents.
            if kind == "isin" and sum(c.isdigit() for c in token) < 4:
                continue
            # One in ten nine-digit numbers passes as a CUSIP.
            if kind == "cusip" and (token.isdigit() or not RE_CUSIP_FORM.fullmatch(token)):
                continue
            confidence = "low" if kind == "cusip" else "medium"
            reason = f"written like a {kind.upper()}, check digit passed"
            yield Hit(kind, *match.span(), token, PASSED, confidence, reason=reason)
            break

    for match in RE_IBAN_START.finditer(text):
        hit = _parse_iban(text, match.start())
        if hit and hit.check == PASSED:
            yield hit._replace(reason="written like an IBAN, check digits passed")

    for match in RE_CARD.finditer(text):
        if match.start() in excluded:
            continue
        found = match.group()
        hit = _parse_card(text, match.start())
        # A row of a table is not a card number.
        spaced = " " in found and re.match(r"\s\d", text[match.end() : match.end() + 2])
        spaced = spaced or (" " in found and re.search(r"[\d,.]\s$", text[max(0, match.start() - 2) : match.start()]))
        if hit and hit.check == PASSED and hit.confidence == "high" and not spaced and "\n" not in found:
            confidence = "low" if found.isdigit() else "medium"
            yield hit._replace(confidence=confidence, reason="issuer prefix known, check digit passed")

    for match in RE_PARTIAL_SSN.finditer(text):
        if match["join"]:
            hit = _parse_partial_ssn(text, match.start())
            yield hit._replace(confidence="medium", reason="written like a masked SSN")
    for match in RE_PARTIAL_ACCOUNT.finditer(text):
        if RE_PARTIAL_CARD.fullmatch(match.group()):
            hit = _parse_partial_account(text, match.start())
            yield hit._replace(confidence="medium", reason="written like a masked card number")

    for match in RE_EMAIL.finditer(text):
        if ".." not in match.group():
            local, _, domain = match.group().rpartition("@")
            yield Hit("email", *match.span(), f"{local}@{domain.lower()}", reason="written like an e-mail address")

    for match in RE_US_PHONE_FORM.finditer(text):
        if match.start() in excluded:
            continue
        # "213 555 0134" may be a row of a table, "29401 843-577-0660" is a zip code and a phone number.
        is_row = (match["join"] or "").isspace() and (
            match.group()[0] in "23456789"
            or re.match(r"\s\d", text[match.end() : match.end() + 2])
            or re.search(r"\d\s$", text[max(0, match.start() - 2) : match.start()])
        )
        hit = None if is_row else _parse_us_phone(text, match.start(), labelled=False)
        if hit:
            yield hit._replace(confidence="medium", reason="written like a US phone number, area code in use")
    for match in RE_FOREIGN_PHONE.finditer(text):
        hit = _parse_foreign_phone(text, match.start())
        if hit:
            yield hit._replace(reason="international number in a valid range")

    for match in RE_APPLICATION.finditer(text):
        hit = None if match.start() in excluded else _parse_application(text, match.start(), labelled=False)
        if hit:
            yield hit._replace(confidence="medium", reason="written like a USPTO serial number, series code in use")
    for match in RE_PUBLICATION.finditer(text):
        if match["country"] and (match["slash"] or match["kind"]):
            hit = _parse_publication(text, match.start())
            yield hit._replace(confidence="medium", reason="written like a US patent publication")
    for match in RE_PATENT_WITH_KIND.finditer(text):
        if hit := _parse_patent(text, match.start()):
            yield hit._replace(confidence="medium", reason="written like a US patent with its kind code")
    for match in RE_COPYRIGHT.finditer(text):
        # "PA 191031234" is a place; the full form has twelve characters.
        if re.search(DASH, match["digits"]) or len(match["prefix"] + match["digits"]) == 12:
            if hit := _parse_copyright(text, match.start()):
                yield hit._replace(confidence="medium", reason="written like a US copyright registration")


def _table_hits(text: str, labels: list[Label]) -> Generator[Hit]:
    """
    Find codes with a valid check digit in the lines below a table heading that names their type.
    """
    headings = [label for label in labels if label.name in TABLE_TYPES]
    if not headings:
        return
    active: dict[str, Label] = {}
    next_heading = 0
    blank_lines = 0
    start = 0
    for line in text.splitlines(keepends=True):
        end = start + len(line)
        in_line = []
        while next_heading < len(headings) and headings[next_heading].start < end:
            in_line.append(headings[next_heading])
            next_heading += 1
        blank_lines = 0 if line.strip() else blank_lines + 1
        if in_line:
            is_heading = re.search(r"\S(?:\t|\||[^\S\n]{2,})\s*\S", line[:500]) or in_line[0].text == line.strip()
            active = {label.name: label for label in in_line} if is_heading and not re.search(r"\d", line) else {}
        elif blank_lines > 1:
            active = {}
        elif active:
            for match in RE_CODE_TOKEN.finditer(text, start, end):
                for kind, label in active.items():
                    length, form, is_valid = CODES[kind]
                    token = match.group()
                    if len(token) == length and form.fullmatch(token) and is_valid(token):
                        if not _is_count(text, *match.span()):
                            hit = Hit(kind, *match.span(), token, PASSED, "medium", label.text)
                            yield hit._replace(reason=f"below the heading {label.text!r}, check digit passed")
        start = end


def _ip_table_hits(text: str, labels: list[Label]) -> Generator[Hit]:
    """
    Find patents and registered marks that fill a cell below the heading "Patent No." or "Registration No.".
    """
    headings = [label for label in labels if label.name in ("us_patent", "registration") and _is_cell(text, label)]
    if not headings:
        return
    starts = [label.start for label in headings]
    for match in RE_IP_CELL.finditer(text):
        i = bisect_left(starts, match.start()) - 1
        if i < 0 or match.start() - headings[i].end > IP_TABLE_LENGTH:
            continue
        label = headings[i]
        # another table may have begun since
        topics = [found.lastgroup for found in RE_MARK_CONTEXT.finditer(text, label.end, match.start())]
        if topics and topics[-1] != ("mark" if label.name == "registration" else "patent"):
            continue
        parse = _parse_patent
        if label.name == "registration":
            # patents have no registration number, so the table must be one of marks
            if _ip_context(text, label.start) == "patent" or not match["number"][0].isdigit():
                continue
            parse = _parse_trademark_registration
        hit = parse(text, match.start("number"))
        if hit:
            yield hit._replace(
                confidence="medium", context=label.text, reason=f"in a cell below the heading {label.text!r}"
            )


def _mark_row_hits(text: str) -> Generator[Hit]:
    """
    Find the serial and registration number in rows of a table of trademarks.
    """
    for match in RE_MARK_ROW.finditer(text):
        if match["series"] not in TRADEMARK_SERIES:
            continue
        if not RE_MARK_TABLE.search(text, max(0, match.start() - IP_TABLE_LENGTH), match.start()):
            continue
        serial = _digits(text[match.start() : match.start("number")])
        end = match.start() + len(text[match.start() : match.start("number")].rstrip(" \t\r\n\u00a0|"))
        reason = "in a row of a table of marks"
        yield Hit(
            "us_trademark_serial", match.start(), end, f"{serial[:2]}/{serial[2:]}", NO_CHECK, "medium", "", reason
        )
        number = _digits(match["number"])
        yield Hit("us_trademark_registration", *match.span("number"), number, confidence="medium", reason=reason)


def _is_cell(text: str, label: Label) -> bool:
    before = re.search(
        r"(?:^|\n|\t|\||[^\S\n]{2})[^\S\n]*(?:U\.?S\.?[^\S\n])?$", text[max(0, label.start - 20) : label.start]
    )
    after = re.match(r"\(?s?\)?[^\S\n]*(?:$|\n|\t|\||[^\S\n]{2})", text[label.end : label.end + 20])
    return before is not None and after is not None


def _without_overlaps(hits: list[Hit]) -> list[Hit]:
    """
    Keep one hit for each piece of text: the more confident one, then the labelled one, then the longer one.
    """
    ranked = sorted(
        set(hits),
        key=lambda h: (-CONFIDENCE_LEVELS.index(h.confidence), not h.context, h.start - h.end, h.start, h.kind),
    )
    kept: list[tuple[int, int, Hit]] = []
    for hit in ranked:
        i = bisect_left(kept, hit.start, key=lambda k: k[0])
        if (i < len(kept) and kept[i][0] < hit.end) or (i and kept[i - 1][1] > hit.start):
            continue
        kept.insert(i, (hit.start, hit.end, hit))
    return [hit for _, _, hit in kept]


def get_identifier_annotations(
    text: str,
    types: Collection[str] | None = None,
    min_confidence: str = "low",
) -> Generator[IdentifierAnnotation]:
    """
    Find identifiers in the text, in the order of their position and without overlaps.
    :param text:
    :param types: only these of IDENTIFIER_TYPES
    :param min_confidence: "low", "medium" or "high", see the description of the module
    """
    if types is not None:
        types = {types} if isinstance(types, str) else set(types)
        if unknown := types.difference(IDENTIFIER_TYPES):
            raise ValueError(f"Unknown identifier types: {', '.join(sorted(unknown))}")
    least = CONFIDENCE_LEVELS.index(min_confidence)

    labels = _get_labels(text)
    hits = [*_labelled_hits(text, labels), *_unlabelled_hits(text, labels), *_table_hits(text, labels)]
    hits += [*_ip_table_hits(text, labels), *_mark_row_hits(text)]
    for hit in _without_overlaps(hits):
        if (types is not None and hit.kind not in types) or CONFIDENCE_LEVELS.index(hit.confidence) < least:
            continue
        yield IdentifierAnnotation(
            coords=(hit.start, hit.end),
            text=text[hit.start : hit.end],
            identifier_type=hit.kind,
            value=hit.value,
            check=hit.check,
            context=hit.context,
            confidence=hit.confidence,
            reason=hit.reason,
        )


def get_identifier_annotation_list(*args, **kwargs) -> list[IdentifierAnnotation]:
    return list(get_identifier_annotations(*args, **kwargs))


def get_identifiers(*args, **kwargs) -> Generator[dict[str, Any]]:
    """
    Find identifiers as dictionaries. Takes the same arguments as get_identifier_annotations.
    """
    for ant in get_identifier_annotations(*args, **kwargs):
        yield ant.to_dictionary_legacy()


def get_identifier_list(*args, **kwargs) -> list[dict[str, Any]]:
    return list(get_identifiers(*args, **kwargs))


class Redaction(NamedTuple):
    """
    A replaced value: where it was, and where its label is in the redacted text.
    """

    identifier_type: str
    start: int
    end: int
    redacted_start: int
    redacted_end: int


def redact_identifiers(
    text: str,
    types: Collection[str] | None = PERSONAL_TYPES,
    min_confidence: str = "low",
) -> tuple[str, list[Redaction]]:
    """
    Replace the identifiers found in the text with their types, as in "SSN: [SSN]".

    This does not anonymize a document. Names, addresses and other details that point to a
    person stay in the text, and an identifier that is not found stays too: in excerpts of real
    contracts about one in twenty was missed, and none of them held a full SSN, card number or
    IBAN to measure. So a person has to check the result.

    :param text:
    :param types: only these of IDENTIFIER_TYPES, None for all of them
    :param min_confidence: "low", "medium" or "high"
    :return: the redacted text and the positions of each replacement, without the values
    """
    parts = []
    redactions = []
    position = 0
    length = 0
    for ant in get_identifier_annotations(text, types, min_confidence):
        start, end = ant.coords
        label = f"[{ant.identifier_type.upper()}]"
        parts += [text[position:start], label]
        length += start - position
        redactions.append(Redaction(ant.identifier_type, start, end, length, length + len(label)))
        length += len(label)
        position = end
    parts.append(text[position:])
    return "".join(parts), redactions
