"""Regulation extraction for English.

This module implements regulation extraction functionality in English.

Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.regulation_annotation import RegulationAnnotation

REGULATION_CODES_MAP = {
    "CFR": "Code of Federal Regulations",
    "USC": "United States Code",
}
SEC_SOURCE = "Securities and Exchange Commission"
FED_SOURCE = "Federal Reserve Board"
TREASURY_SOURCE = "Treasury Regulations"

_FLAGS = re.MULTILINE | re.DOTALL | re.VERBOSE

# EDGAR filings write the section sign as "ss."
_SECTION_SIGN = r"(?:Sec(?:tions?|s?\.)?|Parts?|§§?|(?:ss\.\s?){1,2})"
_SECTION_NUMBER = r"\d+[\da-zA-Z]*(?:\.\d[\da-zA-Z]*|[\-–][\da-zA-Z]+)*(?:\([\da-zA-Z]{1,5}\))*"
# ", 200.83 and 240.24b-2" behind a first number, but not ", 42 U.S.C. 1983" or "and 5 days"
_MORE_NUMBERS = rf"""
(?:(?:\s*,\s*(?:and\s+|or\s+|&\s*)?|\s+(?:and|or|&)\s+)(?:§§?\s*)?
(?P<more>{_SECTION_NUMBER})(?!\w|\.\d|\s*(?:U\.?\s?S\.?\s?C|C\.?\s?F\.?\s?R|Fed\.|Stat\.|F\.|[a-z]*days?|years?|months?|Del\.|Cal\.)))*
"""

REGULATION_PTN = rf"""
(?<![\w.])
(?P<text>
(?P<title>\d+)\s*
(?P<code>U\.?\s?S\.?\s?C\.?(?:\s?A\b\.?)?|C\.?\s?F\.?\s?R\.?|(?:U\.\s?S\.|United\s+States)\s+Code|Code\s+of\s+Federal\s+Regulations)\s*
(?P<sign>{_SECTION_SIGN})?\s*
(?P<number>{_SECTION_NUMBER})
)(?:(?<=(?:§§|[Ss]ections|[Ss]ecs\.|[Pp]arts|ss\.\s?ss\.)\s*{_SECTION_NUMBER}){_MORE_NUMBERS})?"""
REGULATION_PTN_RE = re.compile(REGULATION_PTN, re.IGNORECASE | _FLAGS)

# "Section 362 of Title 11 of the United States Code", "Title 11, U.S. Code"
CODE_TITLE_PTN = rf"""
(?<!\w)
(?P<text>
(?:{_SECTION_SIGN}\s*(?P<number>{_SECTION_NUMBER})\s+of\s+)?
Title\s+(?P<title>\d+)(?:\s+of\s+the|\s*,)?\s+
(?P<code>(?:U\.\s?S\.|United\s+States)\s+Code|Code\s+of\s+Federal\s+Regulations)
(?:,?\s+{_SECTION_SIGN}\s*(?P<number>{_SECTION_NUMBER}))?
)(?!\w)"""
CODE_TITLE_PTN_RE = re.compile(CODE_TITLE_PTN, re.IGNORECASE | _FLAGS)

PUBLIC_LAW_PTN = r"""
(
Pub(?:lic|\.)\s+L(?:aw|\.)(?:\s+No.?)?\s+\d+[\-–]\d+
|
(?<!\d)\d++\s++Stat\.\s+[\d-]+
)
"""
PUBLIC_LAW_PTN_RE = re.compile(PUBLIC_LAW_PTN, re.IGNORECASE | _FLAGS)
PUBLIC_LAW_SUB_RE = re.compile(r".+?(\d+[\-–]\d+)", re.MULTILINE | re.DOTALL)

# "Treasury Regulation Section 1.409A-1(h)"
_TREASURY_NUMBER = r"\d{1,3}\.\d+[A-Z]{0,2}(?:\([a-z]\)(?=-))?(?:-\d+[A-Z]{0,2})?(?:\([\da-zA-Z]{1,5}\))*"
TREASURY_PTN = rf"""
(?<!\w)
(?P<text>
(?:(?:Proposed|Temporary|Prop\.|Temp\.)\s+)?(?:Treas(?:ury|\.)|Income\s+Tax)\s+Reg(?:ulations?|s?\.)\s*
{_SECTION_SIGN}?\s*
(?P<number>{_TREASURY_NUMBER})
)
(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+)(?:§§?\s*)?(?P<more>{_TREASURY_NUMBER})(?!\w))*
|
(?<!\w)(?P<text>{_SECTION_SIGN}\s*(?P<number>{_TREASURY_NUMBER})\s+of\s+the\s+(?:(?:Treas(?:ury|\.)|Income\s+Tax)\s+|(?<=\d\.\d+\S*-\d\S*\s+of\s+the\s+))Reg(?:ulations?|s?\.))
"""
TREASURY_PTN_RE = re.compile(TREASURY_PTN, re.IGNORECASE | _FLAGS)

# "Rule 144A", "Rules 13a-15(f) and 15d-15(f)", "Rule 12g3-2(b)"
_HYPHEN = r"[\-\u2010\u2011–]\s?"
_RULE_NUMBER = rf"(?:2[34]0\.)?\d{{1,4}}[A-Za-z]?\d?(?:{_HYPHEN}\d+[A-Za-z]?)?(?:\([\da-zA-Z]{{1,5}}\))*"
RULE_PTN = rf"""
(?<!\w)
(?P<text>(?:Rules?|RULES?)\s+(?P<number>{_RULE_NUMBER}))(?![\w]|\.\d)
(?:(?:\s*,\s*(?:(?:and|or|AND|OR)\s+)?|\s+(?:and|or|AND|OR)\s+)(?P<more>{_RULE_NUMBER})(?!\w|\.\d|\s*[Dd]ays))*"""
RULE_PTN_RE = re.compile(RULE_PTN, _FLAGS)
SEC_BEFORE_RULE_RE = re.compile(
    r"(?r)(?<!\w)(?:(?:Securities|Exchange|Company|Advisers|19(?:33|34|40))\s+Act|SEC|Commission)\s+"
)
# The rules under the Exchange Act and the Investment Company Act are numbered after its sections: 10b-5
EXCHANGE_ACT_RULE_RE = re.compile(rf"\d{{1,2}}[A-Za-z]\d?{_HYPHEN}\d+.*", re.DOTALL)
# Rules which are quoted by their number only
SECURITIES_ACT_RULES = frozenset(
    [
        "144",
        "144A",
        "145",
        "147",
        "147A",
        "152",
        "153",
        "154",
        "155",
        "158",
        "159",
        "159A",
        "163",
        "164",
        "165",
        "168",
        "169",
        "172",
        "173",
        "174",
        "175",
        "176",
        "405",
        "409",
        "411",
        "413",
        "415",
        "416",
        "418",
        "419",
        "421",
        "424",
        "425",
        "427",
        "428",
        "429",
        "430",
        "430A",
        "430B",
        "430C",
        "430D",
        "431",
        "433",
        "434",
        "436",
        "437",
        "439",
        "456",
        "457",
        "460",
        "461",
        "462",
        "463",
        "473",
        "477",
        "482",
        "485",
        "497",
        "498",
        "501",
        "502",
        "503",
        "504",
        "505",
        "506",
        "507",
        "508",
        "701",
        "801",
        "802",
        "901",
        "902",
        "903",
        "904",
        "905",
    ]
)
RULE_CONTEXT_RE = re.compile(
    r"""
    \s*(?:,\s*)?(?:as\s+)?(?:(?:promulgated|adopted|issued)\s+)?(?:under|of|pursuant\s+to)\s+(?:the\s+)?
    (?:
        (?P<rules>(?:Federal|Bankruptcy)\s+Rules\s+of\s+(?:Civil|Criminal|Appellate|Bankruptcy)\s+Procedure|
            Federal\s+Rules\s+of\s+Evidence)
        |
        (?P<sec>Regulation\s+[A-Z]|(?:(?:U\.\s?S\.|United\s+States)\s+)?(?:Securities|Exchange\s+Act|Investment\s+(?:Company|Advisers)|
            19(?:33|34|40)\s+Act)|Act\b|SEC\b|Commission\b)
        |
        (?P<other>\w+)
    )""",
    _FLAGS | re.IGNORECASE,
)
BANKRUPTCY_RULE_PTN_RE = re.compile(
    r"(?<!\w)(?P<text>(?:Bankruptcy|Fed\.\s*R\.\s*Bankr\.\s*P\.)\s*(?:Rule)?\s+(?P<number>\d{4}(?:\.\d)?(?:\(\w{1,3}\))*))"
    r"|(?<!\w)(?P<text>(?:Fed\.\s*R\.\s*(?P<kind>Civ\.\s*P\.|Evid\.|App\.\s*P\.|Crim\.\s*P\.))\s*(?P<number>\d+(?:\.\d)?(?:\(\w{1,3}\))*))"
)
FEDERAL_RULES = {
    "Civ": "Federal Rules of Civil Procedure",
    "Evi": "Federal Rules of Evidence",
    "App": "Federal Rules of Appellate Procedure",
    "Cri": "Federal Rules of Criminal Procedure",
}

# "Regulation D", "Regulations T, U and X"
SEC_REGULATIONS = frozenset(
    [
        "A",
        "AB",
        "AC",
        "ATS",
        "BI",
        "BTR",
        "CF",
        "D",
        "FD",
        "G",
        "M",
        "M-A",
        "NMS",
        "S",
        "S-B",
        "S-K",
        "S-P",
        "S-T",
        "S-X",
        "SBSR",
        "SCI",
        "SHO",
        "13D",
        "14A",
        "14D",
        "14E",
    ]
)
FED_REGULATIONS = frozenset(["B", "E", "H", "K", "O", "P", "T", "U", "W", "X", "Y", "Z", "CC", "DD", "WW", "YY"])
_LETTERS = r"(?:1[34][ADE]|[A-Z]-[A-Z]|[A-Z]{1,4})"
LETTER_REGULATION_PTN = rf"""
(?<!\w)
(?P<text>(?:Regulations?|REGULATIONS?)\s+(?P<number>{_LETTERS}))(?![\w&]|-\w|\.\w)
(?:(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)(?P<more>{_LETTERS})(?![\w&]|-\w|\.\w))*"""
LETTER_REGULATION_PTN_RE = re.compile(LETTER_REGULATION_PTN, _FLAGS)
FED_CONTEXT_RE = re.compile(
    r"Board\s+of\s+Governors|Federal\s+Reserve|Eurocurrency|Eurodollar|reserve\s+(?:requirement|percentage)|FRB",
    re.IGNORECASE,
)
_CONTEXT_LENGTH = 150

FEDERAL_REGISTER_PTN_RE = re.compile(
    r"(?<![\w.,])(?P<text>(?P<title>\d{1,3})\s+(?:Fed\.\s?Reg\.|Federal\s+Register)\s+(?P<number>\d{1,3}(?:,\d{3})+|\d+))(?!\w)"
)
EXECUTIVE_ORDER_PTN_RE = re.compile(
    r"(?<!\w)(?P<text>Executive\s+Order\s+(?:Nos?\.?\s*)?(?P<number>\d{4,5}))(?![\w/]|[.,]\d)", re.IGNORECASE
)
IRS_PTN_RE = re.compile(
    r"(?<!\w)(?P<text>(?P<kind>Rev(?:enue|\.)\s*Rul(?:ing|\.)|Rev(?:enue|\.)\s*Proc(?:edure|\.)|(?:I\.?R\.?S\.?\s+)?Notice)\s+"
    r"(?P<number>(?:19|20)?\d{2}[\-–]\d{1,3}))(?![\w\-]|[.,]\d)"
)
EU_PTN_RE = re.compile(
    r"(?<!\w)(?P<text>(?:(?:Council|Commission|Delegated|Implementing)\s+)*(?P<kind>Regulation|Directive|Decision)\s+"
    r"(?:\((?P<union>EU|EC|EEC)\)\s+(?:No\.?\s*)?(?P<number>\d{1,4}/\d{1,4})|(?:No\.?\s*)?(?P<number>\d{2,4}/\d{1,4}/(?:EU|EC|EEC))))(?!\w)"
)

# "Cal. Health & Safety Code § 25249.5", "N.J. Rev. Stat. § 46:10B-22"
_STATES = "|".join(
    re.escape(state).replace(r"W\.", r"W\.\s*")
    for state in [
        "Ala.",
        "Alaska",
        "Ariz.",
        "Ark.",
        "Cal.",
        "Colo.",
        "Conn.",
        "D.C.",
        "Del.",
        "Fla.",
        "Ga.",
        "Haw.",
        "Idaho",
        "Ill.",
        "Ind.",
        "Iowa",
        "Kan.",
        "Ky.",
        "La.",
        "Mass.",
        "Md.",
        "Me.",
        "Mich.",
        "Minn.",
        "Miss.",
        "Mo.",
        "Mont.",
        "N.C.",
        "N.D.",
        "N.H.",
        "N.J.",
        "N.M.",
        "N.Y.",
        "Neb.",
        "Nev.",
        "Ohio",
        "Okla.",
        "Or.",
        "Pa.",
        "R.I.",
        "S.C.",
        "S.D.",
        "Tenn.",
        "Tex.",
        "Utah",
        "Va.",
        "Vt.",
        "W.Va.",
        "Wash.",
        "Wis.",
        "Wyo.",
    ]
)
STATE_CODE_PTN = rf"""
(?<![\w.])
(?P<text>
(?P<code>(?:{_STATES})\s*(?:(?:[A-Z][\w.]*|&|and)\s*){{0,6}}?
    (?:Code|Stats?\.|Statutes|Laws?|C\.S\.|R\.S\.)(?:\s*Ann\.|\s+Annotated)?)\s*,?\s*
(?:tit\.\s*\d+\s*,?\s*|[Cc]h(?:ap)?\.\s*\d+\w*\s*,?\s*)?
(?:§§?|(?:ss\.\s?){{1,2}}|[Ss]ec(?:tions?|s?\.))\s*
(?P<number>\d[\w]*(?:[.:\-–]\d*[A-Za-z]*\d*)*(?:\(\w{{1,5}}\))*)
)"""
STATE_CODE_PTN_RE = re.compile(STATE_CODE_PTN, _FLAGS)
REGULATIONS_DICT_KEYS = ["regulation_type", "regulation_code", "regulation_str"]


def get_regulations(
    text: str,
    return_source: bool = False,
    as_dict: bool = False,
) -> Generator[tuple | dict]:
    """
    Get regulations.
    :param text:
    :param return_source:
    :param as_dict:
    :return: tuple or dict
    (volume, reporter, reporter_full_name, page, page2, court, year[, source text])
    """
    for ant in get_regulation_annotations(text):
        if not as_dict:
            item = (ant.source, ant.name)
            if return_source:
                item += (ant.text,)
            yield item
        else:
            yield ant.to_dictionary_legacy()


def get_regulation_list(text: str, return_source: bool = False, as_dict: bool = False) -> list[tuple | dict]:
    """ """
    return list(get_regulations(text, return_source, as_dict))


def get_regulation_annotations(text: str) -> Generator[RegulationAnnotation]:
    """
    Get regulations.
    :param text:
    :param return_source:
    :param as_dict:
    :return: tuple or dict
    (volume, reporter, reporter_full_name, page, page2, court, year[, source text])
    """

    found = [
        *_get_codes(text),
        *_get_public_laws(text),
        *_get_treasury_regulations(text),
        *_get_rules(text),
        *_get_letter_regulations(text),
        *_get_numbered_documents(text),
        *_get_state_codes(text),
    ]
    found.sort(key=lambda ant: (ant.coords[0], -ant.coords[1]))
    last_end = 0
    for ant in found:
        if ant.coords[0] >= last_end:
            last_end = ant.coords[1]
            yield ant


def _annotation(text: str, span: tuple[int, int], source: str, name: str) -> RegulationAnnotation:
    start, end = span
    while text[end - 1].isspace() or text[end - 1] in ".-–":
        end -= 1
    return RegulationAnnotation(coords=(start, end), source=source, name=name, text=text[start:end])


def _code_abbreviation(code: str) -> str:
    code = "".join(code.replace(".", "").split()).upper()
    return {"USCODE": "USC", "UNITEDSTATESCODE": "USC", "CODEOFFEDERALREGULATIONS": "CFR"}.get(code, code)


def _get_codes(text: str) -> Generator[RegulationAnnotation]:
    for match in REGULATION_PTN_RE.finditer(text):
        code = _code_abbreviation(match.group("code"))
        source = REGULATION_CODES_MAP[code.removesuffix("A")]
        sign = (match.group("sign") or "").strip()
        if sign.lower().startswith("sec"):
            sign = "Section"
        elif sign.lower().startswith("part"):
            sign = "Part"
        elif sign.lower().startswith("ss"):
            sign = "§"
        prefix = f"{match.group('title')} {code} {sign}".strip()
        yield _annotation(text, match.span("text"), source, f"{prefix} {match.group('number')}")
        for span in match.spans("more"):
            yield _annotation(text, span, source, f"{prefix} {text[slice(*span)]}")
    for match in CODE_TITLE_PTN_RE.finditer(text):
        code = _code_abbreviation(match.group("code"))
        name = f"{match.group('title')} {code}"
        if match.group("number"):
            name += f" § {match.group('number')}"
        yield _annotation(text, match.span("text"), REGULATION_CODES_MAP[code], name)


def _get_public_laws(text: str) -> Generator[RegulationAnnotation]:
    for match in PUBLIC_LAW_PTN_RE.finditer(text):
        source_text = match.group()
        if "pub" in source_text.lower():
            name = PUBLIC_LAW_SUB_RE.sub(r"Public Law No. \1", source_text)
        else:
            name = " ".join(source_text.lower().title().split())
        yield RegulationAnnotation(coords=match.span(), source="Public Law", name=name, text=source_text)


def _get_treasury_regulations(text: str) -> Generator[RegulationAnnotation]:
    for match in TREASURY_PTN_RE.finditer(text):
        yield _annotation(text, match.span("text"), TREASURY_SOURCE, f"Treas. Reg. § {match.group('number')}")
        for span in match.spans("more"):
            yield _annotation(text, span, TREASURY_SOURCE, f"Treas. Reg. § {text[slice(*span)]}")


def _get_rules(text: str) -> Generator[RegulationAnnotation]:
    for match in RULE_PTN_RE.finditer(text):
        context = RULE_CONTEXT_RE.match(text, match.end())
        source = ""
        if context and context.group("rules"):
            source = " ".join(context.group("rules").split())
        elif (context and context.group("sec")) or SEC_BEFORE_RULE_RE.match(text, 0, match.start()):
            source = SEC_SOURCE
        for span in (match.span("text"), *match.spans("more")):
            number = match.group("number") if span == match.span("text") else text[slice(*span)]
            number = re.sub(_HYPHEN, "-", number)
            if source or EXCHANGE_ACT_RULE_RE.match(number) or number.split("(")[0].upper() in SECURITIES_ACT_RULES:
                yield _annotation(text, span, source or SEC_SOURCE, f"Rule {number}")
    for match in BANKRUPTCY_RULE_PTN_RE.finditer(text):
        source = FEDERAL_RULES.get((match.group("kind") or "")[:3], "Federal Rules of Bankruptcy Procedure")
        yield _annotation(text, match.span("text"), source, f"Rule {match.group('number')}")


def _get_letter_regulations(text: str) -> Generator[RegulationAnnotation]:
    for match in LETTER_REGULATION_PTN_RE.finditer(text):
        for span in (match.span("text"), *match.spans("more")):
            letters = match.group("number") if span == match.span("text") else text[slice(*span)]
            if letters in FED_REGULATIONS:
                source = FED_SOURCE
            elif letters not in SEC_REGULATIONS:
                continue
            # the Federal Reserve has a Regulation D as well, on bank reserves
            elif letters == "D" and FED_CONTEXT_RE.search(
                text, max(0, match.start() - _CONTEXT_LENGTH), match.end() + _CONTEXT_LENGTH
            ):
                source = FED_SOURCE
            else:
                source = SEC_SOURCE
            yield _annotation(text, span, source, f"Regulation {letters}")


def _get_numbered_documents(text: str) -> Generator[RegulationAnnotation]:
    for match in FEDERAL_REGISTER_PTN_RE.finditer(text):
        name = f"{match.group('title')} Fed. Reg. {match.group('number').replace(',', '')}"
        yield _annotation(text, match.span("text"), "Federal Register", name)
    for match in EXECUTIVE_ORDER_PTN_RE.finditer(text):
        yield _annotation(text, match.span("text"), "Executive Order", f"Executive Order {match.group('number')}")
    for match in IRS_PTN_RE.finditer(text):
        kind = match.group("kind")
        if "Rul" in kind:
            kind = "Rev. Rul."
        elif "Proc" in kind:
            kind = "Rev. Proc."
        else:
            kind = "Notice"
        yield _annotation(text, match.span("text"), "Internal Revenue Service", f"{kind} {match.group('number')}")
    for match in EU_PTN_RE.finditer(text):
        union = f"({match.group('union')}) " if match.group("union") else ""
        name = f"{match.group('kind')} {union}{match.group('number')}"
        yield _annotation(text, match.span("text"), "European Union", name)


def _get_state_codes(text: str) -> Generator[RegulationAnnotation]:
    for match in STATE_CODE_PTN_RE.finditer(text):
        code = " ".join(match.group("code").split())
        yield _annotation(text, match.span("text"), code, f"{code} § {match.group('number').rstrip('.:-–')}")


def get_regulation_annotation_list(text: str) -> list[RegulationAnnotation]:
    """ """
    return list(get_regulation_annotations(text))
