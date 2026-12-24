__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from typing import Any

import regex as re

from lexnlp.extract.common.annotations.act_annotation import ActAnnotation

_WORD = r"(?:[A-Z][\w&'’\-]*|\d+[a-z]{0,3})"
# "Age Discrimination in Employment Act", "Health and Safety at Work Act"
_SMALL_WORDS = r"(?:(?:of|for|on|to|and|&|in|at|with|against|through|by)\s+)?"
_GAP = r",?[^\S\n]*\n?[^\S\n]*(?<=\s)"

_COUNTRIES = (
    "Australian|Austrian|Belgian|Brazilian|Canadian|Chinese|Danish|Dutch|English|Finnish|French|German|Greek|Indian|"
    "Irish|Israeli|Italian|Japanese|Korean|Luxembourg|Mexican|Norwegian|Philippine|Polish|Portuguese|Russian|Spanish|"
    "Swedish|Swiss|Turkish"
)
# Also ordinary words, therefore they need a word in small letters in front of them
_PLAIN_LAWS = "Labor|Executive|Tax|Companies|Competition|Arbitration|Mining|Petroleum"
# Statutes which aren't called acts. "Governing Law" or "Applicable Law" are no statutes,
# therefore only these names count, optionally with a state or a country in front of them.
_CODE_NAMES = "|".join(
    name.replace(" ", r"\s+")
    for name in (
        "Internal Revenue Code",
        "Bankruptcy Code",
        "Uniform Commercial Code",
        "General Corporations? Laws?",
        "Business Corporations? Laws?",
        "Limited Liability Company Law",
        "Not-for-Profit Corporation Law",
        "Partnership Law",
        "General Obligations [Ll]aw",
        "Human Rights Law",
        "Insurance Law",
        "Banking Law",
        "Real Property Law",
        "Freedom of Information Law",
        "Civil Practice Laws? and Rules",
        # looks back only once the name is found: looking back over spaces at every position is slow
        rf"(?:{_PLAIN_LAWS}) Law(?<=[a-z.]\s+(?:{_PLAIN_LAWS}) Law)",
        "Health (?:and|&) Safety Code",
        "Business (?:and|&) Professions Code",
        "Business (?:and|&) Commerce Code",
        "Business Organizations Code",
        "Civil Code",
        "Code of Civil Procedure",
        "Commercial Code",
        "Corporations Code",
        "Criminal Code",
        "Evidence Code",
        "Finance Code",
        "Government Code",
        "Insurance Code",
        "Labou?r Code",
        "Natural Resources Code",
        "Penal Code",
        "Property Code",
        "Water Code",
        "Companies Ordinance",
        "Income Tax Ordinance",
        "Securities and Futures Ordinance",
        "Mandatory Provident Fund Schemes Ordinance",
        "Occupational Retirement Schemes Ordinance",
        # capitals gone wrong: "the SECURITIES act"
        "(?:[Ss]ecurities|SECURITIES)(?: (?:[Ee]xchange|EXCHANGE))? act",
        # "the French Social Security Code"
        rf"(?<=(?:{_COUNTRIES})\s)(?:(?:[A-Z][a-z]+|and|of) ){{1,4}}(?:Code|Ordinance)",
    )
)
# Statutes that go by their initials, but not the terms made of them ("ERISA Affiliate")
_ACRONYMS = "ADEA|CERCLA|COBRA|DGCL|ERISA|FATCA|FCPA|FMLA|HIPAA|RCRA|UCC"

# What a reference ends with. The name in front of it is read backwards from here, which takes linear time.
_ANCHOR_RE = re.compile(rf"(?<!\w)(?:Act|ACT|{_CODE_NAMES}|(?:{_ACRONYMS})(?!\s+(?!Section|Title)[A-Z]))(?!\w)")
_ACRONYM_RE = re.compile(_ACRONYMS)
_WORD_BEFORE_RE = re.compile(rf"(?r)(?<![\w.])(?P<word>{_WORD}){_GAP}{_SMALL_WORDS}")
_UPPER_WORD_BEFORE_RE = re.compile(rf"(?r)(?<![\w.])(?P<word>[A-Z][A-Z&'’\-]*){_GAP}")
_PLACE_BEFORE_RE = re.compile(r"(?r)(?<![\w.])(?P<word>[A-Z][\w\-]*)\s+")
_MAX_NAME_WORDS = 20
_MAX_PLACE_WORDS = 3
_NUMBER = r"(?:[ALRD]\.?\s*)?\d[\w.\-]*(?:\(\w+\))*"
_SECTION_RE = re.compile(
    rf"(?<!\w)(?:[Ss]ections?|SECTIONS?|[Ss]ecs?\.|§§?)\s*"
    rf"(?P<section>{_NUMBER}(?:(?:,\s+(?:and\s+|or\s+)?|\s+(?:and|or|to|AND|OR|TO)\s+){_NUMBER})*)"
    rf"\s+(?:of|under|OF|UNDER)\s+"
    rf"(?:(?:the|THE|said|such|[Uu]nited\s+[Ss]tates|UNITED\s+STATES|U\.\s?S\.|U\.\s?K\.)\s+)*"
)
_SECTION_LENGTH = 200
# "Internal Revenue Code Section 409A", but not "the Securities Act. Section 5 of this Agreement"
_SECTION_AFTER_RE = re.compile(
    rf"\s+(?:[Ss]ections?|SECTIONS?|[Ss]ecs?\.|§§?)\s*(?P<section>{_NUMBER})(?<![.\-])(?!\s+(?:of|hereof)\b)"
)
_YEAR_RE = re.compile(
    r"(?:,?\s+(?:(?:of|OF)\s+)?(?P<year>(?:1[6-9]|20)\d{2})(?!\w)|\s+[(\[](?P<year>(?:1[6-9]|20)\d{2})[)\]])"
)

# Words of the sentence which precede a name: "The Securities Act", "Under the ACT", "12 Bank Act" in a table
_NOT_NAME_RE = re.compile(
    r"(?:(?:The|Under|This|That|Such|Said|Each|Any|All|No|See|If|In|By|Of|To|And|Or|For|With|Pursuant|Including|Reference)"
    r"(?![\w\-])|(?!(?:1[6-9]|20)\d\d\s)\d+[a-z]{0,3}\b)[\s,]*(?:(?:of|to|and|for|in|at|on|by|with)\s+)?"
)
_UPPER_NOT_NAME_WORDS = frozenset(
    [
        "THE",
        "UNDER",
        "SAID",
        "SUCH",
        "THIS",
        "THAT",
        "EACH",
        "ANY",
        "AN",
        "A",
        "NO",
        "OR",
        "IF",
        "IS",
        "ARE",
        "BE",
        "REGISTERED",
        "PURSUANT",
    ]
)
_STATUTE_WORDS = frozenset(("Act", "Code", "Law", "Laws", "Ordinance", "Statute", "Statutes"))
_NOT_PLACES = frozenset(
    [
        "The",
        "Under",
        "This",
        "That",
        "Such",
        "Said",
        "See",
        "In",
        "By",
        "Of",
        "To",
        "And",
        "Or",
        "For",
        "With",
        "Section",
        "Article",
        "Any",
    ]
)
_UPPER_REFERENCE_RE = re.compile(r"(?:UNDER|OF|BY|WITH|TO|IN)\s+(?:THE|SAID|SUCH)\s+$")
# "a wrongful Act", "ANY NEGLIGENT ACT OR OMISSION"
_DEED_RE = re.compile(
    r"(?:^|\W)(?:Voluntary|Negligent|Wrongful|Willful|Wilful|Intentional|Criminal|Fraudulent|Unlawful|Illegal|Tortious|Overt|"
    r"Corporate|Other|Further|Omission|Any|Conduct|Dealing|Relationship),?\s+Act$"
    # "any Transaction Act", but not "the Uniform Computer Information Transaction Act"
    r"|(?:^|Any\s+)Transaction\s+Act$|(?:^|\W)Transaction,\s+Act$",
    re.IGNORECASE,
)


def get_acts(text: str) -> Generator[dict[str, Any]]:
    for act in get_acts_annotations(text):
        yield act.to_dictionary_legacy()


def get_act_list(*args, **kwargs) -> list[dict[str, str]]:
    return list(get_acts(*args, **kwargs))


def get_acts_annotations(text: str) -> Generator[ActAnnotation]:
    last_end = 0
    for match in _ANCHOR_RE.finditer(text):
        name_start, name_end = match.span()
        if name_start < last_end:
            continue
        anchor = match.group()
        if text.endswith(("to ", "To "), 0, name_start):
            continue  # "Agreement to Act as Agent"
        if not _ACRONYM_RE.fullmatch(anchor):
            name_start = _find_name_start(text, anchor, name_start, last_end)
        if name_start is None:
            continue
        start = name_start
        section = ""
        for section_match in _SECTION_RE.finditer(text, max(last_end, name_start - _SECTION_LENGTH), match.start()):
            if section_match.end() >= name_start:
                start, name_start = section_match.start(), section_match.end()
                section = " ".join(section_match.group("section").split())
        if anchor == "Act":
            while before := _NOT_NAME_RE.match(text, name_start, match.start()):
                name_start = before.end()
        if not section:
            start = name_start
        act_name = " ".join(text[name_start:name_end].split())
        if _DEED_RE.search(act_name):
            continue
        year_match = _YEAR_RE.match(text, name_end)
        last_end = year_match.end() if year_match else name_end
        section_match = None if section else _SECTION_AFTER_RE.match(text, last_end)
        if section_match:
            section = section_match.group("section")
            last_end = section_match.end()
        yield ActAnnotation(
            act_name=act_name,
            coords=(start, last_end),
            section=section,
            year=int(year_match.group("year")) if year_match else None,
            ambiguous=act_name.upper() == "ACT",
            text=text[start:last_end],
            locale="en",
        )


def _find_name_start(text: str, anchor: str, start: int, lower_limit: int) -> int | None:
    """Read the words of a name backwards from ``start``, where its last word is. None if it is no name."""
    if anchor == "Act":
        word_before_re, max_words = _WORD_BEFORE_RE, _MAX_NAME_WORDS
    elif anchor == "ACT":
        word_before_re, max_words = _UPPER_WORD_BEFORE_RE, _MAX_NAME_WORDS
    else:
        word_before_re, max_words = _PLACE_BEFORE_RE, _MAX_PLACE_WORDS
    name_start = start
    for _ in range(max_words):
        before = word_before_re.match(text, lower_limit, name_start)
        if before is None:
            break
        word = before.group("word")
        if anchor == "ACT" and word in _UPPER_NOT_NAME_WORDS:
            break
        if anchor not in ("Act", "ACT") and word in _NOT_PLACES:
            break
        if anchor == "Act" and word in _STATUTE_WORDS and "," in before.group():
            break  # the end of the previous statute in a list
        name_start = before.start()
    else:
        if anchor == "ACT":
            return None  # a sentence in capitals, there is no telling where the name starts
    if anchor == "ACT" and name_start == start and not _UPPER_REFERENCE_RE.search(text, max(0, start - 20), start):
        return None
    return name_start


def get_acts_annotations_list(text: str) -> list[ActAnnotation]:
    return list(get_acts_annotations(text))
