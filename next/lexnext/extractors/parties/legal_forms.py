# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - long patterns, and dashes and quotes as contracts print them
"""Company endings ("Inc.", "GmbH") and the wording used to describe them."""

from __future__ import annotations

import re
from functools import lru_cache
from unicodedata import combining, normalize

# Endings that finish a company name.
_FORMS = r"""
Incorporated|Inc|Corporation|Corp|Company|Co|Limited\s+Liability\s+Company|Limited\s+Liability\s+Partnership
|Limited\s+Partnership|L\.?\s?L\.?\s?L\.?\s?P|L\.?\s?L\.?\s?C|L\.?\s?L\.?\s?P|P\.?L\.?L\.?C|L\.?\s?C|L\.?\s?P|P\.?\s?L\.?\s?C|plc|Plc|p\.l\.c|P\.C
|Limited|Ltd|Ltda|Limitada|Unlimited|ULC|CIC|CIO|Lt[ée]e|Inc\.?/Lt[ée]e
|GmbH\s*&\s*Co\.?\s*(?:KGaA|KG|OHG)|gGmbH|GmbH|mbH|AG\s*&\s*Co\.?\s*KGaA|KGaA|AG|KG|OHG|UG|e\.V|SE
|S\.?A\.?R\.?L|S\.?\s?[àa]\.?\s?r\.?\s?l|S\.?A\.?S\.?U|S\.?A\.?S|S\.?C\.?A|S\.?N\.?C
|S\.?\s?A\.?\s?(?:P\.?I\.?\s?)?de\s+C\.?\s?V|S\.?\s?de\s+R\.?\s?L\.?\s+de\s+C\.?\s?V|S\.?p\.?A|S\.?r\.?l|S\.?L\.?U|S\.L|S\.A\.U|S\.A|SA
|B\.?V\.?B\.?A|B\.?\s?V|N\.?\s?V|C\.?V\.?A|A/S|ApS|ASA|AS|AB|Oyj|Oy|HF|ehf
|K\.?K|Kabushiki\s+Kaisha|G\.?K|Y\.?K|Sdn\.?\s*Bhd|Bhd|Pte|Pty|Pvt|Private|Proprietary|Tbk|JSC|PJSC|OJSC|CJSC|OOO|LDA|Lda|Sp\.?\s?z\s?o\.?\s?o|s\.r\.o|a\.s|d\.o\.o|Kft|Zrt|Nyrt
|N\.\s?A|F\.S\.B|FSB|FLCA|PCA|National\s+Association
"""
_JOINED = re.sub(r"\n\|?", "|", _FORMS.strip())
# Forms that are also ordinary words are only read as forms when capitalised.
FORM_RE = re.compile(
    rf"(?:LIMITED\s+(?:LIABILITY\s+COMPANY|(?:LIABILITY\s+)?PARTNERSHIP)|{_JOINED}|{'|'.join(f.upper() for f in ('Incorporated', 'Inc', 'Corporation', 'Corp', 'Company', 'Co', 'Limited', 'Ltd', 'Unlimited', 'Private', 'GmbH', 'Pte', 'Pty', 'Pvt', 'ApS', 'Oy'))}"
    r"|SDN\.?\s*BHD|NATIONAL\s+ASSOCIATION|(?<=[,\w]\s)(?:inc|llc|ltd|corp|gmbh))(?!\w|-[A-Za-z])\.?"
)

# Words that show a name belongs to an organisation although it has no ending.
ORG_WORDS = frozenset(
    [
        "trust",
        "fund",
        "bank",
        "organization",
        "organisation",
        "university",
        "college",
        "institute",
        "foundation",
        "association",
        "partners",
        "partnership",
        "group",
        "holdings",
        "holding",
        "authority",
        "agency",
        "board",
        "society",
        "club",
        "hospital",
        "center",
        "centre",
        "council",
        "ministry",
        "ministers",
        "theaters",
        "theatres",
        "department",
        "commission",
        "cooperative",
        "union",
        "enterprises",
        "industries",
        "systems",
        "technologies",
        "laboratories",
        "labs",
        "pharmaceuticals",
        "communications",
        "media",
        "services",
        "solutions",
        "networks",
        "international",
        "corporation",
        "company",
        "capital",
        "securities",
        "insurance",
        "energy",
        "cable",
        "foods",
        "licensing",
        "merchandising",
        "racing",
        "studios",
        "entertainment",
        "productions",
        "records",
        "associates",
        "advisors",
        "ventures",
        "consortium",
        "alliance",
        "federation",
        "guild",
        "league",
        "chamber",
        "academy",
        "orchards",
        "farms",
        "mills",
    ]
)
# Endings after which a name can go on ("Trust Company of America", "Fund I LP").
OPEN_FORMS = frozenset(
    {"company", "co", "co.", "limited", "private", "corporation", "sa", "as", "se", "ag", "ab"}
)

GOVERNMENT_RE = re.compile(
    r"(?i)^(?:the\s+)?(?:city|town|county|state|commonwealth|village|borough|province|republic|kingdom|government|ministry|"
    r"department|united\s+states|(?:his|her)\s+majesty|(?:sovereign|crown|king|queen)\s+in\s+right|secretary\s+of\s+state|port\s+authority)\b(?:\s+of\b)?"
)

# Descriptions of the legal form, longest first.
_TYPES = [
    r"limited\s+liability\s+limited\s+partnership",
    r"limited\s+liability\s+company",
    r"limited\s+liability\s+partnership",
    r"professional\s+(?:limited\s+liability\s+company|corporation|association)",
    r"public\s+limited(?:\s+liability)?\s+company",
    r"private\s+(?:limited(?:\s+liability)?\s+company|company\s+limited\s+by\s+(?:shares|guarantee))",
    r"private\s+(?:stock\s+|joint[\s-]stock\s+)?company",
    r"proprietary\s+limited\s+company",
    r"exempted\s+(?:limited\s+)?(?:company|partnership)",
    r"limited\s+private\s+company",
    r"limited\s+company",
    r"unlimited\s+(?:liability\s+)?company",
    r"(?:open\s+|closed\s+)?joint[\s-]stock\s+company",
    r"general\s+partnership",
    r"limited\s+partnership",
    r"statutory\s+trust",
    r"business\s+trust",
    r"unit\s+trust",
    r"trust\s+company",
    r"(?:non-?profit|not-for-profit)\s+(?:public\s+benefit\s+)?(?:corporation|organi[sz]ation|association|company)",
    r"public\s+benefit\s+corporation",
    r"municipal\s+corporation",
    r"professional\s+corporation",
    r"banking\s+corporation",
    r"stock\s+corporation",
    r"national\s+banking\s+association",
    r"national\s+association",
    r"federal\s+savings\s+bank",
    r"(?:state\s+)?chartered\s+bank",
    r"savings\s+bank",
    r"sole\s+proprietor(?:ship)?",
    r"partnership",
    r"corporation",
    r"body\s+corporate",
    r"cooperative",
    r"association",
    r"company",
    r"trust",
    r"corp\.",
    r"unincorporated\s+association",
    r"soci[ée]t[ée]\s+anonyme",
    r"soci[ée]t[ée]\s+[àa]\s+responsabilit[ée]\s+limit[ée]e",
    r"aktiengesellschaft",
    r"gesellschaft\s+mit\s+beschr[äa]nkter\s+haftung",
    r"besloten\s+vennootschap",
    r"naamloze\s+vennootschap",
    r"L\.?L\.?C\.?",
]
ENTITY_TYPE_RE = re.compile(rf"(?i)\b(?:{'|'.join(_TYPES)})(?!\w)")


_FORM_WORDS = {
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "limited": "ltd",
    "limitedliabilitycompany": "llc",
    "limitedpartnership": "lp",
    "limitedliabilitypartnership": "llp",
}


def name_key(name: str) -> tuple[str, str]:
    """Return a name's core and its ending, both without case, spaces or marks.

    ``Acme LLC`` and ``Acme Limited`` share a core but are two companies.
    """
    name = re.sub(r"(?i)^the\s+", "", name.strip())
    core = strip_form(name)
    ending = name[len(core) :].lower()
    words = re.findall(r"[a-z]+", ending.replace(".", ""))
    # Read "Limited Liability Company" as one form before shortening its individual words.
    form = _FORM_WORDS.get("".join(words)) or "".join(_FORM_WORDS.get(w, w) for w in words)
    plain = "".join(c for c in normalize("NFKD", core) if not combining(c))
    return re.sub(r"\W", "", plain).lower(), form


def same_name(a: str, b: str) -> bool:
    """Tell whether two names can be one party: same core, and no conflicting endings."""
    left, right = name_key(a), name_key(b)
    return left[0] == right[0] and (left[1] == right[1] or not left[1] or not right[1])


@lru_cache(4096)
def strip_form(name: str) -> str:
    """Return the name without its company endings: ``"Acme Co., Ltd."`` gives ``"Acme"``."""
    out = name.strip()
    while True:
        for match in FORM_RE.finditer(out):
            if (
                match.end() == len(out)
                and match.start() > 0
                and not out[match.start() - 1].isalnum()
            ):
                shorter = re.sub(r"[\s,&(<>)]+$", "", out[: match.start()])
                break
        else:
            return out
        if not shorter:
            return out
        out = shorter
