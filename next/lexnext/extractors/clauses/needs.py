# ruff: noqa: E501, RUF001  # long word lists, and contracts use curly quotes
"""Words without which a type is not meant, whatever single word made the model think of it.

"A change in duties" is no change of control, and "the default language" is no
default. Written by hand, and checked against 122,000 clauses of public filings:
at least 98 of 100 clauses of a type hold one of its words.
"""

from __future__ import annotations

import re
from typing import Final

NEEDS: Final[dict[str, re.Pattern[str]]] = {
    kind: re.compile(words, re.IGNORECASE)
    for kind, words in {
        "change_of_control": r"\b(?:merg|consolidat|acqui|reorgani|amalgamat|takeover|successor|surviving)\w*"
        r"|\bsales?\s+of\b|\bsells?\b|\bownership\b"
        r"|\b(?:voting|beneficial\w*|shareholders?|stockholders?|stock|shares?|equity|directors?|outstanding|assets)\b"
        r"|\bchang(?:es?|ed|ing)[\s-]+(?:of|in)[\s-]+(?:\w+\s+)?control\b",
        "registration_rights": r"\b(?:securities|shares?|stock|registrable|prospectus\w*|commission|sec|underwrit\w+|holders?|notes?|bonds?|certificates?|shelf)\b"
        r"|\bregistration[\s-]+(?:statements?|rights|obligations?)\b|\bregistered\s+exchange\b",
        "equity_exercise": r"\b(?:shares?|stock|securities|warrants?|optionee|holders?|notes?|debentures?|awards?|sars?|units?|preferred|participant|grantee|loans?|borrowings?)\b"
        r"|\bexercise\s+price\b|\bconver\w+\s+(?:price|rate|ratio)\b"
        r"|\bexercisable\b|\bth(?:e|is)\s+options?\b|\boptions?\s+(?:shall|may|is|are|will|granted|holder|price)\b",
        "events_of_default": r"\bevents?\s+of\s+(?:default|termination)\b|\bin\s+default\b|\bdefaulting\b|\bupon\s+(?:\w+\s+)?default\b"
        r"|\bdefault(?:s|ed)?\s+(?:under|in|by|on|shall|has|or)\b"
        r"|\b(?:breach|fail|accelerat|cure|insolv|bankrupt|non-?pay|remed|obligat|terminat|payment|debt|violat|perform|occur|continuing|creditor|liquidat|receiver|winding|wound|resolution|petition)\w*",
        "interest": r"\b(?:rates?|per\s+(?:annum|cent)|accru\w+|percent\w*|principal|bears?|bearing|unpaid|overdue|late|libor|sofr|loans?|notes?|compounded|usur\w+|payable|paid|pay|days?|periods?|ratio|certificates?|earned|earns?|credited)\b|%"
        r"|\binterest\s+(?:will|shall|may|must)\s+(?:also\s+)?(?:apply|be\s+(?:added|charged|due))\b",
        "death_disability": r"\b(?:death|die[sd]?|dying|deceased|decedent|surviv\w+|retire\w*|incapaci\w+|illness|sick\w*|injur\w+|disabled|physician|beneficiar\w+)\b"
        r"|\b(?:total|permanent|long[\s-]term|short[\s-]term)\s+(?:\w+\s+){0,2}?disabilit(?:y|ies)\b|\bdisability\s+(?:benefits?|insurance|plan|payments?|income|date|period|leave|termination)\b"
        r"|\b(?:of|to|such|under|during|by|upon|for|or|[’']s?)\s+(?:\w+\s+)?disability\b",
    }.items()
}


# "3.3 The Fees must not exceed": the first words of a clause, and what follows its subject
_FIRST: Final = r"^\W*(?:[\d.]+\s+)?(?:the|all|any|each|every|such)\s+"
_RULED: Final = r"\s+(?:(?:shall|must|will|may|can)\s+(?:not\s+)?(?:be|exceed|increase|rise|go|include|cover|remain|stay)|(?:is|are)\s+(?:capped|fixed|limited|payable|set|due))\b"
# A clause that opens with its subject, as in "Any publicity given to the project must"
_SUBJECT: Final[dict[str, re.Pattern[str]]] = {
    kind: re.compile(words, re.IGNORECASE)
    for kind, words in {
        "publicity": r"\b(?:publicity|press\s+releases?)\b|\bpublish\s+the\s+names?\b",
        "fees": rf"{_FIRST}(?:\w+\s+){{0,2}}?(?:fees?|charges?|prices?){_RULED}",
        "rent": rf"{_FIRST}(?:\w+\s+){{0,2}}?rent{_RULED}",
        "duties": r"^\W*(?:[\d.]+\s+)?(?:duties|responsibilities|obligations)\s+of\s+the\b",
        "data_protection": r"\b(?:categories|types)\s+of\s+(?:personal\s+)?data\b|\bdata\s+subjects?\b",
        "effectiveness": r"\bth(?:is|e)\s+(?:\w+\s+)?(?:agreement|contract|amendment|deed|lease|arrangement)\s+"
        r"(?:(?:shall|will)\s+)?(?:be(?:come)?s?|is|comes?\s+into|takes?)\s+(?:effective|effect|force)\b",
        "change_control": r"^\W*(?:[\d.]+\s+)?(?:revisions?|variations?|changes?|amendments?)\s+(?:and|or)\s+"
        r"(?:revisions?|variations?|changes?|amendments?)\b",
        "interest": r"^\W*(?:[\d.]+\s+)?(?:(?:all|any)\s+)?interest\s+(?:and\s+(?:\w+\s+){1,2})?(?:earned|accru\w+|will|shall|on)\b",
        "license_grant": r"\bhereby\s+grants?\s+to\b",
        "representations": r"\b(?:represents?|represents?\s+and\s+warrants?)\s+(?:to\s+[^.;]{1,30}\s+)?that\b",
        "prepayment": r"\b(?:redeem|prepay|repay\s+early)\s+(?:\w+\s+){0,5}?(?:mortgage|loan|notes?)\b",
        "security_deposit": r"\b(?:tenancy|security|rental|damage)\s+deposit\b",
        "security_interest": r"\bsecurity\s+interests?\b",
        "arbitration": r"\barbitrat(?:ion|ors?)\b",
        "amendments": r"\bis\s+(?:hereby\s+)?amended\b|\bthis\s+amendment\b|\bamendment\s+(?:no\.?\s*|#\s*)?\d+\s+to\s+the\b",
        "interpretation": r"\bunless\s+the\s+context\b|\breferences?\s+(?:in\s+this\s+\w+\s+)?to\b|\bshall\s+be\s+(?:construed|interpreted)\b",
        "equality": r"\b(?:equality\s+act|discrimination|harassment)\b",
        "warranty": r"^\W*(?:[\d.]+\s+)?(?:the|this)\s+(?:\w+\s+)?warrant(?:y|ies)\b",
        "expenses": r"^\W*(?:[\d.]+\s+)?(?:all\s+)?(?:the\s+)?(?:costs\s+and\s+)?expenses\s+(?:of|incurred)\b",
        "payment": r"^\W*(?:[\d.]+\s+)?payment\s+terms\b",
        "limitation_of_liability": r"\bliability\s+(?:that|which)\s+(?:cannot|may\s+not)\s+be\s+(?:excluded|limited)\b",
    }.items()
}
# Words that hardly speak of anything else, wherever they stand
_PLAIN: Final[dict[str, re.Pattern[str]]] = {
    "setoff": re.compile(
        r"\bset[\s-]?off\b|\b(?:be|may|shall|to|right\s+(?:of|to))\s+offset\b", re.IGNORECASE
    ),
}
_OPENING: Final = 90


def names_itself(kind: str, text: str, start: int, end: int) -> bool:
    """Tell whether the clause says outright that it is about this type."""
    if (plain := _PLAIN.get(kind)) is not None and plain.search(text, start, end):
        return True
    subject = _SUBJECT.get(kind)
    return (
        subject is not None and subject.search(text[start : min(end, start + _OPENING)]) is not None
    )


def may_be(kind: str, text: str, start: int, end: int, heading: str | None) -> bool:
    """Tell whether the clause holds a word that its type cannot do without."""
    needed = NEEDS.get(kind)
    return (
        needed is None
        or needed.search(text, start, end) is not None
        or (heading is not None and needed.search(heading) is not None)
    )
