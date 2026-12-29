# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading who must hold insurance, and what it must cover."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
from .exclusive import each_by_name
from .rights import EITHER
from .values import InsuranceValue


@dataclass(frozen=True, slots=True)
class InsuranceFind:
    """A rule about insurance and where its words stand."""

    value: InsuranceValue
    start: int
    end: int


_LONGEST: Final = 2500
_FEWEST: Final = 5
_MENTION: Final = re.compile(
    r"\binsur(?!ance\s+(?:portability|corporation))|\bliability\s+coverage\b", re.IGNORECASE
)
# Any character inside a sentence, with the dot in "example.com"
_IN: Final = r"(?:[^.;]|\.(?=\w))"
# "Birch shall obtain and maintain product liability insurance"
_DUTY: Final = re.compile(
    r"\b(?:shall|will|must|agrees?|undertakes?|covenants?|required|responsible|warrants?|"
    r"has\s+(?:and\s+will|procured|obtained))\b",
    re.IGNORECASE,
)
_HOLDS: Final = re.compile(
    r"\b(?:maintain|obtain|procure|carry|keep|secure|purchase|provide|effect|arrange|take\s+out|"
    r"acquire|have|furnish|deliver|submit|bear|hold|cause|supply|buy|self-insure|include|name)\w*\b",
    re.IGNORECASE,
)
_POLICY: Final = re.compile(
    r"\b(?:insurance\b(?!\s+(?:proceeds|claims?|laws?|regulat\w+|industry|agents?|commissioner|"
    r"department|business|products?|services|funds?(?=\s+to\b)|compan(?:y|ies)\s+(?:may|shall|will)))|"
    r"(?:insurance\s+)?polic(?:y|ies)\s+of\s+insurance\b|liability\s+coverage\b)",
    re.IGNORECASE,
)
_RULE: Final = re.compile(
    # "such insurance shall name Alder", "the policy shall provide for ten days' notice"
    rf"\b(?:insurance(?!\s+compan)|coverages?|(?:insurance\s+)?polic(?:y|ies)|certificates?){_IN}{{0,200}}?\b(?:shall|will|must|may)\s+(?:not\s+)?(?:\w+\s+){{0,3}}?"
    r"(?:nam(?:e|ing)|provid\w+|include|cover|contain|have|insure|state|specify|protect|apply|cancel\w*|modif\w+|maintained|primary|written|issued|obtained|endorsed|placed|carried|with|for|in)\b"
    rf"|\bnam(?:ed|ing|e)\b{_IN}{{0,120}}?\bas\s+(?:an?\s+)?(?:additional(?:\s+named)?|co-?)[\s-]*insureds?\b|\badditional\s+(?:named\s+)?insureds?\b"
    r"|\bcertificates?\s+of\s+insurance\b"
    # "Insurance against theft is to be taken out by the Gallery"
    rf"|\binsurance\b{_IN}{{0,160}}?\b(?:is|are|shall|must|will)\s+(?:to\s+)?be\s+(?:taken\s+out|effected|arranged|procured|provided|maintained|held)\b"
    # A line in a list of policies: "Workers' Compensation Insurance. At least $1,000,000"
    r"|\binsurance\b[^;]{0,220}?(?:\blimits?\b|\bper\s+occurrence\b|\bin\s+the\s+aggregate\b|\bminimum\b)"
    # "shall keep the barn insured against fire"
    rf"|\b(?:shall|must|will)\s+(?:\w+\s+){{0,2}}?(?:keep|have)\s+{_IN}{{0,100}}?\binsured\b"
    r"|\bmaintains?\s+(?:\w+\s+){0,6}?insurance\b|\bliability\s+coverage\b[^;]{0,120}?\blimits?\b",
    re.IGNORECASE,
)
# Benefits for staff, title insurance, insurers as a business, bank deposits
_NOT_THIS: Final = re.compile(
    r"\b(?:health|medical|dental|disability|life|title|deposit|unemployment|social|mortgage|key[\s-]man|group)\s+(?:\w+\s+){0,2}?insurance\b|\binsurance\s+(?:benefits?|premiums?\s+(?:shall|will)\s+be\s+(?:paid|reimbursed)|contracts?|polic(?:y|ies)\s+(?:issued|sold))\b|"
    r"\b(?:no\s+(?:\w+\s+)?(?:obligation|duty)|not\s+(?:be\s+)?(?:obliged|required|bound))\s+to\s+(?:\w+\s+){0,2}?(?:insure|maintain|obtain|carry|hold|take\s+out|effect|procure|provide)\b[^.;]{0,60}?\binsur|"
    r"\bno\s+insurance\s+or\b|\b(?:shall|may|will)\s+(?:\w+\s+){0,2}?be\s+(?:sailed|used|driven|operated|flown)\b[^.;]{0,120}?\binsurance\b|"
    r"\bincluded\s+in\s+(?:\S+\s+){0,3}?insurance\b|\b(?:offer|sell|market|promote|distribute)\s+(?:the\s+)?(?:\w+\s+)?insurance\s+(?:products?|polic(?:y|ies)|services)\b|"
    r"\bfederal\s+deposit\b|\bFDIC\b|\binsurance\s+proceeds\b|\bnot\s+(?:\w+\s+){0,3}?(?:create\s+a\s+limit|limit|relieve|reduce)\b|\b(?:terminate|termination\s+of)\s+this\s+agreement\b|\b(?:master|group|annuity)\s+(?:\w+\s+)?(?:contract|polic(?:y|ies))\b|\bregistration\s+(?:or\s+\w+\s+)?fees\b|\bsurviv\w+\b|\bwages\b|\bemployee\s+benefits?\b|\bindemnifi(?:ed|cation)\s+under\b|\breinsur\w+|\bfreight,?\s+insurance\b|\btaxes,?\s+(?:\w+,?\s+){0,3}?insurance\b|\bcost,\s+insurance\b",
    re.IGNORECASE,
)
# What a price includes, a payment to an insurer, or the insurer's own promise
_IN_PASSING: Final = re.compile(
    r"\b(?:prices?|fees?|rates?|charges?|rent|salar(?:y|ies)|tariffs?)\b[^.;]{0,60}?\b(?:includ\w+|cover(?:s|ed|ing)?|exclud\w+)\b[^.;]{0,200}?\binsur"
    r"|\binsurance\s+(?:contributions?|deductions?)\b|\b(?:national|employment|dental|sickness|pension|travel)\s+insurance\b"
    r"|\bpolicy-?\s?holders?\s+(?:shall|must|will|may)\b|\bpremiums?\s+(?:for|of|on)\s+(?:this|the|your)\s+(?:insurance|policy)\b"
    r"|\binsurers?\s+(?:shall|will|may|must)\s+(?:not\s+)?(?:pay|cover|indemnify|insure|provide|give|compensate|reimburse)\b"
    r"|\binsurers?\s+may\s+(?:\w+\s+)?(?:cancel|terminate|refuse|reject|void|avoid)\b"
    r"|\b(?:irrespective|regardless)\s+of\s+(?:\w+\s+){0,3}?insurance\b"
    r"|\bwe\s+(?:shall|will)\s+(?:not\s+)?(?:pay|cover|insure|provide)\b|\bset\s+out\s+in\s+this\s+policy\b",
    re.IGNORECASE,
)
_COVERS: Final = (
    (
        "general_liability",
        r"(?:commercial|comprehensive|public)\s+(?:\w+\s+){0,2}?(?:general\s+)?(?:public\s+)?liability|general\s+(?:\w+\s+)?liability|public\s+liability",
    ),
    (
        "product_liability",
        r"products?(?:\s+and\s+completed\s+operations)?(?:/completed\s+operations)?\s+liability",
    ),
    (
        "professional_liability",
        r"professional\s+(?:\w+\s+)?(?:liability|indemnity)|errors?\s+(?:and|&|or)\s+omissions?",
    ),
    ("employers_liability", r"employers?['’]?s?['’]?\s+liability"),
    ("workers_compensation", r"work(?:er|m[ae]n)['’]?s?['’]?\s+compensation"),
    (
        "automobile",
        r"(?:auto(?:mobile)?|motor\s+vehicle|vehicle)\s+(?:\w+\s+)?(?:liability|insurance)",
    ),
    (
        "property",
        r"property\s+(?:\w+\s+)?(?:insurance|polic(?:y|ies))|all[\s-]risks?|casualty\s+(?:\w+\s+){0,3}?insurance|fire\s+(?:\w+\s+){0,3}?insurance|loss\s+or\s+damage\s+by\s+fire",
    ),
    ("umbrella", r"umbrella|excess\s+liability"),
    ("cyber", r"cyber\w*(?:\s+\w+)?|network\s+security|data\s+breach|privacy\s+liability"),
    ("clinical_trials", r"clinical\s+trials?\s+(?:\w+\s+)?(?:liability|insurance)"),
    ("business_interruption", r"business\s+interruption"),
    ("cargo", r"cargo\s+(?:\w+\s+)?(?:liability|insurance)"),
    ("media", r"(?:media|advertising|advertisers?['’]?)\s+(?:\w+\s+){0,3}?(?:liability|injury)"),
    ("directors", r"directors?['’]?\s+(?:and|&)\s+officers?['’]?"),
)
_COVER: Final = re.compile(
    r"\b(?:" + "|".join(f"(?P<{name}>{words})" for name, words in _COVERS) + r")", re.IGNORECASE
)
_ADDITIONAL: Final = re.compile(
    r"\b(?:additional(?:ly)?|co)[\s-]*(?:named\s+)?insureds?\b|\badditional\s+insured\s+part(?:y|ies)\b",
    re.IGNORECASE,
)

# "All policies (except workers' compensation)", "it need not carry professional liability"
_LEFT_OUT: Final = re.compile(
    r"\b(?:except(?:ing)?(?:\s+for)?|other\s+than|with\s+the\s+exception\s+of|excluding|need\s+not)\s+[^.;,)]{1,120}",
    re.IGNORECASE,
)
_THE_PARTIES: Final = re.compile(r"\bthe\s+parties\s+(?:shall|will|agree)\b", re.IGNORECASE)


def cover_in(text: str, start: int, end: int) -> tuple[str, ...]:
    """Return the types of insurance that the words name."""
    said = _LEFT_OUT.sub(lambda m: " " * len(m[0]), text[start:end])
    return tuple(dict.fromkeys(m.lastgroup or "" for m in _COVER.finditer(said)))


def find_insurance(text: str, start: int, end: int) -> InsuranceFind | None:
    """Return the rule about insurance that a sentence sets."""
    end = min(end, start + _LONGEST)
    if _MENTION.search(text, start, end) is None or len(text[start:end].split()) < _FEWEST:
        return None
    if _NOT_THIS.search(text, start, end) or _IN_PASSING.search(text, start, end):
        return None
    rule = find_chain(text, start, end, (Step(_DUTY), Step(_HOLDS, 300), Step(_POLICY, 400)))
    if rule is None:
        found = _RULE.search(text, start, end)
        if found is None:
            return None
        rule = found.span()
    covers = cover_in(text, start, end)
    scope: Literal["both", "one"] = (
        "both"
        if EITHER.search(text, start, rule[0] + 20)
        or each_by_name(text, start, end)
        or _THE_PARTIES.search(text, start, rule[0] + 80)
        else "one"
    )
    value = InsuranceValue(scope, covers, _ADDITIONAL.search(text, start, end) is not None)
    return InsuranceFind(value, rule[0], rule[1])
