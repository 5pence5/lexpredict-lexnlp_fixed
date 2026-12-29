# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading who may audit the other side's records or inspect its premises."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
from .looks import PLACES, find_look
from .rights import EITHER, notice_near
from .term import Lasting
from .values import AuditValue


@dataclass(frozen=True, slots=True)
class AuditFind:
    """A right to audit, where its words stand, and where the notice stands."""

    value: AuditValue
    start: int
    end: int
    notice: tuple[int, int] | None


_LONGEST: Final = 2500
_LOOKS: Final = r"(?:audits?|inspections?|examinations?|reviews?)"
_RECORDS: Final = (
    r"(?:(?:books?|records?(?!\s+(?:the|its|any|all|such|each)\b)|accounts?|ledgers?|documentation|documents|receipts|invoices|"
    r"time\s+sheets)\b)"
)
_PREMISES: Final = (
    r"(?:(?:premises|facilit(?:y|ies)|plants?|offices?|sites?|warehouses?|locations?|laborator(?:y|ies)|"
    r"places?\s+of\s+business|propert(?:y|ies)|restaurants?|stores?|factor(?:y|ies)|collateral|business\s+operations?|quality\s+(?:control\s+)?systems?|manufacturing\s+(?:site|process(?:es)?))\b)"
)
_THING: Final = rf"(?:{_RECORDS}|{_PREMISES})"
_POWER: Final = re.compile(
    r"\b(?:may|can|shall|will|must|rights?|entitled|permit(?:s|ted)?|allow(?:s|ed)?|"
    r"authori[sz]ed?|afford|opportunity|agrees?|cause)\b",
    re.IGNORECASE,
)
# Any character inside a sentence, with the dot in "example.com"
_IN: Final = r"(?:[^.;]|\.(?=\w))"
_ANY_THING: Final = re.compile(rf"\b{_THING}", re.IGNORECASE)
_GRANTS: Final = (
    # "Alder may audit Birch's compliance", "the right to have its accountants audit"
    (
        Step(_POWER),
        Step(
            re.compile(
                r"(?:\b(?:to|may|can|shall|will|and|or|and/or|also|periodically|accountants?|firm|"
                r"auditors?|representatives?)|,)\s+audit\s+"
                r"(?!(?:and|or|committee|report|firm|trail|fees?|opinion|standards|results?|"
                r"procedures?|rights?|costs?|shall|will|is|of|by|reveals?|discloses?)\b)(?:\w|\()",
                re.IGNORECASE,
            ),
            330,
        ),
    ),
    (
        Step(_POWER),
        Step(
            re.compile(
                r"\b(?:conduct|perform|make|undertake|carry\s+out|request|have|appoint)\b",
                re.IGNORECASE,
            ),
            330,
        ),
        Step(
            re.compile(
                r"\b(?:audits?\b(?!\s+committee)|(?:on-?site\s+)?inspections?\s+(?:of|at)\b"
                rf"{_IN}{{0,120}}?{_THING}|on-?site\s+inspections?\b)",
                re.IGNORECASE,
            ),
            82,
        ),
    ),
    # "may inspect the books and records"
    (
        Step(_POWER),
        Step(re.compile(r"\b(?:inspect|examin(?:e|ing)|review|inspecting)\b", re.IGNORECASE), 330),
        Step(_ANY_THING, 200),
    ),
    # "shall give Alder access to its records"
    (
        Step(_POWER),
        Step(re.compile(r"\baccess\b", re.IGNORECASE), 260),
        Step(re.compile(r"\bto\b", re.IGNORECASE), 160),
        Step(re.compile(r"\b(?:books|records|accounts)\b", re.IGNORECASE), 120),
    ),
)
_OPENS: Final = re.compile(
    r"\b(?:may|can|shall|will)\s+(?:\w+\s+)?audit\s+(?:the|such|any|all|\w+['’]s?)\b"
    # "to enter the premises for the purpose of inspecting"
    rf"|\benter\b{_IN}{{0,120}}?\b{_PREMISES}{_IN}{{0,120}}?\b(?:inspect(?:ing|ion)?|audit(?:ing)?)\b"
    # "the records shall be open to inspection"
    rf"|\b{_THING}{_IN}{{0,330}}?\b(?:open|available|accessible)\b{_IN}{{0,220}}?\b(?:to|for)\s+{_IN}{{0,80}}?\b{_LOOKS}\b"
    rf"|\b{_THING}{_IN}{{0,120}}?\bto\s+be\s+(?:inspected|examined|audited)\b|\bavailable\b{_IN}{{0,140}}?\bfor\s+(?:\w+\s+){{0,2}}?(?:audit|inspection|examination)\b"
    r"|\b(?:open|available|accessible|subject)\s+(?:to|for)\s+(?:\w+\s+){0,2}?(?:audit|inspection|examination)\b"
    r"|\bbe\s+audited\s+by\b"
    rf"|\b{_RECORDS}{_IN}{{0,80}}?\bavailable\s+to\b{_IN}{{0,160}}?\bauditors?\b"
    # "no such audit may be made more than once a year"
    rf"|\b(?:such|any|each|the)\s+{_LOOKS}\s+(?:\w+\s+){{0,6}}?(?:shall|will|may)\s+(?:not\s+)?(?:\w+\s+){{0,2}}?be\s+(?:\w+\s+){{0,2}}?(?:made|conducted|performed|carried\s+out)\b",
    re.IGNORECASE,
)
# Looking at goods, at the contract or at a data room before signing is something else
_NOT_THIS: Final = re.compile(
    r"\bcop(?:y|ies)\s+of\s+(?:this|the)\s+(?:\w+\s+){0,2}?(?:agreement|plan|indenture|certificate|deed)\b|\bregistration\s+statement\b|\b(?:claimant|arbitrat\w+)\b|\bgoods\s+on\s+arrival\b|\bwaives?\b|\binspection\s+and\s+acceptance\b|"
    r"\b(?:ha(?:s|ve|d)\s+(?:\w+\s+)?(?:reviewed|examined|inspected|been\s+(?:given|afforded))|ha(?:s|ve)\s+had\s+(?:an|the)\s+opportunity|internal\s+accounting\s+controls|financial\s+statements\s+have|indemnif\w+|indemnit\w+|patents?|"
    r"tax(?:es|ing)?|personal\s+health|neither\s+party\s+shall\s+have\s+access|merchants?|represents?\s+(?:and\s+warrants?\s+)?that|"
    r"acknowledges?\s+that\s+(?:it|he|she|they)\s+ha(?:s|ve))\b",
    re.IGNORECASE,
)
# Somebody other than a party looks, or a party looks at something that is no record or premises
_LOOKS_ELSEWHERE: Final = re.compile(
    r"\bpublic\s+(?:inspection|examination|viewing|consultation)\b"
    r"|\b(?:open|available|accessible|inspect\w*)\b[^.;]{0,60}\b(?:by|to)\s+(?:the\s+|any\s+|members?\s+of\s+the\s+|general\s+)*public\b"
    r"|\binspect(?:ion|ed|ing)?\s+(?:\w+\s+){0,3}?by\s+(?:the\s+|any\s+)?(?:buyers|purchasers|bidders|tenderers|visitors)\b"
    r"|\b(?:prospective|potential|intending|would-be)\s+(?:buyers?|purchasers?|tenants?|lessees?|bidders?|tenderers?|occupiers?)\b"
    r"|\b(?:his|her|their|his/her|own)\s+(?:own\s+)?(?:\w+\s+)?(?:personnel|personal|employment|medical)\s+(?:\w+\s+)?(?:files?|records?|folders?)\b"
    r"|\b(?:inspect|examine|review)\w*\s+(?:the|any|a|such|its|this)\s+(?:\w+\s+){0,2}?(?:list|roster|roll|operation|job|award|grievance|description|application|claim|budget|goods|vehicle|agreement|contract)\b(?![^.;]{0,30}\b(?:records?|books?|accounts?)\b)"
    r"|\bexamine\s+the\s+locations?\s+of\b"
    r"|\b(?:inspect|examine|view)\w*\s+(?:the|any|a|such)\s+(?:\w+\s+){0,2}?\w+\s+(?:before|prior\s+to)\s+(?:completion|closing|purchas\w+|accept\w+|buying|bidding|tender\w*|signing|submitting)\b"
    r"|\bexamine\s+(?:how|whether|if|ways|the\s+possibility)\b"
    r"|\b(?:courts?|judge|tribunal|committee)\s+(?:may|shall|will|must|can)\s+(?:\w+\s+)?(?:review|examine|inspect)\b"
    r"|\b(?:their|his|her)\s+(?:own\s+)?time\s+sheets\b"
    r"|\b(?:inspect|examine|review)\w*\s+(?:the|any|a|such)\s+(?:bids?|tenders?|proposals?|rates?|exchange\s+rate|working\s+conditions|environmental)\b"
    r"|\b(?:tools|equipment|report)\s+(?:shall|must|will)\s+be\s+(?:made\s+)?available\s+for\s+inspection\b",
    re.IGNORECASE,
)
# "A copy of the by-laws shall be available for inspection at the office"
_SHOWN: Final = re.compile(
    r"\b(?:by-?laws|plans?|reports?|tools|drawings|register|maps?|lists?|policy|polic(?:y|ies)|minutes|samples?|vehicles?|goods|"
    r"awards?|rules|permit|copy\s+of\s+(?:this|the))\b[^.;]{0,120}?\b(?:open|available|accessible)\b",
    re.IGNORECASE,
)
# A check of oneself, a look before the contract, what a law or a list says, and a doctor's look
_NO_RIGHT: Final = re.compile(
    r"\bno\s+(?:\w+\s+)?rights?\s+to\s+(?:\w+\s+){0,2}?(?:audit|inspect|examine|review)\b"
    r"|\bnot\s+(?:always\s+)?be\s+(?:able|entitled|permitted|allowed)\s+to\s+(?:\w+\s+){0,2}?(?:audit|inspect|examine|review)\b"
    r"|\b(?:recommendations?|findings|results?)\s+(?:of|from)\s+(?:the|an?|any|such)\s+(?:[\w-]+\s+){0,3}?(?:audit|inspection|review)\b(?![^.;]{0,200}?\brights?\s+to\b)"
    r"|^\W*(?:\d[\d.]*\s+)?(?:the|this|these|any|all)\s+(?:[\w-]+\s+){0,3}?(?:fees?|rents?|prices?|charges?|rates?|salar(?:y|ies)|wages?|agreement|deed|contract|treaty)\s+"
    r"(?:(?:for|of|in)\s+(?:\w+\s+){1,4}?)?(?:shall|will|may|must|is|are)\s+(?:\w+\s+)?(?:be\s+)?(?:\w+\s+)?(?:reviewed|subject\s+to\s+(?:an?\s+)?(?:\w+\s+)?review)\b"
    r"|\b(?:gives?\s+up|loses?|forfeits?|waives?)\b[^.;]{0,60}?\brights?\b"
    r"|\bnothing\b[^.;]{0,80}?\b(?:gives?|grants?|confers?|entitles?)\b"
    r"|\breview\s+(?:the|its|their)\s+(?:\w+\s+)?(?:prices?|fees?|rates?|rents?|charges?|salar(?:y|ies)|wages?)\b"
    r"|\b(?:inspect|examine|check)\s+(?:the|its|their|each)\s+(?:[\w-]+\s+){1,4}?(?:every|each|daily|weekly|before\s+(?:(?:each|every|any)\s+)?(?:use|shift|trip|voyage|flight))\b"
    r"|\baccess\s+to\s+(?:his|her|their|its)\s+own\b"
    r"|\bany\s+review\s+or\s+(?:variation|amendment|modification|change)\b"
    r"|\b(?:cause|have)\s+(?:its|their)\s+(?:[\w-]+\s+){0,4}?(?:accounts|statements|books)\s+(?:to\s+be\s+)?audited\b"
    r"|\baudited\s+by\s+(?:its|their|the\s+\w+['’]s)\s+own\b"
    r"|\b(?:patients?|medical|health|student|pupil)['’]?s?\s+records\b|\brecords\s+of\s+(?:their|his|her)\s+(?:own\s+)?(?:child(?:ren)?|pupils?)\b"
    r"|\baccessible\s+for\s+(?:inspection|maintenance|cleaning|repairs?)(?:,|\s+and|\s+or)\s+(?:\w+\s+)?(?:inspection|maintenance|cleaning|repairs?|servicing|upkeep|reading|replacement)\b"
    r"|\b(?:our|these|general|standard)\s+(?:terms|conditions)\b[^.;]{0,160}?\bavailable\s+for\s+inspection\b"
    r"|\b(?:shall|will|must)\s+(?:conduct|perform|carry\s+out|undertake)\s+an?\s+(?:[\w-]+\s+){0,2}?audit\s+of\s+(?:the|its|their)\s+(?:skills|needs|website|energy|safety|security|accessibility|[\w-]+\s+website)\b"
    r"|\b(?:accessibility|energy|skills|safety|waste|environmental|design|website)\s+audits?\s+of\b"
    r"|\baudits?\s+(?:will|shall)\s+consist\b"
    r"|\b(?:perform|conduct|undertake|carry\s+out|satisfy)\s+(?:\w+\s+){0,2}?internal\s+audits?\b"
    r"(?!\s+of\s+(?:the|an?|each|any)\s+[^.;]{0,40}?['’])"
    r"|\bcontrols?,?\s+and\s+(?:internal\s+)?audit\s+functions?\b"
    r"|\bcontact\s+for\s+(?:\w+\s+){0,3}?audit[\s-]+related\b"
    r"|\b(?:retain(?:ed)?|kept|keep|preserved?|maintain(?:ed)?)\b(?:(?!\b(?:access|audit\s+by|inspect|examin|available))[^.;]){0,250}?\baudit\s+findings\b"
    r"|\bshall\s+have\s+(?:an?|its|their)\s+(?:\w+\s+){0,3}?audits?\s+(?:performed|made|conducted|carried\s+out|prepared)\b"
    r"|\b(?:prepar\w+|submit\w*|solicit\w*|mak\w+)\s+(?:\w+\s+){0,2}?(?:bids?|tenders?|quotes?|quotations?|proposals?)\b"
    r"|\b(?:quoters?|bidders?|tenderers?|offerors?)\s+(?:may|shall|must|should|will|can|is|are)\b"
    r"|\b(?:regulations?|statutes?|law|act|code)\s+(?:states?|provides?|says?|requires?)\s+that\b"
    r"|\bby\s+(?:an?|the|his|her|their)\s+(?:\w+\s+)?(?:physician|doctor)\b|\bmedical\s+examinations?\b|\bavailable\s+for\s+inspection\s+by\s+customers\b"
    r"|\b(?:not|never)\s+be\s+(?:considered|deemed|treated\s+as|regarded\s+as)\s+(?:to\s+be\s+)?an?\s+(?:\w+\s+){0,2}?(?:inspection|audit|examination)\b"
    r"|\brequest\s+an?\s+(?:\w+\s+)?review\s+of\s+(?:the|a|its|any)\s+(?:decision|award|ruling|finding|determination)\b"
    r"|\b(?:erect|construct|install|lay)\b[^.;]{0,120}?\binspect\b[^.;]{0,60}?\b(?:repair|replace|remove)\b"
    r"|\b(?:employment|personnel|application)\s+(?:materials|files?|records?)\s+of\s+(?:any|an|each|the)\s+(?:\w+\s+){0,2}?(?:employee|applicant|candidate|deputy|officer|worker|teacher)\b",
    re.IGNORECASE,
)
# Its own auditors at work, named with no owner. "The Funder's audit staff may inspect" is a right.
_OWN_AUDITORS: Final = re.compile(
    r"(?:^\W*(?:\d[\d.]*\s+)?|,\s+)(?:the|an?|its)\s+internal\s+audit(?:ors?|or\(s\))?"
    r"(?:\s+(?:staff|department|team|functions?|unit))?\s+(?:shall|may|will|must|should|has|have)\b",
    re.IGNORECASE,
)
# A definition, as in "Rights" means the right to inspect the books
_MEANS: Final = re.compile(
    r"^[^.;\w]{0,4}(?:\([a-z\d]{1,3}\)\s*)?(?:an?\s+)?[\"“][^\"”]{1,60}[\"”]\s+(?:means?|is|are|shall\s+mean|includes?)\b",
    re.IGNORECASE,
)
_IF_REFUSED: Final = re.compile(
    r"^\W*(?:\w{1,3}[.)]\s+)?(?:if|where|in\s+case)\b[^,;.]{0,200}?\b(?:does\s+not|fails?\s+to|refuses?\s+to)\s+"
    r"(?:allow|give|grant|provide|permit)\b",
    re.IGNORECASE,
)
_ONLY_REVIEWS: Final = re.compile(
    r"\breview(?:s|ed|ing)?\b[^.;]{0,120}?\b(?:documentation|documents|sites?|locations?|offices?|facilit(?:y|ies)|properties|property|plants?)$",
    re.IGNORECASE,
)
_LOOKS_HARDER: Final = re.compile(
    r"\b(?:audit|inspect|examin)\w*|\baccess\b|\bentitled\b|\brights?\s+to\b|\bon-?site\b",
    re.IGNORECASE,
)
_TRUE_RECORDS: Final = re.compile(
    r"\b(?:books|records|accounts|ledgers|invoices|receipts)\b", re.IGNORECASE
)
_COVERS: Final = re.compile(
    rf"\b(?:(?P<records>{_RECORDS})|(?P<premises>{_PREMISES})|(?P<place>{PLACES}\b))", re.IGNORECASE
)
# Somebody goes to the place itself
_GOES_THERE: Final = re.compile(
    rf"\b(?:enter(?!\s+into)\w*|entry|visit\w*|on[\s-]?site|access\b{_IN}{{0,80}}?\bto\s+"
    r"(?:the|its|their|any|all|such|\w+['’]s)\s+(?:\w+,?\s+){0,3}?"
    rf"(?:{_PREMISES}|{PLACES}\b)|(?:inspect|examine|audit|view|(?:inspection|examination|audit|condition|state)s?\s+of)\s+"
    rf"(?:(?!(?:in|on|at|from|of|to|under|with|for|by|and)\b)[\w'’-]+,?\s+){{0,4}}?(?:{_PREMISES}|{PLACES}\b))",
    re.IGNORECASE,
)
# "sales made on the", "in relation to the Leased", "the repair of the"
_LIES_THERE: Final = re.compile(
    r"\b(?:in|on|at|from|of|to|under|with)\s+(?:(?:the|its|their|his|her|such|any|said|each|one|or|an?|[\w-]+['’]s?)\s+)*(?:[\w-]+\s+){0,2}?$",
    re.IGNORECASE,
)
_BESIDE: Final = 40
_ANY_MEMBER: Final = re.compile(
    r"\b(?:any|each|every)\s+(?:participant|member|partner)\b", re.IGNORECASE
)
_NUMBER: Final = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "four": 4}
_PER_YEAR: Final = re.compile(
    r"\b(?P<times>once|twice|one|two|three|four)\b(?:\s+\(\w+\))?\s*(?:times?\s+|(?:such\s+)?(?:audits?|inspections?|examinations?)\s+|\([^)]*\)\s*)?"
    r"(?:(?:may|will|shall)\s+[^.;,]{0,40}?)?"
    r"(?:per|each|every|(?:in|during|within|for)\s+(?:any|each|a|every)|a|annually\b|in\s+any\s+given)\s*"
    r"(?:(?:single|rolling|consecutive|given|calendar|contract|fiscal|licen[cs]e|royalty)\s+)*"
    r"(?:year|annum|(?:twelve|12)(?:\s*\(\w+\))?[\s-]+(?:consecutive\s+)?months?)\b",
    re.IGNORECASE,
)


def _elsewhere(text: str, start: int, end: int, grant: tuple[int, int]) -> bool:
    """Tell whether the look is by the public or a buyer, at goods, or at papers sent in."""
    near = min(end, grant[1] + 120)
    if _LOOKS_ELSEWHERE.search(text, start, near) or _NO_RIGHT.search(text[start:near]):
        return True
    if _OWN_AUDITORS.search(text[start : grant[1]]):
        return True
    if _MEANS.match(text[start : start + 100]) or _IF_REFUSED.match(text[start : start + 260]):
        return True
    if _SHOWN.search(text, start, grant[1]) and _TRUE_RECORDS.search(text, start, end) is None:
        return True
    return (
        _ONLY_REVIEWS.search(text[grant[0] : grant[1]]) is not None
        and _LOOKS_HARDER.search(text, start, end) is None
    )


def covers_in(
    text: str, start: int, low: int, high: int
) -> tuple[Literal["records", "premises"], ...]:
    """Tell what may be looked at. "Records of sales made on the Premises" are only records."""
    named = list(_COVERS.finditer(text, low, high))
    going = [m.span() for m in _GOES_THERE.finditer(text, start, high)]
    # A word like "equipment" or "area" is a place only next to a word for going there
    named = [
        m for m in named if not m["place"] or any(a < m.start() <= b + _BESIDE for a, b in going)
    ]
    if not going:
        named = [
            m for m in named if m["records"] or not _LIES_THERE.search(text[start : m.start()])
        ]
    return tuple(dict.fromkeys("records" if m["records"] else "premises" for m in named))


def find_audit(text: str, start: int, end: int, lengths: Sequence[Lasting]) -> AuditFind | None:
    """Return the right to audit or inspect that a sentence gives."""
    end = min(end, start + _LONGEST)
    runs = [run for steps in _GRANTS if (run := find_chain(text, start, end, steps))]
    if opens := _OPENS.search(text, start, end):
        runs.append(opens.span())
    if not runs and (look := find_look(text, start, end)):
        runs.append(look)
    if not runs:
        return None
    grant = min(runs)
    if _NOT_THIS.search(text, start, grant[1]) or _elsewhere(text, start, end, grant):
        return None
    low, high = max(start, grant[0] - 260), min(end, grant[1] + 420)
    covers = covers_in(text, start, low, high)
    notice = notice_near(lengths, text, low, high)
    often = _PER_YEAR.search(text, start, end)
    scope: Literal["both", "one"] = (
        "both"
        if EITHER.search(text, low, grant[1]) or _ANY_MEMBER.search(text, low, high)
        else "one"
    )
    value = AuditValue(
        scope,
        covers,
        notice.value if notice else None,
        _NUMBER[often["times"].lower()] if often else None,
    )
    part = (notice.start, notice.end) if notice else None
    return AuditFind(value, grant[0], grant[1], part)
