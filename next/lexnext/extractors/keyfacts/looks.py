# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""More ways to say that somebody may look: entering a place, seeing papers, checks by others."""

from __future__ import annotations

import re
from typing import Final

# Any character inside a sentence, with the dot in "example.com"
_IN: Final = r"(?:[^.;]|\.(?=\w))"
PLACES: Final = (
    r"(?:buildings?|land|farms?|barns?|flats?|apartments?|houses?|dwellings?|rooms?|shops?|halls?|mines?|vessels?|boats?|ships?|aircraft|"
    r"greenhouses?|glasshouses?|stables?|yards?|works|worksites?|workplaces?|holdings?|stalls?|kiosks?|units?|crates?|containers?|vehicles?|ports?|terminals?|"
    r"schools?|hospitals?|quarr(?:y|ies)|wells?|grounds?|estate|berths?|areas?|installations?|equipment|machinery)"
)
_PAPERS: Final = (
    r"(?:books?|records?|accounts?|registers?|returns?|ledgers?|documents?|documentation|papers|receipts?|invoices?|vouchers?|"
    r"files|statements?|certificates?|stock\s+lists?)"
)
_POWER: Final = (
    r"\b(?:may|can|shall|will|must|rights?|entitled|permit(?:s|ted)?|allow(?:s|ed)?|enable[sd]?|"
    r"authori[sz]ed?|reserves?|empowered|afford|opportunity)\b"
)
_LOOK: Final = (
    r"(?:(?:to|and|for|of|or|by|in\s+order\s+to)\s+(?:\w+ly\s+|the\s+|an?\s+|any\s+){0,2}|,\s*)(?:inspect(?:s|ing|ions?)?|examin(?:e|es|ing|ations?)|view(?:ing)?|check(?:s|ing)?|ascertain(?:ing)?|"
    r"verify(?:ing)?|verification|audit(?:s|ing)?|monitor(?:ing)?|see\s+(?:how|whether|if|that))"
)
_ENTERS: Final = re.compile(
    # "may enter the shop to examine its condition", "be entitled to visit the greenhouses"
    rf"{_POWER}{_IN}{{0,240}}?\b(?:enter(?!\s+into)|entry|visit|access(?:\s+to)?(?=\s+(?!(?:[\w-]+\s+){{0,4}}?(?:systems?|networks?|information|databases?|services|data|mediation)\b)(?:the|all|any|its|their|such|said|each|\w+['’]s)\b)|open(?=\s+{_IN}{{0,80}}?\b{PLACES}\b))\b"
    rf"{_IN}{{0,220}}?{_LOOK}\b"
    # "have access to all parts of the mine"
    rf"|{_POWER}{_IN}{{0,120}}?\baccess\s+to\s+all\s+parts\s+of\b",
    re.IGNORECASE,
)
_SEES: Final = re.compile(
    # "entitled to inspect the condition of the boat", "the inspection of the state of the flat"
    rf"{_POWER}(?<!shall)(?<!will)(?<!must){_IN}{{0,240}}?\b(?:inspect|examine|view|(?:inspection|examination|viewing)\s+of)\s+(?:the|its|their|any|all|such|said|each)\s+"
    rf"(?:[\w’'-]+\s+){{0,4}}?(?:condition|state(?:\s+of\s+(?:repair|the))?|contents|{PLACES})\b"
    # "may be made the subject of an examination by the officers", "is subject to an audit by"
    r"|\b(?:the\s+)?subject\s+(?:of|to)\s+(?:an?\s+|any\s+|the\s+)?(?:[\w-]+\s+){0,3}?(?:audits?|inspections?|examinations?)\s+(?:\w+\s+){0,4}?by\b"
    r"|\b(?:shall|will|must)\s+(?:\w+\s+)?undergo\s+(?:an?\s+|the\s+|any\s+)?(?:[\w-]+\s+){0,3}?(?:audits?|inspections?)\b",
    re.IGNORECASE,
)
_READS: Final = re.compile(
    # "may require inspection of any books", "may call for any register or return"
    rf"\b(?:may|entitled\s+to|right\s+to)\s+{_IN}{{0,60}}?\b(?:requir|request|demand)\w*\s+(?:an?\s+|the\s+)?(?:inspection|audit|examination|production)\s+of\b{_IN}{{0,80}}?\b{_PAPERS}\b"
    rf"|\bmay\s+(?:\w+\s+){{0,4}}?call\s+for\s+{_IN}{{0,40}}?\b{_PAPERS}\b"
    # "produce these promptly to the Trustees to facilitate audit"
    rf"|\b(?:shall|will|must|agrees?\s+to)\b{_IN}{{0,200}}?\bproduce\b{_IN}{{0,120}}?\b(?:for|to\s+facilitate|on)\s+(?:\w+\s+){{0,2}}?(?:audit|inspection|examination|verification|request|demand)\b"
    # "available to the Museum at all times for checks"
    rf"|\b(?:shall|will|must|to)\b{_IN}{{0,200}}?\bavailable\b{_IN}{{0,100}}?\bfor\s+(?:\w+\s+){{0,2}}?(?:checks?|checking|verification|auditing)\b"
    # "enable the Fund's representatives to examine such records"
    rf"|{_POWER}{_IN}{{0,240}}?\b(?:inspect|examine)\b{_IN}{{0,160}}?\b(?:books|records|accounts|ledgers|registers|vouchers|receipts|invoices)\b"
    # "deliver these records to the City upon request", "open its ledgers to the Author"
    rf"|\b(?:shall|will|must)\b{_IN}{{0,120}}?\b(?:deliver|submit|provide|send|hand\s+over|produce)\b{_IN}{{0,80}}?\b(?:books|records|accounts|ledgers|registers|vouchers|receipts|invoices)\b{_IN}{{0,120}}?\b(?:on|upon|at)\s+(?:\w+\s+)?(?:request|demand)\b"
    rf"|\b(?:shall|will|must)\b{_IN}{{0,120}}?\b(?:deliver|submit|provide|produce)\b{_IN}{{0,80}}?\b(?:on|upon)\s+(?:\w+\s+)?(?:request|demand)\b{_IN}{{0,80}}?\b(?:books|records|accounts|ledgers|registers|vouchers|receipts|invoices)\b"
    rf"|\b(?:shall|will|must)\s+(?:\w+\s+)?open\s+(?:its|the|their|his|her|all)\s+(?:\w+\s+){{0,2}}?(?:books|records|accounts|ledgers)\s+to\b"
    # "records shall be kept, and the auditors have the right to examine them"
    rf"|\b(?:books|records|accounts)\b{_IN}{{0,240}}?\b(?:rights?\s+to|may|entitled\s+to)\s+(?:\w+\s+)?(?:inspect|examine|audit)\s+(?:and\s+\w+\s+)?(?:them|the\s+same)\b",
    re.IGNORECASE,
)
_CHECKS: Final = re.compile(
    # "is entitled to verify the truthfulness of the documents", "may check the performance"
    r"\b(?:may|(?:entitled|authori[sz]ed|empowered|permitted)\s+to|(?:the\s+|a\s+)rights?\s+to)\s+(?:(?!not\b)[\w,]+\s+){0,5}?(?:verify|check)\b"
    rf"{_IN}{{0,60}}?\b(?:compliance|accuracy|correctness|truthfulness|performance|use\s+of|{_PAPERS})\b"
    # "facilitate any lawful audits", "allow for and contribute to audits", "submit to inspections"
    rf"|\b(?:facilitate|allow\s+for(?!\s+visual)|(?:allow|permit)(?=\s+(?:audits?|inspections?)\s+(?:by|of)\b)|contribute\s+to|co-?operate\s+(?:with|in)|submit\s+to|accept|tolerate)\s+(?:(?!compliance|with|as|to\b)[\w,-]+\s+){{0,4}}?(?:audits?|inspections?)\b(?!\s+(?:fees?|costs?|charges?|reports?))"
    # "may, at its expense, instruct auditors to report to it"
    rf"|\b(?:may|entitled\s+to|right\s+to)\b{_IN}{{0,80}}?\b(?:instruct|appoint|engage|send|designate|nominate|commission|employ)\s+(?:[\w’'-]+\s+){{0,4}}?(?:auditors?|inspectors?|monitors?)\s+to\b"
    # "reserves the right to initiate a monitoring of the plans by an independent monitor"
    rf"|\b(?:may|entitled\s+to|right\s+to)\b{_IN}{{0,80}}?\b(?:initiate|arrange|commission|order|require|undertake)\s+(?:an?\s+|the\s+|any\s+)?(?:[\w-]+\s+){{0,3}}?(?:audits?|inspections?|monitoring|verification)\b"
    # "Spot checks by the Brewery may take place unannounced"
    r"|(?<!background )(?<!security )(?<!reference )(?<!credit )"
    rf"\b(?:spot[\s-]checks|checks|inspections|audits)\s+{_IN}{{0,140}}?\b(?:may|can|shall|will)\s+(?:be\s+(?:carried\s+out|made|done|performed|conducted)|take\s+place)\b"
    # "an engineer named by the Lender shall verify on site"
    rf"|\b(?:shall|may|will)\s+(?:\w+\s+)?(?:verify|check)\b{_IN}{{0,40}}?\bon[\s-]site\b",
    re.IGNORECASE,
)
# A web page, the public, a doctor, a bidder, staff files
_NOT_A_LOOK: Final = re.compile(
    r"\b(?:web-?\s?sites?|web\s+pages?|portals?|software|platforms?|hyperlinks?|e-?mails?|internet|passwords?|user\s+accounts?)\b"
    r"|\b(?:members?\s+of\s+the\s+public|general\s+public|visitors|passengers|pupils|patients?|medical|physicians?|doctors?|worship\w*)\b"
    r"|\b(?:no|not\s+(?:have\s+)?(?:an?y?|the))\s+(?:\w+\s+)?(?:rights?|obligation|duty)\s+to\b"
    r"|\b(?:shall|will|may|must|does|do|can)\s+not\s+be\s+(?:able|entitled|permitted|allowed|obliged|required|bound|liable)\b"
    r"|\bcannot\b|\bneither\b|\byear-end\b|\baudit\s+adjustments?\b|\bthis\s+agreement\s+(?:is|shall\s+be)\s+subject\b"
    r"|\bfailure\s+to\b|\bstock\s+exchange\b|\bprospectus\b|\bbid(?:s|ders?|ding)?\b|\btender(?:s|ers?|ing)?\b|\bprospective\b"
    r"|\b(?:his|her|their|own)\s+(?:own\s+)?(?:\w+\s+)?(?:personnel|personal|employment|medical)\s+(?:\w+\s+)?(?:files?|records?)\b"
    r"|\bgrievan\w+\b|\bbargaining\b|\bunion\b|\bcustoms\b|\bcourts?\b|\bcheck[\s-]+(?:in|out|off)\b",
    re.IGNORECASE,
)


def find_look(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return where a sentence gives somebody a look at a place, at papers or at the work done."""
    found = [
        m.span() for p in (_ENTERS, _SEES, _READS, _CHECKS) if (m := p.search(text, start, end))
    ]
    if not found or text[start:end].isupper() or _NOT_A_LOOK.search(text, start, end):
        return None
    return min(found)
