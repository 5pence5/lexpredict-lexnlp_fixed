# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading who may audit the other side's records or inspect its premises."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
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
    r"(?:(?:books?|records?|accounts?|ledgers?|documentation|documents|receipts|invoices|"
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
_COVERS: Final = re.compile(
    rf"\b(?:(?P<records>{_RECORDS})|(?P<premises>{_PREMISES}))", re.IGNORECASE
)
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


def find_audit(text: str, start: int, end: int, lengths: Sequence[Lasting]) -> AuditFind | None:
    """Return the right to audit or inspect that a sentence gives."""
    end = min(end, start + _LONGEST)
    runs = [run for steps in _GRANTS if (run := find_chain(text, start, end, steps))]
    if opens := _OPENS.search(text, start, end):
        runs.append(opens.span())
    if not runs:
        return None
    grant = min(runs)
    if _NOT_THIS.search(text, start, grant[1]):
        return None
    low, high = max(start, grant[0] - 260), min(end, grant[1] + 420)
    covers: tuple[Literal["records", "premises"], ...] = tuple(
        dict.fromkeys(
            "records" if m["records"] else "premises" for m in _COVERS.finditer(text, low, high)
        )
    )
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
