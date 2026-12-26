# SPDX-License-Identifier: MIT
"""Follow a payment default defined just before a creditor's list of remedies."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Facts, Norm, Range
from .who import Parties

_LABEL: Final = r"\s*(?:\d+(?:\.\d+)*[.)]?\s+)?"
_NAME: Final = r"[\w-]+(?:\s+[\w-]+){0,4}?"
_INSTRUMENT: Final = r"(?:promissory\s+note|note|loan\s+agreement)"
_DEFAULT: Final = re.compile(r"(?:events?\s+of\s+)?defaults?", re.I)
_FAILS: Final = re.compile(
    rf"{_LABEL}{_DEFAULT.pattern}(?:\s*[:.])?\s+"
    rf"(?P<definition>(?P<debtor>{_NAME})\s+(?:is|will\s+be|shall\s+be)\s+in\s+default"
    rf"\s+under\s+this\s+(?P<instrument>{_INSTRUMENT})\s+if\s+(?P=debtor)\s+"
    r"(?:does\s+not|fails?\s+to)\s+make\s+(?:a|any)\s+payment\s+when\s+due"
    r"\s+under\s+this\s+(?P=instrument))(?=\s*(?:[.;]|,\s*or\s+if\b|$))",
    re.I,
)
_RIGHTS: Final = re.compile(
    rf"{_LABEL}(?P<heading>(?P<creditor>{_NAME})['\u2019]s\s+(?:rights|remedies)\s+"
    r"(?P<event>(?:if\s+there\s+is|on|upon|after)\s+(?:an?\s+)?(?:event\s+of\s+)?default))"
    r"(?:\s*[:.])?\s+(?:without\s+(?:prior\s+)?(?:notice|demand)\b[^.;:,]{0,110},\s+)?"
    r"(?P<grant>(?P<who>(?P=creditor))\s+(?:may|can|is\s+entitled\s+to))\s*:",
    re.I,
)
_PROMISE: Final = re.compile(
    r"\s+(?:(?:hereby|unconditionally|irrevocably)\s+){0,2}promises?\s+to\s+", re.I
)
_PAY: Final = re.compile(
    rf"pay\s+(?:to\s+(?:the\s+order\s+of\s+)?)?(?P<creditor>{_NAME})"
    r"\s+the\s+(?:principal|amount|sum|balance)\b",
    re.I,
)
_THIS: Final = re.compile(rf"\b(?:under|by|on)\s+this\s+({_INSTRUMENT})\s*\.?$", re.I)
_MARK: Final = re.compile(r"\s*(?:(?:and|or)\s+)?(?:\([a-z0-9]{1,4}\)|[a-z0-9]{1,4}[.)])\s*", re.I)
_QUALIFIED: Final = re.compile(
    r"\b(?:except|unless|subject\s+to|not|provided\s+that|if|other\s+than)\b", re.I
)
_OTHER_GRANT: Final = re.compile(r"\b(?:may|must|shall|can|cannot|will)\b", re.I)


@dataclass(frozen=True, slots=True)
class Default:
    """The quoted event, parties and scope of a shared grant."""

    debtor: str
    creditor: str
    instrument: str
    definition: Range
    alternatives: Range
    event: Range
    grant: Range
    bearer: Range
    items: Range

    def promised(self, text: str, norm: Norm, parties: Parties) -> bool:
        """Require a promise to pay this lender under the very same instrument."""
        if (
            norm.kind != "obligation"
            or norm.end > self.definition[0]
            or norm.exceptions
            or norm.conditions
            or not norm.bearer
            or not norm.action
            or _QUALIFIED.search(text, *norm.range)
        ):
            return False
        payee = _PAY.match(text, *norm.action)
        note = _THIS.search(text, *norm.action)
        return bool(
            payee
            and parties.lookup(text[norm.bearer[0] : norm.bearer[1]]) == self.debtor
            and parties.lookup(payee["creditor"]) == self.creditor
            and note
            and note[1].lower() == self.instrument
            and _PROMISE.fullmatch(text, norm.bearer[1], norm.action[0])
        )

    def allows(self, text: str, norm: Norm) -> bool:
        """Keep separate conditions on an item distinct from other ways to default."""
        if (
            norm.kind not in {"right", "permission"}
            or norm.bearer != self.bearer
            or norm.exceptions
            or self.event not in norm.conditions
            or any(
                c != self.event
                and not (self.alternatives[0] <= c[0] < c[1] <= self.alternatives[1])
                for c in norm.conditions
            )
            or not norm.action
            or not (self.items[0] <= norm.action[0] < norm.action[1] <= self.items[1])
            or _QUALIFIED.search(text, *norm.action)
        ):
            return False
        start = max(self.items[0], text.rfind(";", self.items[0], norm.action[0]) + 1)
        return bool(_MARK.fullmatch(text, start, norm.action[0]))


def read(facts: Facts, parties: Parties) -> Default | None:
    """Require one default section and a grant in the next top-level section."""
    sections = [c for c in facts.clauses if not c.parent and _DEFAULT.fullmatch(c.heading)]
    if len(sections) != 1:
        return None
    clause = sections[0]
    if not (failure := _FAILS.match(facts.text, *clause.range)):
        return None
    later = (c for c in facts.clauses if not c.parent and c.start >= clause.end)
    rights = min(later, key=lambda c: c.start, default=None)
    if not rights or not (grant := _RIGHTS.match(facts.text, *rights.range)):
        return None
    if grant["heading"].lower().split() != rights.heading.lower().split():
        return None
    if _QUALIFIED.search(facts.text, grant.end("heading"), grant.start("grant")):
        return None
    debtor = parties.lookup(failure["debtor"])
    creditor = parties.lookup(grant["creditor"])
    if not debtor or not creditor or debtor == creditor:
        return None
    other = _OTHER_GRANT.search(facts.text, grant.end(), rights.end)
    return Default(
        debtor,
        creditor,
        failure["instrument"].lower(),
        failure.span("definition"),
        clause.range,
        grant.span("event"),
        grant.span("grant"),
        grant.span("who"),
        (grant.end(), other.start() if other else rights.end),
    )
