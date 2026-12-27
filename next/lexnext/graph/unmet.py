# SPDX-License-Identifier: MIT
"""Match an adverse event to a promise to prevent it, for review only.

A missing notice does not prove that the sender failed to send it. A
lapse or an outstanding defect need not be the fault of the party that
agreed to maintain cover or make repairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Facts, Norm, Range
from .who import Parties
from .words import content, stem

_IF: Final = r"\b(?:if|when|where)\s+"
_WHICH: Final = r"(?:(?:an?|the|any|all|each)\s+)?"
_ITEM: Final = _WHICH + r"(?P<item>[\w-]+(?:\s+[\w-]+){0,3}?)"
_NOTICE: Final = (
    r"(?:(?:timely|prior|written|formal)\s+){0,2}(?:notice|notification)\s+"
    r"(?:of|about|regarding)\s+" + _ITEM
)
_END: Final = (
    r"(?:\s+(?:within|after|for|before|on)\s+[^,;:.\n]{1,85})?"
    r"(?=\s*[,.;:]|\s*$)"
)
_ABSENT: Final = re.compile(
    rf"(?:{_IF}(?P<no>no\s+)|\bin\s+the\s+absence\s+of\s+(?:any\s+)?){_NOTICE}"
    rf"(?(no)\s+(?:is|was|has\s+been)\s+(?:received|given|sent|served|provided)){_END}",
    re.I,
)
_NOT_RECEIVED: Final = re.compile(
    rf"{_IF}{_NOTICE}\s+(?:is|was|has)\s+not\s+(?:been\s+)?"
    rf"(?:given|received|sent|served|provided){_END}",
    re.I,
)
# Even a qualified or compound receipt condition which we cannot resolve
# cannot establish a breach of a nearby promise to deal with the damage.
_NOT_RECEIVED_BY: Final = re.compile(
    r"\b(?:no\s+(?:[\w-]+\s+){0,3}(?:notice|notification)\b[^.,;:]{0,85}?\b"
    r"(?:is|was|has\s+been)\s+|(?:notice|notification)\b[^.,;:]{0,85}?\b"
    r"(?:is|was|has)\s+not\s+(?:been\s+)?)received\b",
    re.I,
)
_DEFECT: Final = (
    _WHICH + r"(?P<item>(?:[\w-]+\s+){0,2}?(?:defects?|faults?|deficiencies|deficiency))"
)
_UNCURED: Final = re.compile(
    rf"{_IF}{_DEFECT}\s+(?:remains?|is|are)\s+(?:still\s+)?"
    rf"(?:un|not\s+)(?:cured|remedied|rectified|corrected){_END}",
    re.I,
)
_POLICY: Final = _WHICH + r"(?P<item>(?:[\w-]+\s+){0,3}?(?:insurance|coverage|insurance\s+cover))"
_LAPSE: Final = re.compile(rf"{_IF}{_POLICY}\s+(?:lapses?|has\s+lapsed){_END}", re.I)
_PAY: Final = re.compile(r"\b(?:shall|must|will|is\s+required\s+to)\s+pay\b", re.I)
_DAMAGES: Final = re.compile(r"\b(?:liquidated|delay|agreed)\s+damages\b", re.I)
_DUE: Final = re.compile(
    r"\bdamages(?:\s+of\s+[^;:]{1,36}?)?\s+(?:shall|must|will)\s+be\s+payable\s+to\s+"
    r"(?P<to>[\w-]+(?:\s+[\w-]+){0,3}?)(?=\s+for\b|\s*[,.;]|\s*$)",
    re.I,
)
_RATE: Final = (
    r"\bfor\s+(?:each|every)\s+(?:(?:calendar|working|business)\s+)?"
    r"(?:day|hour|week|month)\s+"
)
_STOP: Final = r"(?=\s*[,.;:]|\s*$)"
_LATE: Final = (
    re.compile(
        rf"{_RATE}of\s+delay\s+in\s+"
        r"(?P<verb>delivering|shipping|returning|supplying|submitting|installing|completing"
        rf"|(?:delivery|shipment)(?=\s+of\b))\s+(?:of\s+)?{_ITEM}{_STOP}",
        re.I,
    ),
    re.compile(
        rf"(?:{_IF}|{_RATE}(?:that\s+)?)(?:the\s+)?(?P<verb>delivery|shipment)\s+of\s+{_ITEM}"
        rf"\s+is\s+(?:late|overdue|delayed){_STOP}",
        re.I,
    ),
    re.compile(
        rf"{_IF}{_ITEM}\s+(?:is|are|has\s+been|have\s+been)\s+"
        rf"(?P<not>not\s+)?(?P<verb>delivered|shipped|returned|submitted|installed)\s+"
        rf"(?(not)(?:on\s+time|by\s+(?:the\s+)?(?:deadline|due\s+date))|late){_STOP}",
        re.I,
    ),
    re.compile(
        rf"\bin\s+the\s+event\s+of\s+late\s+(?P<verb>delivery|shipment)\s+of\s+{_ITEM}{_STOP}",
        re.I,
    ),
)
_FOREIGN: Final = re.compile(
    r"\b(?:unless|except|neither|without|never|even\s+if|or|and|under|pursuant|despite|"
    r"provided\s+that|notwithstanding|subject\s+to|its|their)\b|n['\u2019]t\b",
    re.I,
)
_NEGATED: Final = re.compile(r"\b(?:not|no(?!\s+later))\b", re.I)
_REMEDY: Final = re.compile(
    r"\b(?:may|can|is\s+entitled\s+to|has\s+the\s+right\s+to)\s+"
    r"(?:(?:then|immediately|also)\s+)?(?:terminate|cancel|end|reject|refuse|deny|withhold|"
    r"suspend|deduct|recover|withdraw|decline)\b",
    re.I,
)
_MODAL: Final = re.compile(r"\b(?:shall|must|will|undertakes?\s+to|agrees?\s+to)\s+", re.I)
_BOUND: Final = (
    r"(?=\s+(?:to|within|by|after|before|in|on|at|throughout|for|during|promptly)\b|\s*[,.;:]|\s*$)"
)
_PERFORM: Final = re.compile(rf"(?P<act>[a-z]+)\s+{_ITEM}{_BOUND}", re.I)
_RECIPIENT: Final = r"(?P<who>[\w-]+(?:\s+[\w-]+){0,3}?)"
_SEND: Final = re.compile(
    rf"(?:notify|inform)\s+{_RECIPIENT}\s+(?:in\s+writing\s+)?"
    rf"(?:of|about|regarding)\s+{_ITEM}{_BOUND}",
    re.I,
)
_ISSUE: Final = re.compile(
    rf"(?:give|send|serve|provide|issue|deliver)\s+(?:{_RECIPIENT}\s+)??"
    rf"(?:(?:a|the)\s+)?{_NOTICE}{_BOUND}",
    re.I,
)
_TO: Final = re.compile(rf"\s+to\s+{_RECIPIENT}{_BOUND}", re.I)
_CURE: Final = re.compile(rf"(?:cure|remedy|correct|rectify)\s+{_DEFECT}{_BOUND}", re.I)
_KEEP: Final = re.compile(rf"(?:maintain|keep\s+in\s+force)\s+{_POLICY}{_BOUND}", re.I)
_WRITTEN: Final = re.compile(r"\b(?:written|in\s+writing)\b", re.I)


@dataclass(frozen=True, slots=True)
class Event:
    """The promise needed, the thing it concerns, and where the condition is stated."""

    rule: str
    trigger: Range
    item: frozenset[str]
    written: bool = False
    verb: str = ""
    recipient: str = ""

    def actor(self, text: str, place: Range, parties: Parties) -> str | None:
        """Find the subject of a grant or payment outside the condition."""
        if self.recipient:
            return parties.lookup(self.recipient)
        modal = _PAY if self.rule == "delay_charge" else _REMEDY
        if not (grant := modal.search(text, *place)):
            return None
        start = place[0]
        if start + self.trigger[1] <= grant.start():
            start += self.trigger[1]
        holders = {p for _, _, p in parties.named_in(start, grant.start())}
        return holders.pop() if len(holders) == 1 else None

    def source(self, facts: Facts, before: int, parties: Parties, holder: str) -> Norm | None:
        """Match a single promise owed by the payer of a fee or the other party to a right."""
        duties = [
            n
            for n in facts.norms
            if n.end <= before and self.matches(facts.text, n, parties, holder)
        ]
        if len(duties) != 1:
            return None
        duty = duties[0]
        who = parties.subject(duty.bearer).parties if duty.bearer else ()
        if self.rule == "delay_charge":
            return duty if who == (holder,) else None
        return duty if len(who) == 1 and holder not in who else None

    def matches(self, text: str, norm: Norm, parties: Parties, holder: str) -> bool:
        """Require the promised act and the same subject, excluding incidental mentions."""
        if norm.kind != "obligation" or norm.exceptions or norm.conditions:
            return False
        said = text[slice(*norm.range)]
        if _FOREIGN.search(said) or _NEGATED.search(said):
            return False
        act = text[slice(*norm.action)] if norm.action else said
        modal = _MODAL.search(act)
        start = modal.end() if modal else 0
        if self.verb:
            match = _PERFORM.match(act, start)
            if not match or stem(match["act"]) != self.verb:
                return False
        elif self.rule == "missing_notice":
            if self.written and not _WRITTEN.search(said):
                return False
            match = _SEND.match(act, start) or _ISSUE.match(act, start)
            if not match:
                return False
            if match["who"] and parties.lookup(match["who"]) != holder:
                return False
            if (to := _TO.match(act, match.end())) and parties.lookup(to["who"]) != holder:
                return False
        elif self.rule == "uncured_defect":
            match = _CURE.match(act, start)
        else:
            match = _KEEP.match(act, start)
        return bool(match and self.item == content(match["item"]))


def charge(said: str) -> Event | None:
    """Read the act and object in a charge for delay, leaving ordinary daily rates alone."""
    if not (_PAY.search(said) or _DAMAGES.search(said)) or _FOREIGN.search(said):
        return None
    for pattern in _LATE:
        delay = pattern.search(said)
        if not delay or not (what := content(delay["item"])):
            continue
        rest = said[: delay.start()] + " " + said[delay.end() :]
        if _NEGATED.search(rest):
            return None
        # Strip the gerund first so "delivering" has the same root as
        # "deliver" and "delivery". A named payer owes the earlier duty.
        verb = stem(delay["verb"].lower().removesuffix("ing").removesuffix("ed"))
        recipient = ""
        if _PAY.search(rest):
            rule = "delay_charge"
        elif _DAMAGES.search(rest) and (owed := _DUE.search(rest)):
            rule, recipient = "delay_award", owed["to"]
        elif _DAMAGES.search(rest) and _REMEDY.search(rest):
            rule = "delay_award"
        else:
            return None
        return Event(rule, delay.span(), frozenset(what), verb=verb, recipient=recipient)
    return None


def nonreceipt(said: str) -> bool:
    """Identify a passive failure to receive a notice, even if the sender is unknown."""
    return bool(_NOT_RECEIVED_BY.search(said))


def read(said: str) -> Event | None:
    """Read one self-contained condition, not an exception or a choice of triggers."""
    if not _REMEDY.search(said) or _FOREIGN.search(said):
        return None
    for rule, pattern in (
        ("missing_notice", _ABSENT),
        ("missing_notice", _NOT_RECEIVED),
        ("uncured_defect", _UNCURED),
        ("lapsed_cover", _LAPSE),
    ):
        match = pattern.search(said)
        if match and (item := content(match["item"])):
            rest = said[: match.start()] + " " + said[match.end() :]
            if _NEGATED.search(rest) or not _REMEDY.search(rest):
                return None
            return Event(rule, match.span(), frozenset(item), bool(_WRITTEN.search(match[0])))
    return None
