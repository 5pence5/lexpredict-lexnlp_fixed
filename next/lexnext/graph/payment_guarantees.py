# SPDX-License-Identifier: MIT
"""Look for another party's duty to meet a missed payment."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

from . import payment_events
from .model import ContractGraph, Node

# These questions ask who pays the original debt. Ordinary “Who must pay
# if ...?” can also concern interest, costs or damages.
REQUEST: Final = re.compile(
    r"\b(?:who|which\s+(?:party|company|firm|person|entity))\s+"
    r"(?:(?:must|will|would|has\s+to|is\s+required\s+to)\s+)?"
    r"(?:picks?\s+up\s+the\s+(?:bill|tab)|pays?\s+instead|steps?\s+in\s+and\s+pays?"
    r"|covers?\s+the\s+(?:(?:unpaid|outstanding|remaining)\s+)?"
    r"(?:bill|debt|amount|balance|shortfall))\b",
    re.I,
)
_TIMING: Final = re.compile(
    r"\s*,?\s+and\s+(?:how\s+(?:soon|quickly|fast)|by\s+when|when)\s*\??\s*$", re.I
)

_MONEY: Final = r"(?:sums?|amounts?|debts?|balances?|invoices?|bills?)"
_SHORT: Final = r"(?:unpaid|outstanding|remaining|overdue)"
_SETTLE: Final = re.compile(
    r"^\W*(?:(?:must|shall|will|promptly|immediately)\s+){0,3}(?:pay|settle|remit)\s+"
    rf"(?:(?:that|those|such|the\s+same)\s+{_MONEY}"
    rf"|(?:(?:the|an?|any|all|each)\s+)?(?:{_SHORT}\s+{_MONEY}|{_MONEY}\s+{_SHORT})"
    r"|the\s+(?:shortfall|arrears))"
    r"(?=\s*(?:$|[.,;]|(?:on|upon|within|before|after|by|following|in\s+full)\b))",
    re.I,
)


def without_timing(text: str) -> str:
    """Keep dates and limits, removing just a request to show the time to pay."""
    return _TIMING.sub("", text)


_DIRECTION: Final = re.compile(
    r"\b(?:(?P<for>on\s+behalf\s+of)|to|into|for\s+the\s+benefit\s+of)\s+", re.I
)


def _tail(graph: ContractGraph, duty: Node) -> str:
    """Keep a recipient following a deadline, outside the extracted action span."""
    if not (act := duty.attrs.get("action")):
        return ""
    span = duty.spans[0]
    end = min(
        (
            clause.spans[0].start
            for kind in ("if", "unless")
            for clause in graph.targets(duty.id, kind)
            if span.contains(clause.spans[0]) and clause.spans[0].start >= act[1]
        ),
        default=span.end,
    )
    return graph.documents[span.doc][act[1] : end]


def covers(
    graph: ContractGraph,
    duty: Node,
    action: str,
    debtor: str | None,
    creditor: str | None,
    names: Mapping[str, str | None],
    known: str,
) -> bool:
    """Require a separate named payer and evidence of the very debt in the condition."""
    bound = {e.target for e in graph.out(duty.id, "bound")}
    if (
        duty.attrs["kind"] != "obligation"
        or not debtor
        or debtor == creditor
        or len(bound) != 1
        or debtor in bound
        or creditor in bound
    ):
        return False
    if target := payment_events.recipient(action, known):
        explicit = names.get(target["name"].lower())
        if (
            not explicit
            or explicit == debtor
            or explicit in bound
            or (creditor and explicit != creditor)
        ):
            return False
        creditor = explicit
        before = re.sub(r"\bto\s+$", "", action[: target.start()], flags=re.I)
        action = before + action[target.end() :]
    linked = {e.target for e in graph.out(duty.id, "owed_to")}
    if (linked and linked != {creditor}) or not _SETTLE.match(action):
        return False
    # “Pay that sum within a week to X” can put X outside the action.
    # A named destination must agree with the original creditor.
    wording = action + " " + _tail(graph, duty)
    for marker in _DIRECTION.finditer(wording):
        expected = debtor if marker["for"] else creditor
        target = payment_events.named_at(wording, marker.end(), known)
        if not expected or not target or names.get(target["name"].lower()) != expected:
            return False
    return True
