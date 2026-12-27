# SPDX-License-Identifier: MIT
"""Read a billing rule with the immediately following qualification in its clause."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Set
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from .model import ContractGraph, Node
from .payment_questions import BILLS, seeks_payment
from .words import content, stem

if TYPE_CHECKING:
    from .query import Match, Query


_DISPUTE: Final = frozenset(content("dispute challenge contest"))
_BILL_QUERY: Final = BILLS | _DISPUTE | frozenset(content("wrong incorrect invalid erroneous"))
_VERB: Final = r"^\W*(?:(?:may|shall|must|can|will|still|also|promptly)\s+){0,3}"
_BILL: Final = r"(?:invoices?|bills?)(?!\w|[ -]+of\s+lading\b)"
_CHALLENGE: Final = re.compile(
    rf"{_VERB}(?:(?:not|never|cannot)\s+|(?:has|have)\s+(?:a|the)\s+right\s+to\s+)?"
    r"(?:dispute|challenge|contest)\s+"
    rf"(?:(?:an?|the|any|each|all|such|that|incorrect|invalid|erroneous)\s+){{0,3}}{_BILL}"
    r"(?=\s*(?:$|[;,.:]|(?:in|by|on|within|if|when|for|under|unless|before|after)\b))",
    re.I,
)
_PASSIVE: Final = re.compile(
    rf"\b{_BILL}\s+(?:may|must|shall|can)\s+(?:not\s+)?be\s+(?:disputed|challenged|contested)\b",
    re.I,
)
_PARTICIPLE: Final = re.compile(r"^\W*(?:be\s+)?(?:disputed|challenged|contested)\b", re.I)
_BALANCE: Final = re.compile(
    rf"{_VERB}(?:pay|settle)\s+(?:(?:all|the|an?|each|any)\s+)?"
    r"(?:undisputed|uncontested|unchallenged)\s+(?:parts?|portions?|amounts?|sums?|balances?)"
    rf"(?:\s+of\s+(?:(?:(?:the|that|each|such)\s+)?{_BILL}|it))?"
    r"(?=\s*(?:$|[;,.]|(?:within|on|by|in|under|as|before|after)\b))",
    re.I,
)
_GENERAL: Final = re.compile(
    rf"{_VERB}(?:pay|settle)\s+(?:all|any|each|every)\s+(?:valid\s+)?{_BILL}"
    r"(?=\s*(?:$|[;,.]|(?:within|on|by|in|under|before|after)\b))",
    re.I,
)
_GAP: Final = re.compile(
    r"[\s.,;]*+(?:in\s+(?:(?:which|that)\s+case|such\s+a\s+case)|but|and)?[\s,]*", re.I
)

BALANCE_NOTE: Final = "The same clause requires payment of the undisputed amount."


def disputes_bill(topic: Set[str], verb: str | None = None) -> bool:
    """Require both the challenge and its object, excluding e.g. settling a dispute."""
    return (
        not topic.isdisjoint(BILLS)
        and not topic.isdisjoint(_DISPUTE)
        and topic <= _BILL_QUERY
        and (verb is None or stem(verb) in _DISPUTE)
    )


def challenges(graph: ContractGraph, duty: Node, action: str) -> bool:
    """Distinguish challenging an invoice from paying a disputed one."""
    if _CHALLENGE.match(action) or _PASSIVE.search(action):
        return True
    # “Invoices may be disputed” can have only “disputed” as its act.
    return bool(_PARTICIPLE.match(action) and _PASSIVE.search(graph.quote(duty.spans[0])))


def _actor(graph: ContractGraph, duty: Node) -> str | None:
    actors = {edge.target for edge in graph.out(duty.id, "bound")}
    return next(iter(actors)) if len(actors) == 1 else None


def _next_to(graph: ContractGraph, duty: Node, *, before: bool = False) -> Node | None:
    """Take just the neighbouring duty, with the same sole actor and no intervening text."""
    clause = graph.clause_of(duty.id)
    if not clause or not (actor := _actor(graph, duty)):
        return None
    span = duty.spans[0]
    candidates = [
        n
        for n in graph.targets(clause.id, "contains")
        if n.kind == "duty"
        and n.spans[0].doc == span.doc
        and (n.spans[0].end <= span.start if before else n.spans[0].start >= span.end)
    ]
    if not candidates:
        return None
    near = min(candidates, key=lambda n: -n.spans[0].end if before else n.spans[0].start)
    left, right = (near.spans[0], span) if before else (span, near.spans[0])
    if (
        _GAP.fullmatch(graph.documents[span.doc], left.end, right.start)
        and _actor(graph, near) == actor
        and graph.clause_of(near.id) == clause
    ):
        return near
    return None


def _act(graph: ContractGraph, duty: Node) -> str:
    """Require a distinct action span for the words that connect the two duties."""
    action = duty.attrs.get("action")
    return graph.documents[duty.spans[0].doc][slice(*action)] if action else ""


def _challenge(graph: ContractGraph, duty: Node) -> bool:
    return duty.attrs["kind"] in {"permission", "right"} and challenges(
        graph, duty, _act(graph, duty)
    )


def _balance(graph: ContractGraph, duty: Node) -> bool:
    return (
        duty.attrs["kind"] == "obligation"
        and bool(_BALANCE.match(_act(graph, duty)))
        and not graph.out(duty.id, "if")
        and not graph.out(duty.id, "unless")
    )


def balance_due(graph: ContractGraph, duty: Node) -> Node | None:
    """Find the payment obligation that qualifies an invoice dispute right."""
    if _challenge(graph, duty) and (other := _next_to(graph, duty)) and _balance(graph, other):
        return other
    return None


def common_deadline(
    graph: ContractGraph, query: Query, matches: tuple[Match, ...]
) -> tuple[Match, ...]:
    """Prefer the ordinary invoice rule when the dispute rule repeats the same deadline."""
    if (
        len(matches) < 2
        or not seeks_payment(query.topic)
        or query.payee
        or query.condition
        or query.receipt
        or query.action_verb
        or query.passages
        or query.clause
    ):
        return matches
    general = defaultdict(list)
    balances = {}
    for m in matches:
        duty = graph.node(m.duty)
        if (
            len(m.deadlines) != 1
            or m.kind != "obligation"
            or m.conditions
            or m.exceptions
            or m.amounts
            or m.gives_way_to
            or m.notes
            or not (actor := _actor(graph, duty))
        ):
            continue
        recipients = frozenset(e.target for e in graph.out(m.duty, "owed_to"))
        key = (m.quote.span.doc, actor, recipients, m.deadlines[0].text.casefold())
        if _GENERAL.match(_act(graph, duty)):
            general[key].append(m)
        elif (
            _balance(graph, duty)
            and (earlier := _next_to(graph, duty, before=True))
            and _challenge(graph, earlier)
        ):
            balances[m.duty] = key
    keep = {}
    skip = set()
    for m in matches:
        if m.duty not in balances or len(usual := general[balances[m.duty]]) != 1:
            continue
        (original,) = usual
        # Keep any distinct remedies that apply to the disputed invoice.
        shared = {c.duty for c in original.consequences if c.duty}
        linked = {e.target for e in graph.out(original.duty, "on_breach")}
        if any(c.duty not in shared for c in m.consequences) or any(
            e.target not in linked for e in graph.out(m.duty, "on_breach")
        ):
            continue
        where = f" in clause {m.quote.clause}" if m.quote.clause else ""
        note = f"The dispute provision{where} repeats this deadline for the undisputed amount."
        keep[original.duty] = replace(original, notes=(*original.notes, note))
        skip.add(m.duty)
    return tuple(keep.get(m.duty, m) for m in matches if m.duty not in skip)
