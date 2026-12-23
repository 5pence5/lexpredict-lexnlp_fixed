# SPDX-License-Identifier: MIT
"""Write an answer or a graph out for people."""

from __future__ import annotations

from collections.abc import Iterable

from .model import ContractGraph
from .query import Answer, Match, Quote

_VERB = {
    "obligation": "must",
    "prohibition": "must not",
    "permission": "may",
    "right": "has the right",
    "exemption": "is not bound or liable",
}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _cite(quote: Quote) -> str:
    where = f"clause {quote.clause}" if quote.clause else f"{quote.span.start}:{quote.span.end}"
    return f'"{_flat(quote.text)}" ({where})'


def to_markdown(answer: Answer) -> str:
    """Return the answer as text, each statement followed by its words and clause."""
    if not answer.matches and not answer.unnamed:
        return answer.reason
    lines: list[str] = []
    for match in answer.matches:
        lines += _match(match, answer.query.consequences)
    if answer.unnamed:
        lines.append("The contract does not say who must do these:")
        for match in answer.unnamed:
            lines += _match(match, answer.query.consequences)
    general: dict[str, tuple[Quote, set[str]]] = {}
    excuses: list[Quote] = []
    for match in (*answer.matches, *answer.unnamed):
        for item in match.consequences:
            if item.scope == "agreement":
                if item.rule == "excuse":
                    excuses.append(item.quote)
                general.setdefault(item.duty, (item.quote, set()))[1].add(match.duty)
    total = len(answer.matches) + len(answer.unnamed)
    for quote, duties in general.values():
        what = "Excuse for" if quote in excuses else "After a serious breach of"
        reach = "any of these" if len(duties) == total else f"{len(duties)} of these {total}"
        lines.append(f"- {what} {reach}: {_cite(quote)}")
    if answer.check:
        lines.append(
            "The contract also states these remedies, which could not be tied to one duty:"
        )
        for match in answer.check:
            lines += _match(match, breach=False)
    return "\n".join(lines)


def _match(match: Match, breach: bool) -> Iterable[str]:
    who = " and ".join(match.who) or "Not stated"
    verb = _VERB[match.kind]
    if match.kind == "exemption" and match.amounts:
        verb = "has limited liability"  # it is bound, up to a sum
    yield f"- **{who}** {verb}: {_cite(match.quote)}"
    for title, quotes in (
        ("Time", match.deadlines),
        ("Amount", match.amounts),
        ("Only if", match.conditions),
        ("Unless", match.exceptions),
        ("Gives way to", match.gives_way_to),
    ):
        for quote in quotes:
            yield f"  - {title}: {_cite(quote)}"
    specific = [c for c in match.consequences if c.scope != "agreement"]
    if breach and not any(c.certain for c in specific):
        yield "  - If not done: no consequence is stated for this duty itself."
    for item in specific:
        lead = "If not done" if item.certain else "May apply if not done, check the text"
        yield f"  - {lead}: {_cite(item.quote)}"
        for quote in item.amounts:
            yield f"    - Amount: {_cite(quote)}"
        for quote in item.limits:
            yield f"    - Capped by: {_cite(quote)}"
    for note in match.notes:
        yield f"  - Note: {note}"


def to_mermaid(graph: ContractGraph, kinds: Iterable[str] = ("bound", "due", "on_breach")) -> str:
    """Return a Mermaid flowchart of the chosen links."""
    edges = [e for kind in kinds for e in graph.edges(kind)]
    names: dict[str, str] = {}
    lines = ["flowchart LR"]
    for edge in edges:
        for node_id in (edge.source, edge.target):
            if node_id not in names:
                names[node_id] = f"n{len(names)}"
                label = _flat(graph.node(node_id).label)[:60].replace('"', "'")
                lines.append(f'  {names[node_id]}["{label}"]')
    lines += [f"  {names[e.source]} -->|{e.kind}| {names[e.target]}" for e in edges]
    return "\n".join(lines)
