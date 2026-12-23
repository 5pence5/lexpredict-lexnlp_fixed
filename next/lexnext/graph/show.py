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


_LONGEST = 240
_SHOWN = 3


def _glimpse(quote: Quote) -> str:
    """Return the start of a passage that is only pointed at."""
    text = _flat(quote.text)
    if len(text) > _LONGEST:
        text = f"{text[:_LONGEST].rsplit(' ', 1)[0]} ..."
    where = f"clause {quote.clause}" if quote.clause else f"{quote.span.start}:{quote.span.end}"
    return f'"{text}" ({where})'


_READ_IT = "Read each consequence in the text before you rely on it. These links are often wrong."


def to_markdown(answer: Answer) -> str:
    """Return the answer as text, each statement followed by its words and clause."""
    lines: list[str] = []
    if not answer.matches and not answer.unnamed:
        lines.append(answer.reason)
        if answer.look_at:
            lines.append("These passages use similar words. Check them:")
            lines += [f"- {_glimpse(q)}" for q in answer.look_at]
        return "\n".join(lines)
    for match in answer.matches:
        lines += _match(match, answer.query.consequences)
    if answer.unnamed:
        lines.append("It is not clear who must do these. Check the text:")
        for match in answer.unnamed:
            lines += _match(match, answer.query.consequences)
    general: dict[tuple[str, bool], tuple[Quote, set[str]]] = {}
    excuses: list[Quote] = []
    for match in (*answer.matches, *answer.unnamed):
        for item in match.consequences:
            if item.scope == "agreement":
                if item.rule == "excuse":
                    excuses.append(item.quote)
                key = (item.duty, item.certain)
                general.setdefault(key, (item.quote, set()))[1].add(match.duty)
    total = len(answer.matches) + len(answer.unnamed)
    for (_, certain), (quote, duties) in general.items():
        what = "After a serious breach of" if certain else "May apply after a breach of"
        what = "Excuse for" if quote in excuses else what
        reach = "any of these" if len(duties) == total else f"{len(duties)} of these {total}"
        lines.append(f"- {what} {reach}: {_cite(quote)}")
    if any(m.consequences for m in (*answer.matches, *answer.unnamed)):
        lines.append(_READ_IT)
    if answer.check:
        lines.append(
            "The contract also states these remedies, which could not be tied to one duty:"
        )
        for match in answer.check:
            lines += _match(match, breach=False)
    return "\n".join(lines)


def _match(match: Match, breach: bool) -> Iterable[str]:
    who = " and ".join(match.who) or "Not clear who"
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
        yield (
            f"  - If not done: no {'sure ' if specific else ''}consequence was found for this duty."
            " That does not mean there is none." + (" Check:" if match.look_at else "")
        )
        for quote in match.look_at[:_SHOWN]:
            yield f"    - {_glimpse(quote)}"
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
