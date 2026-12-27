# SPDX-License-Identifier: MIT
"""Separate clauses to read with a match, without transferring duties or deadlines."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Final, NamedTuple

from .locations import Scope
from .model import ContractGraph, Node, Span

_AND: Final = re.compile(r"(?:\s*[,;])?\s+and\s+", re.I)
_CONFIRM: Final = re.compile(
    r"(?:(?!(?:only|unless|if|when|after|before|within|by)\b)[\w&.'\u2019-]+\s+){0,6}?"
    r"(?:must|shall|will)\s+"
    r"(?:(?:also|then)\s+)?(?:(?:confirm|certify)(?:\s+in\s+writing)?"
    r"|(?:give|provide|send)\s+written\s+(?:confirmation|certification))\s+"
    r"that\s+(?:it|this|the\s+foregoing)\s+has\s+been\s+"
    r"(?:done|completed|carried\s+out|performed)[.;]?\s*",
    re.I,
)
_NOTE: Final = "Check the separate confirmation. The time for the first action may not apply to it."


class Context(NamedTuple):
    """A second duty, the passage to read and why it matters."""

    duty: str
    passage: Span
    note: str


def _joined(graph: ContractGraph, first: Node, second: Node) -> Span | None:
    """Read both separate quotes and overlapping quotes with a shared introduction."""
    a, b = first.spans[0], second.spans[0]
    if a.doc != b.doc or a.end >= b.end:
        return None
    if b.start != a.start and not a.end <= b.start <= a.end + 16:
        return None
    if graph.clause_of(first.id) != graph.clause_of(second.id):
        return None
    text = graph.documents[a.doc]
    if not (link := _AND.match(text, a.end, b.end)) or link.end() >= b.end:
        return None
    if b.start not in {a.start, link.end()} or link[0].count("\n") > 1:
        return None
    if not _CONFIRM.fullmatch(text, link.end(), b.end):
        return None
    if any(s.start >= a.end for c in graph.targets(second.id, "if") for s in c.spans):
        return None
    return Span(b.doc, link.end(), b.end)


def _confirmations(graph: ContractGraph) -> dict[str, Context]:
    ordered = sorted(graph.nodes("duty"), key=lambda n: (n.spans[0], n.id))
    found: dict[str, Context] = {}
    for first, second in pairwise(ordered):
        if first.attrs["kind"] != "obligation" or second.attrs["kind"] != "obligation":
            continue
        if not graph.out(first.id, "due") or graph.out(second.id, "due"):
            continue
        if passage := _joined(graph, first, second):
            found[first.id] = Context(second.id, passage, _NOTE)
    return found


def confirmation(
    graph: ContractGraph, duty: Node, scope: Scope, party: str | None
) -> Context | None:
    """Keep the confirmation in scope without asserting who must do the earlier work."""
    if not (related := graph._cached(_confirmations).get(duty.id)):
        return None
    if not scope.allows(graph.node(related.duty)):
        return None
    actors = {e.target for e in graph.out(related.duty, "bound")}
    if party and party not in actors:
        return None
    return related
