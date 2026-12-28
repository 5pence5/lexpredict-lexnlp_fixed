# SPDX-License-Identifier: MIT
"""Keep the location of a duty distinct from similarly numbered clauses."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

from . import signature_events
from .model import ContractGraph, Edge, Node, Span

_ATTACHMENT: Final = r"\b(?:schedule|exhibit|annex|appendix|attachment|addendum)\s+"
_CONTAINER: Final = re.compile(_ATTACHMENT, re.I)
# "Schedule a meeting" and "attach the schedule of charges" do not name clauses.
_BOX: Final = rf"{_ATTACHMENT}(?:\d+(?:\.\d+)*[a-z]?|(?-i:[A-Z])|[ivxl]+)\b"
_WORD: Final = r"(?:\b(?:clause|section|paragraph|article)\s+|§\s*)"
# The last character can be a closing bracket. A word boundary there would make
# "2(a)" backtrack to "2" and put every other item under 2 in the answer.
_NUMBER: Final = r"(?:\d+(?:\.\d+)*[a-z]?|[ivxl]+)(?:\s*\([a-z0-9]+\))*+(?!\w)"
_CLAUSE: Final = re.compile(
    rf"{_WORD}(?P<part>{_NUMBER})(?:\s+(?:of|in)\s+(?:the\s+)?(?P<outer>{_BOX}))?"
    rf"|(?P<box>{_BOX})(?:(?:\s*,\s*(?:{_WORD})?|\s+{_WORD})(?P<inner>{_NUMBER}))?",
    re.I,
)
_PLURAL: Final = re.compile(
    rf"(?:\b(?:clauses|sections|paragraphs|articles)\s+|§§\s*){_NUMBER}", re.I
)
_RANGE: Final = re.compile(
    r"\s*(?:[-\u2013\u2014,]|(?:to|through|and|or)\b)\s*(?:\d|\([a-z0-9]+\)|[ivxl]+\b)", re.I
)


def _label(match: re.Match[str]) -> str:
    box = match["box"] or match["outer"]
    number = match["part"] or match["inner"]
    parts = [" ".join(box.split())] if box else []
    if number:
        parts.append("".join(number.split()))
    return ", ".join(parts)


def _reference(text: str, start: int = 0) -> re.Match[str] | None:
    """Keep a signed attachment separate from the location of the duty."""
    for match in _CLAUSE.finditer(text, start):
        if (
            match["box"]
            and not match["inner"]
            and signature_events.signed_attachment(text, match.start())
        ):
            continue
        return match
    return None


def read_clause(question: str) -> tuple[str | None, str]:
    """Return a clause label and the question with the reference removed."""
    match = _reference(question)
    if not match:
        return None, question
    return _label(match), f"{question[: match.start()]} {question[match.end() :]}"


def condition_reference(text: str) -> str | None:
    """Key for a cited clause, empty if absent, None for competing references.

    An event may name a clause in another document. Compare the words of
    that event without treating its citation as the location of the answer.
    """
    if _PLURAL.search(text):
        return None
    match = _reference(text)
    if not match:
        return ""
    if _RANGE.match(text, match.end()) or _reference(text, match.end()):
        return None
    return _key(_label(match))


def citation(graph: ContractGraph, clause: Node | None) -> str | None:
    """Return a clause's label, including its attachment if numbered inside one."""
    if not clause:
        return None
    label = clause.label
    if _CONTAINER.match(label):
        return label
    seen = {clause.id}
    parent = graph.clause_of(clause.id)
    while parent and parent.id not in seen:
        if _CONTAINER.match(parent.label):
            return f"{parent.label}, {label}"
        seen.add(parent.id)
        parent = graph.clause_of(parent.id)
    return label


def _key(label: str) -> str:
    return "".join(label.split()).casefold()


def _family(graph: ContractGraph, label: str) -> set[str]:
    wanted = _key(label)
    possible = {wanted, wanted.rsplit(",", 1)[-1]}
    pending = [
        n.id
        for n in graph.nodes("clause")
        if _key(n.label) in possible and _key(citation(graph, n) or "") == wanted
    ]
    found = set(pending)
    for item in pending:
        for child in graph.targets(item, "contains"):
            if child.kind == "clause" and child.id not in found:
                found.add(child.id)
                pending.append(child.id)
    return found


type DeadlineFilter = Callable[[Node, Edge], bool]


class Scope:
    """Limits on the evidence for a duty, its deadline or a suggested passage."""

    def __init__(
        self,
        graph: ContractGraph,
        label: str | None,
        passages: tuple[Span, ...],
        *,
        deadline: DeadlineFilter | None = None,
    ) -> None:
        self.graph = graph
        self.deadline = deadline
        self.clauses = _family(graph, label) if label else None
        self.passages = passages

    def includes(self, span: Span, clause: Node | None) -> bool:
        """Whether a passage is in both the named clause and the selected text."""
        if self.clauses is not None and (not clause or clause.id not in self.clauses):
            return False
        return not self.passages or any(p.contains(span) for p in self.passages)

    def allows(self, duty: Node) -> bool:
        """Whether a duty is in scope where its words appear."""
        clause = self.graph.clause_of(duty.id) if self.clauses is not None else None
        return self.includes(duty.spans[0], clause)
