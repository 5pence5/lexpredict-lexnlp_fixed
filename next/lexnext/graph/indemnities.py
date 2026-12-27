# SPDX-License-Identifier: MIT
"""Read an indemnity for all the covenants of one party in a numbered clause."""

from __future__ import annotations

import re
from typing import Final

from .model import ContractGraph, Edge, Node, Span

_FAILURE: Final = re.compile(
    r"any\s+breach(?:\s+or\s+non[-\s]?observance)?\s+of\s+(?:all\s+)?the\s+"
    r"(?:covenants|obligations|undertakings)\s+(?:contained\s+|set\s+out\s+)?"
    r"in\s+(?P<ref>this\s+(?:clause|section|paragraph))",
    re.I,
)
_NAME: Final = r"[\w-]+(?:\s+[\w-]+){0,4}?"
_INTRO: Final = re.compile(rf"(?P<who>{_NAME})\s+covenants?\s+with\s+(?P<other>{_NAME})\s*:", re.I)
_MUST: Final = re.compile(r"\s+(?:shall|must|covenants?\s+to)\s+", re.I)
_GRANT: Final = re.compile(
    rf"(?:(?P<keep>keep)|indemnify)\s+(?P<other>{_NAME})\s+"
    r"(?(keep)(?:fully\s+)?indemnified\s+)(?:for|against|in\s+respect\s+of)\s+",
    re.I,
)
_LOCAL: Final = re.compile(rf"\b{_GRANT.pattern}{_FAILURE.pattern}\b", re.I)
_QUALIFIED: Final = re.compile(
    r"\b(?:not|never|unless|except|excluding|subject\s+to|provided\s+that|other\s+than"
    r"|save\s+for|if(?!\s+any\b)|where|neither|no|may|notwithstanding)\b",
    re.I,
)
_END: Final = re.compile(r"\s*(?:\.|;(?:\s+and)?)?\s*", re.I)


def _normalized(name: str) -> str:
    return " ".join(name.lower().split())


def local(match: re.Match[str]) -> bool:
    """Leave this trigger to the clause link, never blaming the nearby beneficiary."""
    text = match.string
    return any(
        grant.start() < match.end() and match.start() < grant.end()
        for grant in _LOCAL.finditer(text, max(0, match.start() - 190), match.end() + 120)
    )


def _item(graph: ContractGraph, node: Node, *, shared: bool) -> Node | None:
    """Read a complete list item so an omitted exception cannot change the grant."""
    if not (home := graph.clause_of(node.id)) or not home.spans or home.attrs.get("heading"):
        return None
    outer, item = home.spans[0], node.spans[0]
    text = graph.documents[outer.doc]
    if not outer.contains(item) or not _END.fullmatch(text, item.end, outer.end):
        return None
    prefix = home.label + (" To" if shared else "")
    if _normalized(text[outer.start : item.start]) != _normalized(prefix):
        return None
    return graph.clause_of(home.id)


def _promise(graph: ContractGraph, node: Node) -> int | None:
    """Find the action after a named party's own mandatory verb."""
    place = node.spans[0]
    bearer = node.attrs.get("bearer")
    if bearer and bearer[0] == place.start:
        match = _MUST.match(graph.documents[place.doc], bearer[1], place.end)
        if match and match.end() < place.end:
            return match.end()
    return None


def _promisor(graph: ContractGraph, node: Node) -> str | None:
    """Require one named party and no exceptions to the promise."""
    if node.attrs.get("kind") != "obligation" or _QUALIFIED.search(graph.quote(node.spans[0])):
        return None
    if graph.out(node.id, "if") or graph.out(node.id, "unless"):
        return None
    bound = graph.out(node.id, "bound")
    return bound[0].target if len(bound) == 1 and bound[0].rule == "named" else None


def evidence(graph: ContractGraph, edge: Edge, remedy: Node) -> tuple[Span, ...]:
    """Require the same named promisor, an unconditional indemnity and a local citation."""
    if edge.rule != "cited_clause" or not edge.attrs.get("certain") or len(edge.evidence) != 2:
        return ()
    trigger, ref = edge.evidence
    text = graph.documents[trigger.doc]
    failure = _FAILURE.fullmatch(text, trigger.start, trigger.end)
    if not failure or trigger.doc != ref.doc or failure.span("ref") != (ref.start, ref.end):
        return ()
    duty = graph.node(edge.source)
    act, grant = duty.spans[0], remedy.spans[0]
    if act.doc != grant.doc or act.end > grant.start or not grant.contains(trigger):
        return ()
    if trigger.end != grant.end or not (bearer := duty.attrs.get("bearer")):
        return ()
    if not (party := _promisor(graph, duty)) or _promisor(graph, remedy) != party:
        return ()
    shared = remedy.attrs.get("bearer") == bearer
    parent = _item(graph, duty, shared=shared)
    if not parent or not parent.spans or _item(graph, remedy, shared=shared) != parent:
        return ()
    if not parent.spans[0].contains(act) or not parent.spans[0].contains(grant):
        return ()
    if not shared:
        start = _promise(graph, remedy)
        if start and _promise(graph, duty) and _GRANT.fullmatch(text, start, trigger.start):
            return edge.evidence
        return ()

    # "The Borrower covenants with the Lender: 4.1 To ... 4.2 To keep the
    # Lender indemnified ..." Both infinitives rely on this exact introduction.
    lead = _INTRO.match(text, bearer[0], act.start)
    promise = _GRANT.fullmatch(text, grant.start, trigger.start)
    if not lead or not promise or lead.span("who") != tuple(bearer):
        return ()
    if _normalized(lead["other"]) != _normalized(promise["other"]):
        return ()
    title = _normalized(text[parent.spans[0].start : lead.start()]).rstrip(".:")
    name = _normalized(lead["who"])
    label = _normalized(parent.label)
    if title not in {f"{label} covenants", f"{label} covenants by {name}"}:
        return ()
    return (*edge.evidence, Span(grant.doc, *lead.span()))
