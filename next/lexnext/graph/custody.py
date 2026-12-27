# SPDX-License-Identifier: MIT
"""Read a request for both custody and release of the same item."""

from __future__ import annotations

import re
from typing import Final, Literal, NamedTuple

from .locations import Scope
from .model import ContractGraph, Node
from .related import Context
from .words import stem

KEEP_RELEASE: Final = "hold and release"
CUE: Final = re.compile(r"\b(?:where|who)\b[^?!.;]{0,140}\band\b", re.I)
_OBJECT: Final = r"(?:(?:the|our|my|its|these|those)\s+)?(?P<what>[\w-]+(?:\s+[\w-]+){0,4}?)"
_STORE: Final = (
    re.compile(rf"who\s+(?:keeps|holds|stores|has\s+custody\s+of)\s+{_OBJECT}", re.I),
    re.compile(rf"where\s+(?:is|are)\s+{_OBJECT}\s+(?:kept|held|stored)", re.I),
    re.compile(rf"where\s+(?:do|does)\s+{_OBJECT}\s+live", re.I),
    re.compile(rf"where\s+do\s+they\s+(?:keep|hold|store)\s+{_OBJECT}", re.I),
)
_AND: Final = re.compile(r"(?:\s*,)?\s+and\s+", re.I)
_WHEN: Final = r"(?:when|how|how\s+soon|under\s+what\s+conditions)"
_GET: Final = re.compile(
    rf"{_WHEN}\s+(?:can|do|does|may|will|could|would)\s+"
    r"(?P<who>[\w-]+(?:\s+[\w-]+){0,4}?)\s+"
    r"(?:get(?:\s+(?:our|my|their)\s+hands\s+on)?|receive|obtain|retrieve|recover)"
    r"\s+(?:it|them)(?:\s+back)?",
    re.I,
)
_RELEASE: Final = re.compile(
    rf"{_WHEN}\s+(?:can|may|will|could|must|should)\s+(?:it|they)\s+"
    r"be\s+(?:released|returned|handed\s+over|given\s+back)",
    re.I,
)


class Request(NamedTuple):
    """A release recipient, if named, and the object of both questions."""

    recipient: str | None
    item: frozenset[str]


def _terms(text: str) -> frozenset[str]:
    return frozenset(stem(word) for word in text.lower().split())


def request(question: str) -> Request | None:
    """Require one explicit object followed by a request for its release."""
    parts = _AND.split(question.rstrip(" ?.!"), maxsplit=1)
    if len(parts) != 2:
        return None
    who = None
    if get := _GET.fullmatch(parts[1]):
        who = get["who"]
    elif not _RELEASE.fullmatch(parts[1]):
        return None
    for form in _STORE:
        if match := form.fullmatch(parts[0]):
            return Request(who, _terms(match["what"]))
    return None


_PREFIX: Final = r"^\W*(?:(?:must|shall|will|may|not|never|also|securely|promptly)\s+){0,4}"
_HOLD: Final = re.compile(
    rf"{_PREFIX}(?:keep|hold|store|retain)\s+{_OBJECT}"
    r"(?=\s*(?:[.;,]|$|\b(?:in|at|with|for|until|on|under|securely|pending|during)\b))",
    re.I,
)
_GIVE: Final = re.compile(
    rf"{_PREFIX}(?:release|return|hand\s+over|give\s+back)\s+{_OBJECT}"
    r"(?=\s*(?:[.;,]|$|\b(?:to|if|when|on|upon|after|before|within|by|except|unless|under)\b))",
    re.I,
)
# In a passive clause the object can be outside the action span.
_PASSIVE: Final = re.compile(
    rf"(?:^|,\s*){_OBJECT}\s+(?:must|shall|will|may)\s+(?:not\s+)?be\s+"
    r"(?P<verb>kept|held|stored|retained|released|returned|handed\s+over)\b"
    r"(?!\s+(?:secret|confidential|private)\b)",
    re.I,
)
_PASSIVE_ACTION: Final = re.compile(
    rf"{_PREFIX}(?:be\s+)?(?:kept|held|stored|retained|released|returned|handed\s+over)\b",
    re.I,
)
_OTHER: Final = re.compile(
    r"\s+(?:in\s+(?:(?:the\s+)?(?:strictest|strict|absolute)\s+)?"
    r"(?:confidence|secrecy)|under\s+(?:review|consideration)|"
    r"to\s+(?:normal\s+)?(?:service|working\s+order))\b",
    re.I,
)


def role(
    graph: ContractGraph, duty: Node, wanted: frozenset[str]
) -> Literal["keep", "release"] | None:
    """Keep the object of the act separate from an inventory or a receipt for it."""
    span = duty.spans[0]
    text = graph.documents[span.doc]
    if act := duty.attrs.get("action"):
        action = text[slice(*act)]
    else:
        bearer = duty.attrs.get("bearer")
        action = text[bearer[1] if bearer else span.start : span.end]
    if hit := _HOLD.match(action):
        keep = True
    elif hit := _GIVE.match(action):
        keep = False
    elif _PASSIVE_ACTION.match(action) and (hit := _PASSIVE.search(graph.quote(span))):
        keep = hit["verb"].lower() in {"kept", "held", "stored", "retained"}
    else:
        return None
    if _terms(hit["what"]) != wanted or _OTHER.match(hit.string, hit.end()):
        return None
    return "keep" if keep else "release"


def actors(graph: ContractGraph, duty: Node) -> frozenset[str]:
    """Identify the parties performing either act."""
    return frozenset(e.target for e in graph.out(duty.id, "bound"))


_BAN: Final = re.compile(rf"{_PREFIX}(?:release|return|hand\s+over)\s+(?:it|them)\b", re.I)
_CONTINUATION: Final = re.compile(
    r"\s*[,;]?\s*(?:and|but)\s+(?:must|may|can|shall|will)\s+not\s+",
    re.I,
)


def _names_release(graph: ContractGraph, ban: Node, clause: Node) -> bool:
    """Require the clause citation in the exception itself."""
    exceptions = [s for e in graph.out(ban.id, "unless") for s in e.evidence]
    return any(
        x.contains(mention)
        for ref in graph.out(ban.id, "refers_to")
        if ref.target == clause.id
        for mention in ref.evidence
        for x in exceptions
    )


def _same_item(graph: ContractGraph, ban: Node, wanted: frozenset[str], scope: Scope) -> bool:
    """Require a coordinated phrase such as 'keep the keys and must not release them'."""
    parent = graph.clause_of(ban.id)
    action = ban.attrs.get("action")
    if not parent or not action:
        return False
    span = ban.spans[0]
    return any(
        first.kind == "duty"
        and first.spans[0].doc == span.doc
        and 0 < action[0] - first.spans[0].end < 48
        and _CONTINUATION.fullmatch(graph.documents[span.doc], first.spans[0].end, action[0])
        and scope.allows(first)
        and actors(graph, first) == actors(graph, ban)
        and role(graph, first, wanted) == "keep"
        for first in graph.targets(parent.id, "contains")
    )


def restriction(
    graph: ContractGraph, duty: Node, scope: Scope, wanted: frozenset[str]
) -> Context | None:
    """Quote a cross-referenced restriction when its exception names this release clause."""
    clause = graph.clause_of(duty.id)
    if not clause or duty.attrs["kind"] == "prohibition" or not _GIVE.match(duty.label):
        return None
    who = actors(graph, duty)
    if not who:
        return None
    for other in sorted(graph.sources(clause.id, "refers_to"), key=lambda n: (n.spans[0], n.id)):
        if (
            other.kind == "duty"
            and other.attrs["kind"] == "prohibition"
            and other.spans[0].doc == duty.spans[0].doc
            and _BAN.match(other.label)
            and scope.allows(other)
            and actors(graph, other) == who
            and _names_release(graph, other, clause)
            and _same_item(graph, other, wanted, scope)
        ):
            return Context(
                other.id,
                other.spans[0],
                "Check the restriction and the exception referring to this clause.",
            )
    return None
