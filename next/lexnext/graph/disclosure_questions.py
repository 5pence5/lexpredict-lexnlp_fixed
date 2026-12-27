# SPDX-License-Identifier: MIT
"""Read an order to disclose protected information and the steps it requires."""

from __future__ import annotations

import re
from typing import Final, NamedTuple

from .model import ContractGraph, Node
from .topics import subject

_RESPOND: Final = "respond to an order to disclose"
ACTIONS: Final = frozenset({_RESPOND})
_AUTHORITY: Final = r"(?:court|judge|regulator)"
_ORDER: Final = r"(?:order|compel|require)"
_DISCLOSE: Final = r"(?:disclose|release|produce|turn\s+over|hand\s+over)"
_CUE: Final = re.compile(rf"\b{_AUTHORITY}\b", re.I)
_ACTOR: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)"
_ITEM: Final = (
    r"(?P<item>(?:(?:a|the|our|their|its|an)\s+)?(?:[\w-]+['\u2019]s\s+)?"
    r"(?:(?:private|protected|commercial|confidential|sensitive|research|test|business|"
    r"customer|client|patient|personal)\s+){0,2}"
    r"(?:documents?|data|information|files?|records?|reports?|results?|material))"
)
_DIRECTION: Final = rf"(?:{_ACTOR}\s+to\s+{_DISCLOSE}|(?:the\s+)?disclosure\s+of)\s+{_ITEM}"
_ASK: Final = (
    r"what(?:\s+(?:(?:must|should|do|can)\s+(?:we|I)\s+(?:(?:have|need)\s+to\s+)?do|"
    r"are\s+our\s+obligations|happens?|next)(?:\s+now)?|\s+now)?"
)
_LAST: Final = re.compile(rf"{_ASK}\s+(?:if|when|after)\s+(.+)", re.I)
_FIRST: Final = re.compile(rf"(?:(?:if|when)\s+)?(.+)[.,!]\s+{_ASK}", re.I)
_ACTIVE: Final = re.compile(
    rf"(?:(?:the|a)\s+)?(?P<authority>{_AUTHORITY})\s+(?:has\s+)?"
    rf"(?:{_ORDER}s?|ordered|compelled|required)\s+{_DIRECTION}",
    re.I,
)
_PASSIVE: Final = re.compile(
    rf"{_ACTOR}\s+(?:were|was|have\s+been|has\s+been)\s+(?:ordered|compelled|required)\s+"
    rf"by\s+(?:the|a)\s+(?P<authority>{_AUTHORITY})\s+to\s+{_DISCLOSE}\s+{_ITEM}",
    re.I,
)
_NOUN: Final = re.compile(
    rf"(?:a|the)\s+(?P<authority>{_AUTHORITY})\s+order\s+to\s+{_DISCLOSE}\s+{_ITEM}", re.I
)
_DENIED: Final = re.compile(
    rf"\b(?:not|never|refuse[ds]?\s+to)\s+(?:{_ORDER}s?|ordered|compelled|required)\b|"
    rf"\bnot\s+to\s+{_DISCLOSE}\b",
    re.I,
)


class Event(NamedTuple):
    """The actor, the requested action and the words distinguishing its subject."""

    actor: str
    verb: str
    topic: frozenset[str]
    problem: str | None = None


def event(question: str) -> Event | None:
    """Keep a direct request for one duty separate from 'what do we do now?'."""
    if not _CUE.search(question):
        return None
    text = question.rstrip(" ?.!")
    if not (ask := _LAST.fullmatch(text) or _FIRST.fullmatch(text)):
        return None
    if _DENIED.search(ask[1]) and re.search(r"\bdisclos", ask[1], re.I):
        return Event(
            "we", _RESPOND, frozenset(), "No affirmative order to disclose was identified."
        )
    if not (
        act := _ACTIVE.fullmatch(ask[1]) or _PASSIVE.fullmatch(ask[1]) or _NOUN.fullmatch(ask[1])
    ):
        return None
    authority = "regulator" if act["authority"].lower() == "regulator" else "court"
    actor = act.groupdict().get("actor") or "we"
    words = subject(f"{authority} order disclose {act['item']}")
    return Event(actor, _RESPOND, frozenset(words))


_MANDATE: Final = re.compile(
    rf"\b(?:if|when|where|whenever)\s+(?:a\s+|the\s+)?"
    rf"(?P<authority>{_AUTHORITY}(?:\s+or\s+(?:(?:a|the)\s+)?{_AUTHORITY})?)\s+"
    rf"{_ORDER}s?\s+(?:(?:(?!(?:not|never|or|and|to)\b)[\w-]+\s+){{1,5}}to\s+"
    rf"{_DISCLOSE}|(?:the\s+)?disclosure\s+of)\s+(?:the\s+)?"
    r"(?:confidential|private|protected|sensitive)\s+"
    r"(?:information|data|files|records|documents|material)"
    r"(?=\s*(?:[,;.]|$)|\s+(?:to|of|under|in|held|within|provided|relating)\b)",
    re.I,
)
_FOLLOW: Final = re.compile(
    r"^\s*(?:before|after|upon|prior\s+to)\s+(?:making\s+)?(?:such\s+(?:a\s+)?disclosure|"
    r"(?:a\s+)?disclosure\s+of\s+(?:that|this)\s+kind)\b",
    re.I,
)
_STEP: Final = re.compile(
    r"^\s*(?:notify|inform|give\s+(?:written\s+)?notice|cooperate|assist|"
    r"(?:obtain|seek|apply\s+for)\s+a\s+protective\s+order)\b",
    re.I,
)
_RELEASE: Final = re.compile(rf"^\s*{_DISCLOSE}\b", re.I)
_COVERED: Final = "Check whether these materials are protected and what the order requires."


def _action(graph: ContractGraph, duty: Node) -> str:
    """Read just this command, keeping a clipped trigger out of the action."""
    if not (bounds := duty.attrs.get("action")):
        return ""
    return graph.documents[duty.spans[0].doc][slice(*bounds)]


def _same_party(graph: ContractGraph, first: Node, second: Node) -> bool:
    # In reciprocal agreements the same people can hold opposite roles.
    a = graph.out(first.id, "bound")
    b = graph.out(second.id, "bound")
    if {e.target for e in a} != {e.target for e in b}:
        return False
    if a and not any(e.attrs.get("any_party") and not e.attrs.get("role") for e in (*a, *b)):
        return {str(e.attrs.get("role")) for e in a} == {str(e.attrs.get("role")) for e in b}
    if not (left := first.attrs.get("bearer")) or not (right := second.attrs.get("bearer")):
        return False
    text = graph.documents[first.spans[0].doc]
    name = text[slice(*left)].lower()
    return name not in {"it", "they", "we", "you"} and name == text[slice(*right)].lower()


def _near(graph: ContractGraph, first: Node, second: Node) -> bool:
    """Allow the same paragraph or sibling subclauses of a single section."""
    if first.spans[0].doc != second.spans[0].doc:
        return False
    a, b = graph.clause_of(first.id), graph.clause_of(second.id)
    if not a or not b:
        return False
    if a.id == b.id:
        return True
    parent = graph.clause_of(a.id)
    return parent is not None and parent == graph.clause_of(b.id)


type Rules = dict[str, tuple[str, ...]]


def _orders(graph: ContractGraph, authority: str) -> Rules:
    rules: Rules = {}
    anchor = None
    for duty in sorted(graph.nodes("duty"), key=lambda d: (d.spans[0], d.id)):
        action = _action(graph, duty)
        step = bool(_STEP.match(action))
        if not (step or _RELEASE.match(action)):
            anchor = None
            continue
        # The condition can stop at 'If a court orders'. Require the
        # complete wording in this duty's quote or in a linked condition.
        span = duty.spans[0]
        start = duty.attrs["action"][0]
        prefix = graph.documents[span.doc][span.start : start]
        contexts = [part.label for part in graph.targets(duty.id, "if")]
        if not contexts or any(prefix.lstrip().startswith(trigger) for trigger in contexts):
            contexts.append(prefix)
        if any(
            authority in mandate["authority"].lower().replace("judge", "court")
            for text in contexts
            if (mandate := _MANDATE.search(text))
        ):
            anchor = duty
        elif not (
            anchor
            and step
            and _near(graph, anchor, duty)
            and _same_party(graph, anchor, duty)
            and any(_FOLLOW.match(text) for text in contexts)
        ):
            anchor = None
            continue
        rules[duty.id] = (_COVERED,)
    return rules


def rules(graph: ContractGraph, verb: str, topic: frozenset[str]) -> Rules:
    """Find support for the specific event before applying ordinary query limits."""
    authorities = topic & {"court", "regulator"}
    if verb == _RESPOND and len(authorities) == 1:
        return _orders(graph, next(iter(authorities)))
    return {}
