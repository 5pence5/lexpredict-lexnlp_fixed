# SPDX-License-Identifier: MIT
"""Keep the object of a signing request separate from other documents and tasks."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Set
from typing import Final, NamedTuple

from . import signature_events
from .model import ContractGraph, Node
from .words import NO_FAILURE, content, stem

_VERBS: Final = {"sign": "sign", stem("execute"): "execute"}
_DOCUMENTS: Final = {stem(d): d for d in ("contract", "annex", "amendment", "addendum", "schedule")}
_ACT: Final = re.compile(r"\b(?:sign|execute)s?\b", re.I)
_WORK: Final = re.compile(
    r"\bexecut(?:e|es|ed|ing)\s+(?:(?:the|any|all|its|contract)\s+){0,3}works?\b", re.I
)


def mentions(text: str) -> bool:
    """Check the wording before masking any names in the question."""
    return bool(_ACT.search(text))


def qualify(plain: str, words: set[str]) -> None:
    """Keep a document or identifier that ordinary topic extraction leaves out."""
    if words.isdisjoint(_VERBS):
        return
    if item := signature_events.requested(plain):
        if ":" in item:
            # A Roman numeral may also have survived as an ordinary word.
            words.difference_update(content(item.partition(":")[2]))
            words.add(item)
        elif item == "contract":
            words.add(item)
    elif _WORK.search(plain):
        # “Execute work” is distinct from executing a contract.
        words.add("work")


def document(topic: Set[str], verb: str) -> str | None:
    """Recognise a simple request for a signature on one specific document."""
    if verb not in {"sign", "execute"} or len(topic) not in {2, 3} or stem(verb) not in topic:
        return None
    for word in topic:
        if item := _DOCUMENTS.get(word):
            if len(topic) == 2:
                return item
            return next((t for t in topic if t.startswith(item + ":")), None)
    return None


def action(topic: Set[str]) -> str | None:
    """Identify the verb in an open question about signing."""
    for word, verb in _VERBS.items():
        if word in topic and document(topic, verb):
            return verb
    return None


def matches(item: str, actual: str | None) -> bool:
    """Require the named annex, or accept any annex for an open request."""
    return bool(actual and (actual == item or actual.partition(":")[0] == item))


def command(graph: ContractGraph, duty: Node, action: str, item: str) -> bool:
    """Do not turn a choice of documents into a duty to sign the first."""
    if not matches(item, signature_events.direct(action)):
        return False
    if duty.attrs["kind"] != "obligation":
        return True
    span = duty.spans[0]
    start, end = duty.attrs.get("action") or (span.start, span.end)
    return not signature_events.several(graph.documents[span.doc], start, end, allow_pair=True)


def single_condition(graph: ContractGraph, part: Node) -> bool:
    """Check the whole source for a clipped label or competing signature."""
    span = part.spans[0]
    return not signature_events.several(graph.documents[span.doc], span.start, span.end)


class Request(NamedTuple):
    """A failure to sign, separate from any other task in the same passage."""

    item: str
    names: Mapping[str, str | None]
    known: str
    party: str | None

    def fit(self, graph: ContractGraph, duty: Node, action: str) -> tuple[float, tuple[str, ...]]:
        """Require an express duty to sign this document."""
        valid = duty.attrs["kind"] == "obligation" and command(graph, duty, action, self.item)
        return float(valid), ()

    def stated(self, graph: ContractGraph, duty: Node, failures: Iterable[str]) -> bool:
        """Require an unlinked remedy to name the missed signature itself."""
        failed = set(failures)
        for part in graph.targets(duty.id, "if"):
            text = part.label
            if text not in failed or NO_FAILURE.search(text):
                continue
            missed = signature_events.event(text, self.known, missed=True)
            if not matches(self.item, missed) or not single_condition(graph, part):
                continue
            signer = signature_events.actor(text, self.known)
            if not self.party or (signer and self.names.get(signer["name"].lower()) == self.party):
                return True
        return False
