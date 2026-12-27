# SPDX-License-Identifier: MIT
"""Separate a missed inspection from a duty about inspections or their records."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Final, NamedTuple

from .failure_questions import omission
from .model import ContractGraph, Node
from .topics import FORMS, subject
from .words import NO_FAILURE, stem

_WHO: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)"
_ITEM: Final = r"(?P<item>[\w-]+(?:\s+[\w-]+){0,5}?)"
_TIME: Final = r"(?:\s+(?:on\s+time|in\s+time|quickly|promptly|late))?"
_RIGHT: Final = (
    rf"(?:can|could|do|does|will|would|might)\s+{_WHO}\s+"
    r"(?:(?:lose|forfeit)|risk\s+(?:losing|forfeiting))\s+"
    r"(?:(?:the|our|my|its|their)\s+)?right\s+to\s+(?:reject|complain|object|make\s+a\s+claim)"
    r"(?:\s+(?:(?:the|a)\s+)?(?:goods|delivery|shipment))?\s+"
)
_LOSS: Final = re.compile(
    rf"{_RIGHT}by\s+"
    r"(?:not\s+(?:checking|examining|inspecting)|failing\s+to\s+(?:check|examine|inspect))"
    rf"\s+{_ITEM}{_TIME}",
    re.I,
)
_SKIP: Final = (
    r"(?:miss(?:es|ing|ed)?|skip(?:s|ping|ped)?)\s+"
    r"(?:(?:the|its|their|our)\s+)?"
    r"(?:(?P<stage>pre[- ]shipment)\s+)?inspection(?:\s+(?:deadline|window))?"
)
_IF_LOSS: Final = re.compile(rf"{_RIGHT}if\s+(?P=actor)\s+{_SKIP}", re.I)
_MISSED: Final = re.compile(rf"{_WHO}\s+{_SKIP}", re.I)
_CHANCE: Final = re.compile(
    rf"{_WHO}\s+miss(?:es|ed)?\s+(?:(?:the|our|its|their)\s+)?"
    rf"(?:chance|opportunity|deadline)\s+to\s+(?:inspect|check|examine)\s+{_ITEM}",
    re.I,
)
_EVENT: Final = re.compile(
    r"what\s+(?:(?:happens?\s+)?if|(?:is|are)\s+the\s+consequences?\s+of)\s+(.+)", re.I
)
_FIRST: Final = re.compile(r"if\s+(.+),\s*what\s+(?:happens?|follows)", re.I)
_LATE: Final = re.compile(rf"{_WHO}\s+(?:checks?|inspects?|examines?)\s+{_ITEM}\s+late", re.I)
_NOT: Final = re.compile(rf"not\s+(?:checking|inspecting|examining)\s+{_ITEM}{_TIME}", re.I)
_UNDONE: Final = re.compile(
    r"\b(?:(?:fail(?:s|ed|ure|ing)?|neglects?|refus(?:es|ed|al))\s+to"
    r"|(?:do|does|did)(?:n['\u2019]t|\s+not))\s+",
    re.I,
)
_ACT: Final = re.compile(
    r"\s*(?:the\s+)?"
    r"(?:(?:shall|must|will|promptly|also|immediately|carefully|visually|physically)\s+){0,4}"
    r"(?:(?:unload|unpack|weigh|count|open|receive)\s+and\s+)?"
    r"(?:(?:inspect|examine|check)|(?P<review>review|audit))\s+(?P<object>[^;,.]{1,140}?)"
    r"(?=\s*(?:$|[;,\.])|\s+(?:within|after|upon|before|for|prior|on|by|to|and|or)\b)",
    re.I,
)
_BEFORE: Final = re.compile(
    r"\b(?:(?:before|prior\s+to)\s+(?:(?:the|each)\s+)?(?:shipment|delivery|dispatch|shipping)"
    r"|pre[- ]shipment)\b",
    re.I,
)
_AFTER: Final = re.compile(
    r"\b(?:after|on|upon|following|from)\s+(?:(?:the|each)\s+)?"
    r"(?:shipment|delivery|receipt)\b(?!\s+of\b)",
    re.I,
)
_PAPERS: Final = re.compile(
    r"\b(?:records?|certificates?|receipts?|documents?|invoices?|logs?|accounts?|reports?|"
    r"paperwork|notices?|registers?|statements?|orders?|slips?|notes?|lists?|labels?)\b",
    re.I,
)
_FIXED: Final = re.compile(
    r"\b(?:premises|warehouses?|buildings?|facilit(?:y|ies)|sites?|rooms?|areas?|locations?|"
    r"docks?|roads?|storage|factories|factory|plants?)\b",
    re.I,
)
_DETAIL: Final = re.compile(
    r"\b(?:listed|specified|described|identified|set\s+out|in|under|from|with|by|for|to)\b"
    r"|[.;:]",
    re.I,
)
_INSPECT: Final = frozenset({"inspect", "check", "examine"})
_SHIPMENT: Final = frozenset(subject("goods shipment delivery"))
_VERIFY: Final = ("Check that the item inspected after delivery is the shipment in question.",)


def rephrase(text: str, names: Mapping[str, str | None]) -> tuple[str, str] | None:
    """Read the omission in 'lose the right to reject by not checking the goods'."""
    if not re.search(r"\b(?:inspect|check|examin)", text, re.I):
        return None
    text = text.rstrip("?. ")
    if loss := _LOSS.fullmatch(text):
        actor, item = loss["actor"], loss["item"]
    elif loss := _IF_LOSS.fullmatch(text):
        actor, item = loss["actor"], "pre-shipment" if loss["stage"] else ""
    elif event := _EVENT.fullmatch(text) or _FIRST.fullmatch(text):
        if missed := _MISSED.fullmatch(event[1]):
            actor, item = missed["actor"], "pre-shipment" if missed["stage"] else ""
        elif late := _LATE.fullmatch(event[1]) or _CHANCE.fullmatch(event[1]):
            actor, item = late["actor"], late["item"]
        elif missing := _NOT.fullmatch(event[1]):
            actor, item = "someone", missing["item"]
        else:
            return None
    else:
        return None
    return omission(actor, f"inspect {item}", names)


def requested(verb: str, topic: frozenset[str]) -> Request | None:
    """Restrict the check to an explicit inspection act retained in the query."""
    return Request(topic) if verb in _INSPECT and stem(verb) in topic else None


class Request(NamedTuple):
    """An inspection with the item and any specified stage of delivery."""

    topic: frozenset[str]

    def stated(self, graph: ContractGraph, duty: Node, failures: Iterable[str]) -> bool:
        """Require an unlinked remedy to state the inspection failure itself."""
        for trigger in failures:
            if NO_FAILURE.search(trigger):
                continue
            missed = _MISSED.fullmatch(trigger.strip(" .,;"))
            if missed and not re.search(r"\b(?:not|never|without)\b|n['\u2019]t\b", trigger, re.I):
                extra = self.topic - {"inspect", "check", "examin"}
                if not extra or (missed["stage"] and extra == {"pre-ship", "pre", "ship"}):
                    return True
            for missing in _UNDONE.finditer(trigger):
                if act := _ACT.match(trigger, missing.end()):
                    score, notes = _object(graph, duty, act, trigger, self.topic)
                    if score and not notes:
                        return True
        return False

    def fit(self, graph: ContractGraph, duty: Node, action: str) -> tuple[float, tuple[str, ...]]:
        """Check the object of the commanded inspection, without its heading or condition."""
        if duty.attrs["kind"] != "obligation" or not (act := _ACT.match(action)):
            return 0.0, ()
        return _object(graph, duty, act, graph.quote(duty.spans[0]), self.topic)


def _object(
    graph: ContractGraph, duty: Node, act: re.Match[str], quote: str, topic: frozenset[str]
) -> tuple[float, tuple[str, ...]]:
    asked = topic - {"inspect", "check", "examin"}
    obj = act["object"].strip()
    if not obj:
        return 0.0, ()
    papers = bool(_PAPERS.search(obj))
    if "pre-ship" in asked:
        if not _BEFORE.search(quote) or _AFTER.search(quote):
            return 0.0, ()
        asked = asked - {"pre-ship", "pre", "ship"}
        if not asked:
            return float(not (papers or act["review"])), ()
    if act["review"] and not (asked and papers):
        return 0.0, ()
    if not asked:
        # If there are several inspections, prefer the one with an express default.
        direct = any(e.attrs.get("scope") == "duty" for e in graph.out(duty.id, "on_breach"))
        return (1.0 if direct else 0.65), ()
    words = subject(obj)
    head = stem(obj.split()[-1])
    if asked <= _SHIPMENT:
        # "Delivery records" and "shipment details" describe the delivery.
        # "Inspect the pumps after delivery" may describe its contents.
        if head in _SHIPMENT:
            return 1.0, ()
        if words & _SHIPMENT or papers or _FIXED.search(obj) or _BEFORE.search(quote):
            return 0.0, ()
        return (0.75, _VERIFY) if _AFTER.search(quote) else (0.0, ())
    # The modifier in "pump records" does not establish an inspection of pumps.
    heads = {head}
    for term in graph.targets(duty.id, "uses"):
        if not graph.out(term.id, "names") and words and subject(term.label) == words:
            # "Goods means motors listed in the certificate" identifies
            # motors as the item, without also identifying the certificate.
            defined = subject(_DETAIL.split(graph.quote(term.spans[0])[:400], maxsplit=1)[0])
            heads.update(defined)
            words.update(defined)
    if not any(w in heads or not heads.isdisjoint(FORMS.get(w, ())) for w in asked):
        return 0.0, ()
    for word in asked if papers else asked - _SHIPMENT:
        if word not in words and words.isdisjoint(FORMS.get(word, ())):
            return 0.0, ()
    return 1.0, ()
