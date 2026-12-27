# SPDX-License-Identifier: MIT
"""Questions about omitted shipping documents and inadequate packing."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Final, NamedTuple

from .locations import citation
from .model import ContractGraph, Node
from .topics import subject
from .words import NO_FAILURE, stem

_HEADS: Final = "certificate cert declaration document report slip sheet card form"
_HEAD_WORDS: Final = frozenset(subject(_HEADS))
_NOUN: Final = "(?:" + "|".join(_HEADS.split()) + ")s?"
_CUE: Final = re.compile(rf"\b(?:{_NOUN}\b|pack)", re.I)
_NAME: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)"
_MODIFIER: Final = r"(?!(?:with|from|in|to|and|or|of|for|without|out|not|no|on|a|the)\b)[\w-]+"
_DOCUMENT: Final = (
    r"(?:(?:the|a|an|its|our|their|each|any)\s+)?"
    rf"(?P<item>(?:{_MODIFIER}\s+){{0,3}}{_NOUN}(?:\s+of\s+{_MODIFIER}(?:\s+{_MODIFIER})?)?)"
)
_WITH: Final = (
    r"\s+(?:with|in|from|inside|to|for)\s+"
    r"(?:(?:a|the|any|every|all|each|its|our|their)\s+)?(?:shipments?|deliver(?:y|ies))"
)
_VERB: Final = r"(?:enclose|include|attach)"
_COST: Final = re.compile(
    r"(?:will|would|can|could|does)\s+(?:forgetting|omitting|leaving\s+out)\s+"
    rf"{_DOCUMENT}\s+cost\s+(?:us|them|me|it)\s+(?:anything|money|extra)",
    re.I,
)
_EVENT: Final = re.compile(
    r"(?:what\s+(?:happens?\s+)?if|is\s+it\s+a\s+problem\s+if|"
    r"what\s+(?:is|are)\s+the\s+consequences?\s+of)\s+(.+)",
    re.I,
)
_FIRST: Final = re.compile(r"if\s+(.+),\s*what\s+(?:happens?|follows)", re.I)
_UNDONE: Final = (
    r"(?:fail(?:s|ed)?\s+to|(?:does|do|did)(?:n['\u2019]t|\s+not)|"
    r"(?:forget(?:s)?|forgot)\s+to)"
)
_LEFT: Final = (
    rf"(?:{_UNDONE}\s+{_VERB}|forgets?|forgot|omit(?:s|ted)?|leaves?\s+out"
    r"|(?:ships?|sends?\s+the\s+goods)\s+without)"
)
_MISSING: Final = (
    r"(?:a|the|any)\s+(?:shipment|delivery)\s+"
    r"(?:(?:arrives?|comes?|is\s+delivered)\s+without|is\s+missing)"
)
_SHIPMENT: Final = re.compile(
    r"\b(?:ships?|sends?\s+the\s+goods|shipments?|deliver(?:y|ies))\b", re.I
)
_PAPER: Final = re.compile(r"\b(?:cert(?:ificate)?s?|packing\s+slips?)\b", re.I)
_OMISSION: Final = re.compile(
    rf"(?:{_NAME}\s+{_LEFT}|{_MISSING}|forgetting|omitting|leaving\s+out)\s+"
    rf"{_DOCUMENT}(?:{_WITH})?",
    re.I,
)
_BOTH: Final = re.compile(
    rf"{_NAME}\s+{_UNDONE}\s+pack\s+the\s+goods\s+and\s+{_VERB}\s+{_DOCUMENT}", re.I
)
_POOR: Final = r"(?:badly|poorly|improperly|inadequately)"
_PACK: Final = re.compile(
    rf"{_NAME}\s+(?:pack(?:age)?s?\s+the\s+goods\s+{_POOR}|{_UNDONE}\s+"
    r"pack(?:age)?\s+the\s+goods(?:\s+properly)?)",
    re.I,
)
_POOR_PACKING: Final = re.compile(
    r"what\s+(?:about\s+(?:poor|bad|improper|inadequate)\s+pack(?:ag)?ing|"
    rf"(?:happens?\s+)?if\s+the\s+goods\s+(?:are|were)\s+{_POOR}\s+pack(?:ag)?ed)",
    re.I,
)
_ACTION: Final = r"\s*(?:the\s+)?(?:(?:must|shall|will|also)\s+){0,2}"
_ENCLOSE: Final = re.compile(
    rf"{_ACTION}(?P<act>{_VERB}|supply|provide|send)\s+{_DOCUMENT}"
    rf"(?P<shipment>{_WITH})?(?=\s*(?:$|[.;,])|\s+(?:with|in|for|and|on|before|after|within)\b)",
    re.I,
)
_WRAP: Final = re.compile(
    rf"{_ACTION}(?:(?:properly|securely|carefully|safely)\s+)?pack(?:age)?\s+"
    r"(?:(?:the|all|each|every)\s+)?(?:goods|products?|shipments?|equipment)\b"
    r"(?=\s*(?:[.,;]|$)|\s+(?:to|in|for|before|using|and|securely|properly|so|with)\b)",
    re.I,
)
_UNLINKED: Final = re.compile(
    rf"\b(?:{_UNDONE}\s+(?P<act>{_VERB})|{_MISSING})\s+{_DOCUMENT}"
    r"(?=\s*(?:$|[.;,])|\s+(?:with|in|on|to|for|and)\b)",
    re.I,
)
_DID_NOT: Final = re.compile(rf"\b{_UNDONE}\s+", re.I)


def rephrase(text: str, names: Mapping[str, str | None]) -> tuple[str, str] | None:
    """Read the missing document separately from a possible second packing question."""
    if not _CUE.search(text):
        return None
    first, _, rest = text.rstrip("?. ").partition("?")
    packing = bool(_POOR_PACKING.fullmatch(rest.strip()))
    if rest and not packing:
        return None
    actor = "someone"
    item = ""
    if _POOR_PACKING.fullmatch(first):
        packing = True
    elif cost := _COST.fullmatch(first):
        item = cost["item"]
    elif event := _EVENT.fullmatch(first) or _FIRST.fullmatch(first):
        if left := _OMISSION.fullmatch(event[1]):
            actor, item = left["actor"] or actor, left["item"]
        elif both := _BOTH.fullmatch(event[1]):
            actor, item, packing = both["actor"], both["item"], True
        elif packed := _PACK.fullmatch(event[1]):
            actor, packing = packed["actor"], True
        else:
            return None
    else:
        return None
    name = actor.lower().removeprefix("the ")
    if name not in names and name not in {"we", "i", "they", "it", "someone", "you"}:
        return None
    shipment = bool(_SHIPMENT.search(first))
    # "Include the report" could be about an application, a tax return, etc.
    if (
        item
        and not (packing or shipment)
        and (not _PAPER.search(item) or re.search(r"\b(?:include|attach)\b", first, re.I))
    ):
        return None
    # Keep "packing" in the name of a packing slip, even when the second
    # question asks about the packing of the goods themselves.
    pack = "package" if "pack" in subject(item) else "pack"
    actions = [f"{pack} the goods"] if packing else []
    if item:
        actions.append(f"enclose the {_name(item)}" + (" with the shipment" if shipment else ""))
    verb = pack if packing else "enclose"
    fail = "fail" if name in {"we", "i", "they", "you"} else "fails"
    return f"What happens if {actor} {fail} to {' and '.join(actions)}?", verb


def _name(item: str) -> str:
    # Keep the compound as well as its individual words. A shipping
    # certificate is more specific than any certificate with a shipment.
    item = re.sub(r"\bcerts?\b", "certificate", item, flags=re.I)
    return re.sub(r"\b(?:shipping|shipment)\s+(?=\w)", "shipping-", item, flags=re.I)


def _normal(words: frozenset[str]) -> frozenset[str]:
    return (words - {"cert"}) | {"certificat"} if "cert" in words else words


def _document(act: re.Match[str]) -> frozenset[str]:
    return frozenset(subject(_name(act["item"])))


def _actor(graph: ContractGraph, duty: Node) -> str | None:
    bound = graph.out(duty.id, "bound")
    return bound[0].target if len(bound) == 1 else None


type _Item = tuple[str, frozenset[str]]


def _exemptions(graph: ContractGraph) -> dict[_Item, tuple[str, ...]]:
    """Keep a same-party exemption visible without treating it as a breachable duty."""
    notes: dict[_Item, list[str]] = {}
    for duty in graph.nodes("duty"):
        if duty.attrs["kind"] != "exemption" or not (act := _ENCLOSE.match(duty.label)):
            continue
        quote = graph.quote(duty.spans[0])
        if not _SHIPMENT.search(quote) or not (party := _actor(graph, duty)):
            continue
        cite = citation(graph, graph.clause_of(duty.id))
        where = f" in clause {cite}" if cite else f" at character {duty.spans[0].start}"
        detail = f" {quote}" if len(quote) <= 240 else ""
        note = f"Check the exemption{where}.{detail}"
        notes.setdefault((party, _document(act)), []).append(note)
    return {key: tuple(dict.fromkeys(value)) for key, value in notes.items()}


class Request(NamedTuple):
    """The two acts are alternatives to search for, never parts of the same object."""

    document: frozenset[str]
    packing: bool
    shipment: bool

    def fit(self, graph: ContractGraph, duty: Node, action: str) -> tuple[float, tuple[str, ...]]:
        """Check the actual shipping command and the whole name of the missing item."""
        if duty.attrs["kind"] != "obligation":
            return 0.0, ()
        if self.packing and _WRAP.match(action):
            return 1.0, ()
        if self.document and (act := _ENCLOSE.match(action)):
            if not act["shipment"] and (
                self.shipment or self.packing or act["act"].lower() != "enclose"
            ):
                return 0.0, ()
            item = _document(act)
            if self.document <= item:
                if act["shipment"] and (party := _actor(graph, duty)):
                    return 1.0, graph._cached(_exemptions).get((party, item), ())
                return 1.0, ()
        return 0.0, ()

    def stated(self, triggers: Iterable[str]) -> bool:
        """Do not borrow the item from a remedy or a different condition."""
        if not self.document:
            return any(
                _WRAP.match(text, gap.end())
                for text in triggers
                if not NO_FAILURE.search(text)
                for gap in _DID_NOT.finditer(text)
            )
        for text in triggers:
            if NO_FAILURE.search(text):
                continue
            for missing in _UNLINKED.finditer(text):
                shipment = _SHIPMENT.search(text)
                if not shipment and (
                    self.shipment or self.packing or (missing["act"] or "").lower() != "enclose"
                ):
                    continue
                if self.document <= _document(missing):
                    return True
        return False

    def related(self, graph: ContractGraph, duties: list[tuple[Node, str]]) -> set[str]:
        """Tie a packing follow-up to a matching document in the same party's clause."""
        docs = [d for d, act in duties if _ENCLOSE.match(act)]
        packages = [d for d, act in duties if _WRAP.match(act)]
        keep = {d.id for d in docs}
        for doc in docs:
            party = _actor(graph, doc)
            if party:
                keep.update(
                    d.id for d in packages if _actor(graph, d) == party and _together(graph, d, doc)
                )
        return keep


def _together(graph: ContractGraph, first: Node, second: Node) -> bool:
    left, right = graph.clause_of(first.id), graph.clause_of(second.id)
    if left or right:
        return left == right
    a, b = sorted([first.spans[0], second.spans[0]], key=lambda s: s.start)
    if a.doc != b.doc or b.start - a.end > 32:
        return False
    gap = graph.documents[a.doc][a.end : b.start]
    return bool(re.fullmatch(r"[.,;\s]*(?:and\s+)?", gap, re.I))


def requested(verb: str | None, topic: frozenset[str]) -> Request | None:
    """Only an explicit packing act can introduce the separate packing duty."""
    if not verb or verb not in {"pack", "package", "enclose"} or stem(verb) not in topic:
        return None
    packing = verb in {"pack", "package"} and "good" in topic
    if packing and topic == {stem(verb), "good"}:
        return Request(frozenset(), True, False)
    if not (packing or verb == "enclose") or "enclos" not in topic:
        return None
    item = topic - {"enclos", "ship"}
    if packing:
        item = item - {stem(verb), "good"}
    if not item.isdisjoint(_HEAD_WORDS):
        return Request(_normal(item), packing, "ship" in topic)
    return None
