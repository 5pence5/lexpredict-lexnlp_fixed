# SPDX-License-Identifier: MIT
"""Compare the events that start two time limits independently of the acts due."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final, NamedTuple

from . import signature_events
from .locations import condition_reference, read_clause
from .model import ContractGraph, Edge, Node
from .timing import TIME_UNIT
from .words import stem

_AFTER: Final = r"(?:after|following|of|from)\b"
# Keep even an incomplete “within 5 days after?” so the missing event
# cannot turn the request into a search for every five-day deadline.
_WINDOW: Final = re.compile(rf"\b(?:{TIME_UNIT})s?\b\s+(?P<event>{_AFTER}.*)", re.I | re.S)
_RELATIVE: Final = re.compile(rf"^{_AFTER}\s*", re.I)
_BEFORE: Final = re.compile(
    rf"\b(?:{TIME_UNIT})s?\s+(?:before|prior\s+to|preceding|in\s+advance\s+of)\b", re.I
)
_OPENING: Final = re.compile(r"^\s*(?:upon|when|after|following|on)\s+", re.I)
_ASKS: Final = re.compile(
    r"\b(?:must|shall|required|obliged|due|duties|obligations?|owes?|"
    r"mustn['\u2019]t|get|receive|(?:have|has|needs?)\s+to)\b",
    re.I,
)
_COMPETING: Final = re.compile(
    r"\b(?:and|or|but|before|unless|instead|rather|prior|until|except|whichever)\b|[;!?]",
    re.I,
)
_NEGATIVE: Final = re.compile(
    r"\b(?:not|never|fails?|failed|failure|cannot|without|no|neither|nor|"
    r"refus(?:e[sd]?|al)|declin(?:e[sd]?|ing)|reject(?:s|ed|ion)?|withholds?|withheld|"
    r"withdra(?:ws?|wal|wn)|den(?:y|ies|ied|ial))\b|n['\u2019]t\b",
    re.I,
)
_UNCLEAR: Final = re.compile(
    r"\b(?:he|she|him|her|his|their|they|them|you|your|it|its)\b"
    r"|\b(?:of|by|from|to|after|following|the|an|with|under)\s*$",
    re.I,
)
_PASSIVE: Final = re.compile(
    r"\s+(?:is|are|was|were|(?:has|have|had)\s+been)\s+(?:approved|accepted|notified)\b", re.I
)
_WORD: Final = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_LINK: Final = re.compile(r"\b(?:of|by|from|to|for|on|under|in|about|regarding|concerning)\b", re.I)
# “The Agent's manager's approval” does not name the Agent as the approver.
_OWN_EVENT: Final = re.compile(
    r"\s+(?:(?:written|formal|final|prior|initial)\s+)?"
    r"(?:approval|acceptance|delivery|receipt|notice|termination|execution|signing|request)\b",
    re.I,
)
_ARTICLE: Final = re.compile(r"^(?:the\s+)?(?:date|time|day)\s+(?:of|on\s+which|when)\s+", re.I)
_SIGNING: Final = re.compile(
    r"^(?:the\s+)?(?:(?:signing|execution|executing)(?:\s+of)?|"
    r"(?:(?:has|have|had)\s+)?(?:signed|executed))\s+",
    re.I,
)
_REFERENCE: Final = re.compile(r"\s+(?:under|in|per)\s*$", re.I)
_QUALIFIER: Final = re.compile(r"\b(?:for|with|under|by|after|on|at|in|as|to)\b|[,:;]", re.I)
_LABEL: Final = re.compile(r"\b(?:annex|schedule|addendum|amendment)\s+$", re.I)
# General topic searches may ignore “agreement”. Here the receipt of a
# contract and the receipt of an invoice can start different clocks.
_SKIP: Final = frozenset(
    [
        "the",
        "an",
        "a",
        "this",
        "that",
        "such",
        "any",
        "each",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "been",
        "of",
        "on",
    ]
)
_FAMILIES: Final = (
    ("receive", "receives", "received", "receiving", "receipt"),
    ("deliver", "delivers", "delivered", "delivering", "delivery"),
    ("accept", "accepts", "accepted", "accepting", "acceptance"),
    ("approve", "approves", "approved", "approving", "approval"),
    ("terminate", "terminates", "terminated", "terminating", "termination", "end", "ends"),
    ("sign", "signs", "signed", "signing", "execute", "executes", "executed", "execution"),
)
_FAMILY: Final = {
    "agreement": "contract",
    "contract": "contract",
    **{word: group[0] for group in _FAMILIES for word in group},
}
_ACTIVE: Final = frozenset(word for group in _FAMILIES for word in group[:4])
_NOUNS: Final = frozenset(
    {"approval", "acceptance", "receipt", "delivery", "notice", "termination"}
)
_MODIFIERS: Final = frozenset({"written", "formal", "final", "prior", "initial", "first", "last"})


def split(question: str) -> tuple[str, str]:
    """Keep the duration on the request and the starting event on its own."""
    if not (window := _WINDOW.search(question)) or not _ASKS.search(question, 0, window.start()):
        return question, ""
    return question[: window.start("event")].rstrip(), window["event"]


def requested(question: str) -> bool:
    """Check the event even when the question asks for an unsupported direction."""
    return bool(split(question)[1] or (_BEFORE.search(question) and _ASKS.search(question)))


def relative(condition: str) -> bool:
    """Identify an event split off from a relative deadline."""
    return bool(_RELATIVE.match(condition))


class Event(NamedTuple):
    """The event itself, relevant objects, and participants with their stated roles."""

    head: str
    words: frozenset[str]
    parties: frozenset[tuple[str, str]]
    reference: str

    def accepts(self, other: Event | None) -> bool:
        """Require every detail actually requested in the event."""
        return bool(
            other
            and self.head == other.head
            and (not self.reference or self.reference == other.reference)
            and self.words <= other.words
            and self.parties <= other.parties
        )


def _participants(
    text: str, names: Mapping[str, str | None], known: str, speaker: str | None
) -> tuple[str, frozenset[tuple[str, str]]]:
    """Preserve “from”, “to” and “by” separately when names are removed."""
    parties = set()
    parts = []
    start = 0
    for party in re.finditer(
        rf"\b(?:(?P<role>by|from|to|of)\s+)?(?:the\s+)?"
        rf"(?P<name>{known or r'(?!)'}|we|I|us|me|our|my)(?!\w)(?P<owner>['\u2019]s)?",
        text,
        re.I,
    ):
        word = party["name"].lower()
        if word == "i" and _LABEL.search(text, 0, party.start("name")):
            continue
        key = speaker if word in {"we", "i", "us", "me", "our", "my"} else names.get(word)
        if not key or (
            (party["owner"] or word in {"my", "our"}) and not _OWN_EVENT.match(text, party.end())
        ):
            return "", frozenset()
        role = party["role"]
        if not role:
            # “Pike approves Orla” has a subject and an object. The same
            # two names in reverse order describe a different approval.
            subject = party.start() == 0
            role = "by" if subject and not _PASSIVE.match(text, party.end()) else "of"
        parties.add((role.lower(), key))
        # The preposition still separates the event and its object in
        # “receipt of the Trustee's approval”. It is the receipt that matters.
        parts.append(text[start : party.start()])
        if (party["role"] or "").lower() == "of":
            parts.append("of")
        start = party.end()
    parts.append(text[start:])
    return " ".join(parts).strip(), frozenset(parties)


def read(
    text: str,
    names: Mapping[str, str | None],
    known: str,
    speaker: str | None = None,
) -> Event | None:
    """Distinguish receipt of a notice from a notice about receipt."""
    text = _ARTICLE.sub("", _RELATIVE.sub("", text.strip().rstrip("?.!").rstrip()))
    if not text or _COMPETING.search(text) or _NEGATIVE.search(text) or _UNCLEAR.search(text):
        return None
    plain, parties = _participants(text, names, known, speaker)
    plain = _SIGNING.sub("sign ", plain)
    reference = condition_reference(plain)
    if reference is None:
        return None
    if reference:
        plain = _REFERENCE.sub("", read_clause(plain)[1].strip())
    if item := signature_events.direct(plain):
        if _QUALIFIER.search(plain):
            return None
        return Event("sign", frozenset({"sign", item.partition(":")[0], item}), parties, reference)
    tokens = [m for m in _WORD.finditer(plain.lower()) if m[0] not in _SKIP]
    if not tokens:
        return None
    boundary = _LINK.search(plain)
    before = [m[0] for m in tokens if not boundary or m.end() <= boundary.start()]
    if not before:
        return None
    head = before[0] if before[0] in _ACTIVE else before[-1]
    # “The Trustee requests approval” starts the clock on a request.
    # Avoid treating a noun after another act as the act itself.
    if head in _NOUNS and not _MODIFIERS.issuperset(before[:-1]):
        return None
    words = frozenset(_FAMILY.get(m[0], stem(m[0])) for m in tokens)
    # Bare “termination” and “the agreement ends” both name the end
    # of the contract. Keep a specific object such as a licence.
    if words == {"terminate"}:
        words |= {"contract"}
    return Event(_FAMILY.get(head, stem(head)), words, parties, reference)


def source(graph: ContractGraph, duty: Node, edge: Edge) -> str:
    """Use the event on this deadline, never another instalment's event."""
    node = graph.node(edge.target)
    place = node.spans[0]
    quote = graph.quote(place)
    if match := _WINDOW.search(quote):
        return match["event"]
    if label := node.attrs.get("trigger"):
        return graph.documents[place.doc][label[0] : label[1]]
    # “When this agreement ends, remove the software within ten days.”
    # Only a single clock can borrow the duty's sole introductory event.
    others = []
    for part in (*graph.targets(duty.id, "due"), *graph.targets(duty.id, "if")):
        if part.id == node.id:
            continue
        phrase = graph.quote(part.spans[0])
        if part.attrs.get("value") is not None or not (intro := _OPENING.match(phrase)):
            return ""
        others.append(phrase[intro.end() :])
    if others:
        return others[0] if len(others) == 1 else ""
    # Some supplied facts tag an introductory “when” as timing without
    # creating a separate event node. Require it in the duty itself.
    first, comma, _ = graph.quote(duty.spans[0]).partition(",")
    if comma and (opening := _OPENING.match(first)):
        return first[opening.end() :]
    return ""
