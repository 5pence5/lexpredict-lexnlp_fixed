# SPDX-License-Identifier: MIT
"""Find a service together with the words that say how it is charged."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final, Literal, NamedTuple

from .model import ContractGraph, Node
from .words import stem

COST: Final = "check what the price includes"

# Keep the whole description. A promise of minor updates does not by itself
# answer a question about major upgrades, and an update report is not an update.
_ARTICLE: Final = r"(?:(?:the|any|an?|each|all|our|my|its|such)\s+)?"
_MODIFIER: Final = (
    r"(?:security|software|system|product|hardware|web|cloud|server|database|data|"
    r"scheduled|routine|regular|technical|customer|on-?site|remote|annual|monthly|"
    r"emergency|extended|basic|standard|minor|major|priority|premium|replacement)"
)
_SERVICE: Final = (
    r"(?:updates?|upgrades?|patch(?:es)?|fix(?:es)?|backups?|hosting|storage|"
    r"installation|support|maintenance|training|assistance|delivery|shipping|"
    r"repairs?|replacements?|parts?|servic(?:e|es))"
)
CUE: Final = re.compile(rf"\b{_SERVICE}\b", re.I)
_ITEM: Final = rf"{_ARTICLE}(?P<item>(?:{_MODIFIER}\s+){{0,3}}{_SERVICE}(?:\s+services?)?)\b"
_ACTOR: Final = r"(?P<customer>(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,4}?)"
_EXTRA: Final = r"(?:extra|separately|(?:an?\s+)?(?:extra|additional|separate)\s+(?:charge|fee))"
_PAY: Final = (
    rf"(?:do|does|will|must|shall)\s+{_ACTOR}\s+"
    r"(?:(?:need|have)\s+to\s+)?pay"
)
_INCLUDED: Final = re.compile(
    rf"(?:are|is)\s+{_ITEM}\s+(?:free(?:\s+of\s+charge)?|included(?:\s+in\s+"
    r"(?:the\s+)?(?:(?:annual|monthly|licen[cs]e|subscription|service)\s+)?"
    rf"(?:price|fees?|subscription|cost))?)(?:\s*,?\s*or\s+{_PAY}\s+{_EXTRA})?",
    re.I,
)
_PAY_FOR: Final = re.compile(rf"{_PAY}(?:\s+{_EXTRA})?\s+for\s+{_ITEM}", re.I)
_CHARGE_FOR: Final = re.compile(
    rf"(?:is\s+there\s+(?:an?\s+)?(?:(?:additional|extra|separate)\s+)?"
    rf"(?:cost|charge|fee)\s+for|how\s+much\s+extra\s+(?:is|are))\s+{_ITEM}",
    re.I,
)
_HOW_MUCH: Final = re.compile(rf"how\s+much\s+(?:do|does|will|would)\s+{_ITEM}\s+cost", re.I)
_COST_OF: Final = re.compile(
    rf"what(?:['\u2019]s|\s+is)\s+the\s+(?:price|cost|fee|charge)\s+(?:of|for)\s+{_ITEM}",
    re.I,
)


class Request(NamedTuple):
    """The customer, if named, and the service in the question."""

    customer: str | None
    item: frozenset[str]


def _description(text: str) -> frozenset[str]:
    parts = text.lower().split()
    if (
        len(parts) > 1
        and parts[-1] in {"services", "service"}
        and re.fullmatch(_SERVICE, parts[-2])
    ):
        parts.pop()
    return frozenset(map(stem, parts))


def request(text: str) -> Request | None:
    """Read a question about whether one service carries a charge."""
    text = text.rstrip(" ?!.")
    for form in (_INCLUDED, _PAY_FOR, _CHARGE_FOR, _HOW_MUCH, _COST_OF):
        if m := form.fullmatch(text):
            return Request(m.groupdict().get("customer"), _description(m["item"]))
    return None


_START: Final = r"^\W*(?:(?:must|shall|may|will|can|need|not|never|also)\s+){0,4}"
_PRICE: Final = (
    r"(?:free(?:\s+of\s+charge|(?!\s+(?:from|of)\b))|(?:at|for)\s+no\s+"
    r"(?:(?:extra|additional|further|separate)\s+)?(?:charge|cost|fee)"
    r"|without\s+(?:(?:any|an?)\s+)?(?:(?:extra|additional|further)\s+)?(?:charge|cost|fee)"
    r"|(?:at|for)\s+(?:an?\s+)?(?:(?:extra|additional|separate)\s+)?(?:fee|charge|cost)"
    r"|for\s+[$£€]\s*\d[\d.,]*|(?:as\s+part\s+of|included\s+in)\s+(?:the\s+)?"
    r"(?:(?:annual|licen[cs]e|monthly|subscription|service)\s+)?(?:fee|price|subscription))\b"
)
_TO: Final = r"(?:\s+to(?:\s+(?!(?:or|and|with|if|when|unless|for)\b)[\w-]+){1,5}?)?"
_WITH: Final = r"(?:[\w-]+(?:\s+[\w-]+){0,4}?\s+with\s+)?"
_GIVE: Final = re.compile(
    rf"{_START}(?:provide|supply|send|offer|deliver|distribute)\s+{_WITH}"
    rf"{_ITEM}{_TO}\s+{_PRICE}",
    re.I,
)
_GIVEN: Final = re.compile(
    rf"(?:^|,\s*){_ITEM}\s+(?:will|must|shall|may)\s+(?:not\s+)?be\s+"
    rf"(?:(?:provided|supplied|sent|offered|delivered|distributed){_TO}\s+{_PRICE}"
    r"|(?:charged|billed|invoiced)\s+separately\b|included\s+in\s+(?:the\s+)?"
    r"(?:(?:subscription|licen[cs]e|annual|monthly)\s+)?(?:fee|price|subscription)\b)",
    re.I,
)
_RECEIVE: Final = re.compile(rf"{_START}(?:receive|obtain|get|request)\s+{_ITEM}\s+{_PRICE}", re.I)
_FREE: Final = re.compile(
    rf"{_START}(?:(?:supply|provide|receive|deliver|offer|obtain|get|request)\s+|"
    rf"(?:be\s+)?entitled\s+to\s+)?free\s+{_ITEM}(?=\s*(?:[.;,]|$|\bto\b))",
    re.I,
)
_FOR: Final = re.compile(
    rf"{_START}(?P<act>pay|charge|bill|invoice)"
    r"(?:\s+(?!(?:for|on|if|unless|to|with|when|in|and|or|without|late|interest|damages"
    r"|penalt(?:y|ies)|fines?|refunds?|credits?|compensation|cancellation|indemnity)\b)"
    rf"[\w$£€.,-]+){{0,6}}\s+for\s+{_ITEM}"
    r"(?=\s*(?:[.;,]|$|\b(?:within|if|unless|on|in|by|under|before|after|upon|when)\b))",
    re.I,
)
_FEE: Final = re.compile(
    rf"{_START}(?P<act>pay|charge)\s+{_ITEM}\s+(?:fees?|charges?)\b"
    r"(?=\s*(?:[.;,]|$|\b(?:within|of|by|before|on|in|after|upon)\b))",
    re.I,
)


# The customer in "invoice Pike" need not be the beneficiary of the duty.
# Require the complete name and the start of a fee or the word "for".
_BILLED: Final = re.compile(
    rf"{_START}(?:invoice|bill|charge)\s+(?:the\s+)?(?P<name>[\w-]+(?:\s+[\w-]+){{0,4}}?)"
    r"(?:\s+(?:separately|extra|[$£€]\s*[\d,.]+|(?:an?\s+)?"
    r"(?:(?:additional|extra|separate)\s+)?(?:fee|charge)))?\s+for\b",
    re.I,
)


def customer_role(
    graph: ContractGraph,
    duty: Node,
    wanted: frozenset[str],
    customer: str | None,
    names: Mapping[str, str | None],
) -> Literal["bound", "owed_to", "charged"] | None:
    """Distinguish the customer paying for a service from a supplier providing it."""
    span = duty.spans[0]
    text = graph.quote(span)
    if act := duty.attrs.get("action"):
        action = graph.documents[span.doc][slice(*act)]
    else:
        bearer = duty.attrs.get("bearer")
        action = graph.documents[span.doc][bearer[1] : span.end] if bearer else text
    if hit := _FOR.match(action) or _FEE.match(action):
        holder = hit["act"].lower() == "pay"
        if not holder and customer:
            billed = _BILLED.match(action)
            if not billed or names.get(billed["name"].lower()) != customer:
                return None
            return "charged" if wanted and wanted <= _description(hit["item"]) else None
    elif hit := _GIVE.match(action) or _GIVEN.search(text):
        holder = False
    elif hit := _RECEIVE.match(action) or _FREE.match(action):
        holder = not re.match(rf"{_START}(?:supply|provide|deliver|offer)\b", action, re.I)
    else:
        return None
    if not wanted or not wanted <= _description(hit["item"]):
        return None
    return "bound" if holder else "owed_to"
