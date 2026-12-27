# SPDX-License-Identifier: MIT
"""Keep a missed signature with the actor and document actually named."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from . import signature_events
from .facts import Norm, Range
from .who import Parties

_LEAD: Final = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*[.)]?|\([a-z0-9]+\))\s+)?"
    r"(?:in\s+the\s+event\s+that\s+)?",
    re.I,
)
_SIGN: Final = re.compile(r"\b(?:sign(?:s|ed)?|execute[sd]?)\b", re.I)
_COMMAND: Final = re.compile(
    r"^\s*(?:(?:shall|must|will|agrees?\s+to)\s+)?(?:promptly\s+)?(?P<act>sign|execute)\s+", re.I
)
_JOIN: Final = re.compile(r"\b(?:and|or)\b", re.I)
_UNLESS: Final = re.compile(r"unless\b", re.I)
_NEXT_ITEM: Final = re.compile(r"\.\s*\n\s*(?:\d+(?:\.\d+)*[.)]?|\([a-z0-9]+\))\s*$", re.I)


def _literal(action: str) -> str:
    """Keep the whole unclassified act, including 'execute work under this Agreement'."""
    words = " ".join(action.casefold().split()).rstrip(" .,;")
    return re.sub(r"\bunder this (agreement|contract)\b", r"under the \1", words)


@dataclass(frozen=True, slots=True)
class Signature:
    """An empty object and wording mean a nested or unresolved event."""

    document: str | None = None
    wording: str = ""
    combined: bool = False
    signer: str | None = None

    def matches(self, text: str, norm: Norm, parties: tuple[str, ...]) -> bool:
        """Accept a positive instruction to sign this document, never to send a signed copy."""
        if (
            norm.kind != "obligation"
            or not (self.document or self.wording)
            or (self.signer and self.signer not in parties)
        ):
            return False
        if norm.action:
            action = text[slice(*norm.action)]
            end = norm.action[1]
        elif norm.bearer and norm.start <= norm.bearer[1] < norm.end:
            action = text[norm.bearer[1] : norm.end]
            end = norm.end
        else:
            return False
        if self.document:
            # A clipped 'sign the contract' could continue 'amendment'.
            return (
                signature_events.direct(action) == self.document
                and signature_events.direct(action + text[end : end + 40]) == self.document
                and not signature_events.several(action)
            )
        if not (command := _COMMAND.match(action)):
            return False
        return _literal(action[command.start("act") :]) == self.wording


def crosses_item(text: str, norm: Norm, where: Range) -> bool:
    """Reject a suffix attached across the start of the following numbered item."""
    return bool(
        norm.action
        and norm.action[0] < where[0]
        and _NEXT_ITEM.search(text, norm.action[0], where[0])
    )


def read(text: str, where: Range, parties: Parties, known: str) -> Signature:
    """Require the leading actor to be the one who failed to sign.

    In 'Orla reports that Pike failed to sign', neither the report nor the
    reporter is a signature default. A missed signature on a deed, order or
    other unclassified item still admits a literal match.
    """
    said = _LEAD.sub("", text[slice(*where)], count=1)
    if not (failure := signature_events.omission(said)):
        return Signature()
    actor = signature_events.actor(said, known)
    signer = parties.lookup(actor["name"]) if actor else None
    if not actor:
        # A short name can be an explicit mention here without being an
        # unambiguous alias everywhere in this contract.
        start = where[1] - len(said)
        local = parties.named_in(start, start + failure.start())
        if len(local) == 1:
            a, b, signer = local[0]
            known = re.escape(text[a:b])
            actor = signature_events.actor(said, known)
    if (
        not actor
        or actor.end() != failure.start()
        or _UNLESS.match(said)
        or signature_events.several(said)
        or not (verb := _SIGN.search(failure[0]))
    ):
        return Signature()
    document = signature_events.event(said, known, missed=True)
    if document:
        extended = said + text[where[1] : where[1] + 40]
        if signature_events.event(extended, known, missed=True) != document:
            return Signature()
        return Signature(
            document, combined=bool(_JOIN.search(said, failure.start())), signer=signer
        )
    base = "sign" if verb[0].lower().startswith("sign") else "execute"
    action = base + said[failure.start() + verb.end() :]
    return Signature(wording=_literal(action), signer=signer)
