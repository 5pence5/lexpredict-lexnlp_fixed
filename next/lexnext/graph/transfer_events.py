# SPDX-License-Identifier: MIT
"""Read a single recipient of a document, goods or an access right."""

from __future__ import annotations

import re
from functools import cached_property
from typing import Final, NamedTuple

from .facts import Norm
from .who import Parties
from .words import stem

_VERBS: Final = (
    r"share|disclose|deliver|return|provide|submit|send|grant|assign|transfer|"
    r"issue|supply|give|forward|furnish|ship|mail|convey|release|post"
)
_VERB: Final = re.compile(rf"\b({_VERBS})\s+", re.I)
_SUBJECT: Final = re.compile(
    rf"(?:{_VERBS}|do|does|did|will|must|may|shall|can|cannot|never|has|have|had|"
    r"fails?|failed|forgets?|forgot|refuses?|neglects?|\w+n['\u2019]t)\b",
    re.I,
)
# "Sell the fruit to Vale" can say what Vale is to receive. A question
# about what the seller must sell can also concern an unnamed buyer.
# A duty can contain the whole sentence or just the act. A duty to check
# whether someone else sent a document does not require sending it.
_COMMAND: Final = re.compile(
    r"(?:^\W*|\b(?:shall|must|may|will|can|cannot|need|required\s+to|"
    r"agrees?\s+to|undertakes?\s+to|permitted\s+to)\s+)"
    r"(?:(?:not|never|first|also|promptly|directly|immediately|duly|only)\s+){0,3}"
    rf"({_VERBS}|sell)\s+",
    re.I,
)
# Keep the object short and local to the verb. A name after "notice
# about payment to ..." identifies a payee, not a recipient of notice.
_OBJECT: Final = re.compile(
    r"(?:(?!(?:and|or|if|when|unless|after|before|upon|for|against|about|regarding|"
    r"concerning|by|from|on|in|at|with|to|due|payable|related|relating|pursuant|"
    r"subject|according|response|consent|payment|payments|delivery|loan)\b)"
    r"[\w'\u2019-]+\s+){0,12}(?P<prep>to|with)\s+",
    re.I,
)
_BREAK: Final = re.compile(
    r"\s*(?:$|[?!.,;:)]|(?:in|on|by|for|within|before|after|under|when|upon|"
    r"at|as|if|unless|directly|immediately|promptly|each|every|late)\b)",
    re.I,
)
_JOINT: Final = re.compile(r"\s*,?\s*(?:&|(?:and|or)\b)", re.I)
_DATIVE: Final = frozenset(
    {"send", "give", "issue", "grant", "assign", "forward", "mail", "post", "ship"}
)
_ITEM: Final = re.compile(r"\s+(?:an?|the|all|any|its|our|each|their|access|notice)\b", re.I)
_DESTINATION: Final = re.compile(r"\s+(?:to|with)\s+", re.I)


def include_recipient(text: str, end: int, limit: int) -> int:
    """Include 'to Elm' immediately after the action, inside the same quotation."""
    return limit if _DESTINATION.match(text, end, limit) else end


def addressed(text: str) -> bool:
    """Check for 'send ... to' and 'share ... with' before resolving short names."""
    return any(_OBJECT.match(text, m.end()) for m in _VERB.finditer(text))


class Recipient(NamedTuple):
    """A transfer and the name receiving it, or None if the name is unclear."""

    verb: str
    name: str | None


def read(text: str, known: str, *, command: bool = False) -> Recipient | None:
    """Read 'send X to Y', 'share X with Y' and 'give Y the X'."""
    # In "Grant shall send the report to Vale" the first apparent
    # transfer verb is a party name. Look for an actual destination.
    for verb in (_COMMAND if command else _VERB).finditer(text):
        if not command and _SUBJECT.match(text, verb.end()) and re.fullmatch(known, verb[1], re.I):
            continue
        if found := _destination(text, verb, known):
            return found
    return None


def _destination(text: str, verb: re.Match[str], known: str) -> Recipient | None:
    act = verb[1].lower()
    obj = _OBJECT.match(text, verb.end())
    prep = "with" if act == "share" else "to"
    indirect = bool(obj and obj["prep"].lower() == prep)
    start = obj.end() if obj and indirect else verb.end()
    name = re.compile(rf"(?:the\s+)?({known or r'(?!)'}|(?-i:us|me|them|him|her))(?![\w-])", re.I)
    if not (party := name.match(text, start)):
        return None
    end = party.end()
    if not indirect:
        if act in {"provide", "supply", "furnish"}:
            if not re.match(r"\s+with\b", text[end:], re.I):
                return None
        elif act not in _DATIVE or not (_ITEM.match(text, end) or _BREAK.match(text, end)):
            return None
    if _JOINT.match(text, end) or (
        (comma := re.compile(r"\s*,\s*").match(text, end)) and name.match(text, comma.end())
    ):
        return Recipient(act, None)
    if indirect and not _BREAK.match(text, end):
        return Recipient(act, None)  # "to Vega's representatives" is not "to Vega".
    return Recipient(act, party[1])


class Recipients:
    """Compare a missed transfer with each command once per contract."""

    def __init__(self, text: str, parties: Parties) -> None:
        self.text, self.parties = text, parties
        self.commands: dict[str, str | None] = {}

    @cached_property
    def known(self) -> str:
        """Try the complete name before any shorter form."""
        names = sorted(self.parties.names, key=lambda name: (-len(name), name))
        return "|".join(re.escape(name).replace(r"\ ", r"\s+") for name in names)

    def missed(self, text: str, verb: str) -> str | None:
        """Require the transfer itself to be the act that was omitted."""
        if not verb or not _VERB.search(text):
            return None
        found = read(text, self.known)
        if not found or not found.name or stem(found.verb) != verb:
            return None
        return self.parties.lookup(found.name)

    def command(self, duty: Norm) -> str | None:
        """Read the recipient in the command, excluding any condition before the actor."""
        if duty.id not in self.commands:
            start, end = duty.action or duty.range
            if duty.action:
                end = include_recipient(self.text, end, duty.end)
            elif duty.bearer and start <= duty.bearer[1] < end:
                start = duty.bearer[1]
            found = read(self.text[start:end], self.known, command=True)
            self.commands[duty.id] = (
                self.parties.lookup(found.name) if found and found.name else None
            )
        return self.commands[duty.id]
