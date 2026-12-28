# SPDX-License-Identifier: MIT
"""Read a single recipient of a document, goods or an access right."""

from __future__ import annotations

import re
from functools import cached_property
from typing import Final, NamedTuple

from . import breach_topics
from .facts import Norm
from .who import Parties
from .words import STOP, stem

_PAST: Final = {
    "shared": "share",
    "disclosed": "disclose",
    "delivered": "deliver",
    "returned": "return",
    "provided": "provide",
    "submitted": "submit",
    "sent": "send",
    "granted": "grant",
    "assigned": "assign",
    "transferred": "transfer",
    "issued": "issue",
    "supplied": "supply",
    "given": "give",
    "forwarded": "forward",
    "furnished": "furnish",
    "shipped": "ship",
    "mailed": "mail",
    "conveyed": "convey",
    "released": "release",
    "posted": "post",
}
_VERBS: Final = "|".join(_PAST.values())
_MISSED_TRANSFER: Final = re.compile(rf"({_VERBS}|{'|'.join(_PAST)})\s+", re.I)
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
_COMPANY: Final = re.compile(
    r"([A-Z][a-z][A-Za-z]{2,}),?\s+(?i:ltd|llc|llp|plc|inc|corp|corporation|limited|incorporated)\.?"
)
_FIRST: Final = re.compile(r"(?:the\s+)?([a-z]+)", re.I)
_ARTICLE: Final = re.compile(r"\b(?:an?|the)\s+", re.I)
_WORD: Final = re.compile(r"\w+")
_NEXT_LISTED: Final = re.compile(r"\s*,\s*\w+\s+(?:and|or)\b", re.I)
# These can name an object of the transfer or a role, even when capitalised.
_COMMON: Final = re.compile(
    r"(?i:accounts?|amounts?|balances?|bills?|capital|cash|charges?|claims?|commissions?|"
    r"compensation|copies|copy|costs?|credits?|damages|debts?|delivery|demands?|deposits?|"
    r"documents?|fees?|funds?|goods|information|interest|invoices?|money|notices?|orders?|"
    r"payments?|penalt(?:y|ies)|price|principal|profits?|records?|rent|reports?|royalties|"
    r"services?|sums?|taxes|wages|agent|bank|broker|borrower|buyer|company|contractor|"
    r"customer|director|landlord|lender|manager|owner|partner|party|purchaser|seller|"
    r"supplier|tenant|trustee|vendor)"
)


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
    form = verb[1].lower()
    act = _PAST.get(form, form)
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

    @cached_property
    def _companies(self) -> dict[str, str]:
        """Require a distinctive stem belonging to just one registered name."""
        owners: dict[str, set[str]] = {}
        for p in self.parties.entries:
            for name in (p.name, *p.aliases):
                if word := _FIRST.match(name.strip()):
                    owners.setdefault(word[1].casefold(), set()).add(p.id)
        return {
            short: p.id
            for p in self.parties.entries
            if (company := _COMPANY.fullmatch(p.name))
            and p.id in self.parties.ids
            and (short := company[1]).casefold() not in STOP
            and owners[short.casefold()] == {p.id}
            and not self.parties.lookup(short)
            and not _COMMON.fullmatch(short)
        }

    def names_at(self, text: str, start: int) -> tuple[str, dict[str, str]]:
        """Allow a shorter recipient name only at its explicit mention.

        A reconstructed failure may have different wording. Even a literal
        quotation can contain two copies of a name, only one of them tagged.
        In either case stay with the declared names.
        """
        if not self._companies or start < 0 or not self.text.startswith(text, start):
            return self.known, {}
        end = start + len(text)
        candidates = {
            short: (a, b, owner)
            for a, b, owner in self.parties.named_in(start, end)
            if self._companies.get(short := self.text[a:b]) == owner
        }
        if not candidates:
            return self.known, {}
        # Read a long passage once, even if the same name occurs many times.
        names = {short.casefold() for short in candidates}
        positions: dict[str, int] = {}
        for word in _WORD.finditer(self.text, start, end):
            key = word[0].casefold()
            if key in names:
                positions[key] = -1 if key in positions else word.start()
        last = start + len(text.rstrip())
        articles = {m.end() for m in _ARTICLE.finditer(self.text, start, end)}
        local: dict[str, str] = {}
        for short, (a, b, owner) in candidates.items():
            if positions.get(short.casefold()) != a or a in articles:
                continue
            # An action may stop at "Arden" inside "Arden's agent" or
            # "Arden and Pike". Check what follows in the original text.
            if b == last and (
                _JOINT.match(self.text, b)
                or _NEXT_LISTED.match(self.text, b)
                or not (_BREAK.match(self.text, b) or _ITEM.match(self.text, b))
            ):
                continue
            local[short] = owner
        known = "|".join((self.known, *local)) if local else self.known
        return known, local

    def missed(self, text: str, verb: str, start: int) -> str | None:
        """Require the transfer itself to be the act that was omitted."""
        if (
            not verb
            or (pos := breach_topics.missed_position(text)) is None
            or not (act := _MISSED_TRANSFER.match(text, pos))
            or stem(act[1]) != verb
        ):
            return None
        known, local = self.names_at(text, start)
        found = _destination(text, act, known)
        if not found or not found.name:
            return None
        return self.parties.lookup(found.name) or local.get(found.name)

    def command(self, duty: Norm) -> str | None:
        """Read the recipient in the command, excluding any condition before the actor."""
        if duty.id not in self.commands:
            start, end = duty.action or duty.range
            if duty.action:
                end = include_recipient(self.text, end, duty.end)
            elif duty.bearer and start <= duty.bearer[1] < end:
                start = duty.bearer[1]
            text = self.text[start:end]
            known, local = self.names_at(text, start)
            found = read(text, known, command=True)
            party = None
            if found and found.name:
                party = self.parties.lookup(found.name) or local.get(found.name)
            self.commands[duty.id] = party
        return self.commands[duty.id]
