# SPDX-License-Identifier: MIT
"""Everyday words for the things contracts say, as groups of rough synonyms.

Written for this package. Each line is one idea; a question that uses one word of
a line can find a duty that uses another.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Set
from typing import Final

from .words import content, stem

_GROUPS: Final = """
pay settle bill invoice sum payment
bill invoice
price charge fee cost rate
end terminate terminates finish cancel quit expire exit walk leave
late slow slip delay overdue miss
confidential secret leak disclose divulge private confidence
cap ceiling limit most maximum exceed liability liable
fix repair correct mend remedy replace
bug fault defect error problem crack flaw
tell notify inform notice hear acknowledge alert
hand transfer assign novate
subcontract delegate outsource
insurance cover policy insured
install deploy setup
increase raise rise up uplift higher
refund reimburse credit money compensate
deliver ship delivery send supply arrive
inspect check test examine audit review
keep retain hold store
record log document file
use access
copy duplicate
report statement account update
lose loss damage harm
buy purchase order
sell resell
stop suspend halt pause
poach hire solicit recruit employ
announce publicity press public
destroy delete erase shred
borrow loan lend advance draw
rent lease premises building
tenant occupier
landlord owner
certificate cert
interest
staff personnel people team employee worker
penalty damages fine punish
work job task service
start begin commence
claim demand
allow permit let
stay remain
promise warrant guarantee warranty
visit enter attend
data information
breach break violate
logins login account credential
divide split share allocate apportion
defence defense defend
licence license licensing licences
end termination terminate expiry expiration ending cease
undertake perform carry
meet bear cover cost
modify modification alter alteration change amend
sign execute signed
permission consent approval authorisation authorization
dispute challenge disagree contest question wrong
"""


# These forms fall through the short-stem rule (e.g. "filed" would leave
# only "fil") or lose different endings. Use them to look for passages only.
# Linking a duty to a remedy needs stronger evidence. "Fixed" may describe
# a price, "rating" a score, and "using" often just introduces the means.
_INFLECTIONS: Final = """
apply applying
body bodies
box boxes
buy buying
carry carrying
cite cited citing
comply complying
copy copies
cure cured curing
deliver delivered
deny denies
duty duties
exceed exceeded
file filed filing
fix fixes fixing
give giving
hire hired hiring
identify identifying
indemnify indemnifying
justify justifying
levy levies
lose losing
make making
modify modifying
move moved moving
name named naming
notify notifying
qualify qualifying
rely relies
reply replying
satisfy satisfying
save saved saving
specify specifying
supply supplying
take taking
tax taxes taxed taxing
transfer transferred
use used
vary varies
verify verifying
vote voted voting
wire wired wiring
"""


def _build(lines: str) -> dict[str, frozenset[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for line in lines.strip().splitlines():
        ideas = {stem(word) for word in line.split()}
        for idea in ideas:
            groups[idea] |= ideas - {idea}
    return {k: frozenset(v) for k, v in groups.items()}


NEAR: Final = _build(_GROUPS + "return back give\n")
SYNONYMS: Final = _build(_GROUPS + "ask request\n")
FORMS: Final = _build(_INFLECTIONS)
RELATED: Final = SYNONYMS | {
    word: forms | SYNONYMS.get(word, frozenset()) for word, forms in FORMS.items()
}

# Read the expression before dropping small words like "give", "back" and
# "up". A duty to give notice says nothing about returning property.
_BACK: Final = re.compile(
    r"\b(?:giv(?:e[sn]?|ing)|gave|hand(?:s|ed|ing)?|bring(?:s|ing)?|brought|send(?:s|ing)?|sent)"
    r"((?:\s+(?!(?:and|or|but|if|when|to|by|from|for|back|days?|weeks?|months?|years?)\b)"
    r"[\w'\u2019-]+){0,5}?)\s+back\b(?![\s-]+(?:up|pay|orders?)\b)"
    r"|\b(?:comes?|came|coming)\s+back\b(?!\s+(?:with|on)\b)",
    re.I,
)
_PRICE: Final = r"(?:prices?|fees?|costs?|rent|rates?|charges?|premiums?|tariffs?|royalties)"
_MONEY: Final = re.compile(rf"\b{_PRICE}\b", re.I)
_DIRECTION: Final = re.compile(
    rf"\b({_PRICE})\s+(?:(?:can|may|might|could|will|would|is|are|have|has|ever|still|to)\s+){{0,3}}"
    r"(?:go(?:es|ing|ne)?|went)\s+(up|down)\b",
    re.I,
)
_PUT_UP: Final = re.compile(
    rf"\bput(?:s|ting)?\s+(?:((?:\w+\s+){{0,3}}{_PRICE})\s+up|up\s+((?:\w+\s+){{0,3}}{_PRICE}))\b",
    re.I,
)
_REPAIR: Final = re.compile(
    r"\b(?:bug|defect|fault|error|issue|problem|leak|crack|machine|device|vehicle|damage|equipment)s?\b",
    re.I,
)
_FIXED: Final = re.compile(
    r"\bfixed\b(?=\s*(?:$|[?.!,;]|(?:by|within|before|after|in|on|under|and|or)\b))", re.I
)


def wording(text: str) -> str:
    """Read everyday expressions in a working copy, keeping the original quotes intact."""
    lower = text.lower()
    if "back" in lower:
        text = _BACK.sub(r"return\1", text)
    if "up" in lower or "down" in lower:
        text = _PUT_UP.sub(r"increase \1\2", text)
        text = _DIRECTION.sub(
            lambda m: m[1] + (" increase" if m[2].lower() == "up" else " reduce"), text
        )
    if "fixed" in lower and _REPAIR.search(text) and not _MONEY.search(text):
        text = _FIXED.sub("fix", text)
    return text


def subject(text: str) -> set[str]:
    """Words to index for a question, independent of the graph builder's word list."""
    return content(wording(text))


def matching_positions(by_word: Mapping[str, list[int]], topic: Set[str]) -> list[int]:
    """Which passages or duties mention a topic word or an alternative, in source order."""
    found: set[int] = set()
    for word in topic:
        found.update(by_word.get(word, ()))
        for near in RELATED.get(word, ()):
            found.update(by_word.get(near, ()))
    return sorted(found)


def mentions_act(words: Set[str], verb: str, topic: frozenset[str]) -> bool:
    """Require the act and, where given, evidence for what it concerns."""
    action = stem(verb)
    if action not in words and words.isdisjoint(RELATED.get(action, ())):
        return False
    # “Store the records” and “store the tools” are distinct permissions.
    other = topic - {action}
    return not other or any(w in words or not words.isdisjoint(RELATED.get(w, ())) for w in other)


def widen(words: set[str]) -> dict[str, frozenset[str]]:
    """Each word with the words that can stand in for it."""
    return {w: NEAR.get(w, frozenset()) for w in words}


__all__ = [
    "FORMS",
    "NEAR",
    "RELATED",
    "SYNONYMS",
    "content",
    "matching_positions",
    "mentions_act",
    "subject",
    "widen",
    "wording",
]
