# SPDX-License-Identifier: MIT
"""Read whose exposure a liability limit concerns before looking for amounts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

QUALIFIERS: Final = r"(?:(?:total|aggregate|cumulative|overall|maximum|entire)\s+){0,3}"
_TITLE: Final = r"([\w&.'-]+(?:,? [\w&.'-]+){0,6}?)"
_AFTER: Final = r"(?=$|[?!,.]| (?:to|for|in|under|if|on|when|from|against|arising)\b)"
_OWNER: Final = re.compile(
    rf"\b(?:most|maximum)(?: amount)?(?: that)? (?:the )?{_TITLE}"
    r" (?:can|could|will|would|may|might|must|shall|has)\b"
    rf"|\b(?:liability of|exposure of|owed by|paid by|payable by) (?:the )?{_TITLE}{_AFTER}"
    rf"|\b(?:paid|owed|payable) to {_TITLE} by (?:the )?{_TITLE}{_AFTER}"
    rf"|\b(?:liability|exposure)(?: cap| limit)? for the {_TITLE}{_AFTER}"
    rf"|^(?:the )?{_TITLE}'s? {QUALIFIERS}(?:liability|exposure)\b"
    rf"|^(?:the )?{_TITLE} (?:be )?liable\b",
    re.I,
)
_PAYS: Final = re.compile(
    rf"^what (?:the )?{_TITLE} (?:pays?|owes?|can|could|will|would|may|might|must|shall|has"
    r"|(?:is|are) liable to pay)\b",
    re.I,
)
SHARED: Final = re.compile(
    r"(?:anyone|anybody|everyone|everybody|(?:a|any|each|every|either|neither|no) party"
    r"|(?:(?:both|all) )?parties)"
)
SPEAKER: Final = frozenset({"we", "us", "our", "i", "me", "my"})


def _plain(text: str) -> str:
    return " ".join(text.lower().replace("\u2019", "'").split())


def owner(question: str, known: str) -> str | None:
    """Keep the owner in “the upper limit on the Buyer's liability to the Seller”."""
    plain = _plain(question)
    plain = re.sub(r"^(?:what(?:'s| is)|how much is) (?:the )?", "", plain)
    plain, limited = re.subn(r"^(?:cap|(?:upper )?limit|ceiling) on (?:the )?", "", plain)
    match = _PAYS.match(plain) if limited else None
    if not match:
        match = _OWNER.search(plain)
    if not match or not match.lastindex:
        return None
    key = match[match.lastindex]
    # “For” and commas can be part of a longer registered company name.
    if known:
        start = match.start(match.lastindex)
        full = re.match(rf"{known}(?!\w)", plain[start:], re.I)
        if full and len(full[0]) > len(key):
            key = full[0]
    return key.removeprefix("the ")


# A limit on liability to Pike is different from Pike's own liability.
_TO: Final = re.compile(
    rf"\b(?:(?:liabilit(?:y|ies)|exposure)(?: of {_TITLE})?|liable) to (?!pay\b)"
)
_DEBT_TO: Final = re.compile(rf"\b(?:paid|owed|payable)(?: by {_TITLE})? to ")
_CEILING: Final = re.compile(r"\b(?:most|(?:cap|(?:upper )?limit|ceiling) on what)\b")
_PAYS_TO: Final = re.compile(
    r"\b(?:pays?|owes?)(?: out)? "
    r"(?P<to>(?:(?:in |as )?(?:damages|compensation|fees?) )?to )?"
)
_NO_RECIPIENT: Final = re.compile(
    r"^(?:$|[?!.,£€$\d]|(?:out|in|for|by|under|as|at|on|during|after|before|per|within|"
    r"if|when|upon|each|every|damages|compensation|fees?|annually|altogether|overall)\b)"
)
_END: Final = re.compile(
    r"^\s*(?:$|[?!.;]|(?:,\s*)?(?:in|under|on|with|for|by|during|after|before|per|within|if|when|"
    r"arising|at|from|upon|is|are|will|can|must|shall|does|may|cannot|should|would|"
    r"whether|including|excluding|subject|limited|capped|exceeds?)\b)"
)
_ALL: Final = r"(?:neither|either|each|every|both|all|no)\s+part(?:y|ies)"
GENERAL: Final = re.compile(
    rf"\b(?:{_ALL}(?:['\u2019]s?)?(?:\s+\w+){{0,4}}\s+(?:liable|liability)|liability\s+of\s+{_ALL})\b",
    re.I,
)


def recipient(
    text: str,
    names: Mapping[str, str | None],
    known: str,
    *,
    asked_by: str | None = None,
    statement: bool = False,
) -> tuple[str | None, bool]:
    """Return the recipient, and whether a stated one could not be identified."""
    plain = _plain(text)
    head = _TO.search(plain)
    if not head and not statement:
        head = _DEBT_TO.search(plain)
    if head:
        if head[1]:
            owner = head[1].removeprefix("the ")
            if owner not in names and not SHARED.fullmatch(owner):
                # “Liability of Orla for damage to Pike” can describe the damage.
                return None, True
        tail = plain[head.end() :]
        if _TO.search(tail):
            return None, True
    elif (
        not statement
        and (limit := _CEILING.search(plain))
        and (pay := _PAYS_TO.search(plain, limit.end()))
    ):
        tail = plain[pay.end() :]
        if not pay["to"] and _NO_RECIPIENT.match(tail):
            return None, False
    else:
        return None, False
    name = re.match(rf"(?:the )?({known or r'(?!)'}|us|me)(?!\w|'s)", tail, re.I)
    if not name or not _END.match(tail[name.end() :]):
        return None, True
    party = asked_by if name[1] in {"us", "me"} else names.get(name[1])
    return party, not party
