# SPDX-License-Identifier: MIT
"""Read whose exposure a liability limit concerns before looking for amounts."""

from __future__ import annotations

import re
from typing import Final

QUALIFIERS: Final = r"(?:(?:total|aggregate|cumulative|overall|maximum|entire)\s+){0,3}"
_TITLE: Final = r"([\w&.'-]+(?:,? [\w&.'-]+){0,6}?)"
_AFTER: Final = r"(?=$|[?!,.]| (?:to|for|in|under|if|on|when|from|against|arising)\b)"
_OWNER: Final = re.compile(
    rf"\b(?:most|maximum)(?: amount)?(?: that)? (?:the )?{_TITLE}"
    r" (?:can|could|will|would|may|might|must|shall|has)\b"
    rf"|\b(?:liability of|exposure of|owed by|paid by) (?:the )?{_TITLE}{_AFTER}"
    rf"|\b(?:liability|exposure)(?: cap| limit)? for the {_TITLE}{_AFTER}"
    rf"|^(?:the )?{_TITLE}'s? {QUALIFIERS}(?:liability|exposure)\b"
    rf"|^(?:the )?{_TITLE} (?:be )?liable\b",
    re.I,
)
_PAYS: Final = re.compile(
    rf"^what (?:the )?{_TITLE} (?:pays?|owes?|can|could|will|would|may|might|must|shall|has)\b",
    re.I,
)
SHARED: Final = re.compile(
    r"(?:anyone|anybody|everyone|everybody|(?:a|any|each|every|either|neither|no) party"
    r"|(?:(?:both|all) )?parties)"
)
SPEAKER: Final = frozenset({"we", "us", "our", "i", "me", "my"})


def owner(question: str, known: str) -> str | None:
    """Keep the owner in “the upper limit on the Buyer's liability to the Seller”."""
    plain = " ".join(question.lower().replace("\u2019", "'").split())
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
