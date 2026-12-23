# SPDX-License-Identifier: MIT

"""Finding the parties of forms and templates that never name them.

A standard note says "Borrower must pay Lender" and leaves the names to blanks. The
parties are then the roles that the text gives duties and rights to.
"""

from __future__ import annotations

import re

from .introduction import Draft
from .records import Alias
from .roles import is_role

_ACTOR = re.compile(
    r"(?<![\w“\"])(?:(?:[Tt]he|THE|[Ee]ach|[Ii]f|[Tt]hat)\s+)?(?P<role>[A-Z][A-Za-z\-]+(?:\s[A-Z][A-Za-z\-]+)?)\s+"
    r"(?:(?:hereby|also|further|unconditionally|irrevocably)\s+)?"
    r"(?i:shall|will|must|may|agrees?|warrants?|represents?|acknowledges?|covenants?|undertakes?|guarantees?|grants?|promises?|permits?|is\s+(?:required|entitled|responsible|liable|obliged)|has\s+the\s+right|(?:does|is|need)\s+not)\b"
)
# Roles that a contract talks about without binding whoever holds them.
_OUTSIDERS = frozenset(
    [
        "affiliate",
        "subsidiary",
        "parent",
        "person",
        "individual",
        "user",
        "holder",
        "participant",
        "member",
        "shareholder",
        "stockholder",
        "subcontractor",
        "trustee",
        "insurer",
        "broker",
        "representative",
        "state",
        "county",
        "city",
        "court",
        "team",
        "station",
        "network",
        "plan",
        "third-party",
        "administrator",
        "beneficiary",
        "receiver",
        "undersigned",
        "association",
        "lead",
    ]
)
_MORE = frozenset(["council", "seller", "applicant", "grantee", "recipient", "collaborator"])


def role_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Return a record without a name for each role that acts, when ``drafts`` has under two."""
    if any(d.name and not any(a.is_role for a in d.aliases) for d in drafts):
        return []  # the party already named may be any of the roles
    known = {a.text.lower().rstrip("s") for d in drafts for a in d.aliases}
    known |= {d.name.lower() for d in drafts if d.name}
    counts: dict[str, int] = {}
    for match in _ACTOR.finditer(text):
        role = re.sub(
            r"^(?:The|THE|Each|If|That|Any|No|Neither|Such|Every|Either)\s", "", match["role"]
        )
        key = role.lower().rstrip("s")
        last = key.rsplit(" ", 1)[-1]
        if last in _OUTSIDERS or not (is_role(role) or last in _MORE):
            continue
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return []
    top = max(counts.values())
    keys = [k for k, n in counts.items() if n >= 3 and n >= top / 8 and k not in known]
    keys = [k for k in keys if not any(k != o and k.endswith(" " + o) for o in keys)]
    if len(keys) + len(drafts) < 2:
        return []
    if drafts:  # one side is named, so the most active role is the other
        keys = [max(keys, key=lambda k: counts[k])]
    found: list[Draft] = []
    for key in keys:
        first = re.search(rf"(?<!\w){re.escape(key)}(?:s)?(?!\w)", text, re.I)
        capital = re.search(rf"(?<!\w){re.escape(key.title())}(?!\w)", text) or first
        if capital:
            alias = Alias(capital[0], capital.start(), capital.end(), True)
            found.append(
                Draft(None, alias.start, alias.end, aliases=[alias], kind="other", source="form")
            )
    return sorted(found, key=lambda d: d.start)
