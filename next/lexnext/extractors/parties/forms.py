# SPDX-License-Identifier: MIT
# ruff: noqa: PLR0915, RUF001 - quotes as contracts print them, and one long reading

"""Finding the parties of forms and templates that never name them.

A standard note says "Borrower must pay Lender" and leaves the names to blanks. The
parties are then the roles that the text gives duties and rights to.
"""

from __future__ import annotations

import re

from .bodies import body_kind, is_body
from .introduction import Draft, clean
from .names import read_name
from .records import Alias
from .roles import is_role, only_role

_ACTOR = re.compile(
    r"(?<![\w“\"])(?:(?:[Tt]he|THE|[Ee]ach|[Ii]f|[Tt]hat)\s+)?(?P<role>[A-Z][A-Za-z\-]{1,60}(?:\s[A-Z][A-Za-z\-]{1,60})?)\s+"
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
        "claimant",
        "association",
        "lead",
    ]
)
_NOT_INITIALS = frozenset(["VAT", "GDPR", "TUPE", "FOIA", "DPA"])
_MORE = frozenset(
    ["secretary", "council", "seller", "applicant", "grantee", "recipient", "collaborator"]
)


# The same act by a role in small letters: "the landlord must".
_PLAIN_ACTOR = re.compile(
    r"(?<!\w)(?i:the|each|a|an|any)\s+(?P<role>[a-z][a-z\-]+(?:\s[a-z][a-z\-]+)?)(?:\(s\))?\s+"
    r"(?:shall|must|will|agrees?|undertakes?|may\s+not|is\s+(?:required|responsible|liable))\b"
)
_PLAIN = frozenset(
    "landlord tenant applicant grantee recipient licensee licensor borrower lender supplier "  # noqa: SIM905
    "contractor customer buyer seller purchaser consultant grantor lessee lessor guarantor "
    "employer employee provider council bidder owner operator agent".split()
)
# "[local authority's name]", "[insert name of the Tenant]"
_BRACKET = re.compile(
    r"[\[(]\s*(?i:insert\s+)?(?i:(?:full\s+)?name\s+of\s+)?(?i:the\s+)?(?P<who>[A-Za-z/]+(?:\s[a-z]+){0,2}?)"
    r"(?:['\u2019]s?)?(?P<name>\s+(?i:(?:full\s+)?name))?\s*[\])]"
)
_ORGANISATION = re.compile(
    r"(?i)(?:\w+\s)?(?:authority|agency|council|company|charity|school|organi[sz]ation|university|"
    r"trust|hospital|practice)$"
)
_BODY_ACTOR = re.compile(
    r"(?<![\w.])(?P<name>[A-Z][A-Za-z\-]{0,60}(?:\s(?:of\s|for\s|and\s)?[A-Z][A-Za-z\-]{0,60}){0,4})\s+"
    r"(?:(?:hereby|also|further)\s+)?(?:shall|will|must|may|agrees?|undertakes?|reserves|grants?|permits|"
    r"is\s+(?:not\s+)?(?:required|entitled|responsible|liable|obliged))\b"
)
_MEANS = (
    r"[\"\u201c\u201d]\s*(?:the\s+)?{0}\s*[\"\u201c\u201d]\s*,?\s+(?:shall\s+)?means?\s+(?:the\s+)?"
)
_YOU = re.compile(
    r"\b[Yy]ou\s+(?:shall|must|will|agree|undertake|are\s+(?:required|responsible))\b"
)
_YOU_THE = re.compile(
    r"\b[Yy]ou,\s+the\s+(?P<a>[a-z]{4,14}),|[“\"‘'][Yy]ou[”\"’'][^.;]{0,60}?\bmeans?\s+(?:the\s+)?(?P<b>[a-z]{4,14})\b"
)
_NATIONS = re.compile(r"(?i)\b(?:commission|court|auditors?|audit|parliament|assembly)\b")


_THROUGH = re.compile(
    r"\b[Tt]he\s+((?:United\s+States|UNITED\s+STATES)(?:\s+(?:of|OF)\s+(?:America|AMERICA))?),?\s+"
    r"acting\s+(?:by\s+and\s+)?through\b"
)


# "By booking a room with Alder Town Council you are agreeing ..."
_BOOKED_WITH = re.compile(
    r"\bBy\s+[a-z]+ing\b[^.;\n]{0,80}?\bwith\s+(?i:the\s+)?(?=[A-Z][^.;\n]{3,80}?,?\s+you\b)"
)


def booked_with(text: str) -> Draft | None:
    """Return the body that the reader deals with by booking or applying."""
    match = _BOOKED_WITH.search(text, 0, min(len(text), 3000))
    span = read_name(text, match.end(), min(len(text), match.end() + 160)) if match else None
    name = clean(text[slice(*span)]) if span else ""
    if span and is_body(name) and not only_role(name):
        return Draft(name, *span, kind=body_kind(name), source="form")
    return None


def _body_parties(text: str, least: int = 3) -> list[Draft]:
    """Return the public bodies that the text gives duties to, for example "AHA shall"."""
    if through := _THROUGH.search(text, 0, min(len(text), 4000)):
        return [Draft(clean(through[1]), *through.span(1), kind="government", source="form")]
    if host := booked_with(text):
        return [host]
    counts: dict[str, int] = {}
    for match in _BODY_ACTOR.finditer(text):
        name = re.sub(r"^(?:The|If|Where|That|When|Each)\s+", "", clean(match["name"]))
        counts[name] = counts.get(name, 0) + 1
    out: list[Draft] = []
    top = max((n for k, n in counts.items() if is_body(k) or k.isupper()), default=0)
    if re.search(r"\bbetween\s+(?:the\s+)?Secretary\s+of\s+State\s+and\b", text) or re.search(
        r"\bSecretary\s+of\s+State(?:\s+for\s[^.;]{3,60}?)?\s(?:lays|sets)\s+(?:down|out)\b", text
    ):
        counts["Secretary of State"] = max(top, least, counts.get("Secretary of State", 0))
    states = re.findall(
        r"\b[Tt]he\s+(United\s+States)\s+(?:shall|will|may|must|is|becomes)\s", text
    )
    if len(states) >= 2:
        counts["United States"] = max(top, least)
    for name, count in counts.items():
        initials = re.fullmatch(r"[A-Z]{3,6}", name)
        minister = name == "Secretary of State"
        if count < max(least, top / 4) or not (
            initials or is_body(name) or name == "United States"
        ):
            continue
        if is_role(name) and not minister and name != "United States":
            continue
        if " " not in name and not initials:
            continue  # "the Service"
        if _NATIONS.search(name) or (initials and name in _NOT_INITIALS):
            continue
        defined = re.search(_MEANS.format(re.escape(name)), text)
        span = read_name(text, defined.end(), len(text)) if defined else None
        words = r"\W+(?:(?:of|and|for|the)\s+)*".join(rf"{c}[\w\-]*" for c in name)
        if initials and defined and (full := re.compile(words).match(text, defined.end())):
            span = full.span()
        if minister and (field := re.search(r"Secretary\s+of\s+State\s+for\s+[A-Z]", text)):
            span = read_name(text, field.start(), len(text))
        before = re.search(rf"\(\s*(?:the\s+)?[\"\u201c]?{re.escape(name)}[\"\u201d]?\s*\)", text)
        if initials and not span and before:
            # "the Animal Health Agency (AHA)": as many words as there are letters.
            head = text[max(0, before.start() - 120) : before.start()].rstrip()
            if full := re.search(rf"\b{words}$", head):
                at = text.index(full[0], max(0, before.start() - 120))
                span = at, at + len(full[0])
        first = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
        if initials and not span and not defined:
            continue
        if span is None and first:
            span = first.span()
        if span is None:
            continue
        full_name = clean(text[slice(*span)])
        draft = Draft(full_name, *span, kind=body_kind(full_name), source="form")
        if full_name != name and first:
            draft.aliases.append(Alias(name, *first.span(), False))
        out.append(draft)
    return out


_PRINTED = re.compile(
    r"(?i:\bbetween)\s*:\s*\n(?P<lines>(?:\s*(?:The\s+)?[A-Z][A-Za-z]+(?:\s[A-Za-z]+){0,3}"
    r"(?:\s*\([^()\n]{1,40}\))?[ \t:_]*(?:\n|$)){2,8})"
)


# "OWNER (Name and Address):"
_NAME_FIELD = re.compile(
    r"(?m)^[ \t]*([A-Z]{4,20})(?:/[A-Z]+)?\s?\((?i:full\s+)?(?i:name)\b[^()\n]{0,60}\)\s*:"
)


# "Customer name: ABN: Contact name:", an order form with nothing filled in
_EMPTY_NAME = re.compile(
    r"\b(?P<role>[A-Z][a-z]{3,16})(?:['’]s)?\s+(?i:name)\s*:\s*(?=$|\n|_|\.{3}|[\[<|]|[A-Z][A-Za-z/]*(?:\s[a-z]+){0,2}\s*:)"
)


def _name_fields(text: str) -> list[Draft]:
    """Read the roles of a form with an empty field for the name of each party."""
    out: dict[str, Draft] = {}
    for match in _EMPTY_NAME.finditer(text):
        role = match["role"]
        if is_role(role) and role not in out:
            label = Alias(role, *match.span("role"), True)
            out[role] = Draft(
                None, label.start, label.end, kind="other", aliases=[label], source="form"
            )
    return list(out.values()) if 2 <= len(out) <= 4 else []


def _printed_roles(text: str) -> list[Draft]:
    """Read "This agreement is between:" with one role on each line and space for the name."""
    fields = [m for m in _NAME_FIELD.finditer(text, 0, min(len(text), 6000)) if is_role(m[1])]
    fields = list({m[1]: m for m in reversed(fields)}.values())[::-1]
    if 2 <= len(fields) <= 8:
        return [
            Draft(
                None,
                m.start(1),
                m.end(1),
                kind="other",
                aliases=[
                    Alias(m[1], m.start(1), m.end(1), True),
                    Alias(m[1].capitalize(), m.start(1), m.end(1), True),
                ],
                source="form",
            )
            for m in fields
        ]
    if named := _name_fields(text):
        return named
    match = _PRINTED.search(text, 0, min(len(text), 4000))
    if match is None:
        return []
    out = []
    for line in re.compile(r"(?:The\s+)?([A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)[^\n]*").finditer(
        text, *match.span("lines")
    ):
        if not is_role(line[1]):
            break
        aliases = [Alias(line[1], *line.span(1), True)]
        if plain := re.search(rf"(?<!\w){re.escape(line[1].lower())}(?!\w)", text):
            aliases.append(Alias(plain[0], *plain.span(), True))
        out.append(Draft(None, *line.span(1), kind="other", aliases=aliases, source="form"))
    return out if len(out) >= 2 else []


def _bracket_parties(text: str) -> list[Draft]:
    """Return the parties of a template that writes "[authority's name]" for each."""
    seen: dict[str, list[re.Match[str]]] = {}
    for match in _BRACKET.finditer(text):
        who = match["who"].lower()
        known = is_role(who) or _ORGANISATION.fullmatch(who)
        if match["name"] or (known and match[0][0] == "["):
            seen.setdefault(who, []).append(match)
    out = []
    for matches in seen.values():
        if len(matches) < 3 or not (any(m["name"] for m in matches) or matches[0][0][0] == "["):
            continue
        label = Alias(matches[0]["who"], *matches[0].span("who"), True)
        aliases = [label]
        for match in matches:
            if match[0] not in {a.text for a in aliases}:
                aliases.append(Alias(match[0], match.start(), match.end(), False))
        out.append(
            Draft(None, label.start, label.end, aliases=aliases, kind="other", source="form")
        )
    return out if len(out) >= 2 else []


_LABELLED = re.compile(r"\([\"\u201c]?the\s+([A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)[\"\u201d]?\)")


def _longer_role(text: str, key: str) -> str | None:
    """Return "Local Authority" for "authority" when that is what the text nearly always says."""
    if " " in key:
        return None
    uses = [m[1] for m in re.finditer(rf"(?i)(\w+)\s+{re.escape(key)}(?!\w)", text)]
    words = {w for w in uses if w[0].isupper() and w.lower() not in _SMALL and w.isalpha()}
    for word in sorted(words, key=lambda w: -uses.count(w)):
        same = [u for u in uses if u.lower() == word.lower()]
        if len(same) >= 4 and len(same) >= 0.6 * len(uses):
            return f"{word} {key.title()}"
    return None


_SMALL = frozenset(
    "the a an each any that this such if no to by of for and or other every either".split()  # noqa: SIM905
)


def role_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Return a record without a name for each role that acts, when ``drafts`` has under two."""
    if any(d.name and not any(a.is_role for a in d.aliases) for d in drafts):
        return []  # the party already named may be any of the roles
    if not drafts and (template := _bracket_parties(text)):
        return template
    known = {a.text.lower().rstrip("s") for d in drafts for a in d.aliases}
    known |= {d.name.lower() for d in drafts if d.name}
    labelled = {m[1].lower().rstrip("s") for m in _LABELLED.finditer(text, 0, min(len(text), 5000))}
    counts: dict[str, int] = {}
    small: set[str] = set()
    for match in _ACTOR.finditer(text):
        role = re.sub(
            r"^(?:The|THE|Each|If|That|Any|No|Neither|Such|Every|Either)\s", "", match["role"]
        )
        key = role.lower().rstrip("s")
        last = key.rsplit(" ", 1)[-1]
        if key == "united state" or key.startswith(("future ", "new ", "returning ")):
            continue
        if (last in _OUTSIDERS and key not in labelled) or not (is_role(role) or last in _MORE):
            continue
        counts[key] = counts.get(key, 0) + 1
    for match in _PLAIN_ACTOR.finditer(text):
        key = match["role"].rsplit(" ", 1)[-1].rstrip("s")
        if key in _PLAIN:
            small.add(key)
            counts[key] = counts.get(key, 0) + 1
    if not drafts and (printed := _printed_roles(text)):
        return printed
    bodies = _body_parties(text) if not drafts else []
    reader = _YOU.search(text) if len(_YOU.findall(text)) >= 3 and not drafts else None
    if reader and not bodies:  # a body writes to one reader, who is the other side
        bodies = sorted(_body_parties(text, 2), key=lambda d: -text.count(d.name or ""))[:1]
    top = max(counts.values(), default=0)
    keys = [
        k
        for k, n in counts.items()
        if k not in known and ((n >= 3 and n >= top / 8) or (n >= 2 and k in labelled))
    ]
    keys = [k for k in keys if not any(k != o and k.endswith(" " + o) for o in keys)]
    if reader and len(bodies) == 1 and not keys:
        label = Alias("you", reader.start(), reader.start() + 3, False)
        side = Draft(None, label.start, label.end, aliases=[label], kind="other", source="form")
        if named := _YOU_THE.search(text):
            role = named["a"] or named["b"]
            if is_role(role):
                at = named.start("a") if named["a"] else named.start("b")
                side.aliases.append(Alias(role, at, at + len(role), True))
        return sorted([*bodies, side], key=lambda d: d.start)
    if len(keys) + len(drafts) + len(bodies) < 2:
        return []
    if drafts:  # one side is named, so the most active role is the other
        most = max(keys, key=lambda k: counts[k])
        keys = [k for k in keys if k == most or k in labelled]
    found: list[Draft] = []
    for short in keys:
        key = (_longer_role(text, short) or short).lower()
        first = re.search(rf"(?<!\w){re.escape(key)}(?:s)?(?!\w)", text, re.I)
        capital = re.search(rf"(?<!\w){re.escape(key.title())}(?!\w)", text) or first
        if capital:
            alias = Alias(capital[0], capital.start(), capital.end(), True)
            draft = Draft(
                None, alias.start, alias.end, aliases=[alias], kind="other", source="form"
            )
            plain = re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text)
            if short in small and plain and alias.text != key:
                draft.aliases.append(Alias(key, *plain.span(), True))
            found.append(draft)
    if len(found) == 1 and bodies and reader:
        found[0].aliases.append(Alias("you", reader.start(), reader.start() + 3, False))
    return sorted([*bodies, *found], key=lambda d: d.start)
