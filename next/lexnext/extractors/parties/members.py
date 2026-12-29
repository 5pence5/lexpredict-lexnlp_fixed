# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - long patterns
"""Finding who belongs to a group, such as "the States, being: New South Wales, Victoria ..."."""

from __future__ import annotations

import re
from typing import Final

from .introduction import Draft, clean, kind_of
from .names import has_form
from .roles import only_role

_KINDS: Final = (
    r"lenders|banks|guarantors|holders|noteholders|bondholders|purchasers|stockholders"
    r"|shareholders|investors|sellers|subsidiaries|members|unions|parties|institutions"
    r"|participants|partners|signatories|creditors|borrowers|grantors|obligors"
    r"|states|territories|provinces|counties|cities|councils|tribes|agencies|governments"
    r"|organi[sz]ers|organi[sz]ations|producers|exporters|companies|exchanges|trustees"
    r"|contributors|collaborators|universities|employers|respondents|defendants|plaintiffs"
)
_PLURAL: Final = re.compile(rf"(?i)(?:[\w'’/-]+\s+){{0,3}}?(?:{_KINDS})")  # noqa: RUF001
_BULLET: Final = r"(?:[•●▪◦‣*·–—-]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)])"  # noqa: RUF001
_ITEM: Final = re.compile(
    rf"[ \t]*(?:{_BULLET}[ \t]*)?(?:(?:and|the|The)\s+)*(?P<name>[A-Z][^\n;:]{{1,90}}?)[ \t]*(?:;|,)?(?:(?<=[\s;,])(?:and|or))?[ \t]*\.?[ \t]*(?:\n|$)"
)
_OPENS: Final = re.compile(
    r"[\s\"”')]{0,4}(?:\([^()\n]{1,40}\)\s*)?,?\s*(?:being|namely|consisting\s+of|comprising|comprise[sd]?(?:\s+of)?|which\s+are|are|means?|include)?\s*(?:the\s+following\s*)?(?P<colon>:)?"
)
_WORDS: Final = re.compile(
    r"(?i)\b(?:shall|will|may|must|is|are|has|have|means|any|each|every|if)\b"
)
_SMALL: Final = {"of", "the", "and", "for", "in", "on", "de", "la", "del", "di", "van", "von", "&"}


def _is_name(value: str) -> bool:
    words = value.split()
    return (
        0 < len(words) <= 10
        and not _WORDS.search(value)
        and not only_role(value)
        and all(w[0].isupper() or w[0] in "(&" or w.lower() in _SMALL for w in words)
    )


def _in_lines(text: str, at: int) -> list[tuple[int, int]]:
    """Read names that stand on lines of their own from ``at`` on."""
    out: list[tuple[int, int]] = []
    pos = at
    while pos < len(text) and text[pos] in " \t\n":
        pos += 1
    while len(out) < 40:
        match = _ITEM.match(text, pos)
        if not match or not _is_name(match["name"]):
            break
        out.append(match.span("name"))
        pos = match.end()
        while pos < len(text) and text[pos] in " \t\n":
            pos += 1
    return out


def _in_a_row(text: str, at: int) -> list[tuple[int, int]]:
    """Read "A, B, C and D" from ``at`` on."""
    stop = re.search(r"[;:(]|\.(?=\s+[A-Z])|\n\s*\n(?!\s*[A-Z])|\.?\s*$", text[at : at + 900])
    end = at + (stop.start() if stop else 900)
    out: list[tuple[int, int]] = []
    for part in re.finditer(r"(?:(?!,\s|\s(?:and|or)\s).)+", text[at:end], re.S):
        lead = re.match(r"(?:[\s,]|and\s|or\s|the\s)*", part[0])
        start = at + part.start() + (lead.end() if lead else 0)
        value = text[start : at + part.end()].rstrip()
        if not value:
            continue
        if has_form(value) and out and len(value.split()) == 1:
            out[-1] = (out[-1][0], start + len(value))
            continue
        if not _is_name(clean(value)) or len(value.split()) < 2:
            break
        out.append((start, start + len(value)))
    return out


def members_of(text: str, label: str) -> list[tuple[int, int]]:
    """Return where the text lists the members of the group called ``label``, or nothing."""
    words = r"\s+".join(map(re.escape, label.split()))
    for match in re.finditer(rf"(?i)(?<!\w){words}(?!\w)", text[:60_000]):
        opens = _OPENS.match(text, match.end())
        if not opens or opens.end() == match.end():
            continue
        said = opens[0].strip(" \t\n\"”')")
        if not said:
            continue
        listed = _in_lines(text, opens.end()) if opens["colon"] else []
        if len(listed) < 2 and re.search(r"(?i)being|namely|consist|compris|means?\b|which", said):
            listed = _in_a_row(text, opens.end())
        if len(listed) >= 2:
            return listed
    heading = re.compile(
        rf"(?im)^[ \t]*(?:list|schedule|names)\s+of\s+(?:the\s+)?(?:\w+\s+)?{words}[ \t]*:?[ \t]*\n"
    )
    for match in heading.finditer(text):
        listed = _in_lines(text, match.end())
        if len(listed) >= 2:
            return listed
    return []


def is_plural(draft: Draft) -> bool:
    """Say whether a party's name only names a kind of party, in the plural."""
    name = draft.name or next((a.text for a in draft.aliases), "")
    return not has_form(name) and _PLURAL.fullmatch(name.strip(" ,.")) is not None


def spell_out(text: str, drafts: list[Draft]) -> list[Draft]:
    """Put the members of each group in its place where the text lists them."""
    out: list[Draft] = []
    for draft in drafts:
        labels = [draft.name] if draft.name else []
        labels += [a.text for a in draft.aliases]
        listed = (
            next((m for x in labels if (m := members_of(text, x))), []) if is_plural(draft) else []
        )
        if not listed:
            out.append(draft)
            continue
        known = {clean(d.name).casefold() for d in drafts if d.name}
        for start, end in listed:
            name = clean(text[start:end])
            if name.casefold() in known:
                continue
            known.add(name.casefold())
            out.append(
                Draft(
                    name,
                    start,
                    end,
                    kind=kind_of(name, described=False),
                    aliases=list(draft.aliases),
                    source="model",
                    score=4.0,
                    sure=True,
                    rules_agree=False,
                )
            )
    return out
