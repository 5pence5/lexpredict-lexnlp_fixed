# SPDX-License-Identifier: MIT
"""Separate the public body that acts from the government it represents."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from typing import Final

from .facts import Norm, Party, Range, Term

AGENCY: Final = "graph.agency"

# A role for the principal can intervene. The body itself must be named,
# followed by its own parenthesised label in a definition.
_WORD: Final = r"[A-Z][a-zA-Z-]{1,35}"
_BODY: Final = rf"{_WORD}(?:\s+(?:of|the|{_WORD})){{1,8}}"
_PUBLIC: Final = re.compile(
    r"\b(?:Agency|Authority|Service|Department|Office|Administrator|Bureau)\b"
)
_VIA: Final = re.compile(
    r"(?:\s*\([^()]{1,64}\))?\s*,?\s*"
    r"(?i:acting\s+(?:by\s+and\s+)?through|represented\s+by)\s+(?i:the\s+)?"
    rf"(?P<name>{_BODY})(?:,\s*Department\s+of\s+{_WORD})?\s*"
)
_OPEN: Final = re.compile(r"""\(\s*(["'“\u2018]?)\s*(?:(?i:the)\s+)?\Z""")
_CLOSE: Final = re.compile(r"""\s*(["'”\u2019]?)\s*\)""")
_QUOTES: Final = {"": "", "'": "'", '"': '"', "“": "”", "\u2018": "\u2019"}
_ACTING: Final = re.compile(
    rf"\b(?i:the)\s+(?P<body>{_BODY})\s*\(\s*(?i:acting\s+on\s+behalf\s+of\s+(?:the\s+)?)"
    rf"(?P<principal>{_BODY})\s*\)"
)
_REGULATED: Final = re.compile(
    rf"\b(?i:is|are)\s+regulated\s+by\s+(?P<body>{_BODY}|{_WORD})(?=[,;.])"
)


def _name(text: str) -> str:
    return re.sub(r"^(?i:the) ", "", " ".join(text.split()))


def _declaration(text: str, term: Term) -> int | None:
    """Find the opening parenthesis of a definition confined to one alias."""
    if _name(text[slice(*term.range)]) != _name(term.term):
        return None
    opening = _OPEN.search(text, max(0, term.start - 20), term.start)
    closing = _CLOSE.match(text, term.end, term.end + 20)
    if opening and closing and _QUOTES[opening[1]] == closing[1]:
        return opening.start()
    return None


def _department(text: str, party: Party, label: str, end: int) -> tuple[Range, str] | None:
    """Read a government alias pair like 'Department of Works' and 'Department'.

    Require the government's own territorial name before the longer alias,
    as in 'North Coast Department of Works ("Department")'.
    """
    if not _PUBLIC.fullmatch(label):
        return None
    head = re.split(r"(?i)\s+of\s+", _name(party.name))[0]
    if len(head.split()) < 2:
        return None
    longer = [a for a in party.aliases if a.startswith(f"{label} of ")]
    if len(longer) != 1:
        return None
    name = re.escape(f"{head} {longer[0]}").replace(r"\ ", r"\s+")
    office = re.compile(
        rf"\b((?i:{name}))(?:,\s+{_WORD}(?:\s+(?:and|{_WORD})){{0,5}}\s+(?:Division|Section)){{0,2}}\s*\Z"
    ).search(text, max(party.end, end - 200), end)
    return (office.span(1), longer[0]) if office else None


def _represented(text: str, party: Party, term: Term) -> Party | None:
    at = _declaration(text, term)
    if at is None or at < party.end:
        return None
    label = _name(term.term)
    aliases = [label]
    if at - party.end <= 240 and (match := _VIA.fullmatch(text, party.end, at)):
        place = match.span("name")
        name = _name(match["name"])
        initials = "".join(w[0] for w in name.split() if w[0].isupper())
        if not _PUBLIC.search(name) or not (
            label == name or (len(initials) >= 3 and label == initials)
        ):
            return None
    elif department := _department(text, party, label, at):
        place, longer = department
        aliases.append(longer)
        name = _name(text[slice(*place)])
    else:
        return None
    return Party(
        id=f"agency-{place[0]}",
        start=place[0],
        end=place[1],
        confidence=min(party.confidence, term.confidence),
        rule=AGENCY,
        name=name,
        aliases=tuple(a for a in aliases if a != name),
    )


def _keys(party: Party) -> set[str]:
    return {_name(s).casefold() for s in (party.name, *party.aliases)}


def _offices(text: str, public: list[str]) -> Iterator[Range]:
    """Read an operating agency with one principal, or an expressly named regulator."""
    for match in _ACTING.finditer(text):
        if not _PUBLIC.search(match["body"]):
            continue
        head = _name(match["principal"]).casefold()
        if sum(p == head or p.startswith(f"{head} for ") for p in public) == 1:
            yield match.span("body")
    for match in _REGULATED.finditer(text):
        # A second, possessive use must specify the regulator's function.
        name = re.escape(_name(match["body"])).replace(r"\ ", r"\s+")
        if re.compile(
            rf"\b{name}['\u2019]s\s+regulatory\s+(?:duties|responsibilities|functions|powers)\b"
        ).search(text, match.end(), match.end() + 400):
            yield match.span("body")


def _independent(
    text: str,
    parties: list[Party],
    terms: tuple[Term, ...],
    norms: tuple[Norm, ...],
    governments: set[str],
) -> Iterator[Party]:
    """Require two distinct, explicit duty subjects after a single introduction."""
    public = [_name(p.name).casefold() for p in parties if p.id in governments]
    offices = list(_offices(text, public)) if public else []
    if not offices:
        return
    taken = {k for p in parties for k in _keys(p)} | {_name(t.term).casefold() for t in terms}
    counts = Counter(_name(text[slice(*place)]).casefold() for place in offices)
    required: dict[str, list[Range]] = defaultdict(list)
    for norm in norms:
        if norm.kind in ("obligation", "prohibition") and norm.bearer:
            required[_name(text[slice(*norm.bearer)])].append(norm.bearer)
    for start, end in offices:
        name = _name(text[start:end])
        if name.casefold() in taken or counts[name.casefold()] != 1:
            continue
        duties = {place for place in required[name] if place[0] >= end}
        # Two actions with one subject can differ only in the leading article.
        if len({stop for _, stop in duties}) >= 2:
            yield Party(
                id=f"agency-{start}",
                start=start,
                end=end,
                name=name,
                rule=AGENCY,
                confidence=0.8,
                mentions=tuple(sorted(duties)),
            )


def agencies(
    text: str,
    parties: tuple[Party, ...],
    terms: tuple[Term, ...],
    norms: tuple[Norm, ...],
    governments: set[str],
) -> tuple[Party, ...]:
    """Give a named agency its own duties, leaving the principal a contracting party."""
    if not governments:
        return parties
    owners: dict[str, set[str]] = defaultdict(set)
    for p in parties:
        for name in _keys(p):
            owners[name].add(p.id)
    counts = Counter(_name(t.term).casefold() for t in terms)
    labels = {_name(t.term).casefold(): t for t in terms}
    actors: dict[str, set[int]] = defaultdict(set)
    for norm in norms:
        if norm.bearer:
            actors[_name(text[slice(*norm.bearer)])].add(norm.bearer[0])
    result = list(parties)
    for i, party in enumerate(parties):
        if party.id not in governments:
            continue
        for label in party.aliases:
            key = _name(label).casefold()
            term = labels.get(key)
            if not term or not (body := _represented(text, party, term)):
                continue
            names = _keys(body)
            if (
                _name(party.name).casefold() in names
                or any(owners[k] - {party.id} for k in names)
                or sum(counts[k] for k in names) != 1
                or not any(
                    start >= term.end
                    for alias in (body.name, *body.aliases)
                    for start in actors[alias]
                )
            ):
                continue
            moved = {m for m in party.mentions if _name(text[slice(*m)]).casefold() in names}
            result[i] = replace(
                party,
                aliases=tuple(a for a in party.aliases if _name(a).casefold() not in names),
                mentions=tuple(m for m in party.mentions if m not in moved),
            )
            result.append(replace(body, mentions=tuple(sorted(moved))))
            break
    return (*result, *_independent(text, result, terms, norms, governments))
