# SPDX-License-Identifier: MIT
"""Work out which parties a piece of text means."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from .facts import Facts, Range

# "Customer Data" and "Supplier Personnel" are not the Customer or the Supplier.
_COMPOUND: Final = re.compile(
    r"\s+(?!(?:Ltd|Limited|Inc|Incorporated|Corp|Corporation|Company|Group\s+(?:Ltd|Limited|plc)"
    r"|Shall|Must|Will|May|Agrees?|And|Or)\b)[A-Z][a-z]+(?:-[A-Z]?[a-z]+)*\b"
)
_ALL: Final = re.compile(
    r"\b(?:each|every|either|neither|no|any|both|all|a|one|the|such|that|whichever|defaulting"
    r"|breaching|non-\w+)\s+(?:of\s+(?:the|them)\s*)?(?:\w+\s+)?(?:part(?:y|ies)|sides?)\b(?!['\u2019]s)",
    re.I,
)
_FIRST_FEW: Final = re.compile(r"\bfirst\s+(two|three|four)\s+parties\b", re.I)
_COUNT: Final = {"two": 2, "three": 3, "four": 4}
_OTHER: Final = re.compile(
    r"\b(?:the\s+)?other\s+(?:\w+\s+)?(?:part(?:y|ies)|sides?)\b|\b(?:the|those)\s+others?\s*$",
    re.I,
)
_JOINT: Final = re.compile(
    r"""\b(?:collectively|jointly|together)\b[^"“”'\u2018\u2019();]{0,80}"""
    r"""["“'\u2018]\s*(?:the\s+)?([^"“”'\u2019]{1,80})["”'\u2019]""",
    re.I,
)
_ALTERNATIVES: Final = re.compile(r"\b(?:either|neither)\b[^.;]{1,180}\b(?:or|nor)\b", re.I)
_PRONOUN: Final = re.compile(r"\b(?:it|they|he|she|the\s+same|such\s+part(?:y|ies))\b", re.I)
_IMPERSONAL: Final = re.compile(
    r"it\s+(?:(?:will|would|may|might|shall|could|can)\s+depend|depends)\s+"
    r"(?:on|upon)\b[^.;?!]{1,200}\bwhether\b",
    re.I,
)
_OF_THEM: Final = re.compile(r"\b(?:each|either|neither|both|all|any|none|one)\s+of\s+them\b", re.I)
# "May be terminated by the Buyer": the party that acts comes after the verb.
_DONE_BY: Final = re.compile(
    r"\bbe\s+(?:\w+\s+){0,3}?\w+(?:ed|en|de|ld|nt|ought|aid)\s+(?:[\w-]+\s+){0,4}?by\s+", re.I
)
_OWNER: Final = re.compile(r"\b(?:owner|holder|creator)\s+of\s+", re.I)
_ROLE: Final = re.compile(
    r"\bmeans?\b(?:[^.;]{0,60}?,)?\s+(?:\w+\s+){0,3}?part(?:y|ies)\s+(?:\w+\s+){0,3}?"
    r"(?:that|which|who|named|identified|designated|appointed|shown|listed|giving|receiving|making|disclosing|seeking|entitled|liable|obliged|required|in\s+breach)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Who:
    """The parties meant, and how that was worked out. No parties means not known."""

    parties: tuple[str, ...] = ()
    rule: str = "unknown"
    confidence: float = 0.0
    role: str = ""
    """A role that passes between the parties, such as "receiving party"."""
    alternatives: bool = False
    """The two sides can trade places, as in "neither Alder nor Birch may bind the other"."""

    @property
    def generic(self) -> bool:
        """Whether the text means the parties in general, not one by name."""
        return self.rule in {"every_party", "role"}


UNKNOWN: Final = Who()


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _joint_labels(facts: Facts) -> dict[str, set[str]]:
    """Find shared labels like "Sellers" that can refer to several parties at one place.

    "Seller" can name either one of them. Require an explicit collective
    definition before reading a singular label as a group.
    """
    labels: dict[str, set[str]] = {}
    for party in facts.parties:
        for label in party.aliases:
            labels.setdefault(_key(label).removeprefix("the "), set()).add(party.id)
    shared = {key: ids for key, ids in labels.items() if len(ids) > 1}
    if not shared:
        return {}
    together = {_key(m[1]) for m in _JOINT.finditer(facts.text)}
    return {
        key: ids
        for key, ids in shared.items()
        if key in together
        or (key.endswith("s") and not key.endswith("ss") and key not in {"us", "ours"})
    }


class Parties:
    """Finds the parties named, or meant, in any range of one document."""

    def __init__(self, facts: Facts) -> None:
        self._text = facts.text
        self.ids = tuple(p.id for p in facts.parties)
        names: dict[str, set[str]] = {}
        for party in facts.parties:
            for name in (party.name, *party.aliases):
                if name.strip():
                    names.setdefault(_key(name), set()).add(party.id)
        # A name that two parties share says nothing about which is meant.
        self._names = {name: next(iter(ids)) for name, ids in names.items() if len(ids) == 1}
        found: dict[Range, list[str]] = {}
        for party in facts.parties:
            for mention in party.mentions:
                start, end = mention
                if self._text[start] == "[" and self._text[end - 1] == "]":
                    start, end = start + 1, end - 1  # a blank in a form: "[Buyer's name] shall"
                found.setdefault((start, end), []).append(party.id)
        if self._names:
            as_given = {
                re.sub(r"^the\s+(?=\S)", "", " ".join(n.split()), flags=re.I)
                for p in facts.parties
                for n in (p.name, *p.aliases)
            }
            by_length = sorted((n for n in as_given if n), key=lambda n: (-len(n), n))
            pattern = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in by_length)
            for match in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", self._text, re.I):
                said = " ".join(match[0].split())
                party_id = self._names.get(_key(said))
                if party_id and (said[0].isupper() or said in as_given):
                    found.setdefault(match.span(), [party_id])
        groups = _joint_labels(facts)
        self._mentions: list[tuple[int, int, tuple[str, ...]]] = []
        for (start, end), parties in sorted(found.items()):
            owners = tuple(dict.fromkeys(parties))
            if len(owners) > 1:
                label = _key(self._text[start:end]).removeprefix("the ")
                if groups.get(label) != set(owners):
                    continue  # a shared name fragment does not establish a group
            self._mentions.append((start, end, owners))
        self._roles = tuple(
            term.term.lower()
            for term in facts.terms
            if _key(term.term) not in self._names
            and _ROLE.search(self._text[term.start : term.end])
        )
        self._role = (
            re.compile(rf"\b(?:{'|'.join(map(re.escape, self._roles))})\b", re.I)
            if self._roles
            else None
        )

        shared = [
            re.escape(term.term)
            for term in facts.terms
            if re.search(
                r"\b(?:a|any|each|either|the)\s+(?:part(?:y|ies)|sides?)\b",
                self._text[term.start : term.end],
                re.I,
            )
        ]
        self._shared = re.compile(rf"\b(?:{'|'.join(shared)})\b") if shared else None

    def lookup(self, name: str) -> str | None:
        """Return the party with exactly this name or role name."""
        return self._names.get(re.sub(r"^the\s+", "", _key(name)))

    @property
    def names(self) -> dict[str, str]:
        """Name without its capitals to party id."""
        return dict(self._names)

    def named_in(self, start: int, end: int) -> list[tuple[int, int, str]]:
        """Mentions inside a range. Not "the Supplier's staff", which is not the Supplier."""
        return [(s, e, party) for s, e, owners in self._groups_in(start, end) for party in owners]

    def _groups_in(self, start: int, end: int) -> list[tuple[int, int, tuple[str, ...]]]:
        """Resolve overlapping spans before separating members of a joint mention."""
        out: list[tuple[int, int, tuple[str, ...]]] = []
        for k in range(bisect_left(self._mentions, (start,)), len(self._mentions)):
            s, e, owners = self._mentions[k]
            if s >= end:
                break
            if e <= end and not self._possessive(e, end) and not self._part(e, end):
                if out and s < out[-1][1]:  # keep the longer of two overlapping mentions
                    if e - s > out[-1][1] - out[-1][0]:
                        out[-1] = (s, e, owners)
                    continue
                out.append((s, e, owners))
        return out

    def _part(self, position: int, end: int) -> bool:
        """Whether a name is only the first word of the name of a thing."""
        return bool(_COMPOUND.match(self._text, position, end))

    def _possessive(self, position: int, end: int) -> bool:
        if re.search(
            r"\b(?:our|your|my|their)$", self._text[max(0, position - 6) : position], re.I
        ):
            return True
        return self._text[position : min(position + 2, end)] in {"'s", "\u2019s", "' ", "\u2019 "}

    def resolve(self, where: Range | None, before: Sequence[Range | Who] = ()) -> Who:
        """Who a bearer means.

        ``before`` lists places to look for the person "it" stands for, nearest first.
        """
        if where is None:
            return UNKNOWN
        text = self._text[where[0] : where[1]]
        few = _FIRST_FEW.search(text)
        if few:
            return Who(self.ids[: _COUNT[few[1].lower()]], "listed_order", 0.8)
        if other := _OTHER.search(text):
            return self.other_than(before, singular=not other[0].rstrip().lower().endswith("s"))
        named = self.named_in(*where)
        if named:
            members = tuple(dict.fromkeys(p for _, _, p in named))
            pair = len(members) == 2 and bool(_ALTERNATIVES.search(text))
            return Who(members, "named", 0.98, alternatives=pair)
        if self._role and (role := self._role.search(text)):
            return Who(self.ids, "role", 0.8, role[0].lower())
        if _OF_THEM.search(text):
            for place in before:
                if not isinstance(place, Who):
                    them = tuple(dict.fromkeys(p for _, _, p in self.named_in(*place)))
                    if len(them) > 1:
                        return Who(them, "of_them", 0.85)
            return Who(self.ids, "every_party", 0.7)
        if _PRONOUN.search(text) and not _ALL.search(text.replace("such", "")):
            if _IMPERSONAL.match(self._text, where[0]):
                return UNKNOWN
            return self._antecedent(before)
        owner = _OWNER.search(text)
        if owner and self._shared and self._shared.search(text, owner.end()):
            return Who(self.ids, "every_party", 0.5)  # whichever party the asset belongs to
        if _ALL.search(text) or re.fullmatch(r"\s*part(?:y|ies)\s*", text, re.I):
            return Who(self.ids, "every_party", 0.9)
        return UNKNOWN

    def subject(self, where: Range) -> Who:
        """Return the first party named, as in "If the Supplier fails to pay the Client"."""
        text = self._text[where[0] : where[1]]
        hits: list[tuple[int, Who]] = []
        named = self._groups_in(*where)
        if named:
            first = named[0]
            parties = first[2]
            if len(named) > 1:
                between = self._text[first[1] : named[1][0]]
                if re.fullmatch(r"\s*(?:,|and|or|nor|and/or)?\s*(?:the\s+)?", between):
                    parties = tuple(dict.fromkeys((*parties, *named[1][2])))
            pair = len(parties) == 2 and bool(_ALTERNATIVES.search(text))
            hits.append((first[0] - where[0], Who(parties, "named", 0.9, alternatives=pair)))
        role = self._role.search(text) if self._role else None
        if role:
            hits.append((role.start(), Who(self.ids, "role", 0.8, role[0].lower())))
        every = _ALL.search(text)
        if (
            every
            and not (role and every.start() <= role.start() < every.end())
            and not (
                named
                and len(named[0][2]) > 1
                and every.start() <= named[0][0] - where[0] < every.end()
            )
        ):
            hits.append((every.start(), Who(self.ids, "every_party", 0.8)))
        return min(hits, key=lambda h: h[0])[1] if hits else UNKNOWN

    def doer(self, where: Range) -> Who:
        """Who acts in "may be terminated by the Buyer". Nobody if a party does not follow "by"."""
        match = _DONE_BY.search(self._text, *where)
        if not match:
            return UNKNOWN
        start = match.end()
        who = self.subject((start, min(where[1], start + 100)))
        lead = re.compile(r"(?:the\s+|either\s+|both\s+|each\s+|any\s+)?", re.I).match(
            self._text, start, where[1]
        )
        named = self.named_in(start, where[1])
        direct = lead is not None and bool(named) and named[0][0] <= lead.end()
        if direct or (who.generic and _ALL.match(self._text, start, where[1])):
            return Who(who.parties, who.rule if who.generic else "done_by", 0.85, who.role)
        return UNKNOWN

    def _antecedent(self, before: Sequence[Range | Who]) -> Who:
        for place in before:
            who = place if isinstance(place, Who) else self.subject(place)
            if who.parties:
                rule = who.rule if who.generic else "pronoun"
                return Who(who.parties, rule, round(who.confidence * 0.85, 3), who.role)
        return UNKNOWN

    def other_than(self, before: Sequence[Range | Who], *, singular: bool = False) -> Who:
        """Who "the other party" is, given places that say who the first one is."""
        if len(self.ids) < 2:
            return UNKNOWN
        for place in before:
            who = place if isinstance(place, Who) else self.subject(place)
            if who.generic or who.alternatives:
                return Who(who.parties, "every_party", 0.7)
            if who.parties:
                rest = tuple(p for p in self.ids if p not in who.parties)
                if not rest or (singular and len(rest) != 1):
                    return UNKNOWN
                return Who(rest, "the_other", 0.8 if len(rest) == 1 else 0.5)
        return UNKNOWN
