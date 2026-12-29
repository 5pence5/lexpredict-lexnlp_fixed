# SPDX-License-Identifier: MIT
"""Puts what the model finds beside what the rules find."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

from lexnext import (
    Candidate,
    Context,
    Extraction,
    ExtractionResult,
    ExtractorSpec,
    Part,
    Registry,
    TextView,
)
from lexnext.core.document import Intervals
from lexnext.core.plugins import LazyResource
from lexnext.extractors.deadlines import plugin as deadlines
from lexnext.extractors.deadlines.finds import TimeFind, read_finds
from lexnext.extractors.deadlines.signing import near_signature
from lexnext.extractors.parties import plugin as parties
from lexnext.extractors.parties.names import has_form
from lexnext.extractors.parties.plugin import PartyRecord
from lexnext.extractors.parties.roles import is_role
from lexnext.models import read_manifest

from .decode import key
from .reader import DateFind, FactModel, OnnxFactModel, PartyFind

LIMITS = frozenset({"deadline", "period.event", "recurrence"})
"""A time limit from the model that touches one of these from the rules is left out."""
UNSURE = frozenset({"date", "period.event", "recurrence"})
"""Kinds of the rules that limit a duty or a right in some places and not in others."""
LIMITED = "time_limit"
"""The attribute of a result that limits the time of a duty or a right, and is no ``deadline``."""
SURE = 0.7
"""Below this score, a party that the rules did not find is more often wrong than right."""
ENOUGH = 2
"""When the rules find this many parties, the ones that only the model sees are mostly wrong."""
DATES = frozenset({"date.agreement", "date.effective", "date.expiry", "date.signature"})


class FactExtractor:
    """Finds parties and times with the rules, and adds what only the model sees.

    Register it instead of ``PartyExtractor`` and ``TimeExtractor``, not beside
    them, or every fact is reported twice. Nothing that the rules find is
    dropped, and its value never changes. A plain ``date`` can get a more exact
    kind, such as ``date.expiry``. Whatever the model decides has a ``rule_id``
    that starts with ``model-``. Parties are added only where the rules find
    fewer than two. A repeating time, an event period or a date that limits a
    duty or a right has the attribute ``time_limit``: see ``time_limits``.
    """

    def __init__(self, model: FactModel | str | Path) -> None:
        self._rules = (parties.PartyExtractor(), deadlines.TimeExtractor())
        people, times = (rule.spec for rule in self._rules)
        version = f"1.5.0+parties.{people.version}.times.{times.version}"
        self._model: LazyResource[FactModel]
        if isinstance(model, (str, Path)):
            # Confidence tables go by version, and each model needs its own.
            fingerprint = read_manifest(model).fingerprint
            version += f".{fingerprint[:8]}"
            self._model = LazyResource(
                lambda: OnnxFactModel(model, expected_fingerprint=fingerprint)
            )
        else:
            self._model = LazyResource(lambda: model)
        self.spec: ExtractorSpec = replace(
            people,
            id="facts.model",
            version=version,
            kinds=people.kinds | times.kinds | DATES,
            relations=people.relations | times.relations,
            uses=people.uses | times.uses,
            nested=people.nested or times.nested,
            optional_layers=people.optional_layers | times.optional_layers,
        )

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield all finds of the rules, then the new ones of the model."""
        known = [found for rule in self._rules for found in rule.extract(view, context)]
        facts = self._model.get().facts(view.text)
        new, marked = _limits(view.text, facts.times, known)
        dates = Intervals(facts.dates)
        signed = {found.start for found in known if found.kind == "date.signature"}
        for found in known:
            named = _with_purpose(view.text, found, dates) if found.kind == "date" else found
            yield _limited(named) if id(found) in marked else named
            if found.kind == "date.agreement" and found.start not in signed:
                # The day of the last signature is often the only date that a contract has.
                named = _with_purpose(view.text, found, dates)
                if named.kind == "date.signature":
                    yield replace(named, key=None, links=(), attributes={})
        yield from _new_parties(facts.parties, known)
        for found in new:
            yield found if found.kind == "deadline" else _limited(found)


def register_with(registry: Registry, model: FactModel | str | Path) -> None:
    """Add the extractor to a registry that has neither the party nor the time extractor yet."""
    add_values(registry)
    registry.add(FactExtractor(model))


def add_values(registry: Registry) -> None:
    """Tell a registry how to save the values of parties and times."""
    known = Registry()
    for plugin in (parties, deadlines):
        plugin.register(known)
    for tag, kind in known.codec.by_tag.items():
        if tag not in registry.codec.by_tag:
            registry.add_value_type(kind)


def time_limits(result: ExtractionResult) -> list[Extraction[object]]:
    """Return every time limit: the deadlines, and the other times that the model sees as one."""
    return [
        found
        for found in result
        if found.kind == "deadline" or dict(found.attributes).get(LIMITED) is True
    ]


def _limits(
    text: str, finds: Sequence[TimeFind], known: Sequence[Candidate]
) -> tuple[list[Candidate], set[int]]:
    """Return the new time limits and the identities of existing ones to mark."""
    if not finds:
        return [], set()
    # "Annual" in "the annual funding agreement" is part of a name, not a limit.
    kinds = LIMITS | UNSURE
    times = [c for c in known if c.kind in kinds and c.attributes.get("role") != "name"]
    limits = Intervals(c for c in times if c.kind in LIMITS)
    new = [f for f in read_finds(text, finds) if not limits.overlapping(f.start, f.end)]
    seen = Intervals([c for c in times if c.kind == "deadline"] + new)
    unsure = Intervals(c for c in times if c.kind in UNSURE)
    # Equal overlaps go to the first rule, even when its result starts later in the text.
    order = {id(c): i for i, c in enumerate(times)}
    marked = set()
    for find in finds:
        if seen.overlapping(find.start, find.end):
            continue
        rivals = unsure.overlapping(find.start, find.end)
        if rivals:
            winner = max(rivals, key=lambda c: (_shared(c, find), -order[id(c)]))
            marked.add(id(winner))
    return new, marked


def _shared(a: Candidate, b: TimeFind) -> int:
    return min(a.end, b.end) - max(a.start, b.start)


def _limited(found: Candidate) -> Candidate:
    return replace(found, attributes={**dict(found.attributes), LIMITED: True})


def _with_purpose(text: str, date: Candidate, finds: Intervals[DateFind]) -> Candidate:
    """Say what a date is for, if the model can tell."""
    matches = finds.overlapping(date.start, date.end)
    if not matches:
        return date
    find = matches[0]
    if find.role == "signature" and not near_signature(text, date.start, date.end, date.value):
        return date  # a blank, or the "last modified" at the top of a page
    return replace(
        date, kind=f"date.{find.role}", rule_id="model-date", raw_score=min(1.0, find.score)
    )


def _new_parties(finds: Sequence[PartyFind], known: Sequence[Candidate]) -> Iterator[Candidate]:
    records = [c.value for c in known if isinstance(c.value, PartyRecord)]
    if len(records) >= ENOUGH:
        return
    names = {
        key(name)
        for r in records
        for name in (r.name, r.role, *r.aliases, *r.short_names, *r.former_names)
        if name
    }
    names |= {name.removesuffix("s") for name in names}
    for find in finds:
        words = [key(find.name), *(key(form.text) for form in find.others)]
        if find.score < SURE or any(mark in find.name for mark in "[]()<>{}"):  # or a blank to fill
            continue
        if any(w.removesuffix("s") in names or _part_of(w, names) for w in words):
            continue
        yield _candidate(find)


def _part_of(word: str, names: set[str]) -> bool:
    """Tell whether one of the names begins with the word, or the other way round."""
    return any(f"{word} ".startswith(f"{n} ") or f"{n} ".startswith(f"{word} ") for n in names)


def _candidate(find: PartyFind) -> Candidate:
    labels = tuple(form for form in find.others if is_role(form.text))
    named = not is_role(find.name)
    role = labels[0].text if labels else None if named else find.name
    rest = tuple(form for form in find.others if form.text != role)
    return Candidate(
        kind="party",
        start=find.start,
        end=find.end,
        value=PartyRecord(
            name=find.name if named else None,
            kind="company" if has_form(find.name) else "other",
            role=role,
            capacity=None,
            capacity_source=None,
            aliases=(),
            short_names=tuple(form.text for form in rest),
            entity_type=None,
            jurisdiction=None,
            jurisdiction_code=None,
            address=None,
            registration_number=None,
            former_names=(),
            signatories=(),
        ),
        raw_score=min(1.0, find.score),
        rule_id="model-party",
        parts=(
            *((Part("name", find.start, find.end),) if named else ()),
            *(Part("role", f.start, f.end) for f in labels[:1]),
        ),
    )
