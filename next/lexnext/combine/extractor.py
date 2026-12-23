# SPDX-License-Identifier: MIT
"""Runs several extractors as one, and keeps the best of what they find."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace

from lexnext import (
    Candidate,
    ConfigurationError,
    Context,
    Extractor,
    ExtractorSpec,
    Link,
    Part,
    TextView,
)
from lexnext.core.model import Scalar

from .choose import Chooser, Decision
from .pool import Family, Group, pool
from .signals import pattern, signals


class Combined:
    """Several extractors that look for the same kinds, combined into one.

    Register it instead of its sources, not beside them, or the same fact is
    reported twice. Leave out a source that is not installed: the chooser has
    its own weights for what is left. Kinds without a chooser come from the
    first source that declares them.

    Every find of a chosen kind says which sources saw it (``rule_id`` and the
    attribute ``sources``). ``raw_score`` is the chooser's estimate, and the
    attribute ``doubtful`` says whether a person should look. Neither is set
    when this set of sources was never measured.
    """

    def __init__(
        self,
        plugin_id: str,
        version: str,
        sources: Sequence[Extractor],
        choosers: Sequence[Chooser] = (),
    ) -> None:
        if not sources:
            raise ConfigurationError("combining needs at least one source")
        self._sources = tuple(sources)
        self._choosers = tuple(choosers)
        self._check()
        self.spec = _joint_spec(plugin_id, version, self._sources)

    def _check(self) -> None:
        versions = {source.spec.id: source.spec.version for source in self._sources}
        if len(versions) < len(self._sources):
            raise ConfigurationError("two sources have the same id")
        taken: set[str] = set()
        for chooser in self._choosers:
            if taken & chooser.family.kinds:
                raise ConfigurationError("two choosers cover the same kind")
            taken |= chooser.family.kinds
            for name, version in versions.items():
                if name in chooser.order and chooser.versions.get(name) != version:
                    raise ConfigurationError(
                        f"the chooser for {chooser.family.name!r} was fitted on {name} "
                        f"{chooser.versions.get(name)}, not {version}: fit it again"
                    )

    def load(self) -> None:
        """Load the sources' models now instead of on first use."""
        for source in self._sources:
            load = getattr(source, "load", None)
            if load is not None:
                load()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield the finds that were kept, in text order."""
        found = [
            (source.spec.id, _own_keys(source.spec.id, candidate))
            for source in self._sources
            for candidate in source.extract(view, context)
        ]
        kept: list[Candidate] = []
        chosen: set[str] = set()
        for chooser in self._choosers:
            kept += choose(chooser, found, view.text, [s.spec.id for s in self._sources])
            chosen |= chooser.family.kinds
        for kind in sorted(self.spec.kinds - chosen):
            first = next(s.spec.id for s in self._sources if kind in s.spec.kinds)
            kept += [c for name, c in found if name == first and c.kind == kind]
        keys = {c.key for c in kept if c.key is not None}
        kept.sort(key=lambda c: (c.start, c.end, c.kind))
        for c in kept:
            links = tuple(link for link in c.links if link.key is None or link.key in keys)
            yield c if len(links) == len(c.links) else replace(c, links=links)


def choose(
    chooser: Chooser,
    found: Sequence[tuple[str, Candidate]],
    text: str,
    ran: Sequence[str],
    checks: Mapping[tuple[int, int, str], float] | None = None,
) -> list[Candidate]:
    """Combine finds that are already there, for example read from a file.

    ``ran`` names every source that ran, also those that found nothing.
    """
    order = [source for source in chooser.order if source in ran]
    finds = [(source, c) for source, c in found if source in order]
    groups = pool(finds, order, chooser.family)
    decisions = chooser.decide(groups, signals(groups, text, checks), order)
    return [_merged(d, chooser.family) for d in decisions if d.keep]


def _merged(decision: Decision, family: Family) -> Candidate:
    """Take the find of the most trusted source and add what the others know."""
    group = decision.group
    best = group.first.candidate
    attributes: dict[str, Scalar] = dict(best.attributes)
    if decision.score is None:
        return replace(best, attributes=attributes | {"sources": group.first.source})
    attributes["sources"] = " ".join(group.sources)
    attributes["doubtful"] = decision.doubtful
    values = [best.value, *best.alternatives]
    for find in group.finds[1:]:
        value = find.candidate.value
        if find.candidate.kind == best.kind and value is not None and value not in values:
            values.append(value)
    return replace(
        best,
        value=values[0],
        alternatives=tuple(values[1:]) if values[0] is not None else best.alternatives,
        parts=_parts(group, family),
        attributes=attributes,
        raw_score=round(decision.score, 4),
        rule_id=pattern(group),
    )


def _parts(group: Group, family: Family) -> tuple[Part, ...]:
    parts = group.first.candidate.parts
    by_source = {find.source: find.candidate.parts for find in group.finds}
    for role, source in family.parts_from:
        if source in by_source:
            others = [part for part in parts if part.role != role]
            parts = (*others, *(part for part in by_source[source] if part.role == role))
    return parts


def _own_keys(source: str, c: Candidate) -> Candidate:
    """Keep the link names of two sources apart."""
    if c.key is None and not c.links:
        return c
    return replace(
        c,
        key=None if c.key is None else f"{source}:{c.key}",
        links=tuple(_own_key(source, link) for link in c.links),
    )


def _own_key(source: str, link: Link) -> Link:
    return link if link.key is None else replace(link, key=f"{source}:{link.key}")


def _joint_spec(plugin_id: str, version: str, sources: Sequence[Extractor]) -> ExtractorSpec:
    specs = [source.spec for source in sources]
    if len({spec.view for spec in specs}) > 1:
        raise ConfigurationError("sources that read different views cannot be combined")
    if len({spec.locales for spec in specs}) > 1:
        raise ConfigurationError("sources for different languages cannot be combined")

    def joint(name: str) -> frozenset[str]:
        return frozenset[str]().union(*(getattr(spec, name) for spec in specs))

    triggers = joint("triggers") if all(s.triggers is not None for s in specs) else None
    return ExtractorSpec(
        id=plugin_id,
        version="+".join((version, *(spec.version for spec in specs))),
        kinds=joint("kinds"),
        locales=specs[0].locales,
        view=specs[0].view,
        layers=joint("layers"),
        optional_layers=joint("optional_layers") - joint("layers"),
        depends_on=joint("depends_on"),
        uses=joint("uses") - joint("depends_on"),
        relations=joint("relations"),
        nested=any(spec.nested for spec in specs),
        triggers=triggers,
        priority=max(spec.priority for spec in specs),
    )
