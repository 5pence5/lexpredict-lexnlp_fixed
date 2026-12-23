"""Chooses which plug-ins run for a call, and in which order.

This happens before the text is touched, and depends only on the arguments.
"""

from __future__ import annotations

import difflib
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Final

from lexnext.core.errors import (
    ConfigurationError,
    DependencyCycleError,
    UnknownExtractorError,
    UnknownKindError,
    UnsupportedLocaleError,
)
from lexnext.core.model import Issue, kind_matches
from lexnext.core.plugins import ExtractorSpec, LayerProvider, LinkerSpec, check_locale
from lexnext.core.registry import Registry

ANY_LANGUAGE: Final = "und"


def locale_chain(locale: str) -> tuple[str, ...]:
    """Return the locales to try, most specific first: ``en-gb``, ``en``, ``und``."""
    parts = check_locale(locale).split("-")
    chain = ["-".join(parts[:count]) for count in range(len(parts), 0, -1)]
    if ANY_LANGUAGE not in chain:
        chain.append(ANY_LANGUAGE)
    return tuple(chain)


def _best_locale(chain: tuple[str, ...], locales: Iterable[str]) -> str | None:
    lowered = {locale.lower() for locale in locales}
    return next((locale for locale in chain if locale in lowered), None)


@dataclass(frozen=True, slots=True)
class Step:
    """One extractor to run."""

    spec: ExtractorSpec
    locales: dict[str, str]
    """The kinds wanted from it, each with the declared locale that matched."""
    needs: frozenset[str]
    """Ids of the extractors behind its hard dependencies."""


@dataclass(frozen=True, slots=True)
class LinkStep:
    """One linker to run."""

    spec: LinkerSpec
    locale: str
    needs: frozenset[str]
    relations: frozenset[str]


@dataclass(frozen=True, slots=True)
class Plan:
    """Everything decided before the text is touched."""

    steps: tuple[Step, ...]
    linkers: tuple[LinkStep, ...]
    layers: dict[str, LayerProvider]
    returned: frozenset[str]
    """Exact kinds that belong in the result."""
    requested_relations: frozenset[str]
    """Relation kinds asked for by name. Their ends are returned too."""
    relations: frozenset[str] | None
    """Relation kinds that belong in the result. ``None`` means all."""
    nested: frozenset[str]
    producers: dict[str, frozenset[str]]
    issues: tuple[Issue, ...]


class Planner:
    """Answers planning questions about one registry snapshot."""

    def __init__(self, registry: Registry) -> None:
        self.extractors = {i: e.spec for i, e in sorted(registry.extractors.items())}
        self.linkers = {i: linker.spec for i, linker in sorted(registry.linkers.items())}
        self.layer_providers = tuple(registry.layers.values())
        self.by_kind: dict[str, list[ExtractorSpec]] = {}
        for spec in self.extractors.values():
            for kind in sorted(spec.kinds):
                self.by_kind.setdefault(kind, []).append(spec)
        self.all_specs: tuple[ExtractorSpec | LinkerSpec, ...] = (
            *self.extractors.values(),
            *self.linkers.values(),
        )
        self.relation_kinds = frozenset(kind for spec in self.all_specs for kind in spec.relations)
        if clash := self.relation_kinds & set(self.by_kind):
            raise ConfigurationError(
                f"{min(clash)!r} is used both as a relation kind and as an extraction kind"
            )
        layer_names = {provider.layer for provider in self.layer_providers}
        for spec in self.extractors.values():
            if spec.view not in registry.views:
                raise ConfigurationError(
                    f"{spec.id} needs the view {spec.view!r}, which is missing"
                )
            if missing := spec.layers - layer_names:
                raise ConfigurationError(
                    f"{spec.id} needs the layer {min(missing)!r}, which nothing provides"
                )
        self._check_cycles()

    def _check_cycles(self) -> None:
        declared = {locale for spec in self.all_specs for locale in spec.locales}
        for locale in sorted(declared):
            self.plan(locale, None, None)

    def expand(self, kind: str) -> list[str]:
        """Return the exact extraction kinds covered by a requested kind."""
        return [known for known in self.by_kind if kind_matches(kind, known)]

    def plan(
        self, locale: str, kinds: Collection[str] | None, only: Collection[str] | None
    ) -> Plan:
        """Choose extractors, linkers and layers for one call."""
        return _Planning(self, locale, kinds, only).run()


class _Planning:
    def __init__(
        self,
        planner: Planner,
        locale: str,
        kinds: Collection[str] | None,
        only: Collection[str] | None,
    ) -> None:
        self.p = planner
        self.locale = locale
        self.chain = locale_chain(locale)
        self.kinds = None if kinds is None else tuple(dict.fromkeys(kinds))
        self.only = None if only is None else frozenset(only)
        self.issues: list[Issue] = []
        self.order: list[ExtractorSpec] = []
        self.state: dict[str, bool | None] = {}
        self.wanted: dict[str, dict[str, str]] = {}
        self.pools: dict[str, tuple[list[ExtractorSpec], str]] = {}
        self.layers = {
            name: provider
            for name in {provider.layer for provider in planner.layer_providers}
            if (provider := self._layer(name)) is not None
        }

    def _layer(self, name: str) -> LayerProvider | None:
        fitting = [p for p in self.p.layer_providers if p.layer == name]
        for locale in self.chain:
            level = [p for p in fitting if locale in {x.lower() for x in p.locales}]
            if level:
                return min(level, key=lambda p: (-p.priority, p.id))
        return None

    def _pool(self, kind: str) -> tuple[list[ExtractorSpec], str]:
        """Return the extractors that provide an exact kind, at the best locale level."""
        if kind not in self.pools:
            candidates = self.p.by_kind.get(kind, [])
            if self.only is not None and any(s.id in self.only for s in candidates):
                candidates = [s for s in candidates if s.id in self.only]
            found: tuple[list[ExtractorSpec], str] = ([], "")
            for locale in self.chain:
                level = [s for s in candidates if locale in {x.lower() for x in s.locales}]
                if level:
                    found = (level, locale)
                    break
            self.pools[kind] = found
        return self.pools[kind]

    def _problem(self, spec: ExtractorSpec | LinkerSpec) -> str | None:
        """Visit everything a plug-in reads. Return what is missing, if anything."""
        for kind in sorted(spec.uses):
            self._provide(kind)
        for kind in sorted(spec.depends_on):
            if not self._provide(kind):
                return f"kind {kind!r}"
        if isinstance(spec, ExtractorSpec):
            for layer in sorted(spec.layers):
                if layer not in self.layers:
                    return f"layer {layer!r}"
        return None

    def _provide(self, requested: str) -> bool:
        """Schedule everything that provides a kind. Return whether anything does."""
        available = False
        for kind in self.p.expand(requested):
            available = self._provide_exact(kind) or available
        return available

    def _visit(self, spec: ExtractorSpec) -> bool:
        if spec.id in self.state:
            known = self.state[spec.id]
            if known is None:
                raise DependencyCycleError(f"{spec.id} depends on its own results")
            return known
        self.state[spec.id] = None
        missing = self._problem(spec)
        if missing is not None:
            self._report_missing(spec, missing)
            self.state[spec.id] = False
            return False
        self.state[spec.id] = True
        self.order.append(spec)
        return True

    def _report_missing(self, spec: ExtractorSpec | LinkerSpec, missing: str) -> None:
        if self.only is not None and spec.id in self.only:
            raise UnsupportedLocaleError(
                f"{spec.id} needs {missing}, which is not available for locale {self.locale!r}"
            )
        self.issues.append(
            Issue(
                "dependency_unavailable",
                f"left out: needs {missing}, which is not available for this locale",
                spec.id,
            )
        )

    def _check_names(self) -> None:
        if self.only is not None:
            for plugin_id in sorted(self.only):
                spec = self.p.extractors.get(plugin_id) or self.p.linkers.get(plugin_id)
                if spec is None:
                    raise UnknownExtractorError(_unknown("extractor", plugin_id, self.p.extractors))
                if _best_locale(self.chain, spec.locales) is None:
                    raise UnsupportedLocaleError(
                        f"{plugin_id} does not support locale {self.locale!r}; "
                        f"it supports {', '.join(sorted(spec.locales))}"
                    )
        for kind in self.kinds or ():
            if not self.p.expand(kind) and not self._relations_like(kind):
                raise UnknownKindError(
                    _unknown("kind", kind, [*self.p.by_kind, *self.p.relation_kinds])
                )

    def _relations_like(self, kind: str) -> list[str]:
        return [known for known in sorted(self.p.relation_kinds) if kind_matches(kind, known)]

    def _unsupported(self, kind: str) -> UnsupportedLocaleError:
        locales = {
            locale
            for known in self.p.expand(kind)
            for s in self.p.by_kind[known]
            for locale in s.locales
        } | {
            locale
            for s in self.p.all_specs
            if any(kind_matches(kind, r) for r in s.relations)
            for locale in s.locales
        }
        return UnsupportedLocaleError(
            f"kind {kind!r} is not available for locale {self.locale!r}; "
            f"it is declared for {', '.join(sorted(locales))}"
        )

    def run(self) -> Plan:
        self._check_names()
        returned: set[str] = set()
        requests = self.kinds if self.kinds is not None else tuple(self.p.by_kind)
        relations: set[str] = set()
        for request in requests:
            exact = [
                kind
                for kind in self.p.expand(request)
                if self.only is None or any(s.id in self.only for s in self.p.by_kind[kind])
            ]
            available = False
            for kind in exact:
                if self._provide_exact(kind):
                    returned.add(kind)
                    available = True
            if self.kinds is not None:
                linked = self._relations_like(request)
                relations.update(linked)
                available = self._link_sources(linked) or available
                if not available:
                    raise self._unsupported(request)
        linkers = self._linkers(None if self.kinds is None else frozenset(relations))
        producers: dict[str, set[str]] = {}
        for plugin_id, kinds in self.wanted.items():
            for kind in kinds:
                producers.setdefault(kind, set()).add(plugin_id)
        frozen = {kind: frozenset(ids) for kind, ids in producers.items()}
        steps = tuple(
            Step(spec, self.wanted[spec.id], self._needs(spec.depends_on, frozen))
            for spec in self.order
            if self.wanted.get(spec.id)
        )
        return Plan(
            steps=steps,
            linkers=tuple(
                LinkStep(spec, locale, self._needs(spec.depends_on, frozen), wanted)
                for spec, locale, wanted in linkers
            ),
            layers=self.layers,
            returned=frozenset(returned),
            requested_relations=frozenset(relations),
            relations=None if self.kinds is None else self._visible(returned, relations),
            nested=frozenset(k for s in steps if s.spec.nested for k in s.locales),
            producers=frozen,
            issues=tuple(self.issues),
        )

    def _visible(self, returned: set[str], relations: set[str]) -> frozenset[str]:
        # A link an extractor made anyway is shown when both of its ends are.
        own = {r for s in self.order if s.kinds & returned for r in s.relations}
        return frozenset(relations | own)

    @staticmethod
    def _needs(depends_on: frozenset[str], producers: dict[str, frozenset[str]]) -> frozenset[str]:
        return frozenset(
            plugin_id
            for requested in depends_on
            for kind, ids in producers.items()
            if kind_matches(requested, kind)
            for plugin_id in ids
        )

    def _provide_exact(self, kind: str) -> bool:
        specs, locale = self._pool(kind)
        available = False
        for spec in specs:
            if self._visit(spec):
                available = True
                self.wanted.setdefault(spec.id, {})[kind] = locale
        return available

    def _link_sources(self, relations: list[str]) -> bool:
        """Schedule the extractors that make these links themselves."""
        available = False
        for spec in self.p.extractors.values():
            if (
                spec.relations.intersection(relations)
                and (self.only is None or spec.id in self.only)
                and _best_locale(self.chain, spec.locales) is not None
            ):
                for kind in sorted(spec.kinds):
                    if spec in self._pool(kind)[0]:
                        available = self._provide_exact(kind) or available
        for linker in self.p.linkers.values():
            if linker.relations.intersection(relations):
                available = _best_locale(self.chain, linker.locales) is not None or available
        return available

    def _linkers(
        self, requested: frozenset[str] | None
    ) -> list[tuple[LinkerSpec, str, frozenset[str]]]:
        levels: dict[str, int] = {}
        fitting: list[tuple[LinkerSpec, int]] = []
        for spec in self.p.linkers.values():
            if self.only is not None and spec.id not in self.only:
                continue
            locale = _best_locale(self.chain, spec.locales)
            if locale is None or not (requested is None or spec.relations & requested):
                continue
            level = self.chain.index(locale)
            fitting.append((spec, level))
            for kind in spec.relations:
                levels[kind] = min(level, levels.get(kind, level))
        chosen: list[tuple[LinkerSpec, str, frozenset[str]]] = []
        for spec, level in fitting:
            wanted = frozenset(
                kind
                for kind in spec.relations
                if levels[kind] == level and (requested is None or kind in requested)
            )
            if not wanted:
                continue
            missing = self._problem(spec)
            if missing is None:
                chosen.append((spec, self.chain[level], wanted))
            else:
                self._report_missing(spec, missing)
        return chosen


def _unknown(what: str, name: str, known: Iterable[str]) -> str:
    names = sorted(known)
    close = difflib.get_close_matches(name, names, n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else f"; there are {len(names)} known"
    return f"unknown {what} {name!r}{hint}"
