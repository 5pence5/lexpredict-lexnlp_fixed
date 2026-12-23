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
    """Return the declared locale that fits best, spelled as it was declared."""
    declared = {locale.lower(): locale for locale in sorted(locales)}
    return next((declared[locale] for locale in chain if locale in declared), None)


def reads(requested: str, kind: str, emitted: Collection[str]) -> bool:
    """Return whether declaring ``requested`` as a dependency covers ``kind``.

    It covers sub-kinds, unless the plug-in emits one of them itself. An
    extractor of ``date.effective`` that reads ``date`` means plain dates only.
    Otherwise two such extractors would wait for each other.
    """
    if any(kind_matches(requested, own) for own in emitted):
        return kind == requested
    return kind_matches(requested, kind)


@dataclass(frozen=True, slots=True)
class Step:
    """One extractor to run."""

    spec: ExtractorSpec
    locale: str
    """The declared locale that matched."""
    kinds: frozenset[str]
    """The kinds wanted from it."""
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
    readable: dict[str, frozenset[str]]
    """Which extractors other plug-ins see results of, for each exact kind."""
    returned: dict[str, frozenset[str]]
    """Which extractors the caller gets results of, for each exact kind."""
    requested_relations: frozenset[str]
    """Relation kinds asked for by name. Their ends are returned too."""
    relations: frozenset[str] | None
    """Relation kinds that belong in the result. ``None`` means all."""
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

    def check_names(self, kinds: Collection[str], plugin_ids: Collection[str]) -> None:
        """Raise when a kind or a plug-in id is not known at all."""
        ids = [spec.id for spec in self.all_specs]
        for plugin_id in sorted(plugin_ids):
            if plugin_id not in ids:
                raise UnknownExtractorError(_unknown("extractor", plugin_id, ids))
        known = [*self.by_kind, *self.relation_kinds]
        for kind in kinds:
            if not any(kind_matches(kind, name) for name in known):
                raise UnknownKindError(_unknown("kind", kind, known))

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
        self.issues: dict[str, Issue] = {}
        self.missing: dict[str, str | None] = {}
        self.checking: list[str] = []
        self.pools: dict[str, tuple[ExtractorSpec, ...]] = {}
        self.order: dict[str, ExtractorSpec] = {}
        self.visiting: list[str] = []
        self.wanted: dict[str, set[str]] = {}
        self.readable: dict[str, frozenset[str]] = {}
        self.layers = {
            name: provider
            for name in {provider.layer for provider in planner.layer_providers}
            if (provider := self._layer(name)) is not None
        }

    # What is available. This never schedules anything.

    def _layer(self, name: str) -> LayerProvider | None:
        fitting = [p for p in self.p.layer_providers if p.layer == name]
        for locale in self.chain:
            level = [p for p in fitting if locale in {x.lower() for x in p.locales}]
            if level:
                return min(level, key=lambda p: (-p.priority, p.id))
        return None

    def _pool(self, kind: str) -> tuple[ExtractorSpec, ...]:
        """Return the extractors responsible for an exact kind.

        These are the ones for the closest locale that can run, and always the
        ones for any language.
        """
        if kind not in self.pools:
            specs = self.p.by_kind.get(kind, [])
            chosen: list[ExtractorSpec] = []
            for locale in self.chain:
                if locale == ANY_LANGUAGE or not chosen:
                    chosen += [
                        s
                        for s in specs
                        if s not in chosen
                        and locale in {x.lower() for x in s.locales}
                        and self._missing(s) is None
                    ]
            self.pools[kind] = tuple(sorted(chosen, key=lambda s: s.id))
        return self.pools[kind]

    def _read_kinds(self, spec: ExtractorSpec | LinkerSpec, requested: str) -> list[str]:
        emitted = spec.kinds if isinstance(spec, ExtractorSpec) else frozenset[str]()
        return [kind for kind in self.p.by_kind if reads(requested, kind, emitted)]

    def _missing(self, spec: ExtractorSpec | LinkerSpec) -> str | None:
        """Return what a plug-in needs but cannot have here, if anything."""
        if spec.id not in self.missing:
            if spec.id in self.checking:
                raise _cycle([*self.checking[self.checking.index(spec.id) :], spec.id])
            self.checking.append(spec.id)
            self.missing[spec.id] = self._find_missing(spec)
            self.checking.pop()
        return self.missing[spec.id]

    def _find_missing(self, spec: ExtractorSpec | LinkerSpec) -> str | None:
        missing: str | None = None
        if isinstance(spec, ExtractorSpec):
            absent = sorted(spec.layers - self.layers.keys())
            missing = f"layer {absent[0]!r}" if absent else None
        for requested in sorted(spec.depends_on):
            if missing is None and not any(
                self._pool(kind) for kind in self._read_kinds(spec, requested)
            ):
                missing = f"kind {requested!r}"
        if missing is not None:
            self.issues[spec.id] = Issue(
                "dependency_unavailable",
                f"left out: needs {missing}, which is not available for this locale",
                spec.id,
            )
        return missing

    # What runs

    def _read(self, spec: ExtractorSpec | LinkerSpec) -> None:
        """Schedule everything a plug-in reads."""
        for requested in sorted(spec.depends_on | spec.uses):
            for kind in self._read_kinds(spec, requested):
                pool = self._pool(kind)
                self.readable[kind] = frozenset(s.id for s in pool)
                for provider in pool:
                    self._schedule(provider, kind)

    def _schedule(self, spec: ExtractorSpec, kind: str) -> None:
        self.wanted.setdefault(spec.id, set()).add(kind)
        if spec.id in self.order:
            return
        if spec.id in self.visiting:
            raise _cycle([*self.visiting[self.visiting.index(spec.id) :], spec.id])
        self.visiting.append(spec.id)
        self._read(spec)
        self.visiting.pop()
        self.order[spec.id] = spec

    # Arguments

    def _check_names(self) -> None:
        self.p.check_names(self.kinds or (), self.only or ())
        for plugin_id in sorted(self.only or ()):
            spec = self.p.extractors.get(plugin_id) or self.p.linkers[plugin_id]
            if _best_locale(self.chain, spec.locales) is None:
                raise UnsupportedLocaleError(
                    f"{plugin_id} does not support locale {self.locale!r}; "
                    f"it supports {', '.join(sorted(spec.locales))}"
                )
            if (missing := self._missing(spec)) is not None:
                raise UnsupportedLocaleError(
                    f"{spec.id} needs {missing}, which is not available for locale {self.locale!r}"
                )

    def _relations_like(self, kind: str) -> list[str]:
        """Return the relation kinds a request names.

        A request that matches extraction kinds never means relations, so
        asking for ``term`` does not pull in what ``term.refers_to`` points to.
        """
        if self.p.expand(kind):
            return []
        return [known for known in sorted(self.p.relation_kinds) if kind_matches(kind, known)]

    def _unsupported(self, kind: str) -> UnsupportedLocaleError:
        makers = [
            s
            for s in self.p.all_specs
            if any(kind_matches(kind, made) for made in _makes(s))
            and (self.only is None or s.id in self.only)
        ]
        if not makers:
            return UnsupportedLocaleError(f"none of the chosen extractors makes {kind!r}")
        for spec in makers:
            if spec.id in self.issues:
                return UnsupportedLocaleError(
                    f"kind {kind!r} is not available for locale {self.locale!r}: "
                    f"{spec.id} needs {self.missing[spec.id]}"
                )
        locales = {locale for s in makers for locale in s.locales}
        return UnsupportedLocaleError(
            f"kind {kind!r} is not available for locale {self.locale!r}; "
            f"it is declared for {', '.join(sorted(locales))}"
        )

    # The plan

    def _targets(self, kind: str) -> tuple[ExtractorSpec, ...]:
        """Return the extractors whose results of an exact kind go to the caller."""
        if self.only is None:
            return self._pool(kind)
        # Naming an extractor overrides the choice by locale.
        return tuple(s for s in self.p.by_kind[kind] if s.id in self.only)

    def _link_sources(self, relations: Collection[str]) -> dict[str, tuple[ExtractorSpec, ...]]:
        """Return the kinds and extractors that make these links themselves."""
        return {
            kind: makers
            for kind in self.p.by_kind
            if (makers := tuple(s for s in self._targets(kind) if s.relations & set(relations)))
        }

    def run(self) -> Plan:
        self._check_names()
        returned: dict[str, frozenset[str]] = {}
        relations: set[str] = set()
        for kind in self.p.by_kind if self.kinds is None else ():
            if targets := self._targets(kind):
                returned[kind] = frozenset(s.id for s in targets)
        if self.kinds is None and self.only is not None:
            for plugin_id in self.only:
                spec = self.p.extractors.get(plugin_id) or self.p.linkers[plugin_id]
                relations |= spec.relations
        for request in self.kinds or ():
            available = False
            for kind in self.p.expand(request):
                if targets := self._targets(kind):
                    returned[kind] = frozenset(s.id for s in targets)
                    available = True
            linked = self._relations_like(request)
            relations.update(linked)
            if not (available or self._link_sources(linked) or self._linkers(frozenset(linked))):
                raise self._unsupported(request)
        for kind, ids in returned.items():
            for plugin_id in sorted(ids):
                self._schedule(self.p.extractors[plugin_id], kind)
        for kind, makers in self._link_sources(relations).items():
            for maker in makers:
                self._schedule(maker, kind)
                self.readable.setdefault(kind, frozenset(s.id for s in self._pool(kind)))
        everything = self.kinds is None and self.only is None
        linkers = self._linkers(None if everything else frozenset(relations))
        for linker, _, _ in linkers:
            self._read(linker)
        own = {r for s in self.order.values() for r in s.relations}
        return Plan(
            steps=tuple(
                Step(spec, self._locale(spec), frozenset(self.wanted[spec.id]), self._needs(spec))
                for spec in self.order.values()
            ),
            linkers=tuple(
                LinkStep(spec, locale, self._needs(spec), wanted)
                for spec, locale, wanted in linkers
            ),
            layers=self.layers,
            readable=self.readable,
            returned=returned,
            requested_relations=frozenset(relations),
            # A link an extractor made anyway is shown when both of its ends are.
            relations=None if everything else frozenset(relations | own),
            issues=self._relevant_issues(),
        )

    def _relevant_issues(self) -> tuple[Issue, ...]:
        """Return what was left out, if the caller could have expected it."""
        if self.kinds is None and self.only is None:
            for spec in self.p.all_specs:
                if _best_locale(self.chain, spec.locales) is not None:
                    self._missing(spec)
            spoken = [s for s in self.p.all_specs if set(s.locales) != {ANY_LANGUAGE}]
            if spoken and not any(self._locale(s) != ANY_LANGUAGE for s in spoken):
                # An empty result would look as if there were nothing to find.
                self.issues[""] = Issue(
                    "language_not_covered", f"no extractor for the language of {self.locale!r}"
                )
        return tuple(self.issues[plugin_id] for plugin_id in sorted(self.issues))

    def _locale(self, spec: ExtractorSpec | LinkerSpec) -> str:
        return _best_locale(self.chain, spec.locales) or ANY_LANGUAGE

    def _needs(self, spec: ExtractorSpec | LinkerSpec) -> frozenset[str]:
        return frozenset(
            provider.id
            for requested in spec.depends_on
            for kind in self._read_kinds(spec, requested)
            for provider in self._pool(kind)
        )

    def _linkers(
        self, requested: frozenset[str] | None
    ) -> list[tuple[LinkerSpec, str, frozenset[str]]]:
        """Return the linkers for these relation kinds, chosen by locale like extractors."""
        fitting = [
            (spec, locale)
            for spec in self.p.linkers.values()
            if (self.only is None or spec.id in self.only)
            and (locale := _best_locale(self.chain, spec.locales)) is not None
            and (requested is None or spec.relations & requested)
            and self._missing(spec) is None
        ]
        closest: dict[str, int] = {}
        for spec, locale in fitting:
            for kind in spec.relations:
                level = self.chain.index(locale.lower())
                closest[kind] = min(level, closest.get(kind, level))
        chosen: list[tuple[LinkerSpec, str, frozenset[str]]] = []
        for spec, locale in fitting:
            wanted = frozenset(
                kind
                for kind in spec.relations
                if (requested is None or kind in requested)
                and (
                    self.only is not None
                    or locale.lower() == ANY_LANGUAGE
                    or closest[kind] == self.chain.index(locale.lower())
                )
            )
            if wanted:
                chosen.append((spec, locale, wanted))
        return chosen


def _makes(spec: ExtractorSpec | LinkerSpec) -> frozenset[str]:
    return spec.relations | spec.kinds if isinstance(spec, ExtractorSpec) else spec.relations


def _cycle(path: list[str]) -> DependencyCycleError:
    return DependencyCycleError(
        f"these extractors wait for each other: {' -> '.join(path)}; both depends_on and uses count"
    )


def _unknown(what: str, name: str, known: Iterable[str]) -> str:
    names = sorted(known)
    close = difflib.get_close_matches(name, names, n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else f"; there are {len(names)} known"
    return f"unknown {what} {name!r}{hint}"
