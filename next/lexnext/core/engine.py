"""Runs plug-ins over a document and turns candidates into checked results."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import Final, Literal, final

from lexnext.core.document import Document
from lexnext.core.errors import (
    ExtractorError,
    InvalidCandidateError,
    UncalibratedError,
    UngroundedSpanError,
    UnknownLanguageError,
    UnsupportedLocaleError,
)
from lexnext.core.language import guess_language
from lexnext.core.model import (
    Extraction,
    Issue,
    Part,
    Provenance,
    Relation,
    Span,
    TargetType,
    freeze_attributes,
    kind_matches,
)
from lexnext.core.overlap import settle
from lexnext.core.planning import LinkStep, Plan, Planner, Step, reads
from lexnext.core.plugins import (
    Candidate,
    ExtractorSpec,
    Link,
    LinkerSpec,
    RelationCandidate,
)
from lexnext.core.registry import Registry
from lexnext.core.result import ExtractionResult, RunSettings, canonical_json
from lexnext.core.sections import Shift, read_sections
from lexnext.core.values import ValueCodec
from lexnext.core.views import TextView

type OnUncalibrated = Literal["error", "keep", "drop"]
type Overlaps = Literal["longest", "all"]
type OnError = Literal["raise", "collect"]

logger: Final = logging.getLogger("lexnext")

_ASCII_LOWER: Final = {code: code + 32 for code in range(ord("A"), ord("Z") + 1)}


@dataclass(frozen=True, slots=True)
class SupportedKind:
    """What is available for one kind."""

    kind: str
    locales: tuple[str, ...]
    extractor_ids: tuple[str, ...]
    is_relation: bool = False


@dataclass(frozen=True, slots=True)
class Options:
    """Checked arguments of one call, apart from the plug-in choice."""

    min_confidence: float | None = None
    on_uncalibrated: OnUncalibrated = "error"
    overlaps: Overlaps = "longest"
    on_error: OnError = "raise"

    def __post_init__(self) -> None:
        if self.min_confidence is not None and not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")
        if self.on_uncalibrated not in ("error", "keep", "drop"):
            raise ValueError("on_uncalibrated must be 'error', 'keep' or 'drop'")
        if self.overlaps not in ("longest", "all"):
            raise ValueError("overlaps must be 'longest' or 'all'")
        if self.on_error not in ("raise", "collect"):
            raise ValueError("on_error must be 'raise' or 'collect'")


@final
class Engine:
    """A fixed set of plug-ins, ready to run. Safe to share between threads."""

    def __init__(self, registry: Registry) -> None:
        self._extractors = dict(registry.extractors)
        self._linkers = dict(registry.linkers)
        self._layers = dict(registry.layers)
        self._views = dict(registry.views)
        self._calibrations = {
            key: dict(table.groups) for key, table in registry.calibrations.items()
        }
        self.codec = ValueCodec(dict(registry.codec.by_class), dict(registry.codec.by_tag))
        self._planner = Planner(registry)
        self._priorities = {i: spec.priority for i, spec in self._planner.extractors.items()}
        self._fallbacks = frozenset(
            i for i, spec in self._planner.extractors.items() if spec.fallback
        )
        self._plans: dict[object, Plan] = {}
        self._use_triggers = True

    def supported(self) -> tuple[SupportedKind, ...]:
        """Return every kind with its locales and the plug-ins that produce it."""
        found: dict[str, tuple[set[str], set[str]]] = {}
        planner = self._planner
        for spec in planner.extractors.values():
            for kind in spec.kinds | spec.relations:
                locales, ids = found.setdefault(kind, (set(), set()))
                locales |= spec.locales
                ids.add(spec.id)
        for linker in planner.linkers.values():
            for kind in linker.relations:
                locales, ids = found.setdefault(kind, (set(), set()))
                locales |= linker.locales
                ids.add(linker.id)
        return tuple(
            SupportedKind(
                kind, tuple(sorted(locales)), tuple(sorted(ids)), kind in planner.relation_kinds
            )
            for kind, (locales, ids) in sorted(found.items())
        )

    def plan(
        self,
        locale: str,
        kinds: Collection[str] | None = None,
        extractors: Collection[str] | None = None,
    ) -> Plan:
        """Check the plug-in choice of a call and return what would run."""
        if isinstance(kinds, str) or isinstance(extractors, str):
            raise TypeError(_NOT_ONE_STRING)
        wanted = None if kinds is None else frozenset(kinds)
        only = None if extractors is None else frozenset(extractors)
        key = (locale, wanted, only)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._planner.plan(locale, None if wanted is None else sorted(wanted), only)
            if len(self._plans) < 1000:
                self._plans[key] = plan
        return plan

    def check_names(
        self, kinds: Collection[str] | None = None, extractors: Collection[str] | None = None
    ) -> None:
        """Raise when a kind or extractor is not known at all, in any locale."""
        if isinstance(kinds, str) or isinstance(extractors, str):
            raise TypeError(_NOT_ONE_STRING)
        self._planner.check_names(kinds or (), extractors or ())

    def load(self, plan: Plan | None = None) -> None:
        """Load slow resources now, by calling ``load()`` on every plug-in that has it."""
        plugins: list[object] = [*(self._layers if plan is None else plan.layers).values()]
        if plan is None:
            plugins += [*self._extractors.values(), *self._linkers.values()]
        else:
            plugins += [self._extractors[step.spec.id] for step in plan.steps]
            plugins += [self._linkers[step.spec.id] for step in plan.linkers]
        for plugin in plugins:
            load = getattr(plugin, "load", None)
            if callable(load):
                load()

    def unmet(self) -> tuple[tuple[str, str], ...]:
        """Return plug-in ids with a kind they read that no plug-in makes. Finds typing errors."""
        return tuple(
            (spec.id, kind)
            for spec in self._planner.all_specs
            for kind in sorted(spec.depends_on | spec.uses)
            if not self._planner.expand(kind)
        )

    def extract(
        self,
        text: str | Document,
        *,
        locale: str | None = None,
        kinds: Collection[str] | None = None,
        extractors: Collection[str] | None = None,
        min_confidence: float | None = None,
        on_uncalibrated: OnUncalibrated = "error",
        overlaps: Overlaps = "longest",
        on_error: OnError = "raise",
    ) -> ExtractionResult:
        """Find everything asked for in one document. See :func:`lexnext.extract`."""
        options = Options(min_confidence, on_uncalibrated, overlaps, on_error)
        if locale is None:
            # Find wrong arguments first: they do not depend on the text.
            self.check_names(kinds, extractors)
        document = text if isinstance(text, Document) else Document(text)
        guessed = locale is None
        if locale is None:
            locale = guess_language(document.text)
            if locale is None:
                message = "the text does not settle its language; pass locale, such as 'en'"
                if not document.text.strip():
                    message = _NO_TEXT
                elif _PATH.fullmatch(document.text):
                    message = f"{_PATH_GIVEN}, or the text is too short to tell its language"
                if on_error == "raise":
                    raise UnknownLanguageError(message)
                issue = Issue("language_unknown", message)
                return ExtractionResult(document, (), (), (issue,), codec=self.codec)
        try:
            plan = self.plan(locale, kinds, extractors)
        except UnsupportedLocaleError as error:
            if not guessed or on_error == "raise":
                raise
            # In a folder of contracts, one in another language must not stop the rest.
            issue = Issue("locale_unsupported", str(error))
            return ExtractionResult(document, (), (), (issue,), locale, self.codec)
        if any(a.kind == "reading.gap" for a in document.annotations):
            return read_sections(
                document,
                self.codec,
                lambda section, shift: _Run(self, plan, section, locale, options, shift).result(),
            )
        result = _Run(self, plan, document, locale, options).result()
        if not document.text.strip():
            return replace(result, issues=(*result.issues, Issue("no_text", _NO_TEXT)))
        if not result and _PATH.fullmatch(document.text):
            issue = Issue("looks_like_a_path", _PATH_GIVEN)
            return replace(result, issues=(*result.issues, issue))
        return result


_NOT_ONE_STRING: Final = 'kinds and extractors must be collections of strings, such as ["money"]'
_NO_TEXT: Final = "there is no text in it; if it is a scan, install the extra 'ocr' to read it"
_PATH: Final = re.compile(r"[^\n]{1,300}\.(?:docx?|pdf|rtf|txt)", re.IGNORECASE)
_PATH_GIVEN: Final = (
    "this looks like the name of a file, not its text; read the file first with open_document()"
)


@dataclass(frozen=True, slots=True)
class _PendingLink:
    source_id: str
    target_id: str
    target_type: TargetType
    link: Link


class _Context:
    """The read-only context handed to one plug-in."""

    __slots__ = ("_run", "_spec", "_view", "document", "locale", "wanted")

    def __init__(self, run: _Run, view: TextView | None, step: Step | LinkStep) -> None:
        self._run = run
        self._view = view
        self._spec: ExtractorSpec | LinkerSpec = step.spec
        self.wanted = step.kinds if isinstance(step, Step) else step.relations
        self.document = run.document
        self.locale = run.locale

    def layer(self, name: str) -> tuple[Span, ...]:
        spec = self._spec
        if self._view is None or not isinstance(spec, ExtractorSpec):
            raise LookupError("only extractors can read layers")
        if name not in spec.layers | spec.optional_layers:
            raise LookupError(f"the layer {name!r} is not declared in the spec")
        if name not in self._run.plan.layers:
            return ()
        return self._run.layer(name, self._view)

    def results(self, kind: str) -> tuple[Extraction[object], ...]:
        spec = self._spec
        emitted = spec.kinds if isinstance(spec, ExtractorSpec) else frozenset[str]()
        if not any(reads(declared, kind, emitted) for declared in spec.depends_on | spec.uses):
            raise LookupError(f"the kind {kind!r} is not declared in the spec")
        return self._run.results(kind, emitted)

    def to_view(self, span: Span) -> Span | None:
        return span if self._view is None else self._view.to_view(span)

    def part(self, role: str, extraction: Extraction[object]) -> Part | None:
        span = self.to_view(extraction.span)
        return None if span is None else Part(role, span.start, span.end, extraction.value)


class _Run:
    """All state of one call. Nothing here outlives it."""

    def __init__(
        self,
        engine: Engine,
        plan: Plan,
        document: Document,
        locale: str,
        options: Options,
        shift: Shift | None = None,
    ) -> None:
        self.engine = engine
        self.plan = plan
        self.document = document
        self.locale = locale
        self.options = options
        self.shift = shift
        self.issues = list(plan.issues)
        self.failed: set[str] = set()
        # By kind and extractor, then by id.
        self.found: dict[tuple[str, str], dict[str, Extraction[object]]] = {}
        self.known: set[str] = set()
        self.nested = {step.spec.id for step in plan.steps if step.spec.nested}
        self.resolved: dict[tuple[str, frozenset[str]], tuple[Extraction[object], ...]] = {}
        self.merged: dict[tuple[str, bool], tuple[Extraction[object], ...]] = {}
        self.links: list[tuple[ExtractorSpec, str, _PendingLink]] = []
        self.relations: dict[str, Relation] = {}
        self.views: dict[str, TextView] = {}
        self.layers: dict[tuple[str, str], tuple[Span, ...]] = {}
        self.lowered: dict[tuple[str, bool], str] = {}

    # Shared, built at most once per call

    def view(self, name: str) -> TextView:
        view = self.views.get(name)
        if view is None:
            view = self.engine._views[name](self.document)
            if (
                not isinstance(view, TextView)
                or view.document is not self.document
                or view.name != name
            ):
                raise InvalidCandidateError(
                    f"the builder of view {name!r} returned something else, "
                    "or a view with another name"
                )
            self.views[name] = view
        return view

    def layer(self, name: str, view: TextView) -> tuple[Span, ...]:
        key = (name, view.name)
        spans = self.layers.get(key)
        if spans is None:
            spans = tuple(self.plan.layers[name].build(view))
            last = 0
            for span in spans:
                if span.start < last or span.end > len(view.text):
                    raise InvalidCandidateError("a layer has overlapping or misplaced spans")
                last = span.end
            self.layers[key] = spans
        return spans

    def results(self, requested: str, emitted: frozenset[str]) -> tuple[Extraction[object], ...]:
        """Return the resolved extractions of a kind, in order."""
        exact = any(kind_matches(requested, own) for own in emitted)
        merged = self.merged.get((requested, exact))
        if merged is None:
            groups = [
                self._resolve(kind, ids)
                for kind, ids in self.plan.readable.items()
                if reads(requested, kind, emitted)
            ]
            merged = tuple(sorted((e for group in groups for e in group), key=_order))
            self.merged[(requested, exact)] = merged
        return merged

    def _resolve(self, kind: str, ids: frozenset[str]) -> tuple[Extraction[object], ...]:
        """Settle overlaps between the results that these extractors gave for a kind."""
        done = self.resolved.get((kind, ids))
        if done is None:
            free: list[Extraction[object]] = []
            competing: list[Extraction[object]] = []
            spare: list[Extraction[object]] = []
            for plugin_id in ids:
                exempt = self.options.overlaps == "all" or plugin_id in self.nested
                items = self.found.get((kind, plugin_id), {}).values()
                yields = plugin_id in self.engine._fallbacks
                (free if exempt else spare if yields else competing).extend(items)
            free += settle(competing, spare, self.engine._priorities)
            done = tuple(sorted(free, key=_order))
            self.resolved[(kind, ids)] = done
        return done

    # The steps of one call

    def result(self) -> ExtractionResult:
        for step in self.plan.steps:
            self._run_extractor(step)
        everything = {
            e.id: e
            for group in (self.plan.readable, self.plan.returned)
            for kind, ids in group.items()
            for e in self._resolve(kind, ids)
        }
        self._settle_links(everything)
        for link_step in self.plan.linkers:
            self._run_linker(link_step, everything)
        return self._finish(everything)

    def _dependency_failed(self, plugin_id: str, needs: frozenset[str]) -> bool:
        if not needs & self.failed:
            return False
        self.failed.add(plugin_id)
        self.issues.append(
            Issue("dependency_failed", "skipped: an extractor it depends on failed", plugin_id)
        )
        return True

    def _fail(self, plugin_id: str, error: Exception) -> None:
        """Report a plug-in failure. The original message may quote the document, so it is
        kept only as the cause of a raised error.
        """
        if isinstance(error, (InvalidCandidateError, UngroundedSpanError)):
            code, reason = "invalid_candidate", str(error)
        else:
            code, reason = "extractor_failed", f"failed with {type(error).__name__}"
        if self.options.on_error == "raise":
            raise ExtractorError(plugin_id, reason) from error
        logger.warning("%s %s", plugin_id, reason)
        self.failed.add(plugin_id)
        self.issues.append(Issue(code, reason, plugin_id))

    def _triggered(self, view: TextView, triggers: frozenset[str] | None) -> bool:
        if triggers is None or not self.engine._use_triggers:
            return True
        # Full lower-casing is fast and keeps every ASCII character in place, so
        # it is safe for ASCII triggers. Others need ASCII-only lower-casing.
        for plain in (True, False):
            group = [t for t in triggers if t.isascii() is plain]
            if not group:
                continue
            key = (view.name, plain)
            text = self.lowered.get(key)
            if text is None:
                text = view.text.lower() if plain else view.text.translate(_ASCII_LOWER)
                self.lowered[key] = text
            if any(trigger.translate(_ASCII_LOWER) in text for trigger in group):
                return True
        return False

    def _run_extractor(self, step: Step) -> None:
        spec = step.spec
        if self._dependency_failed(spec.id, step.needs):
            return
        try:
            view = self.view(spec.view)
            if not self._triggered(view, spec.triggers):
                return
            context = _Context(self, view, step)
            candidates = self.engine._extractors[spec.id].extract(view, context)
            builder = _Builder(self, step, view)
            for candidate in candidates:
                builder.add(candidate)
            links = builder.settle_links()
        except Exception as error:
            self._fail(spec.id, error)
            return
        for kind, items in builder.found.items():
            self.found[(kind, spec.id)] = items
            self.known.update(items)
        self.links.extend(links)

    def calibrated(
        self,
        plugin_id: str,
        version: str,
        kind: str,
        locale: str,
        rule: str | None,
        raw: float | None,
    ) -> float | None:
        groups = self.engine._calibrations.get((plugin_id, version, kind, locale.lower()))
        if groups is None:
            return None
        group = groups.get(rule or "*") or groups.get("*")
        return None if group is None else group.apply(raw)

    def _settle_links(self, everything: dict[str, Extraction[object]]) -> None:
        for spec, locale, pending in self.links:
            if pending.source_id == pending.target_id:
                continue  # Two candidates that turned out to be the same.
            if pending.source_id not in everything or (
                pending.target_type == "extraction" and pending.target_id not in everything
            ):
                continue
            link = pending.link
            self._add_relation(
                spec,
                locale,
                spec.view,
                RelationCandidate(
                    kind=link.kind,
                    source_id=pending.source_id,
                    target_id=pending.target_id,
                    target_type=pending.target_type,
                    raw_score=link.raw_score,
                    rule_id=link.rule_id,
                ),
                self.relations,
            )

    def _add_relation(
        self,
        spec: ExtractorSpec | LinkerSpec,
        locale: str,
        view: str,
        c: RelationCandidate,
        into: dict[str, Relation],
    ) -> None:
        raw = _score(c.raw_score)
        identity: dict[str, object] = {
            "kind": c.kind,
            "source_id": c.source_id,
            "target_id": c.target_id,
            "extractor_id": spec.id,
            "extractor_version": spec.version,
            "rule_id": c.rule_id,
        }
        relation = Relation(
            id=_digest(identity),
            kind=c.kind,
            source_id=c.source_id,
            target_id=c.target_id,
            target_type=c.target_type,
            confidence=self.calibrated(spec.id, spec.version, c.kind, locale, c.rule_id, raw),
            raw_score=raw,
            evidence=tuple(c.evidence),
            provenance=Provenance(spec.id, spec.version, c.rule_id, locale, view),
        )
        previous = into.get(relation.id)
        if previous is None or _higher(raw, previous.raw_score):
            into[relation.id] = relation

    def _run_linker(self, step: LinkStep, everything: dict[str, Extraction[object]]) -> None:
        spec = step.spec
        if self._dependency_failed(spec.id, step.needs):
            return
        made: dict[str, Relation] = {}
        try:
            context = _Context(self, None, step)
            for c in self.engine._linkers[spec.id].link(self.document, context):
                if c.kind not in spec.relations:
                    raise InvalidCandidateError(
                        "returned a relation kind its spec does not declare"
                    )
                if c.source_id not in everything:
                    raise InvalidCandidateError("a relation starts at an unknown extraction")
                if c.target_type not in ("extraction", "block"):
                    raise InvalidCandidateError("target_type must be 'extraction' or 'block'")
                _check_rule(c.rule_id)
                if c.target_type == "extraction" and c.target_id not in everything:
                    raise InvalidCandidateError("a relation points to an unknown extraction")
                if c.target_type == "block" and not self.document.has_block(c.target_id):
                    raise InvalidCandidateError("a relation points to an unknown block")
                for span in c.evidence:
                    _check_span(self.document.text, span.start, span.end)
                if c.kind in step.relations:
                    self._add_relation(spec, step.locale, "source", c, made)
        except Exception as error:
            self._fail(spec.id, error)
            return
        self.relations.update(made)

    def _keep(self, items: Iterable[Extraction[object] | Relation]) -> set[str]:
        """Apply ``min_confidence`` and return the ids that stay."""
        limit = self.options.min_confidence
        if limit is None:
            return {item.id for item in items}
        kept: set[str] = set()
        for item in items:
            if item.confidence is None:
                if self.options.on_uncalibrated == "error":
                    raise UncalibratedError(
                        f"{item.provenance.extractor_id} has no measured confidence for "
                        f"{item.kind!r}; pass on_uncalibrated='keep' or 'drop', "
                        "or leave out min_confidence"
                    )
                if self.options.on_uncalibrated == "keep":
                    kept.add(item.id)
            elif item.confidence >= limit:
                kept.add(item.id)
        return kept

    def _ends(self, relations: Iterable[Relation]) -> set[str]:
        """Return what relations asked for by name connect. The caller gets that too."""
        return {
            end
            for r in relations
            if r.kind in self.plan.requested_relations
            for end in (r.source_id, r.target_id)
        }

    def _finish(self, everything: dict[str, Extraction[object]]) -> ExtractionResult:
        plan = self.plan
        relations = [
            r for r in self.relations.values() if plan.relations is None or r.kind in plan.relations
        ]
        returned = {e.id for kind, ids in plan.returned.items() for e in self._resolve(kind, ids)}
        candidates = returned | self._ends(relations)
        relations = [r for r in relations if _connects(r, candidates)]
        kept_relations = self._keep(relations)
        kept = self._keep(e for e in everything.values() if e.id in candidates)
        relations = [r for r in relations if r.id in kept_relations and _connects(r, kept)]
        shown = kept & (returned | self._ends(relations))
        visible = [e for e in everything.values() if e.id in shown]
        position = {e.id: e.start for e in visible}
        return ExtractionResult(
            document=self.document,
            extractions=tuple(sorted(visible, key=_order)),
            relations=tuple(
                sorted(
                    relations,
                    key=lambda r: (position[r.source_id], r.kind, r.source_id, r.target_id, r.id),
                )
            ),
            issues=tuple(self.issues),
            locale=self.locale,
            codec=self.engine.codec,
            settings=RunSettings(
                extractors=tuple(sorted(step.spec.id for step in plan.steps)),
                overlaps=self.options.overlaps,
                min_confidence=self.options.min_confidence,
            ),
        )


class _Builder:
    """Checks the candidates of one extractor and turns them into extractions."""

    def __init__(self, run: _Run, step: Step, view: TextView) -> None:
        self.run = run
        self.spec = step.spec
        self.kinds = step.kinds
        self.locale = step.locale
        self.view = view
        self.found: dict[str, dict[str, Extraction[object]]] = {}
        self.keys: dict[str, str] = {}
        self.pending: list[tuple[str, str, Link]] = []
        self.provenances: dict[str | None, Provenance] = {}
        self.known_values = run.engine.codec.by_class

    def _source(self, start: int, end: int) -> tuple[int, int]:
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end <= len(self.view.text)
        ):
            raise InvalidCandidateError("a span is empty or outside the view")
        if self.view.name != "source":
            span = self.view.to_source(start, end)
            start, end = span.start, span.end
        text = self.run.document.text
        if text[start].isspace() or text[end - 1].isspace():
            raise InvalidCandidateError("a span begins or ends with whitespace")
        return start, end

    def _check_value(self, value: object | None) -> None:
        if value is not None and type(value) not in self.known_values:
            raise InvalidCandidateError(
                f"the value type {type(value).__name__} is not registered; "
                "use a core value or registry.add_value()"
            )

    def add(self, c: Candidate) -> None:
        if not isinstance(c, Candidate):
            raise InvalidCandidateError("extract() must yield Candidate objects")
        spec = self.spec
        if c.kind not in spec.kinds:
            raise InvalidCandidateError("returned a kind its spec does not declare")
        start, end = self._source(c.start, c.end)
        self._check_value(c.value)
        for value in c.alternatives:
            self._check_value(value)
        if c.alternatives and c.value is None:
            raise InvalidCandidateError("alternatives need a best value first")
        parts: tuple[Part, ...] = ()
        if c.parts:
            for part in c.parts:
                self._check_value(part.value)
            parts = tuple(Part(p.role, *self._source(p.start, p.end), p.value) for p in c.parts)
        evidence = tuple(Span(*self._source(s.start, s.end)) for s in c.evidence)
        raw = _score(c.raw_score)
        attributes = freeze_attributes(c.attributes) if c.attributes else ()
        _check_rule(c.rule_id)
        encode = self.run.engine.codec.encode
        # Use the final positions for ids, including those of linked results.
        # Plug-ins keep seeing positions in the section they are reading.
        shift = self.run.shift
        offset = shift.by if shift else 0
        identity: dict[str, object] = {
            "kind": c.kind,
            "start": start + offset,
            "end": end + offset,
            "value": encode(shift.value(c.value) if shift else c.value),
            "extractor_id": spec.id,
            "extractor_version": spec.version,
            "rule_id": c.rule_id,
        }
        if parts:
            placed = tuple(shift.part(p) for p in parts) if shift else parts
            identity["parts"] = [[p.role, p.start, p.end, encode(p.value)] for p in placed]
        extraction_id = _digest(identity)
        if c.key is not None:
            if c.key in self.keys:
                raise InvalidCandidateError("two candidates have the same key")
            self.keys[c.key] = extraction_id
        for link in c.links:
            if link.kind not in spec.relations:
                raise InvalidCandidateError("made a link of a kind its spec does not declare")
            _score(link.raw_score)
            _check_rule(link.rule_id)
            self.pending.append((c.kind, extraction_id, link))
        if c.kind not in self.kinds:
            return  # Checked, but another extractor is responsible or nobody asked.
        provenance = self.provenances.get(c.rule_id)
        if provenance is None:
            provenance = Provenance(spec.id, spec.version, c.rule_id, self.locale, spec.view)
            self.provenances[c.rule_id] = provenance
        group = self.found.setdefault(c.kind, {})
        previous = group.get(extraction_id)
        if previous is not None and not _higher(raw, previous.raw_score):
            return
        group[extraction_id] = Extraction(
            id=extraction_id,
            kind=c.kind,
            start=start,
            end=end,
            text=self.run.document.text[start:end],
            value=c.value,
            alternatives=tuple(c.alternatives),
            locale=self.run.locale,
            confidence=self.run.calibrated(
                spec.id, spec.version, c.kind, self.locale, c.rule_id, raw
            ),
            raw_score=raw,
            evidence=evidence,
            parts=parts,
            attributes=attributes,
            provenance=provenance,
        )

    def settle_links(self) -> list[tuple[ExtractorSpec, str, _PendingLink]]:
        """Turn link targets into ids, once every candidate is known."""
        settled: list[tuple[ExtractorSpec, str, _PendingLink]] = []
        for kind, source_id, link in self.pending:
            target_type: TargetType = "extraction"
            if link.key is not None:
                target = self.keys.get(link.key)
                if target is None:
                    raise InvalidCandidateError("a link names a key that no candidate has")
            elif link.block_id is not None:
                target, target_type = link.block_id, "block"
                if not self.run.document.has_block(target):
                    raise InvalidCandidateError("a link points to an unknown block")
            else:
                target = link.extraction_id or ""
                if target not in self.run.known:
                    raise InvalidCandidateError("a link points to an unknown extraction")
            if kind in self.kinds:
                pending = _PendingLink(source_id, target, target_type, link)
                settled.append((self.spec, self.locale, pending))
        return settled


def _check_span(text: str, start: int, end: int) -> None:
    if not 0 <= start < end <= len(text) or text[start].isspace() or text[end - 1].isspace():
        raise InvalidCandidateError("a span is empty, outside the text or has blank edges")


def _connects(relation: Relation, ids: set[str]) -> bool:
    return relation.source_id in ids and (
        relation.target_type == "block" or relation.target_id in ids
    )


def _check_rule(rule_id: str | None) -> None:
    if rule_id is not None and not isinstance(rule_id, str):
        raise InvalidCandidateError("rule_id must be str or None")


def _score(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidCandidateError("raw_score must be a finite number or None")
    return float(value)


def _higher(new: float | None, old: float | None) -> bool:
    return new is not None and (old is None or new > old)


def _digest(identity: dict[str, object]) -> str:
    return hashlib.sha256(canonical_json(identity)).hexdigest()[:16]


def _order(e: Extraction[object]) -> tuple[int, int, str, str, str]:
    return (e.start, e.start - e.end, e.kind, e.provenance.extractor_id, e.id)
