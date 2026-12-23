"""Runs plug-ins over a document and turns candidates into checked results."""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Final, Literal, final

from lexnext.core.document import Document
from lexnext.core.errors import (
    ExtractorError,
    InvalidCandidateError,
    UncalibratedError,
    UngroundedSpanError,
)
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
from lexnext.core.overlap import longest
from lexnext.core.planning import LinkStep, Plan, Planner, Step
from lexnext.core.plugins import (
    Candidate,
    ExtractorSpec,
    Link,
    LinkerSpec,
    RelationCandidate,
)
from lexnext.core.registry import Registry
from lexnext.core.result import ExtractionResult, canonical_json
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
        self._views = dict(registry.views)
        self._calibrations = dict(registry.calibrations)
        self.codec = ValueCodec(dict(registry.codec.by_class), dict(registry.codec.by_tag))
        self._planner = Planner(registry)
        self._priorities = {i: spec.priority for i, spec in self._planner.extractors.items()}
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
            raise TypeError("kinds and extractors must be collections of strings")
        key = (
            locale,
            None if kinds is None else frozenset(kinds),
            None if extractors is None else frozenset(extractors),
        )
        plan = self._plans.get(key)
        if plan is None:
            plan = self._planner.plan(
                locale,
                None if kinds is None else sorted(set(kinds)),
                extractors,
            )
            if len(self._plans) < 1000:
                self._plans[key] = plan
        return plan

    def extract(
        self,
        text: str | Document,
        *,
        locale: str,
        kinds: Collection[str] | None = None,
        extractors: Collection[str] | None = None,
        min_confidence: float | None = None,
        on_uncalibrated: OnUncalibrated = "error",
        overlaps: Overlaps = "longest",
        on_error: OnError = "raise",
    ) -> ExtractionResult:
        """Find everything asked for in one document. See :func:`lexnext.extract`."""
        options = Options(min_confidence, on_uncalibrated, overlaps, on_error)
        plan = self.plan(locale, kinds, extractors)
        document = text if isinstance(text, Document) else Document(text)
        return _Run(self, plan, document, locale, options).result()


@dataclass(frozen=True, slots=True)
class _PendingLink:
    source_id: str
    target_id: str
    target_type: TargetType
    link: Link


class _Context:
    """The read-only context handed to one plug-in."""

    __slots__ = ("_kinds", "_layers", "_run", "_view", "document", "locale")

    def __init__(
        self, run: _Run, view: TextView | None, layers: frozenset[str], kinds: frozenset[str]
    ) -> None:
        self._run = run
        self._view = view
        self._layers = layers
        self._kinds = kinds
        self.document = run.document
        self.locale = run.locale

    def layer(self, name: str) -> tuple[Span, ...]:
        if self._view is None or name not in self._layers:
            raise LookupError(f"the layer {name!r} is not declared in the spec")
        return self._run.layer(name, self._view)

    def results(self, kind: str) -> tuple[Extraction[object], ...]:
        if not any(kind_matches(declared, kind) for declared in self._kinds):
            raise LookupError(f"the kind {kind!r} is not declared in the spec")
        return self._run.results(kind)

    def to_view(self, span: Span) -> Span | None:
        return span if self._view is None else self._view.to_view(span)


class _Run:
    """All state of one call. Nothing here outlives it."""

    def __init__(
        self, engine: Engine, plan: Plan, document: Document, locale: str, options: Options
    ) -> None:
        self.engine = engine
        self.plan = plan
        self.document = document
        self.locale = locale
        self.options = options
        self.issues = list(plan.issues)
        self.failed: set[str] = set()
        self.found: dict[str, dict[str, Extraction[object]]] = {}
        self.resolved: dict[str, tuple[Extraction[object], ...]] = {}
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
            if not isinstance(view, TextView) or view.document is not self.document:
                raise InvalidCandidateError(
                    "the view builder did not return a view of the document"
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

    def results(self, requested: str) -> tuple[Extraction[object], ...]:
        """Return the resolved extractions of a kind, sub-kinds included, in order."""
        kinds = [kind for kind in self.plan.producers if kind_matches(requested, kind)]
        if len(kinds) == 1:
            return self._resolve(kinds[0])
        return tuple(sorted((e for kind in kinds for e in self._resolve(kind)), key=_order))

    def _resolve(self, kind: str) -> tuple[Extraction[object], ...]:
        done = self.resolved.get(kind)
        if done is None:
            items = list(self.found.get(kind, {}).values())
            if self.options.overlaps == "longest" and kind not in self.plan.nested:
                items = longest(items, self.engine._priorities)
            done = tuple(sorted(items, key=_order))
            self.resolved[kind] = done
        return done

    # The steps of one call

    def result(self) -> ExtractionResult:
        for step in self.plan.steps:
            self._run_extractor(step)
        everything = {e.id: e for kind in self.plan.producers for e in self._resolve(kind)}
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
            context = _Context(self, view, spec.layers, spec.depends_on | spec.uses)
            candidates = self.engine._extractors[spec.id].extract(view, context)
            builder = _Builder(self, step, view)
            for candidate in candidates:
                builder.add(candidate)
            links = builder.settle_links()
        except Exception as error:
            self._fail(spec.id, error)
            return
        for kind, items in builder.found.items():
            self.found.setdefault(kind, {}).update(items)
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
        table = self.engine._calibrations.get((plugin_id, version, kind, locale))
        return None if table is None else table.apply(rule, raw)

    def _settle_links(self, everything: dict[str, Extraction[object]]) -> None:
        for spec, locale, pending in self.links:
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
            context = _Context(self, None, frozenset(), spec.depends_on | spec.uses)
            for c in self.engine._linkers[spec.id].link(self.document, context):
                if c.kind not in spec.relations:
                    raise InvalidCandidateError(
                        "returned a relation kind its spec does not declare"
                    )
                if c.source_id not in everything:
                    raise InvalidCandidateError("a relation starts at an unknown extraction")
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

    def _finish(self, everything: dict[str, Extraction[object]]) -> ExtractionResult:
        plan = self.plan
        relations = [
            r for r in self.relations.values() if plan.relations is None or r.kind in plan.relations
        ]
        # Asking for a relation by name also returns what it connects.
        ends = {
            end
            for r in relations
            if r.kind in plan.requested_relations
            for end in (r.source_id, r.target_id)
        }
        visible = [e for e in everything.values() if e.kind in plan.returned or e.id in ends]
        kept = self._keep(visible)
        relations = [
            r
            for r in relations
            if r.source_id in kept and (r.target_type == "block" or r.target_id in kept)
        ]
        kept_relations = self._keep(relations)
        position = {e.id: e.start for e in visible}
        return ExtractionResult(
            document=self.document,
            extractions=tuple(sorted((e for e in visible if e.id in kept), key=_order)),
            relations=tuple(
                sorted(
                    (r for r in relations if r.id in kept_relations),
                    key=lambda r: (position[r.source_id], r.kind, r.source_id, r.target_id, r.id),
                )
            ),
            issues=tuple(self.issues),
            codec=self.engine.codec,
        )


class _Builder:
    """Checks the candidates of one extractor and turns them into extractions."""

    def __init__(self, run: _Run, step: Step, view: TextView) -> None:
        self.run = run
        self.spec = step.spec
        self.locales = step.locales
        self.view = view
        self.found: dict[str, dict[str, Extraction[object]]] = {}
        self.keys: dict[str, str] = {}
        self.pending: list[tuple[str, str, Link]] = []
        self.provenances: dict[tuple[str | None, str], Provenance] = {}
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
        locale = self.locales.get(c.kind)
        encode = self.run.engine.codec.encode
        identity: dict[str, object] = {
            "kind": c.kind,
            "start": start,
            "end": end,
            "value": encode(c.value),
            "extractor_id": spec.id,
            "extractor_version": spec.version,
            "rule_id": c.rule_id,
        }
        if parts:
            identity["parts"] = [[p.role, p.start, p.end, encode(p.value)] for p in parts]
        extraction_id = _digest(identity)
        if c.key is not None:
            if c.key in self.keys:
                raise InvalidCandidateError("two candidates have the same key")
            self.keys[c.key] = extraction_id
        for link in c.links:
            if link.kind not in spec.relations:
                raise InvalidCandidateError("made a link of a kind its spec does not declare")
            self.pending.append((c.kind, extraction_id, link))
        if locale is None:
            return  # Checked, but another extractor is responsible or nobody asked.
        provenance = self.provenances.get((c.rule_id, locale))
        if provenance is None:
            provenance = Provenance(spec.id, spec.version, c.rule_id, locale, spec.view)
            self.provenances[(c.rule_id, locale)] = provenance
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
            confidence=self.run.calibrated(spec.id, spec.version, c.kind, locale, c.rule_id, raw),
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
                if not any(target in group for group in self.run.found.values()):
                    raise InvalidCandidateError("a link points to an unknown extraction")
            locale = self.locales.get(kind)
            if locale is not None:
                pending = _PendingLink(source_id, target, target_type, link)
                settled.append((self.spec, locale, pending))
        return settled


def _check_span(text: str, start: int, end: int) -> None:
    if not 0 <= start < end <= len(text) or text[start].isspace() or text[end - 1].isspace():
        raise InvalidCandidateError("a span is empty, outside the text or has blank edges")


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
