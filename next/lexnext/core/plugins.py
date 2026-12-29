"""What plug-in authors implement: extractors, layer providers and linkers."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final, Protocol, final, runtime_checkable

from lexnext.core.document import Document
from lexnext.core.model import Extraction, Part, Scalar, Span, TargetType, is_kind
from lexnext.core.views import SOURCE, TextView

_LOCALE: Final = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*")
_ID: Final = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+")


def check_locale(locale: str) -> str:
    """Return the locale in lower case, or raise when it is not a BCP 47 tag."""
    if not isinstance(locale, str):
        raise TypeError("locale must be str")
    if not _LOCALE.fullmatch(locale):
        raise ValueError("locale must be a BCP 47 tag such as 'en' or 'en-GB'")
    lowered = locale.lower()
    if lowered.endswith("-uk"):
        raise ValueError(f"the country code of the United Kingdom is GB: use '{locale[:-2]}GB'")
    return lowered


def _check_common(
    plugin_id: str, version: str, locales: frozenset[str], kinds: Iterable[str]
) -> None:
    if not _ID.fullmatch(plugin_id):
        raise ValueError("a plug-in id must be dotted, such as 'example.ref'")
    if not version:
        raise ValueError("a plug-in needs a version")
    if not locales:
        raise ValueError("a plug-in needs at least one locale; use 'und' for any language")
    for locale in locales:
        check_locale(locale)
    for kind in kinds:
        if not is_kind(kind):
            raise ValueError(f"{kind!r} is not a valid kind")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractorSpec:
    """What the engine needs to know about an extractor before running it."""

    id: str
    """Dotted and unique, such as ``example.ref``."""
    version: str
    """Change it whenever the output can change."""
    kinds: frozenset[str]
    """Every kind it may emit."""
    locales: frozenset[str]
    """Such as ``en`` or ``en-GB``. ``und`` means any language."""
    view: str = SOURCE
    layers: frozenset[str] = frozenset()
    """Shared structure it needs, such as ``sentences``."""
    optional_layers: frozenset[str] = frozenset()
    """Layers that help. ``context.layer()`` returns nothing when they are missing."""
    depends_on: frozenset[str] = frozenset()
    """Kinds it cannot work without. Sub-kinds count, unless it emits one of them itself."""
    uses: frozenset[str] = frozenset()
    """Kinds it reads when some extractor provides them. They run first, so two
    extractors cannot use each other's results."""
    relations: frozenset[str] = frozenset()
    """Every relation kind its links may have."""
    nested: bool = False
    """Whether its results may overlap others of the same kind, as sections do."""
    fallback: bool = False
    """Whether its results give way to any overlapping result of another extractor, even
    a shorter one, unless that one is a reference that could not be resolved."""
    triggers: frozenset[str] | None = None
    """Skip the extractor when none of these is in the text. ASCII case is ignored."""
    priority: int = 0

    def __post_init__(self) -> None:
        for name in (
            "kinds",
            "locales",
            "layers",
            "optional_layers",
            "depends_on",
            "uses",
            "relations",
        ):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"{name} must be a set of strings, not one string")
            object.__setattr__(self, name, frozenset(value))
        if self.triggers is not None:
            if isinstance(self.triggers, str):
                raise TypeError("triggers must be a set of strings, not one string")
            object.__setattr__(self, "triggers", frozenset(self.triggers))
            if not self.triggers or "" in self.triggers:
                raise ValueError("triggers must be non-empty strings, or None")
        _check_common(
            self.id,
            self.version,
            self.locales,
            (*self.kinds, *self.depends_on, *self.uses, *self.relations),
        )
        if not self.kinds:
            raise ValueError("an extractor needs at least one kind")
        if self.kinds & self.relations:
            raise ValueError("a relation kind must differ from every extraction kind")


@dataclass(frozen=True, slots=True, kw_only=True)
class Link:
    """A link from a candidate to something else in the document.

    Give exactly one target: the ``key`` of another candidate from the same
    extractor, an ``extraction_id`` from ``context.results()``, or a
    ``block_id`` of the document.
    """

    kind: str
    key: str | None = None
    extraction_id: str | None = None
    block_id: str | None = None
    raw_score: float | None = None
    rule_id: str | None = None

    def __post_init__(self) -> None:
        if sum(t is not None for t in (self.key, self.extraction_id, self.block_id)) != 1:
            raise ValueError("a link needs exactly one of key, extraction_id and block_id")


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """What an extractor returns. All positions are view positions."""

    kind: str
    start: int
    end: int
    value: object | None = None
    alternatives: tuple[object, ...] = ()
    raw_score: float | None = None
    rule_id: str | None = None
    evidence: tuple[Span, ...] = ()
    parts: tuple[Part, ...] = ()
    attributes: Mapping[str, Scalar] = field(default_factory=dict)
    key: str | None = None
    """A name other candidates of this extractor can link to. Not in the output."""
    links: tuple[Link, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class RelationCandidate:
    """What a linker returns. Evidence is in source positions."""

    kind: str
    source_id: str
    target_id: str
    target_type: TargetType = "extraction"
    raw_score: float | None = None
    rule_id: str | None = None
    evidence: tuple[Span, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkerSpec:
    """What the engine needs to know about a linker."""

    id: str
    version: str
    relations: frozenset[str]
    """Every relation kind it may emit."""
    locales: frozenset[str]
    depends_on: frozenset[str]
    uses: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("relations", "locales", "depends_on", "uses"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"{name} must be a set of strings, not one string")
            object.__setattr__(self, name, frozenset(value))
        _check_common(
            self.id, self.version, self.locales, (*self.relations, *self.depends_on, *self.uses)
        )
        if not self.relations:
            raise ValueError("a linker needs at least one relation kind")


class Context(Protocol):
    """Read-only access to everything else known about the document."""

    @property
    def locale(self) -> str:
        """The locale the caller asked for."""
        ...

    @property
    def document(self) -> Document:
        """The whole document, with its blocks."""
        ...

    @property
    def wanted(self) -> frozenset[str]:
        """The kinds of this plug-in that the caller or another plug-in uses.

        Work that serves no other kind can be left out. Everything else is thrown
        away anyway, so a plug-in may ignore this. For a linker these are its relations.
        """
        ...

    def layer(self, name: str) -> tuple[Span, ...]:
        """Return a declared layer as spans in the current view."""
        ...

    def results(self, kind: str) -> tuple[Extraction[object], ...]:
        """Return resolved extractions of a declared kind, in source positions."""
        ...

    def to_view(self, span: Span) -> Span | None:
        """Convert a source span to the current view."""
        ...

    def part(self, role: str, extraction: Extraction[object]) -> Part | None:
        """Return another extractor's result as a part, in view positions, with its value."""
        ...


@runtime_checkable
class Extractor(Protocol):
    """Finds things in a text view.

    A plug-in with slow resources may also have a ``load()`` method without
    arguments. Batch workers call it before they take documents, so that
    loading does not count towards a document's time limit.
    """

    @property
    def spec(self) -> ExtractorSpec:
        """The extractor's description. Must not change."""
        ...

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Return everything found."""
        ...


@runtime_checkable
class LayerProvider(Protocol):
    """Builds shared structure, such as sentences or tokens."""

    @property
    def id(self) -> str:
        """Dotted and unique."""
        ...

    @property
    def version(self) -> str:
        """Change it whenever the output can change."""
        ...

    @property
    def layer(self) -> str:
        """The name extractors ask for, such as ``sentences``."""
        ...

    @property
    def locales(self) -> frozenset[str]:
        """The languages it works for."""
        ...

    @property
    def priority(self) -> int:
        """The highest wins when several providers fit."""
        ...

    def build(self, view: TextView) -> Iterable[Span]:
        """Return spans in order and without overlaps."""
        ...


@runtime_checkable
class Linker(Protocol):
    """Connects extractions after all of them have been found."""

    @property
    def spec(self) -> LinkerSpec:
        """The linker's description. Must not change."""
        ...

    def link(self, document: Document, context: Context) -> Iterable[RelationCandidate]:
        """Return the relations found."""
        ...


@final
class LazyResource[T]:
    """Loads something large on first use, once, even when threads race.

    A failed load is tried again on the next use.
    """

    __slots__ = ("_loader", "_lock", "_value")

    def __init__(self, loader: Callable[[], T]) -> None:
        self._loader = loader
        self._lock = threading.Lock()
        self._value: tuple[T] | None = None

    def get(self) -> T:
        """Return the resource, loading it if needed."""
        value = self._value
        if value is None:
            with self._lock:
                value = self._value
                if value is None:
                    value = (self._loader(),)
                    self._value = value
        return value[0]
