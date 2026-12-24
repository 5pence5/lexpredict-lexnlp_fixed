"""Typed facts from legal text, each with an exact position and an honest confidence.

The package name is a placeholder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lexnext.core.api import default_engine, extract, load_plugins, supported
from lexnext.core.calibration import Calibration
from lexnext.core.document import Annotation, Block, Document, Label, Origin
from lexnext.core.engine import Engine
from lexnext.core.errors import (
    ConfigurationError,
    CoreError,
    DependencyCycleError,
    DocumentTimeoutError,
    DuplicateIdError,
    ExtractorError,
    PluginLoadError,
    UncalibratedError,
    UngroundedSpanError,
    UnknownExtractorError,
    UnknownKindError,
    UnknownLanguageError,
    UnsupportedLocaleError,
    WorkerCrashError,
    WorkerStartError,
)
from lexnext.core.model import Extraction, Issue, Part, Provenance, Relation, Span
from lexnext.core.plugins import (
    Candidate,
    Context,
    Extractor,
    ExtractorSpec,
    LayerProvider,
    LazyResource,
    Link,
    Linker,
    LinkerSpec,
    RelationCandidate,
)
from lexnext.core.registry import Registry
from lexnext.core.result import ExtractionResult, RunSettings
from lexnext.core.values import (
    DateValue,
    DurationValue,
    IdentifierValue,
    MoneyValue,
    NumberValue,
    PercentValue,
    RangeValue,
    ReferenceValue,
    TextValue,
    ValueType,
    value_type,
)
from lexnext.core.views import TextView, ViewBuilder

if TYPE_CHECKING:
    from lexnext.core.batch import extract_many
    from lexnext.files import open_document
    from lexnext.summary import summarize

__version__ = "3.0.0.dev0"


def __getattr__(name: str) -> Any:
    # multiprocessing is slow to import and most callers never need it.
    if name == "extract_many":
        from lexnext.core.batch import extract_many  # noqa: PLC0415

        return extract_many
    if name == "open_document":
        from lexnext.files import open_document  # noqa: PLC0415

        return open_document
    if name == "summarize":
        from lexnext.summary import summarize  # noqa: PLC0415

        return summarize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Annotation",
    "Block",
    "Calibration",
    "Candidate",
    "ConfigurationError",
    "Context",
    "CoreError",
    "DateValue",
    "DependencyCycleError",
    "Document",
    "DocumentTimeoutError",
    "DuplicateIdError",
    "DurationValue",
    "Engine",
    "Extraction",
    "ExtractionResult",
    "Extractor",
    "ExtractorError",
    "ExtractorSpec",
    "IdentifierValue",
    "Issue",
    "Label",
    "LayerProvider",
    "LazyResource",
    "Link",
    "Linker",
    "LinkerSpec",
    "MoneyValue",
    "NumberValue",
    "Origin",
    "Part",
    "PercentValue",
    "PluginLoadError",
    "Provenance",
    "RangeValue",
    "ReferenceValue",
    "Registry",
    "Relation",
    "RelationCandidate",
    "RunSettings",
    "Span",
    "TextValue",
    "TextView",
    "UncalibratedError",
    "UngroundedSpanError",
    "UnknownExtractorError",
    "UnknownKindError",
    "UnknownLanguageError",
    "UnsupportedLocaleError",
    "ValueType",
    "ViewBuilder",
    "WorkerCrashError",
    "WorkerStartError",
    "__version__",
    "default_engine",
    "extract",
    "extract_many",
    "load_plugins",
    "open_document",
    "summarize",
    "supported",
    "value_type",
]
