"""The functions most callers need."""

from __future__ import annotations

import importlib
import pkgutil
import threading
from collections.abc import Collection
from typing import Final

from lexnext.core.document import Document
from lexnext.core.engine import (
    Engine,
    OnError,
    OnUncalibrated,
    Overlaps,
    SupportedKind,
)
from lexnext.core.errors import PluginLoadError
from lexnext.core.registry import Registry
from lexnext.core.result import ExtractionResult

ROOT_PACKAGE: Final = __name__.split(".", maxsplit=1)[0]
ENTRY_POINT_GROUP: Final = f"{ROOT_PACKAGE}.plugins"
BUNDLED_GROUPS: Final = ("extractors", "packs")

_lock: Final = threading.Lock()
_default: Engine | None = None


def bundled_plugins() -> tuple[str, ...]:
    """Return the names of the plug-ins shipped inside this package.

    Every sub-package of ``extractors`` and ``packs`` with a ``plugin`` module
    is one, and so is ``structure``. No list has to be edited to add another.
    """
    found = ["structure"]
    for group in BUNDLED_GROUPS:
        package = importlib.import_module(f"{ROOT_PACKAGE}.{group}")
        for module in pkgutil.iter_modules(package.__path__):
            if module.ispkg and any(
                inner.name == "plugin"
                for inner in pkgutil.iter_modules(
                    [f"{path}/{module.name}" for path in package.__path__]
                )
            ):
                found.append(f"{group}.{module.name}")
    return tuple(sorted(found))


def load_plugins(registry: Registry, *, skip: Collection[str] = ()) -> None:
    """Register every bundled and installed plug-in that is not skipped."""
    for name in bundled_plugins():
        if name in skip:
            continue
        try:
            module = importlib.import_module(f"{ROOT_PACKAGE}.{name}.plugin")
            module.register(registry)
        except Exception as error:
            raise PluginLoadError(f"bundled plug-in {name!r} could not be loaded") from error
    from importlib.metadata import entry_points  # noqa: PLC0415 - slow to import

    installed = entry_points(group=ENTRY_POINT_GROUP)
    for entry in sorted(installed, key=lambda e: (e.name, e.value)):
        if entry.name in skip:
            continue
        package = entry.dist.name if entry.dist is not None else "unknown package"
        try:
            entry.load()(registry)
        except Exception as error:
            raise PluginLoadError(
                f"plug-in {entry.name!r} from {package!r} could not be loaded"
            ) from error


def default_engine(skip: Collection[str] = ()) -> Engine:
    """Return an engine with every bundled and installed plug-in.

    Without ``skip`` the engine is built once and shared.
    """
    global _default  # noqa: PLW0603
    if skip:
        registry = Registry()
        load_plugins(registry, skip=skip)
        return Engine(registry)
    if _default is None:
        with _lock:
            if _default is None:
                registry = Registry()
                load_plugins(registry)
                _default = Engine(registry)
    return _default


def extract(
    text: str | Document,
    *,
    locale: str | None = None,
    kinds: Collection[str] | None = None,
    extractors: Collection[str] | None = None,
    min_confidence: float | None = None,
    on_uncalibrated: OnUncalibrated = "error",
    overlaps: Overlaps = "longest",
    on_error: OnError = "raise",
    engine: Engine | None = None,
) -> ExtractionResult:
    """Find everything asked for in one document.

    Args:
        text: The document. It is never changed. Where a reader marked a
            ``reading.gap``, the two sides are read independently. All positions
            in the result refer to the original document.
        locale: BCP 47 tag, or ``None`` to work out the language from the text. Give it
            when you know it: only a region settles which part of 1/2/2027 is the month.
            ``en-GB`` falls back to ``en``. Plug-ins for any language always run.
        kinds: What to look for. ``date`` includes ``date.effective``. ``None`` means
            everything the locale supports.
        extractors: Use only these plug-in ids.
        min_confidence: Leave out results with a lower measured confidence.
        on_uncalibrated: What ``min_confidence`` does with results nobody measured.
        overlaps: ``longest`` keeps one of several overlapping results of a kind.
        on_error: ``collect`` reports plug-in failures as issues instead of raising.
        engine: The plug-ins to use. ``None`` means every installed one.

    """
    return (engine or default_engine()).extract(
        text,
        locale=locale,
        kinds=kinds,
        extractors=extractors,
        min_confidence=min_confidence,
        on_uncalibrated=on_uncalibrated,
        overlaps=overlaps,
        on_error=on_error,
    )


def supported(engine: Engine | None = None) -> tuple[SupportedKind, ...]:
    """Return every kind with its locales and the plug-ins that produce it."""
    return (engine or default_engine()).supported()
