"""Collects plug-ins. An :class:`~lexnext.core.engine.Engine` then takes a snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, final

from lexnext.core.calibration import Calibration
from lexnext.core.errors import DuplicateIdError
from lexnext.core.plugins import Extractor, LayerProvider, Linker, check_locale
from lexnext.core.values import ValueCodec, ValueType, is_custom_tag, value_type
from lexnext.core.views import (
    SOURCE,
    WHITESPACE,
    ViewBuilderFunction,
    source_view,
    whitespace_view,
)


@final
class Registry:
    """A mutable collection of extractors, linkers, layers, views, values and calibrations."""

    def __init__(self) -> None:
        self.extractors: dict[str, Extractor] = {}
        self.linkers: dict[str, Linker] = {}
        self.layers: dict[str, LayerProvider] = {}
        self.views: dict[str, ViewBuilderFunction] = {
            SOURCE: source_view,
            WHITESPACE: whitespace_view,
        }
        self.calibrations: dict[tuple[str, str, str, str], Calibration] = {}
        self.codec = ValueCodec()

    def _check_new_id(self, plugin_id: str) -> None:
        if plugin_id in self.extractors or plugin_id in self.linkers or plugin_id in self.layers:
            raise DuplicateIdError(f"a plug-in with id {plugin_id!r} is already registered")

    def add(self, extractor: Extractor) -> None:
        """Register an extractor."""
        if not isinstance(extractor, Extractor):
            raise TypeError("an extractor needs 'spec' and 'extract'")
        self._check_new_id(extractor.spec.id)
        self.extractors[extractor.spec.id] = extractor

    def add_linker(self, linker: Linker) -> None:
        """Register a linker."""
        if not isinstance(linker, Linker):
            raise TypeError("a linker needs 'spec' and 'link'")
        self._check_new_id(linker.spec.id)
        self.linkers[linker.spec.id] = linker

    def add_layer(self, provider: LayerProvider) -> None:
        """Register a provider of shared structure, such as sentences."""
        if not isinstance(provider, LayerProvider):
            raise TypeError(
                "a layer provider needs id, version, layer, locales, priority and build"
            )
        self._check_new_id(provider.id)
        for locale in provider.locales:
            check_locale(locale)
        self.layers[provider.id] = provider

    def add_view(self, name: str, build: ViewBuilderFunction) -> None:
        """Register a text view under a name."""
        if name in self.views:
            raise DuplicateIdError(f"a view named {name!r} is already registered")
        self.views[name] = build

    def add_value_type(self, kind: ValueType) -> None:
        """Register a value type with its own JSON functions."""
        if not is_custom_tag(kind.tag):
            raise ValueError(
                "the tag of a plug-in value type must contain a dot, such as 'acme.party'"
            )
        if kind.tag in self.codec.by_tag or kind.cls in self.codec.by_class:
            raise DuplicateIdError(f"value type {kind.tag!r} or its class is already registered")
        self.codec.by_tag[kind.tag] = kind
        self.codec.by_class[kind.cls] = kind

    def add_value(self, tag: str, cls: type[Any]) -> None:
        """Register a frozen dataclass as a value type, using its type hints.

        Registering the same class under the same tag again is harmless, so
        plug-ins that share a class can each register it.
        """
        known = self.codec.by_tag.get(tag)
        if known is not None and known.cls is cls:
            return
        self.add_value_type(value_type(tag, cls))

    def add_calibration(self, table: Calibration | Mapping[str, Any]) -> None:
        """Register a calibration table, after checking it."""
        calibration = table if isinstance(table, Calibration) else Calibration.from_dict(table)
        if calibration.key in self.calibrations:
            raise DuplicateIdError("a calibration for the same extractor and kind is registered")
        self.calibrations[calibration.key] = calibration
