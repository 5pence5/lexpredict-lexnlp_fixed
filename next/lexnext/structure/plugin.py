"""Registers the shared layers ``sentences`` and ``segments``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lexnext.core.document import Document
from lexnext.core.model import Span
from lexnext.core.registry import Registry
from lexnext.core.views import TextView
from lexnext.structure.sentences import segments, sentences


@dataclass(frozen=True, slots=True)
class StructureLayer:
    """A layer worked out on the source text and shown in whichever view asks."""

    layer: str
    find: Callable[[Document], tuple[Span, ...]]
    version: str = "1.2.0"
    locales: frozenset[str] = frozenset({"en"})
    priority: int = 0

    @property
    def id(self) -> str:
        """Dotted and unique."""
        return f"structure.{self.layer}"

    def build(self, view: TextView) -> Iterable[Span]:
        """Return the spans in view positions."""
        last = 0
        for span in self.find(view.document):
            shown = view.to_view(span)
            if shown is not None and shown.end > last:
                yield Span(max(last, shown.start), shown.end)
                last = shown.end


def register(registry: Registry) -> None:
    """Add both layers."""
    registry.add_layer(StructureLayer("sentences", sentences))
    registry.add_layer(StructureLayer("segments", segments))
