"""Registers the UK pack."""

from __future__ import annotations

from lexnext import Registry

from .cases import UKCases
from .courts import UKCourts
from .legislation import UKLegislation
from .numbers import UKNumbers


def register(registry: Registry) -> None:
    """Add every extractor of this pack."""
    for extractor in (UKLegislation(), UKCases(), UKCourts(), UKNumbers()):
        registry.add(extractor)
