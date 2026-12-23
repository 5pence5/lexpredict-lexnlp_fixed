"""Registers the UK pack."""

from __future__ import annotations

from lexnext import Registry

from .legislation import UKLegislation


def register(registry: Registry) -> None:
    """Add every extractor of this pack."""
    registry.add(UKLegislation())
