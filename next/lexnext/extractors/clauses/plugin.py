"""Registers the clause classifier."""

from __future__ import annotations

import json
from importlib.resources import files

from lexnext import Registry

from .confidence import add_confidence
from .extractor import ClauseExtractor, ClauseValue


def register(registry: Registry) -> None:
    """Add the extractor, its value type and its measured confidence."""
    registry.add_value("clause.label", ClauseValue)
    registry.add(ClauseExtractor())
    table = json.loads(files(__package__).joinpath("calibration.json").read_text("utf-8"))
    add_confidence(registry, table, table["shared"]["extractor_version"])
