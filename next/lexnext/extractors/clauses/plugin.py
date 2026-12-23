"""Registers the clause classifier."""

from __future__ import annotations

import json
from importlib.resources import files

from lexnext import Registry

from .extractor import UNKNOWN, ClauseExtractor, ClauseValue


def register(registry: Registry) -> None:
    """Add the extractor, its value type and its measured confidence."""
    registry.add_value("clause.label", ClauseValue)
    registry.add(ClauseExtractor())
    table = json.loads(files(__package__).joinpath("calibration.json").read_text("utf-8"))
    for kind in table["kinds"]:
        registry.add_calibration({**table["shared"], "kind": kind, "groups": table["groups"]})
    registry.add_calibration(
        {**table["shared"], "kind": f"clause.{UNKNOWN}", "groups": table["unknown"]}
    )
