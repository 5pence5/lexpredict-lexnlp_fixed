"""Tells a registry how often labels with a given score were right."""

from __future__ import annotations

from typing import Any

from lexnext import Registry

from .extractor import UNKNOWN


def add_confidence(registry: Registry, table: dict[str, Any], version: str) -> None:
    """Add the measured confidence of one version of an extractor."""
    shared = {**table["shared"], "extractor_version": version}
    for kind in table["kinds"]:
        registry.add_calibration({**shared, "kind": kind, "groups": table["groups"]})
    registry.add_calibration({**shared, "kind": f"clause.{UNKNOWN}", "groups": table["unknown"]})
