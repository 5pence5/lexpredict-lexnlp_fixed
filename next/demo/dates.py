"""Work out due dates with the 3.0 core, which knows holidays and says what it doubts."""

from __future__ import annotations

import datetime
import importlib
import json
from collections.abc import Callable
from typing import Any

from reading import CORE

NEEDED = {"certain", "missing_code"}
type Timeline = Callable[[str, str, str], dict[str, Any]]


def core_timeline() -> Timeline | None:
    """Return a function that dates the deadlines, or None when this copy of the core cannot.

    It takes the contract, the event dates as a JSON object, and the first day
    to look at for deadlines that repeat ("" leaves those without a date).
    """
    try:
        module = importlib.import_module(f"{CORE}.extractors.deadlines.timeline")
    except ModuleNotFoundError:
        return None
    # Older versions do not say what they doubt. The page then counts by itself.
    entry = module.TimelineEntry
    if NEEDED - {*dir(entry), *entry.__annotations__}:
        return None

    def run(text: str, events: str = "{}", start: str = "") -> dict[str, Any]:
        known = {k: datetime.date.fromisoformat(v) for k, v in json.loads(events).items()}
        window = None
        if start:
            first = datetime.date.fromisoformat(start)
            window = (first, first + datetime.timedelta(days=366))
        return {"timeline": as_rows(module.timeline(text, known, window=window), start)}

    return run


def as_rows(entries: Any, start: str = "") -> list[dict[str, Any]]:
    """Return one row for each deadline. A deadline that repeats keeps its next date only."""
    rows: dict[tuple[int, int], dict[str, Any]] = {}
    for entry in entries:
        due = entry.due
        row = {
            "start": entry.start,
            "end": entry.end,
            "event": entry.trigger,
            "meaning": entry.meaning,
            "date": due.date.isoformat()[:10] if due else None,
            "certain": entry.certain,
            "doubts": list(due.doubts) if due else [],
            "missing": entry.missing,
            "needs_event": entry.missing_code == "event_date" and entry.trigger is not None,
            "repeats": entry.missing_code == "window",
        }
        key = (entry.start, entry.end)
        earlier = rows.get(key)
        if earlier is None:
            rows[key] = row
            continue
        earlier["repeats"] = True
        dates = sorted(
            (r for r in (earlier, row) if r["date"]), key=lambda r: (r["date"] < start, r["date"])
        )
        if dates:
            rows[key] = {**dates[0], "repeats": True}
    return list(rows.values())


def with_timeline(engine: Callable[[Any], Any], timeline: Timeline) -> Callable[[Any], Any]:
    """Add the dates that the contract settles by itself to an engine's result."""

    def run(contract: Any) -> dict[str, Any]:
        found = engine(contract)
        result: dict[str, Any] = found.to_dict() if hasattr(found, "to_dict") else found
        text = contract if isinstance(contract, str) else contract.text
        return {**result, **timeline(text, "{}", "")}

    return run
