from __future__ import annotations

import json

import pytest

from lexnext.portfolio import COLUMNS, row_from_json, row_to_json

from .samples import risks, row


def test_a_row_survives_json() -> None:
    before = row(problems=("odd \ud800 mark",), same_as="b.txt", findings=risks())
    assert row_from_json(json.loads(json.dumps(row_to_json(before)))) == before


@pytest.mark.parametrize(
    ("place", "value"),
    [
        ("status", "maybe"),
        ("file", 3),
        ("same_as", 12),
        ("cells", ["date"]),
        ("cells", {"date": {"state": "found", "sources": [None]}}),
        ("cells", {"date": {"state": "found", "day": "2026-02-31"}}),
        ("cells", {"largest": {"state": "check", "number": "many"}}),
        ("cells", {"largest": {"state": "found", "number": "NaN"}}),
        ("cells", {"largest": {"state": "check", "number": "Infinity"}}),
        ("cells", {"start": {"state": "found", "sources": [{"start": 7, "end": 1}]}}),
        ("cells", {"start": {"state": "check", "sources": [{"end": 1, "clause": 12}]}}),
        ("cells", {"start": {"state": "check", "why": "uncertain"}}),
        ("dates", [{"what": "Ends", "day": "2027-06-30", "certain": "false"}]),
        ("dates", [{"what": "Ends", "day": "2027-06-30", "ends": "2027-06-31"}]),
        ("dates", [{"what": "Ends", "day": "2027-06-30", "repeats": -12}]),
        ("dates", [{"what": "Ends", "day": "2027-06-30", "repeats": True}]),
        ("dates", [{"what": "Ends", "day": "2027-06-30", "repeats": "12"}]),
        ("findings", [{"check": "x", "what": "x", "group": "x", "sure": "0", "weight": 1}]),
        ("problems", "unknown"),
        ("cells", {"date": {"state": "sure"}}),
        ("dates", [{}]),
        ("findings", [{}]),
    ],
)
def test_a_damaged_row_is_refused(place: str, value: object) -> None:
    data = row_to_json(row()) | {place: value}
    with pytest.raises((ValueError, KeyError, TypeError)):
        row_from_json(data)


def test_doubts_are_counted_and_columns_are_unique() -> None:
    assert row().to_check == 1
    assert len({c.key for c in COLUMNS}) == len({c.title for c in COLUMNS}) == len(COLUMNS)
