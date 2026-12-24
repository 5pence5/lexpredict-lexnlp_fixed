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
