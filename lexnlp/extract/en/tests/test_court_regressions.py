"""Regression tests for courts which were missed or attributed to the wrong place."""

import csv
from pathlib import Path

import pytest

from lexnlp.extract.common.base_path import lexnlp_base_path
from lexnlp.extract.en.courts import get_court_annotations


def get_courts(text: str) -> list[tuple[str, str, str, str]]:
    return [
        (a.name, a.court_type, a.jurisdiction, text[a.coords[0] : a.coords[1]]) for a in get_court_annotations(text)
    ]


def get_table_rows(court_type: str) -> list[dict[str, str]]:
    path = Path(lexnlp_base_path) / "lexnlp/config/en/us_courts.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if row["Court Type"] == court_type]


@pytest.mark.parametrize("court_type", ["Federal District Court", "Bankruptcy Court"])
def test_every_federal_district_is_resolved(court_type):
    written_type = court_type.removeprefix("Federal ")
    rows = get_table_rows(court_type)
    assert len(rows) > 80
    for row in rows:
        reference = f"United States {written_type} for the {row['Court Name']}"
        assert get_courts(f"an action in the {reference} was dismissed") == [
            (row["Court Name"], court_type, row["Jurisdiction"], reference)
        ]


@pytest.mark.parametrize(
    "reference",
    ["Supreme Court of the United States", "U.S. Supreme Court", "United States Supreme Court", "SCOTUS"],
)
def test_supreme_court_of_the_united_states(reference):
    assert get_courts(f"as the {reference} held") == [
        ("United States Supreme Court", "Court of Last Resort", "Federal", reference)
    ]


@pytest.mark.parametrize(
    "text",
    ["the UK Supreme Court held", "the Supreme Court of the United Kingdom held", "the Supreme Court held"],
)
def test_no_jurisdiction_is_claimed_without_evidence(text):
    assert get_courts(text) == [("Supreme Court", "Supreme Court", "", "Supreme Court")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "IN THE UNITED STATES DISTRICT COURT\nFOR THE NORTHERN DISTRICT OF CALIFORNIA",
            ("Northern District of California", "Federal District Court", "California"),
        ),
        ("the United States Court of Appeals for the Ninth Circuit", ("Ninth Circuit", "Appellate Court", "Federal")),
        ("5 F.3d 1 (2nd Cir. 1999)", ("Second Circuit", "Appellate Court", "Federal")),
        ("the First Circuit Court of Hawaii", ("First Circuit", "Circuit Court", "Hawaii")),
        ("the Alaska Supreme Court", ("Alaska Supreme Court", "Supreme Court", "Alaska")),
        ("the Supreme Court of the State of New York", ("Supreme Court", "Supreme Court", "New York")),
        ("District Court, Harris County, Texas", ("District Court", "District Court", "Texas")),
        ("Bankr. E.D.N.C.", ("Eastern District of North Carolina", "Bankruptcy Court", "North Carolina")),
    ],
)
def test_court_is_resolved_from_its_whole_reference(text, expected):
    assert [court[:3] for court in get_courts(text)] == [expected]


@pytest.mark.parametrize("text", ["offices in the District of Columbia.", "District 5 of the plan", "FISA applies"])
def test_places_and_statutes_are_not_courts(text):
    assert get_courts(text) == []
