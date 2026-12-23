"""Tests for resolving written courts to one identified court or to the candidates."""

import csv
import re
import time

import pytest

from lexnlp.extract.en.court_registry import COURT_DETAILS_PATH, get_court_registry
from lexnlp.extract.en.courts import (
    get_court_annotation_list,
    get_court_by_id,
    get_courts,
    resolve_court,
)

TEXAS = "lexnlp:us/texas/appellate-court/{}-court-of-appeals-of-texas"


@pytest.mark.parametrize(
    ("text", "court_id"),
    [
        ("9th Cir.", "ca9"),
        ("2nd Cir.", "ca2"),
        ("Second Circuit Court of Appeals", "ca2"),
        ("D.C. Cir.", "cadc"),
        ("Fed. Cir.", "cafc"),
        ("S.D.N.Y.", "nysd"),
        ("SDNY", "nysd"),
        ("S. D. New York", "nysd"),
        ("United States District Court for the Southern District of New York", "nysd"),
        ("E.D. Pa. 2019", "paed"),
        ("D.D.C.", "dcd"),
        ("N.D.", "nd"),
        ("D.N.D.", "ndd"),
        ("Bankr. D. Del.", "deb"),
        ("Bankr. S.D.N.Y.", "nysb"),
        ("B.A.P. 9th Cir.", "bap9"),
        ("J.P.M.L.", "jpml"),
        ("Fed. Cl.", "uscfc"),
        ("Ct. Int’l Trade", "cit"),
        ("C.C.S.D.N.Y.", "circtsdny"),
        ("Cal. Ct. App.", "calctapp"),
        ("Tex. App.", "texapp"),
        ("Tex. App.—Houston [1st Dist.]", TEXAS.format("first")),
        ("Tex.App.-Houston [14th Dist.]", TEXAS.format("fourteenth")),
        ("Tex. Civ. App.—Dallas", TEXAS.format("fifth")),
        ("Fifteenth Court of Appeals of Texas", TEXAS.format("fifteenth")),
        ("Texas Business Court", "texbizct"),
        ("District Court of Guam", "gud"),
        ("District Court of Appeal of the State of California", "calctapp"),
        ("Navajo Nation Supreme Court", "navajo"),
        ("Court of Appeals of Maryland", "md"),
        ("Supreme Court of Maryland", "md"),
        ("Appellate Court of Maryland", "mdctspecapp"),
        ("One Hundred Third District Court of Texas", "lexnlp:us/texas/district-court/103rd-district-court"),
        ("ABKB", "lexnlp:ca/alberta/superior-court/court-of-kings-bench-of-alberta"),
        ("High Court of Australia", "lexnlp:au/commonwealth/federal-court/high-court-of-australia"),
    ],
)
def test_court_is_resolved(text, court_id):
    resolution = resolve_court(text)
    assert (resolution.status, resolution.court_id) == ("resolved", court_id)
    assert resolution.candidate_ids == (court_id,)


@pytest.mark.parametrize(
    ("text", "some_candidates"),
    [
        ("Supreme Court", {"cal", "nysupct", "scotus"}),
        ("Court of Appeals", {"calctapp", "texapp"}),
        ("Tax Court", {"tax", "njtaxct"}),
        ("Southern District", {"nysd", "txsd"}),
        ("Tex. App.—Houston", {TEXAS.format("first"), TEXAS.format("fourteenth")}),
        ("Md. App. Ct.", {"md", "mdctspecapp"}),
        ("Montgomery County Court of Common Pleas", {"ohctcomplmontgo", "pactcomplmontgo"}),
        # other states have a Marion County too, even if none of its courts is known
        ("Marion County Circuit Court", {"orccmarion"}),
        ("Fifteenth Court of Appeals", {TEXAS.format("fifteenth")}),
        ("Eastern and Western Districts of Arkansas Bankruptcy Court", {"areb", "arwb"}),
    ],
)
def test_ambiguous_court_has_its_candidates(text, some_candidates):
    resolution = resolve_court(text)
    assert resolution.is_ambiguous
    assert resolution.court is None
    assert resolution.court_id == ""
    assert some_candidates <= set(resolution.candidate_ids)


@pytest.mark.parametrize(
    "text", ["", "()", "Court", "New York Court", "West", "5th ed.", "Del. Code", "1999", "June 1999"]
)
def test_other_text_is_no_court(text):
    resolution = resolve_court(text)
    assert (resolution.status, resolution.candidates) == ("not found", ())


@pytest.mark.parametrize(
    ("text", "year", "court_id"),
    [
        ("Court of Appeals of the District of Columbia", 1920, "cadc"),
        ("NLCA", 2010, "supreme-court-of-newfoundland-and-labrador-court-of-appeal"),
        ("NLCA", 2020, "court-of-appeal-of-newfoundland-and-labrador"),
    ],
)
def test_year_decides_between_courts(text, year, court_id):
    assert resolve_court(text).is_ambiguous
    resolution = resolve_court(text, year)
    assert resolution.court_id.rpartition("/")[2] == court_id
    assert resolution.existed_in_year


def test_year_outside_the_dates_of_the_only_court_is_reported():
    assert resolve_court("Family Court of Australia", 2019).existed_in_year is True
    resolution = resolve_court("Family Court of Australia", 2023)
    assert resolution.status == "resolved"
    assert resolution.existed_in_year is False


def test_jurisdiction_decides_between_courts():
    assert resolve_court("Supreme Court", jurisdiction="Texas").court_id == "tex"
    assert resolve_court("Montgomery County Court of Common Pleas", jurisdiction="Ohio").court_id == "ohctcomplmontgo"
    assert resolve_court("S.D.N.Y.", jurisdiction="Texas").status == "not found"


@pytest.mark.parametrize(
    ("court_id", "start_date", "end_date"),
    [
        ("texbizct", "2024-09-01", None),
        (TEXAS.format("fifteenth"), "2024-09-01", None),
        ("fladistctapp6", "2023-01-01", None),
        ("nysb", "1979-10-01", None),
        ("lexnlp:ca/alberta/superior-court/court-of-queens-bench-of-alberta", None, "2022-09-08"),
        ("lexnlp:ca/alberta/superior-court/court-of-kings-bench-of-alberta", "2022-09-08", None),
        ("lexnlp:au/commonwealth/federal-court/family-court-of-australia", None, "2021-08-31"),
        ("lexnlp:au/commonwealth/federal-court/federal-circuit-and-family-court-of-australia", "2021-09-01", None),
    ],
)
def test_dates_of_changed_courts(court_id, start_date, end_date):
    court = get_court_by_id(court_id)
    assert court is not None
    assert (court.start_date, court.end_date) == (start_date, end_date)


def test_court_details_are_consistent():
    courts = get_court_registry().by_id
    with open(COURT_DETAILS_PATH, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({row["Court ID"] for row in rows}) == len(rows)
    for row in rows:
        assert row["Court ID"] in courts
        assert not row["Parent ID"] or row["Parent ID"] in courts
        dates = [date for date in (row["Start Date"], row["End Date"]) if date]
        assert all(re.fullmatch(r"\d{4}-\d\d-\d\d", date) for date in dates)
        assert not dates or row["Source"].startswith("https://")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "See Smith v. Jones, 12 S.W.3d 4 (Tex. App.—Houston [1st Dist.] 2001, no pet.).",
            ("First Court of Appeals of Texas", "Appellate Court", "Texas", TEXAS.format("first")),
        ),
        (
            "Smith v. Jones, 5 So. 2d 1 (La. Ct. App. 1st Cir. 1999)",
            ("1st Circuit", "Appellate Court", "Louisiana", "lexnlp:us/louisiana/appellate-court/1st-circuit"),
        ),
        (
            "Smith v. Jones, 5 A.2d 1, 3 (Pa. 1999)",
            ("Supreme Court of Pennsylvania", "Supreme Court", "Pennsylvania", "pa"),
        ),
        (
            "the United States Circuit Court for the Southern District of New York held",
            (
                "United States Circuit Court for the Southern District of New York",
                "Circuit Court",
                "Federal",
                "circtsdny",
            ),
        ),
        (
            "the District Court of Appeal of Florida, Second District, reversed",
            ("Second District Court of Appeal", "Appellate Court", "Florida", "fladistctapp2"),
        ),
        (
            "Smith v. Jones, 5 F.2d 1 (4th Cir. Md. 1990)",
            ("Fourth Circuit", "Appellate Court", "Federal", "ca4"),
        ),
        (
            "the United States Bankruptcy Appellate Panel for the Ninth Circuit affirmed",
            (
                "United States Bankruptcy Appellate Panel of the Ninth Circuit",
                "Bankruptcy Appellate Panel",
                "Federal",
                "bap9",
            ),
        ),
        ("in 5 B.R. 1 (Bankr. D.D.C. 1985)", ("District of D.C.", "Bankruptcy Court", "Washington D.C.", "dcb")),
        (
            "the Judicial Panel on Multidistrict Litigation ordered",
            ("Judicial Panel on Multidistrict Litigation", "Federal Court", "Federal", "jpml"),
        ),
        (
            "the Texas Business Court dismissed the claim",
            ("Texas Business Court", "Business Court", "Texas", "texbizct"),
        ),
        (
            "the Court of King's Bench of Alberta granted",
            (
                "Court of King's Bench of Alberta",
                "Superior Court",
                "Alberta",
                "lexnlp:ca/alberta/superior-court/court-of-kings-bench-of-alberta",
            ),
        ),
        (
            "the Supreme Court of British Columbia held",
            (
                "Supreme Court of British Columbia",
                "Superior Court",
                "British Columbia",
                "lexnlp:ca/british-columbia/superior-court/supreme-court-of-british-columbia",
            ),
        ),
    ],
)
def test_court_in_text_is_identified(text, expected):
    [court] = get_court_annotation_list(text)
    assert (court.name, court.court_type, court.jurisdiction, court.court_id) == expected
    assert not court.is_ambiguous


@pytest.mark.parametrize(
    "text", ["he lives in Pennsylvania (Pa. 1999)", "the plan (June 1999)", "see note 5 (May 2001)"]
)
def test_parenthesis_with_a_year_is_not_always_a_court(text):
    assert get_court_annotation_list(text) == []


def test_ambiguous_court_in_text_claims_no_state():
    [court] = get_court_annotation_list("the Marion County Circuit Court entered judgment")
    assert court.is_ambiguous
    assert (court.court_id, court.jurisdiction) == ("", "")
    [court] = get_court_annotation_list("the Saginaw County Circuit Court entered judgment")
    assert court.candidate_ids == ()
    [court] = get_court_annotation_list("the Marion County Circuit Court, Oregon, entered judgment")
    assert (court.court_id, court.jurisdiction) == ("orccmarion", "Oregon")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Cincinnati Superior Court held", ["Cincinnati Superior Court"]),
        ("the Washington Supreme Court. The Supreme Court", ["Washington Supreme Court", "Supreme Court"]),
        ("However Superior Court rules apply", ["Superior Court"]),
    ],
)
def test_words_before_a_court_belong_to_it_only_if_they_name_it(text, expected):
    assert [court.text for court in get_court_annotation_list(text)] == expected


def test_dictionaries_only_have_ids_on_request():
    text = "an appeal to the D. Del."
    [plain] = get_courts(text)
    assert plain == {
        "attrs": {"start": 17, "end": 24},
        "tags": {
            "Extracted Entity Type": "court",
            "Extracted Entity Court Name": "District of Delaware",
            "Extracted Entity Text": "D. Del.",
            "Extracted Entity Court Type": "Federal District Court",
            "Extracted Entity Court Jurisdiction": "Delaware",
        },
    }
    [detailed] = get_courts(text, with_ids=True)
    assert plain["tags"].items() <= detailed["tags"].items()
    assert detailed["tags"]["Extracted Entity Court ID"] == "ded"
    assert detailed["tags"]["Extracted Entity Court Citation"] == "D. Del."
    assert detailed["tags"]["Extracted Entity Court Start Date"] == "1789-09-24"
    assert detailed["tags"]["Extracted Entity Court Is Ambiguous"] is False


def test_time_grows_linearly_with_repeated_courts():
    def measure(count: int) -> float:
        text = "Supreme Court of " * count
        start = time.process_time()
        assert get_court_annotation_list(text)
        return time.process_time() - start

    measure(100)
    short = min(measure(2000) for _ in range(3))
    # eight times the text took more than thirty times as long when each find was compared with all others
    assert measure(16000) < 20 * short


@pytest.mark.parametrize(
    ("abbreviation", "court_id"),
    [("CADC", "cadc"), ("CA DC", "cadc"), ("C.A.D.C.", "cadc"), ("CAFC", "cafc"), ("C.A.Fed.", "cafc")],
)
def test_short_abbreviations_of_circuits(abbreviation, court_id):
    assert resolve_court(abbreviation).court.court_id == court_id


def test_unknown_initials_are_not_a_court():
    # the Interstate Commerce Commission, not an intermediate court
    assert resolve_court("I.C.C.").court is None
