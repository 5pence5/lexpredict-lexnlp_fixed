"""Tests for the finder of countries, regions and cities."""

import time

import pytest

from lexnlp.extract.common import gazetteer
from lexnlp.extract.en.entities.nltk_maxent import get_place_annotations
from lexnlp.extract.en.places import find_places


def places(text: str) -> list[tuple[str, str, str, str]]:
    return [(place.text, place.kind, place.country, place.role) for place in find_places(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Acme Inc., a Delaware corporation,", [("Delaware", "region", "US", "incorporation")]),
        ("governed by the laws of England and Wales.", [("England", "region", "GB", "governing_law"), ("Wales", "region", "GB", "governing_law")]),
        ("a company organized under the laws of the Netherlands", [("Netherlands", "country", "NL", "incorporation")]),
        ("the courts of Singapore have jurisdiction", [("Singapore", "country", "SG", "court")]),
        ("The plant is in Goshen, Indiana.", [("Goshen", "city", "US", "other"), ("Indiana", "region", "US", "other")]),
        (
            "at 12 Sample Road, Springfield, IL 62701",
            [("Springfield", "city", "US", "address"), ("IL", "region", "US", "address")],
        ),
    ],
)  # fmt: skip
def test_places_and_their_role(text, expected):
    assert places(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "listed on the New York Stock Exchange",
        "payable in U.S. dollars",
        "a loan from Bank of Ireland",
        "agreed OR waived IN writing",
        "advised by Credit Suisse",
        "signed by Acme US yesterday",
        "Reading is required in Reading",
        "a branch of Paris Samplewear",
        "Goshen Pumps are blue",
        "agreed, OR waived",
        "the IBM and CAT machines",
        "the Goshen of old",
        "Zurich Samplewear",
        "Austin Samplewood resigned.",
    ],
)
def test_names_of_something_else_are_not_places(text):
    assert places(text) == []


def test_georgia_is_the_state_unless_the_text_points_to_the_country():
    assert [place.country for place in find_places("a Georgia corporation")] == ["US"]
    assert [place.country for place in find_places("the laws of Georgia, with a seat in Tbilisi")] == ["GE", "GE"]


def test_new_york_is_the_state_or_the_city():
    assert [place.kind for place in find_places("the laws of the State of New York")] == ["region"]
    assert [place.kind for place in find_places("at its office in New York, New York")] == ["city", "region"]


def test_annotations():
    text = "This Agreement is governed by the laws of France."
    (place,) = get_place_annotations(text)
    assert text[slice(*place.coords)] == place.text == "France"
    assert (place.name, place.kind, place.country, place.region, place.role) == (
        "France",
        "country",
        "FR",
        None,
        "governing_law",
    )
    assert place.to_dictionary()["tags"]["Extracted Entity Role"] == "governing_law"
    assert place.get_cite_value_parts() == ["France", "FR"]


def test_the_lists_are_in_the_package():
    assert len(gazetteer.countries()) > 249
    assert gazetteer.alpha_3_codes()["GRC"] == "GR"
    assert "PER" not in gazetteer.alpha_3_codes()
    assert gazetteer.cities()["munchen"][0].country == "DE"
    assert "orla" in gazetteer.given_names()
    assert "agreement" in gazetteer.common_words()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in Orange County, California", [("Orange County", "region", "US", "other"), ("California", "region", "US", "other")]),
        ("in the County of Kent", [("Kent", "region", "GB", "other")]),
        ("The Netherlands is small", [("Netherlands", "country", "NL", "other")]),
        ("in the State of New York or New York", [("New York", "region", "US", "other"), ("New York", "city", "US", "other")]),
        ("at Paulova 9, 152 00 Prague 5, Czech Republic", [("Prague", "city", "CZ", "address"), ("Czech Republic", "country", "CZ", "address")]),
        ("at 9, rue Exemple, 1202 Geneva, the Netherlands", [("Geneva", "city", "NL", "address"), ("Netherlands", "country", "NL", "address")]),
        ("in the City of Boston", [("Boston", "city", "US", "other")]),
        ("the plant in Albany, NY.", [("Albany", "city", "US", "other"), ("NY", "region", "US", "other")]),
        ("an office in Boston, Mass. and more", [("Boston", "city", "US", "other"), ("Mass", "region", "US", "other")]),
        ("in Zzyzxville, Texas", [("Zzyzxville", "city", "US", "other"), ("Texas", "region", "US", "other")]),
        ("Acme Ltd, registered in France", [("France", "country", "FR", "incorporation")]),
        ("a dinner in Birmingham.", [("Birmingham", "city", "GB", "other")]),
        (
            "at 1 Sample Road, Goshen, IN 46526. The Goshen plant closes",
            [("Goshen", "city", "US", "address"), ("IN", "region", "US", "address"), ("Goshen", "city", "US", "other")],
        ),
    ],
)  # fmt: skip
def test_towns_counties_and_abbreviations(text, expected):
    assert places(text) == expected


@pytest.mark.parametrize(
    "piece", ["Aa ", "A ", "ACME CORP ", "John Smith ", "Aa-", "Aa'", "Aa, ", "Aa\n", "1 Aa Street "]
)
def test_repeated_capitals_do_not_hang(piece):
    """Such text, as in tables, once took seconds for 2,000 characters; 8,000 now take a fraction of one."""
    text = (piece * 8000)[:8000]
    started = time.perf_counter()
    list(find_places(text))
    assert time.perf_counter() - started < 5
