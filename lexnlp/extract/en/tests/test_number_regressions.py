"""Numbers, money, percents, durations, distances and ratios which used to be read wrongly or missed."""

from decimal import Decimal

import pytest

from lexnlp.extract.de.money import get_money_list as get_money_list_de
from lexnlp.extract.de.percents import get_percent_annotation_list as get_percent_annotation_list_de
from lexnlp.extract.en.amounts import get_amount_annotations
from lexnlp.extract.en.distances import get_distance_annotations
from lexnlp.extract.en.durations import get_duration_annotations
from lexnlp.extract.en.money import get_money_annotations, get_money_list
from lexnlp.extract.en.percents import get_percent_annotations
from lexnlp.extract.en.ratios import get_ratio_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Purchase Price is £1.5m", [(1500000, "GBP")]),
        ("a facility of £1.5bn", [(1500000000, "GBP")]),
        ("the price is €5", [(5, "EUR")]),
        ("$1,000 and $2,000", [(1000, "USD"), (2000, "USD")]),
        ("HK$ 250,000", [(250000, "HKD")]),
        ("CAD $500", [(500, "CAD")]),
        ("5,000 rupees", [(5000, "INR")]),
        ("USD5,000", [(5000, "USD")]),
        ("The price is subject to Section 12", []),
        ("we try 5 times", []),
        ("a loss of -$45,000", [(-45000, "USD")]),
        ("$0.00001 par value", [(Decimal("0.00001"), "USD")]),
        ("between $50,000 and $75,000 per year", [(50000, "USD"), (75000, "USD")]),
        ("€300,000 and £150,000", [(300000, "EUR"), (150000, "GBP")]),
        ("a conversion price of $.75 per share", [(Decimal("0.75"), "USD")]),
        ("on the Closing Date. $5,000 shall be paid.", [(5000, "USD")]),
        ("The price is payable within 30 days", []),
    ],
)
def test_money(text, expected):
    assert get_money_list(text) == [(Decimal(amount), currency) for amount, currency in expected]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("first and second", [1, 2]),
        ("one hundred and twenty-five thousand", [125000]),
        ("twenty one and 5/100", [Decimal("21.05")]),
        ("1½ million units", [1500000]),
    ],
)
def test_amounts(text, expected):
    assert [a.value for a in get_amount_annotations(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10 consecutive days", [("day", 10)]),
        ("5 working days", [("business day", 5)]),
        ("ninety (90) business days", [("business day", 90)]),
        # the amount is given in days, so the unit has to be the day as well
        ("One year and six months", [("day", 545)]),
        ("6..23 Days", []),
    ],
)
def test_durations(text, expected):
    assert [(a.duration_type, a.amount) for a in get_duration_annotations(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5 per cent", [Decimal("0.05")]),
        ("1/2 of 1%", [Decimal("0.005")]),
        ("3½%", [Decimal("0.035")]),
        ("4 1/4%", [Decimal("0.0425")]),
        ("5.125%", [Decimal("0.05125")]),
    ],
)
def test_percents(text, expected):
    assert [a.fraction for a in get_percent_annotations(text)] == expected


def test_german_percent_fraction():
    ant = get_percent_annotation_list_de("Zinsen von 5,5 % pro Jahr")[0]
    assert (ant.amount, ant.fraction) == (Decimal("5.5"), Decimal("0.055"))


def test_german_symbol_belongs_to_the_amount_before_it():
    assert get_money_list_de("5 € 6 €") == [(5, "EUR"), (6, "EUR")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3.0 to 1.0", [(3, 1)]),
        ("10 to 15 percent", []),
        ("from 5 to 10 days", []),
        ("at 10:30 a.m.", []),
        ("1:2:3", []),
    ],
)
def test_ratios(text, expected):
    assert [(left, right) for left, right, _ in get_ratio_list(text)] == expected


@pytest.mark.parametrize(
    ("get_annotations", "text", "source"),
    [
        (get_amount_annotations, "about 25 units.", "25"),
        (get_money_annotations, "İ pays $5,000, then", "$5,000"),
        (get_percent_annotations, "İ holds ten percent (10", "ten percent"),
        (get_duration_annotations, "İ within thirty (30) days, or", "thirty (30) days"),
        (get_distance_annotations, "İ is a 5-mile radius", "5-mile"),
    ],
)
def test_coords_cover_exactly_the_matched_text(get_annotations, text, source):
    ants = list(get_annotations(text))
    assert [text[slice(*a.coords)] for a in ants] == [source]
