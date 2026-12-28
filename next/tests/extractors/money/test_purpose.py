"""The purpose model. All clauses are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.extractors.money import analyse
from lexnext.extractors.money.meaning import PURPOSES
from lexnext.extractors.money.purpose import Amount, Feature, PurposeModel, features, load_model
from lexnext.extractors.money.read import tokenize

CLAUSES = {
    "The Executive shall receive an annual base salary of $300,000.": "compensation",
    "The Tenant shall pay base rent of $4,500 per month for the Premises.": "rent",
    "The Notes shall bear interest at a rate of 6% per annum.": "interest",
    "No person shall own more than 20% of the outstanding voting stock of the Company.": (
        "ownership"
    ),
    "The Lender agrees to make term loans in an aggregate principal amount of $5,000,000.": (
        "principal"
    ),
    "The Contractor shall maintain general liability insurance of $1,000,000 per occurrence.": (
        "insurance"
    ),
}


@pytest.mark.parametrize(
    ("value", "size", "half"),
    [
        ("0E+70", 1, False),
        ("0.099999999999999999999999", 1, False),
        ("0.499999999999999999999999", 2, False),
        ("0.5", 2, True),
        ("-1.25", 3, False),
        ("1e400", 403, True),
    ],
)
def test_exact_size_and_threshold_features(value: str, size: int, half: bool) -> None:
    amount = Amount(0, 2, 2, "percent", Decimal(value))
    names = {f.name for f in features(tokenize("1%"), {}, amount, {}, "exact")}
    assert f"size=percent{size}" in names
    assert ("half" in names) == half


@pytest.mark.parametrize("text", CLAUSES)
def test_purpose_of_common_clauses(text: str) -> None:
    (found,) = analyse(text).terms
    assert found.term.purpose == CLAUSES[text]
    assert 0 < found.purpose_probability <= 1
    assert found.purpose_words is not None


def test_every_label_is_a_known_purpose() -> None:
    assert set(load_model().labels) <= set(PURPOSES)


def test_the_model_adds_up_weights_and_names_the_deciding_words() -> None:
    model = PurposeModel(["rent", "fee"], {"bias": [1, 0.5], "w:rent": [0, 2.0]})
    found = [Feature("bias", 1.0), Feature("w:rent", 0.5, 3, 4), Feature("w:rent", 1.0, 7, 8)]
    label, first, last, probability = model.predict(iter(found))
    assert (label, first, last) == ("rent", 7, 8)
    assert probability == pytest.approx(0.8176, abs=1e-4)


def test_nothing_known_gives_an_even_answer() -> None:
    model = PurposeModel(["rent", "fee"], {})
    assert model.predict(iter([Feature("w:x", 1.0, 0, 1)]))[3] == pytest.approx(0.5)
