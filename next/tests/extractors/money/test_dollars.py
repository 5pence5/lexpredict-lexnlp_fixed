"""Which dollar "$" is. All text is invented."""

from __future__ import annotations

import pytest

from lexnext import Engine, Registry
from lexnext.extractors.money.dollars import dollar_for
from lexnext.extractors.money.plugin import register


def _engine() -> Engine:
    registry = Registry()
    register(registry)
    return Engine(registry)


@pytest.mark.parametrize(
    ("locale", "code"),
    [
        ("en-US", "USD"),
        ("en-AU", "AUD"),
        ("en-NZ", "NZD"),
        ("en-CA", "CAD"),
        ("en-SG", "SGD"),
        ("en-GB", "USD"),
        ("en", "USD"),
    ],
)
def test_the_locale_decides(locale: str, code: str) -> None:
    text = "The Buyer shall pay $5,000 on signing."
    items = _engine().extract(text, locale=locale)
    (amount,) = (i for i in items if i.kind == "money")
    assert amount.value.currency == code


def test_what_the_text_says_comes_first() -> None:
    text = "All amounts are in US dollars. The Buyer shall pay $5,000."
    items = _engine().extract(text, locale="en-AU")
    assert [i.value.currency for i in items if i.kind == "money"] == ["USD"]


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("This deed is governed by the laws of New South Wales.", "AUD"),
        ("The law in force in the State of Victoria applies.", "AUD"),
        ("The laws of Ontario apply, and the laws of Singapore do not.", "USD"),
        ("The laws of Ontario apply. The United States has no part in it.", "USD"),
    ],
)
def test_the_governing_law_decides_without_a_country(text: str, code: str) -> None:
    assert dollar_for("en", text)[0] == code
    assert dollar_for("en-US", text) == ("USD", "country")


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (
            "The Commissioner of Works, Wellington, New Zealand, and Kauri Roads Limited (NZBN "
            "0000000000000) agree. Email works@kauri.example.govt.nz. The Contractor pays $900.",
            "NZD",
        ),
        ("Wattle Pty Ltd (ABN 00 000 000 000), Brisbane, Queensland, shall pay $900.", "AUD"),
        ("Maple Mills Inc. of Toronto, Ontario, Canada, shall pay $900.", "CAD"),
        ("Merlion Pte Ltd, 1 Example Road, Singapore, shall pay $900.", "SGD"),
        ("Harbour Ltd, 1 Example Street, Hong Kong, shall pay $900.", "HKD"),
        ("Palm Ltd of Suva, Fiji, shall pay $900.", "FJD"),
        ("Acme, 1 Main Street, Springfield, IL 60000, shall pay $900.", "USD"),
    ],
)
def test_the_places_named_decide_when_no_law_does(text: str, code: str) -> None:
    assert dollar_for("en", text) == (code, "places")


@pytest.mark.parametrize(
    "text",
    [
        "The Buyer shall pay $900.",
        "Acme of Ohio sells to Maple Mills of Ontario for $900.",
        "Koala Ltd of Sydney, Australia, shall pay $900. The bond is US$5,000.",
        "The laws of Singapore apply. Acme of Ohio, Bolt of Texas and Cog of Utah pay $900.",
        "The Buyer is a company incorporated under the laws of the State of Ohio and pays $900. "
        "The Seller is of Perth, Western Australia, Australia.",
    ],
)
def test_the_dollar_is_assumed_when_the_document_does_not_tell(text: str) -> None:
    assert dollar_for("en", text) == ("USD", "assumed")


def test_american_law_is_a_sign_too() -> None:
    assert dollar_for("en", "This Lease is governed by the laws of Ohio.") == ("USD", "law")


def test_an_assumed_dollar_is_reported() -> None:
    text = "The Buyer shall pay a price of not more than $900."
    items = [i for i in _engine().extract(text, locale="en") if i.kind.startswith(("mon", "pay"))]
    amount, cap = items
    assert amount.attribute("issues") == "currency_assumed"
    assert "currency_assumed" in cap.value.issues
    assert {v.currency for v in amount.alternatives} >= {"AUD", "CAD", "NZD"}
    items = [i for i in _engine().extract(text, locale="en-NZ") if i.kind == "money"]
    assert items[0].attribute("issues") is None


def test_a_long_document_needs_more_than_one_sign() -> None:
    filler = "The parties shall act in good faith. " * 100
    assert dollar_for("en", f"{filler} A visit to Fiji is planned.") == ("USD", "assumed")
