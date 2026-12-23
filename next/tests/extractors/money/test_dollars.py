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
