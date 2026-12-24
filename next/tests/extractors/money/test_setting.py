"""The title, the headings and the sentence above an amount."""

from __future__ import annotations

from lexnext.extractors.money.setting import headings, title

TEXT = """Agreement for the supply of lamps
between a buyer and a seller

2. Prices
Item | Price
Lamp | £45.00

Schedule 1: Rebates
The Supplier shall credit the Buyer with the sums set out in the table below
Sales over 1,000 | £50
Sales over 2,000 | £90
"""


def test_title() -> None:
    assert title(TEXT).startswith("Agreement for the supply of lamps between a buyer")
    assert title("") == ""


def test_the_nearest_headings_and_the_sentence() -> None:
    found, lead = headings(TEXT, TEXT.index("£90"))
    assert found == ["Item | Price", "Schedule 1: Rebates"]
    assert lead.startswith("The Supplier shall credit the Buyer")


def test_nothing_above() -> None:
    assert headings("£5 is due", 0) == ([], "")
