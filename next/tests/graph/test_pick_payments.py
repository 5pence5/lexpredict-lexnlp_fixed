# SPDX-License-Identifier: MIT
"""Payment questions should never select an invoice just because it mentions both parties."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker

AGREEMENT = """SUPPORT AGREEMENT

This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").

1. INVOICES
1.1 The Buyer shall pay the Seller $40 within 14 days.
1.2 The Seller must refund the Buyer $20 within 7 days.
1.3 The Buyer shall notify the Seller of any late payment.
1.4 The Buyer must pay all taxes.
1.5 The Buyer shall reimburse the Seller for travel expenses.
1.6 The Seller shall pay the Buyer a rebate by 1 June 2027.
1.7 The Seller may pay the Buyer by wire.
2. RECORDS
2.1 The Seller shall retain proof of payment for one year.
"""


@pytest.fixture(scope="module")
def picker():
    return FactPicker(extract(AGREEMENT, locale="en"))


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("What must the Buyer pay the Seller?", ["1.1", "1.5"]),
        ("How much is the Buyer owed by the Seller?", ["1.2", "1.6"]),
        ("What does Pike Limited owe Orla Limited?", ["1.2", "1.6"]),
        ("What must Orla pay Pike?", ["1.1", "1.5"]),
        ("What does the Buyer owe Pike for travel?", ["1.5"]),
        ("When must the Buyer pay Pike?", ["1.1"]),
        ("Who must pay Pike?", ["1.1", "1.5"]),
        ("What must Pike pay Orla within 7 days?", ["1.2"]),
        ("How much must the Seller pay to the Buyer by 1 June 2027?", ["1.6"]),
        ("What must Pike pay Orla under clause 1.2?", ["1.2"]),
        ("What must the Buyer pay the Seller under clause 1.2?", []),
        ("How much must Orla pay Pike within 7 days?", []),
        ("How much is the Seller owed by the Buyer in under 14 days?", []),
        ("How much must the Buyer pay the Seller by June 2027?", []),
        ("What does the Buyer owe the Buyer?", []),
        ("What must Orla pay Pike or Orla?", []),
    ],
)
def test_payment_clauses_must_match_both_parties_and_the_time(picker, question, clauses):
    picks = picker.choose(question)
    assert [p.clause for p in picks] == clauses
    assert all(p.text == AGREEMENT[p.start : p.end] for p in picks)
    assert all(p.kind == "obligation" for p in picks)
    assert all("notify" not in p.text and "taxes" not in p.text for p in picks)


def test_picks_still_respect_the_requested_limit(picker):
    (first,) = picker.choose("What must the Buyer pay Pike?", most=1)
    assert first.clause == "1.1"
    assert "within 14 days" in first.text
