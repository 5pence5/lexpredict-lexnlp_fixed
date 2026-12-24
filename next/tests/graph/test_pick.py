# SPDX-License-Identifier: MIT
"""Picking facts for ordinary questions. The contract is invented."""

from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, choose_facts

CONTRACT = """SUPPLY AGREEMENT

This Agreement is made on 3 March 2025 between Harrow Mills Limited, a company incorporated in \
England (the "Supplier"), and Pell Foods plc, a company incorporated in England (the "Buyer").

1. DEFINITIONS
1.1 "Goods" means the flour described in Schedule 1.

2. TERM
2.1 This Agreement shall commence on 1 April 2025 and shall continue for a period of three years.

3. DELIVERY
3.1 The Supplier shall deliver the Goods within 10 days of each order.
3.2 If the Supplier fails to deliver the Goods on time, the Buyer may cancel the order and recover \
its losses.

4. PRICE AND PAYMENT
4.1 The Buyer shall pay each invoice within 30 days of receipt.
4.2 Interest shall accrue on any overdue sum at the rate of 4% per annum above the base rate.

5. INSURANCE
5.1 The Supplier shall maintain product liability insurance of not less than £5,000,000.

6. ASSIGNMENT
6.1 Neither party may assign this Agreement without the prior written consent of the other party.

7. TERMINATION
7.1 Either party may terminate this Agreement at any time by giving three months' written notice.
7.2 Either party may terminate this Agreement at once by written notice if the other commits a \
material breach.

8. LAW
8.1 This Agreement is governed by the laws of England, and the courts of England shall have \
exclusive jurisdiction.
"""


@pytest.fixture(scope="module")
def picker() -> FactPicker:
    return FactPicker(extract(CONTRACT))


@pytest.mark.parametrize(
    ("question", "words"),
    [
        ("Who is this between and what are they called?", "Harrow Mills Limited"),
        ("When was this signed?", "3 March 2025"),
        ("How long are we tied into this?", "three years"),
        ("How soon do we have to pay a bill?", "within 30 days"),
        ("What do we owe if we pay late?", "4% per annum"),
        ("Can we walk away for no reason, and how much warning do we give?", "three months"),
        ("Where would we have to sue, and under whose law?", "exclusive jurisdiction"),
        ("Can we hand the contract over to someone else?", "Neither party may assign"),
        ('What does "Goods" mean?', "flour"),
        ("What happens if the Supplier doesn't deliver on time?", "recover its losses"),
        ("How much insurance does the Supplier need?", "£5,000,000"),
    ],
)
def test_everyday_questions_find_their_clause(
    picker: FactPicker, question: str, words: str
) -> None:
    assert words in picker.choose(question)[0].text


def test_a_neighbouring_fact_is_not_an_answer(picker: FactPicker) -> None:
    # The insurance minimum is not a cap, and nothing is said about renting or secrecy.
    assert picker.choose("What is the most we can be liable for?") == ()
    assert picker.choose("How much deposit do we have to put down?") == ()


def test_a_right_that_needs_a_breach_comes_after_the_free_one(picker: FactPicker) -> None:
    found = picker.choose("Who can end it without the other's fault, and on how much notice?")
    assert found[0].clause == "7.1"
    assert all("material breach" not in fact.text for fact in found[:1])


def test_picks_are_literal_and_say_what_was_found(picker: FactPicker) -> None:
    for question in ("Who is this between?", "When is an invoice due?", "Which law applies?"):
        found = picker.choose(question)
        assert found
        for fact in found:
            assert CONTRACT[fact.start : fact.end] == fact.text
        assert [f.score for f in found] == sorted((f.score for f in found), reverse=True)
    due = picker.choose("When is an invoice due?")[0]
    assert "duty of The Buyer" in due.says
    assert "time limit: within 30 days of receipt" in due.says or "30 days" in due.says


def test_blank_values_are_said_to_be_blank() -> None:
    text = (
        "1. FEES\n1.1 The Client shall pay the fee within [insert number] days of each invoice.\n"
    )
    found = choose_facts(extract(text), "How soon must we pay an invoice?")
    assert "left blank" in found[0].says


def test_the_items_of_a_list_come_with_the_line_that_opens_it() -> None:
    text = (
        "4. LICENCE\nThe Licensee must not do any of the following with the Software:\n"
        "(a) copy it;\n(b) sell it to anyone; or\n(c) change it.\n\n5. NOTICES\nNotices go by post."
    )
    found = choose_facts(extract(text), "What can the Licensee not do with the Software?")
    assert "change it" in found[0].text
    assert "Notices" not in found[0].text


def test_most_and_empty_text(picker: FactPicker) -> None:
    assert len(picker.choose("What must the Supplier do?", most=1)) <= 1
    assert choose_facts(extract("", locale="en"), "Who is this between?") == ()
    assert picker.choose("") == ()
    with pytest.raises(ValueError, match="at least 1"):
        picker.choose("Who is this between?", most=0)
