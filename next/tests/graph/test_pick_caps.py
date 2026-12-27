# SPDX-License-Identifier: MIT
"""Keep each liability limit with its owner and distinguish limits from floors."""

from dataclasses import replace

import pytest

from lexnext import ExtractionResult, extract
from lexnext.extractors.parties.plugin import PartyRecord
from lexnext.graph import FactPicker

CONTRACT = """SUPPLY AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. LIABILITY
1.1 The Supplier's total liability to the Buyer shall not exceed £100,000 per year.
1.2 The Buyer's liability to the Supplier shall not be more than £70,000 in total.
1.3 The Supplier must maintain public liability insurance of not less than £5,000,000.
1.4 The Buyer shall pay invoices within ten days.
1.5 The Supplier may raise the price by up to three percent per year.
1.6 Neither party will be liable for more than £1,000,000 in the aggregate.
1.7 The Supplier's liability shall be unlimited for death or personal injury.
"""


@pytest.fixture(scope="module")
def result() -> ExtractionResult:
    return extract(CONTRACT, locale="en")


@pytest.fixture(scope="module")
def picker(result: ExtractionResult) -> FactPicker:
    return FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clause", "amount"),
    [
        ("What's the most the Supplier could be made to pay in a year?", "1.1", "£100,000"),
        ("What's the limit on Orla Tools Ltd's liability to the Buyer?", "1.1", "£100,000"),
        ("What is the cap on the Supplier\u2019s liability to the Buyer?", "1.1", "£100,000"),
        ("What's Supplier's liability cap?", "1.1", "£100,000"),
        ("What is the maximum liability of the Buyer?", "1.2", "£70,000"),
        ("How much is the Buyer liable for at most?", "1.2", "£70,000"),
        ("What is the cap on damages owed by Pike Foods plc?", "1.2", "£70,000"),
    ],
)
def test_the_specific_limit_precedes_the_general_one_and_excludes_the_recipient(
    picker: FactPicker, question: str, clause: str, amount: str
) -> None:
    specific, shared = picker.choose(question)
    assert (specific.clause, shared.clause) == (clause, "1.6")
    assert specific.kind == shared.kind == "cap"
    assert amount in specific.text
    assert amount in specific.says
    assert CONTRACT[specific.start : specific.end] == specific.text


def test_a_question_about_everyone_includes_all_three_limits(picker: FactPicker) -> None:
    picks = picker.choose("What is the upper limit on what anyone pays out?")
    assert {p.clause for p in picks} == {"1.1", "1.2", "1.6"}
    assert picker.choose("How much liability insurance does the Supplier carry?")[0].clause == "1.3"
    assert picker.choose("What is the maximum price increase?")[0].clause == "1.5"


@pytest.mark.parametrize(
    "question",
    [
        "What's the most Rowan could have to pay out?",
        "What is Rowan's liability cap?",
        "What is the maximum liability of Rowan?",
        "What is the cap on rowan's liability to the Buyer?",
        "How much is Rowan liable for at most?",
        "What is the limit on damages owed by rowan works ltd?",
        "What is the maximum liability of Orla Tools Holdings Ltd?",
    ],
)
def test_an_unmentioned_owner_cannot_receive_the_known_parties_limits(
    picker: FactPicker, question: str
) -> None:
    assert not picker.choose(question)


def test_a_short_form_is_usable_only_when_the_name_is_unique(result: ExtractionResult) -> None:
    def with_short_name(source: ExtractionResult) -> FactPicker:
        entries = tuple(
            replace(f, value=replace(f.value, short_names=("Orla",)))
            if isinstance(f.value, PartyRecord) and f.value.role == "Supplier"
            else f
            for f in source
        )
        return FactPicker(replace(source, extractions=entries))

    question = "What's the most Orla could have to pay out?"
    assert with_short_name(result).choose(question)[0].clause == "1.1"
    shared = extract(CONTRACT.replace("Pike Foods plc", "Orla Foods plc"), locale="en")
    assert not with_short_name(shared).choose(question)


@pytest.mark.parametrize(
    "statement",
    [
        "The Supplier must maintain liability insurance of not less than £5,000,000.",
        "The Supplier's maximum liability insurance is £125,000.",
        "Price increases shall not exceed 5% in any year.",
        "Annual charges are limited to £500.",
        "The aggregate liability of each party has no limit.",
        "The Supplier's liability shall not be capped at £100,000.",
        "The Supplier's total liability shall not be less than £30,000.",
        "The Supplier's liability for damages may exceed £500.",
        "No liability is limited to £500.",
        "Every liability under this agreement is limited to repair or replacement.",
    ],
)
def test_a_heading_cannot_turn_another_amount_or_an_exclusion_into_a_cap(statement: str) -> None:
    text = f"1. LIMITATION OF LIABILITY\n1.1 {statement}"
    assert not FactPicker(extract(text, locale="en")).choose("What is the maximum liability?")


def test_an_untyped_limit_still_needs_amount_and_limit_in_the_passage(
    result: ExtractionResult,
) -> None:
    untyped = replace(result, extractions=tuple(f for f in result if f.kind != "payment.cap"))
    picker = FactPicker(untyped)
    assert picker.choose("What is the maximum liability?")[0].clause == "1.1"
    assert not picker.choose("What is the maximum liability of the Buyer?")
