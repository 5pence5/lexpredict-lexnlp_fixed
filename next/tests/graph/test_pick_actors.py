# SPDX-License-Identifier: MIT
"""Two parties with overlapping actions and different deadlines, all invented."""

from dataclasses import replace

import pytest

from lexnext import ExtractionResult, extract
from lexnext.extractors.parties.plugin import PartyRecord
from lexnext.graph import FactPicker

CONTRACT = """SUPPLY AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. DELIVERY
1.1 The Buyer shall deliver the red cases to the Supplier within 30 days of each order.
1.2 The Supplier shall deliver the blue cases to the Buyer within 20 days of each order.
1.3 The Buyer may cancel orders at its discretion.
1.4 The Supplier must not deliver broken cases.

2. TERMINATION
2.1 The Supplier may terminate this agreement by giving the Buyer ten days' notice.
2.2 The Buyer may terminate this agreement by giving the Supplier forty days' notice.

3. PAYMENT
3.1 The Buyer shall pay each invoice within 10 days of receipt.
3.2 The Supplier shall pay each invoice within 20 days of receipt.
3.3 The Buyer shall pay compensation for delays of more than five days.

4. RECORDS
4.1 Neither party shall share the records without consent.
4.2 Each party shall send weekly reports.
4.3 Either the Buyer or the Supplier may request access to the records.
4.4 The Supplier's employees shall sign the register.
"""


@pytest.fixture(scope="module")
def result() -> ExtractionResult:
    return extract(CONTRACT, locale="en")


@pytest.fixture(scope="module")
def picker(result: ExtractionResult) -> FactPicker:
    return FactPicker(result)


@pytest.mark.parametrize("supplier", ["Orla Tools Ltd", "Orla   Tools Ltd", "the supplier"])
def test_the_role_and_the_company_find_the_same_actions(picker: FactPicker, supplier: str) -> None:
    duties = picker.choose(f"What must {supplier} do?")
    assert {p.clause for p in duties} == {"1.2", "3.2", "4.2"}
    assert all(p.kind == "obligation" for p in duties)
    assert picker.choose(f"What must {supplier} deliver?")[0].clause == "1.2"
    assert picker.choose(f"What must {supplier} do with the patents?") == ()


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("What may the Buyer do?", {"1.3", "2.2", "4.3"}),
        ("What can Pike Foods plc do?", {"1.3", "2.2", "4.3"}),
        ("What can the Supplier do?", {"2.1", "4.3"}),
        ("What must the Supplier sign?", set()),
        ("What must the Supplier never do?", {"1.4", "4.1"}),
        ("What must Orla Tools Ltd not do?", {"1.4", "4.1"}),
        ("What is the Buyer not required to do?", set()),
        ("What must the Buyer do in under three weeks?", {"3.1"}),
        ("What must the Buyer do within 30 days?", {"1.1", "3.1"}),
        ("Which obligations apply to Orla Tools Ltd within 20 days?", {"1.2", "3.2"}),
        ("What must the Supplier do in less than 20 days?", set()),
        ("What must the Buyer do within five days?", set()),
    ],
)
def test_party_kind_and_time_limit_belong_to_the_same_duty(
    picker: FactPicker, question: str, clauses: set[str]
) -> None:
    found = picker.choose(question)
    assert {p.clause for p in found} == clauses
    assert all(CONTRACT[p.start : p.end] == p.text for p in found)


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("When must the Buyer pay invoices?", "3.1"),
        ("When must the Supplier pay invoices?", "3.2"),
        ("How much notice must the Buyer give to terminate?", "2.2"),
        ("How much notice must Orla Tools Ltd give to terminate?", "2.1"),
        ("Who delivers the blue cases to the Buyer?", "1.2"),
    ],
)
def test_the_actor_helps_rank_passages_even_when_both_parties_are_named(
    picker: FactPicker, question: str, clause: str
) -> None:
    assert picker.choose(question, most=1)[0].clause == clause


@pytest.mark.parametrize(
    "question",
    [
        "What must Orla Tools Holdings Ltd do?",
        "What must the Supplier Group deliver?",
        "When must Pike Foods Ltd pay invoices?",
        "What may Pike Foods Group do?",
    ],
)
def test_a_nearby_name_cannot_answer_for_an_unmentioned_company(
    picker: FactPicker, question: str
) -> None:
    assert picker.choose(question) == ()


def test_two_parties_who_share_a_role_are_not_resolved_by_declaration_order(
    result: ExtractionResult,
) -> None:
    extractions = tuple(
        replace(f, value=replace(f.value, aliases=("The Supplier",)))
        if isinstance(f.value, PartyRecord) and f.value.role == "Buyer"
        else f
        for f in result.extractions
    )
    for order in (extractions, extractions[::-1]):
        picker = FactPicker(replace(result, extractions=order))
        assert picker.choose("What must the Supplier deliver?") == ()
        assert picker.choose("What must Pike Foods plc deliver?")[0].clause == "1.1"


def test_a_role_and_a_neighbouring_duty_do_not_supply_the_action_word() -> None:
    text = """SALES AGREEMENT

This Agreement is made between Orla Pharma Ltd, a company incorporated in England
(the "Seller"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. SALES
1.1 The Seller shall store pears at its own cost.
1.2 The Seller shall sell the apples to the Buyer.
1.3 The Buyer shall provide cash to the Seller and the Seller shall store the invoices.
"""
    picker = FactPicker(extract(text, locale="en"))
    assert [p.clause for p in picker.choose("What must the Seller sell?")] == ["1.2"]
    assert [p.clause for p in picker.choose("What must the Buyer provide?")] == ["1.3"]
    assert picker.choose("What must the Seller provide?") == ()
    assert picker.choose("What must the Buyer sell?") == ()
    # The Buyer acts in the other half of 1.3. The Seller owes it no storage there.
    assert [p.clause for p in picker.choose("What must the Seller give to the Buyer?")] == ["1.2"]
    assert [
        p.clause for p in picker.choose("What must Pike Foods plc give to Orla Pharma Ltd?")
    ] == ["1.3"]
    assert picker.choose("What must the Seller store for Pike Foods plc?") == ()


def test_a_partial_date_never_turns_into_a_request_for_all_duties() -> None:
    text = CONTRACT + "\n5. REPORTS\n5.1 The Supplier shall submit the records by 20 June 2028."
    picker = FactPicker(extract(text, locale="en"))
    for date in ("2028", "June 2028", "20 June 2028"):
        found = picker.choose(f"What must the Supplier do by {date}?")
        assert found[0].clause == "5.1"


def test_quoted_roles_and_the_first_two_parties_follow_the_introductions() -> None:
    text = """SUPPLY AGREEMENT

Orla Tools Ltd ("Maker" or the "Supplier")

Pike Foods plc (the "Buyer")

Keel Stores Ltd (the "Carrier")

1. DELIVERY
1.1 Maker shall repair the tools.
1.2 The Supplier must inspect parts.
1.3 The Buyer must pay each invoice.
1.4 The Carrier must unload boxes.
1.5 The order may not be changed by either of the first two parties without consent.
1.6 The Carrier may not enter the site at night."""
    result = extract(text, locale="en")
    for order in (result.extractions, result.extractions[::-1]):
        picker = FactPicker(replace(result, extractions=order))
        for actor in ("Orla Tools Ltd", "Maker", "the Supplier"):
            assert {p.clause for p in picker.choose(f"What must {actor} do?")} == {"1.1", "1.2"}
            assert [p.clause for p in picker.choose(f"What must {actor} not do?")] == ["1.5"]
        assert [p.clause for p in picker.choose("What must Pike Foods plc not do?")] == ["1.5"]
        assert [p.clause for p in picker.choose("What must the Carrier not do?")] == ["1.6"]
        assert picker.choose("What must Orla Tools Ltd unload?") == ()
