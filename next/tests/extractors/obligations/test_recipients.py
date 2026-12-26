# SPDX-License-Identifier: MIT
"""A recipient can stand after the price or be named inside a second verb phrase."""

import pytest

from lexnext import extract as read
from lexnext.extractors.obligations import extract
from lexnext.graph import Query, build_graph, facts_from_result, find


def _recipients(action: str) -> list[str]:
    text = f"The Buyer shall {action}."
    (duty,) = extract(text).norms
    for person in duty.counterparties:
        assert text[person.start : person.end] == person.text
    return [p.text for p in duty.counterparties]


@pytest.mark.parametrize(
    ("action", "name"),
    [
        ("pay all sums due to the Seller by wire transfer", "the Seller"),
        ("remit the amounts owed to the Supplier", "the Supplier"),
        ("pay the outstanding balance due to the Agent", "the Agent"),
        ("repay all unpaid amounts owed to Orla", "Orla"),
        ("pay interest due to the Lender", "the Lender"),
        ("make available to the Seller all documents", "the Seller"),
        ("make a copy of each report available to the Seller", "the Seller"),
        ("maintain and make accessible to the Seller a copy of the register", "the Seller"),
        ("give written notice to each director", "each director"),
        ("act for or represent the Owner", "the Owner"),
        ("not purport to bind the other party", "the other party"),
        ("not bind or otherwise obligate the Owner", "the Owner"),
        ("not pay or compensate the Consultant", "the Consultant"),
        ("bring proceedings against the Agent", "the Agent"),
        ("notify the Supplier of any third party claims", "the Supplier"),
    ],
)
def test_the_person_who_receives_the_payment_communication_or_service(
    action: str, name: str
) -> None:
    assert _recipients(action) == [name]


@pytest.mark.parametrize(
    "action",
    [
        "report any payment due to the Seller",
        "pay ten percent of all sums due to the Seller",
        "pay an amount equal to the fees due to the Agent",
        "pay a fee due to the Agent's delay",
        "pay the balance due to Seller failing to deliver",
        "pay the fee due to Buyer having failed to sign",
        "supply only documents acceptable to the Lender",
        "hold confidential information proprietary to the Seller",
        "delete all copies already available to the Buyer",
        "discard the documents made available to the Agent by the Supplier",
        "make use of the records available to the Seller",
        "make no warranty that files are available to the Owner",
        "not represent that the Owner has signed",
        "employ a manager with experience relevant to the Seller",
        "charge an administration fee",
    ],
)
def test_a_formula_reference_or_incidental_mention_has_no_recipient(action: str) -> None:
    assert not _recipients(action)


def test_the_payer_and_the_reference_amount_do_not_name_two_payees() -> None:
    assert _recipients("pay the Lender any amount owed to the Seller") == ["the Lender"]


def test_indemnity_covers_people_not_claims_or_recoverable_fees() -> None:
    action = (
        "indemnify and hold harmless the Seller, and its officers and directors, "
        "from and against any third party claims, including but not limited to attorney fees"
    )
    assert _recipients(action) == ["the Seller", "its officers and directors"]


def test_an_actor_in_the_following_promise_is_not_part_of_the_list() -> None:
    text = "The Seller shall notify the Buyer, and the Lender must remit the funds."
    first, second = extract(text).norms
    assert [p.text for p in first.counterparties] == ["the Buyer"]
    assert second.bearer
    assert second.bearer.text == "the Lender"


@pytest.mark.parametrize(
    ("action", "names"),
    [
        ("decide whether to pay the Seller", []),
        ("be responsible for deciding whether to grant a refund to the Seller", []),
        ("notify Pike whether to deliver parcels to the Seller", ["Pike"]),
        ("tell Pike whether an invoice was issued to the Seller", ["Pike"]),
        ("advise the Agent and Pike whether to pay the Contractor", ["the Agent", "Pike"]),
        ("confirm to Pike whether the Agent submitted a report to the Seller", ["Pike"]),
        ("state, in a letter to Pike, whether to pay the Seller", ["Pike"]),
        ("notify Pike whether to pay Orla, and then instruct the Seller", ["Pike", "the Seller"]),
        ("decide whether the fee is due, and pay the Seller", ["the Seller"]),
    ],
)
def test_the_person_mentioned_in_a_question_does_not_receive_the_answer(
    action: str, names: list[str]
) -> None:
    assert _recipients(action) == names


@pytest.mark.parametrize(
    ("action", "names"),
    [
        ("report losses, whether actual or potential, to the Seller", ["the Seller"]),
        ("report any loss, whether or not the Agent is responsible, to Pike", ["Pike"]),
        (
            "report losses, whether to the Seller or to Pike, within two days",
            ["the Seller", "Pike"],
        ),
        ("pay all sums (whether due or disputed) to the Seller", ["the Seller"]),
        ("pay the fee whether in cash or by transfer to Pike", ["Pike"]),
    ],
)
def test_a_choice_of_medium_or_recipient_keeps_the_person_named(
    action: str, names: list[str]
) -> None:
    assert _recipients(action) == names


def test_search_for_the_recipient_of_a_payment_rejects_reports_and_percentage_bases() -> None:
    text = (
        'This Agreement is between Atlas Ltd (the "Buyer") and Pike Inc (the "Seller").\n\n'
        "1. The Buyer shall pay all sums due to the Seller by wire transfer.\n"
        "2. The Buyer shall report the amounts due to the Seller.\n"
        "3. The Buyer shall pay ten percent of the amounts due to the Seller.\n"
        "4. The Buyer shall determine whether to pay the Seller.\n"
    )
    graph = build_graph(facts_from_result(read(text, locale="en")))
    seller = next(n for n in graph.nodes("party") if n.label == "Pike Inc")
    (payment,) = find(graph, Query(payee=seller.id)).matches
    assert payment.quote.text == "The Buyer shall pay all sums due to the Seller by wire transfer"
    assert payment.who == ("Atlas Ltd",)
