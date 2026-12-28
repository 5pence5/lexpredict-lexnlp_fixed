# SPDX-License-Identifier: MIT
"""Keep conditions about requests distinct from agents, objects and deadlines."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "request_words",
    ["on demand", "on request", "on written demand", "on first demand", "on reasonable request"],
)
def test_a_short_request_is_a_condition_in_its_own_right(request_words: str) -> None:
    for text in (
        f"{request_words.capitalize()}, the Dealer shall return the keys.",
        f"The Dealer shall {request_words} return the keys.",
        f"The Dealer shall return the keys {request_words}.",
    ):
        (duty,) = extract(text).norms
        assert duty.action.text == "return the keys"
        assert [p.text.lower() for p in duty.conditions] == [request_words]


def test_the_object_can_resume_after_an_inserted_request() -> None:
    text = "The Buyer must pay, immediately on demand of the same, the fee, if the order is late."
    (duty,) = extract(text).norms
    assert duty.action.text == "pay, immediately on demand of the same, the fee"
    assert [p.text for p in duty.conditions] == ["on demand of the same", "if the order is late"]
    assert [p.text for p in duty.timing] == ["immediately"]


@pytest.mark.parametrize("phrase", ["on request", "on demand", "on written demand"])
def test_the_person_requesting_payment_is_not_the_payer(phrase: str) -> None:
    (payment,) = extract(f"The fee must be paid to Orla {phrase} by Pike within a week.").norms
    assert payment.bearer is None
    assert [p.text for p in payment.counterparties] == ["Orla"]
    assert [p.text for p in payment.conditions] == [f"{phrase} by Pike"]
    assert [p.text for p in payment.timing] == ["within a week"]


def test_the_express_payer_is_preserved() -> None:
    (duty,) = extract("The fee must be paid by Orla on demand by Pike.").norms
    assert duty.bearer
    assert duty.bearer.text == "Orla"
    assert [p.text for p in duty.conditions] == ["on demand by Pike"]


def test_a_deadline_after_a_request_is_separate() -> None:
    (duty,) = extract("The Buyer must pay the fee on demand by Friday.").norms
    assert duty.action.text == "pay the fee"
    assert [p.text for p in duty.conditions] == ["on demand"]
    assert [p.text for p in duty.timing] == ["by Friday"]


def test_a_service_name_is_not_a_request() -> None:
    (duty,) = extract("The Seller shall supply the On Demand Services.").norms
    assert duty.action.text == "supply the On Demand Services"
    assert not duty.conditions
