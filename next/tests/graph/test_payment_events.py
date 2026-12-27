# SPDX-License-Identifier: MIT
"""The recipient of money and parties mentioned nearby play different roles."""

import pytest

from lexnext.graph.payment_events import recipient


@pytest.mark.parametrize(
    ("event", "payee"),
    [
        ("If Gale fails to pay Otter", "Otter"),
        ("When Gale pays the Broker", "Broker"),
        ("If Gale has not paid Otter that amount", "Otter"),
        ("If Gale fails to pay the Broker within 14 days", "Broker"),
        ("If Gale refuses to pay an outstanding amount to Otter", "Otter"),
        ("If Gale cannot pay each sum due to the Broker under this lease", "Broker"),
        ("Unless Gale pays the balance owed to Otter Bay", "Otter Bay"),
        ("After paying Otter the service fee", "Otter"),
        ("If Gale fails to pay interest to Otter Bay by its due date", "Otter Bay"),
        ("If Gale does not pay us on time", "us"),
        ("Unless Gale pays the bill to me", "me"),
    ],
)
def test_literal_recipient_span(event, payee):
    found = recipient(event, r"otter\ bay|otter|gale|broker")
    assert found
    assert found["name"] == payee == event[slice(*found.span("name"))]


@pytest.mark.parametrize(
    "event",
    [
        "If Gale cannot pay the Otter invoice",
        "If Gale fails to pay Otter invoices",
        "If Gale fails to pay Otter Bay's invoice",
        "If Gale pays the Broker\u2019s commission",
        "If Gale fails to pay a bill received from Otter",
        "If Gale fails to pay after sending a notice to Otter",
        "If Gale fails to pay the rent under a lease granted to Otter",
        "If Gale cannot pay Otter Bay Holdings",
        "If Gale cannot pay attention to Otter",
        "If Gale fails to pay Otter and the Broker",
        "If Gale pays Otter, or the Broker",
        "If Gale pays Otter, the Broker and another person",
        "If Gale fails to pay US taxes",
        "If payment to Otter is delayed",
    ],
)
def test_no_recipient_inferred_from_a_modifier_or_another_transaction(event):
    assert recipient(event, r"otter\ bay|otter|gale|broker") is None
