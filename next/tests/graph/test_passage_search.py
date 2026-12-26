# SPDX-License-Identifier: MIT
"""Check the passages pointed out when no duty answers a question directly."""

import pytest

from lexnext.graph import ContractGraph
from lexnext.graph.look import Look, glimpse
from tests.clock import least_seconds


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("The maximum aggregate liability is five thousand dollars.", True),
        ("The damages payable are capped at the deposit.", True),
        ("Damages, damages for delay included, cannot exceed the fee.", True),
        ("The maximum liabilities of the Supplier are fixed.", True),
        ("The limit of one vehicle per driver applies; liability is separate.", False),
        ("Liability attaches on delivery. The maximum weight is ten tons.", False),
        ("Liability for any loss or damage is excluded.", False),
    ],
)
def test_the_limit_and_liability_belong_together(text, found):
    lookup = Look(ContractGraph({"d": text}))
    assert bool(lookup.about(set(), caps=True)) is found


@pytest.mark.parametrize(
    ("clause", "failure"),
    [
        ("if the fee is not paid", True),
        ("if the fee and, where relevant, interest are not received", True),
        ("should the Buyer be unable to comply", True),
        ("unless the Buyer doesn't comply", True),
        ("where no alternative exists", True),
        ("if requested; no action was taken", False),
        ("if requested. no action was taken", False),
        ("when asked for help", False),
    ],
)
def test_a_negative_condition_ends_at_a_clause_boundary(clause, failure):
    text = f"The Supplier may suspend the service {clause}."
    ((place, both, _, _),) = Look(ContractGraph({"d": text})).remedies()
    assert place.text == text
    assert both is failure


@pytest.mark.parametrize("first", ["if no replacement is sent", "on breach of this clause"])
def test_the_glimpse_starts_near_the_first_failure(first):
    text = f"{'part ' * 150}{first} {'item ' * 150}if not paid, a penalty is due on default."
    shown = glimpse(text)
    assert first in shown
    assert "penalty" not in shown


def test_padding_and_paragraphs_retain_the_original_positions():
    opening = "First the Buyer must pay the Supplier"
    closing = "Then the Supplier must ship the Goods."
    text = f"{opening}  \r\n  \t\r\n   {closing}"
    a, b = Look(ContractGraph({"terms": text})).places
    assert [a.text, b.text] == [opening, closing]
    for place in (a, b):
        assert text[place.span.start : place.span.end] == place.text


@pytest.mark.parametrize("piece", [" ", "if ", "liability "])
def test_a_long_unfinished_passage_is_scanned_in_linear_time(piece):
    def time_for(n):
        text = f"The Buyer must pay on delivery {piece * n} each month."

        def run():
            look = Look(ContractGraph({"d": text}))
            look.remedies()
            look.about(set(), caps=True)

        return least_seconds(run)

    assert time_for(2400) < 9 * time_for(600)
