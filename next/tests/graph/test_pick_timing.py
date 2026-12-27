# SPDX-License-Identifier: MIT
"""Passage filters use the actor, action and deadline from the same duty."""

import pytest

from lexnext import ExtractionResult, extract
from lexnext.graph import ContractGraph, FactPicker, Facts, build_graph, facts_from_result
from lexnext.graph import pick as picking
from lexnext.graph.build import _timed_duties

CONTRACT = """SUPPLY AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. DEFINITIONS
1.1 "Reply Time" means two days from receipt of a written request.
1.2 "Closing Date" means 30 September 2028.

2. REPORTS
2.1 The Supplier shall acknowledge the request within the Reply Time.
2.2 The Buyer shall confirm its order within the Reply Time.
2.3 The Supplier must update the register after the Reply Time.
2.4 The Supplier shall respond within three days of an enquiry.
2.5 The Supplier shall keep invoices for two days after payment.
2.6 The Supplier must send receipts within five days and must file the reports within two days.
2.7 The Supplier shall give the Buyer notice at least 15 days before the inspection.

3. CLOSING
3.1 The Supplier shall deliver the goods by the Closing Date.
3.2 The Buyer shall pay the price by 30 September 2028.
3.3 The Supplier shall return the tools after the Closing Date.
3.4 The Supplier shall provide samples by 28 September 2028.
3.5 The Supplier shall deliver spare parts by 1 October 2028.
3.6 The Supplier shall ship the packaging within five days after 25 September 2028.

4. OTHER
4.1 The Supplier's employees must file receipts within two days.
4.2 The Supplier shall make a refund if the Buyer delivers a notice within two days.
4.3 The Supplier shall sign the order by 30 September 2028 or 31 October 2028.
4.4 The Supplier must not make a delivery before 30 September 2028.
4.5 The Buyer shall test tools by 30 September 2028 and the Supplier shall test by 1 November 2028.
"""


@pytest.fixture(scope="module")
def result() -> ExtractionResult:
    return extract(CONTRACT, locale="en")


@pytest.fixture(scope="module")
def picker(result: ExtractionResult) -> FactPicker:
    return FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("What must the Supplier do within two days?", {"2.1", "2.6"}),
        ("What must Orla Tools Ltd do in under three days?", {"2.1", "2.6"}),
        ("What must the Supplier send within two days?", set()),
        ("What must the Supplier file within two days?", {"2.6"}),
        ("What must the Supplier do at least 15 days before inspection?", {"2.7"}),
        ("What must the Supplier do by 30 September 2028?", {"3.1", "3.4"}),
        ("What must the Supplier do before 30 September 2028?", {"3.4"}),
        ("What must the Buyer do by 30 September 2028?", {"3.2", "4.5"}),
        ("What must the Supplier deliver by 30 September 2028?", {"3.1"}),
        ("What must the Supplier not do by 30 September 2028?", set()),
        ("Under section 3.2, what must the Supplier do by 30 September 2028?", set()),
        ("Under clause 2.1 what must the Supplier do within two days?", {"2.1"}),
        ("Under clause 2.4 what must the Supplier do within two days?", set()),
        ("Under clause 99 what must the Supplier do within two days?", set()),
    ],
)
def test_direct_time_constraints_are_specific_to_the_action_and_clause(
    picker: FactPicker, question: str, clauses: set[str]
) -> None:
    picks = picker.choose(question, most=20)
    assert {p.clause for p in picks} == clauses
    assert all(CONTRACT[p.start : p.end] == p.text for p in picks)


def test_the_smaller_graph_preserves_the_links_needed_for_timing(result: ExtractionResult) -> None:
    facts = facts_from_result(result)
    full, timed = build_graph(facts), _timed_duties(facts)
    for kind in ("bound", "owed_to", "if", "unless", "due"):
        assert tuple(timed.edges(kind)) == tuple(full.edges(kind))
    assert any(e.rule == "defined_term" for e in timed.edges("due"))


def test_linking_is_lazy_and_the_picker_reuses_it(
    result: ExtractionResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def build(facts: Facts) -> ContractGraph:
        nonlocal calls
        calls += 1
        return _timed_duties(facts)

    monkeypatch.setattr(picking, "_timed_duties", build)
    picker = FactPicker(result)
    for question in (
        "Who are the parties?",
        "What must the Supplier do?",
        "What does Reply Time mean?",
        "What must the Supplier do by September 2028?",
        "How soon must the Buyer pay?",
    ):
        picker.choose(question)
    assert calls == 0
    picker.choose("What must the Buyer do by 30 September 2028?")
    picker.choose("What must the Supplier do within two days?")
    assert calls == 1
