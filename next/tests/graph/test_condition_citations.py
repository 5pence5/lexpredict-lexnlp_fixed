# SPDX-License-Identifier: MIT
"""The debt or report named in a condition can sit in a separate clause."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Length,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

_TERMS = """FINANCE AGREEMENT

This Agreement is between Fen Limited (the "Borrower"), Aero Limited (the "Lender"),
Boron Limited (the "Guarantor") and Luma Limited (the "Insurer").

1. GUARANTEES
1.1 If the Borrower fails to pay the Lender under clause 2.3, the Guarantor
shall pay the Lender that sum within 7 days.
1.2 If the Borrower fails to pay the Lender under clause 2.30, the Insurer
shall pay the Lender that sum within 4 days.
1.3 If the Borrower fails to pay the Lender under clause 2.3(a), the Insurer
shall pay the Lender that sum within 5 days.
1.4 If the Borrower fails to pay the Lender under clause 2.3 of Schedule A,
the Guarantor shall pay the Lender that sum within 8 days.
1.5 If the Borrower fails to pay the Lender under Schedule B, clause 2.3,
the Insurer shall pay the Lender that sum within 9 days.
1.6 If the Borrower fails to pay the Lender, the Guarantor shall pay the Lender
that sum under clause 2.4.
1.7 If the Borrower fails to pay the Lender under clause 2.3 or clause 2.4,
the Insurer shall pay the Lender that sum within 3 days.

2. REPORTS
2.1 If the Borrower fails to deliver the report under clause 3.1,
the Guarantor must inspect the files.
2.2 If the Borrower fails to deliver the report under clause 3.2,
the Insurer must inspect the files.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TERMS, locale="en")
    graph = ContractGraph.from_json(build_graph(facts_from_result(result)).to_json())
    return graph, FactPicker(result)


def _answer(terms, question, expected):
    graph, picker = terms
    answer = ask(graph, question)
    saved = Query.from_json(read_question(graph, question).to_json())
    assert answer == find(graph, saved)
    assert [m.quote.clause for m in answer.matches] == expected
    assert [p.clause for p in picker.choose(question, most=10)] == expected
    return answer


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("section 2.3", ["1.1"]),
        ("article 2.30", ["1.2"]),
        ("§2.3 (a)", ["1.3"]),
        ("paragraph 2.3(b)", []),
        ("Schedule A, clause 2.3", ["1.4"]),
        ("clause 2.3 of Schedule B", ["1.5"]),
        ("Schedule C, clause 2.3", []),
        ("clause 2.4", []),
        ("clause 1.1", []),
    ],
)
def test_reference_must_occur_in_the_event_itself(terms, reference, expected):
    question = f"Who picks up the bill if the Borrower cannot pay the Lender under {reference}?"
    answer = _answer(terms, question, expected)
    assert answer.query.clause is None


@pytest.mark.parametrize(
    "reference",
    [
        "clause 2.3 and clause 2.30",
        "clauses 2.3 and 2.4",
        "clause 2.3 or 2.4",
        "§§2.3-2.4",
        "clause 2.3(a) and (b)",
    ],
)
def test_multiple_references_do_not_collapse_to_the_first_one(terms, reference):
    question = f"Who must pay if the Borrower fails to pay the Lender under {reference}?"
    answer = _answer(terms, question, [])
    assert "one clause reference" in answer.reason


def test_command_scope_and_trigger_reference_survive_replay_independently(terms):
    graph, _ = terms
    question = "Under clause 1.1, who must pay if the Borrower cannot pay the Lender under §2.3?"
    answer = _answer(terms, question, ["1.1"])
    assert answer.query.clause == "1.1"
    assert not find(graph, replace(answer.query, clause="1.2"))
    assert not find(graph, replace(answer.query, within=Length(6, "day")))
    assert find(graph, replace(answer.query, within=Length(7, "day"))).matches == answer.matches


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Who must inspect the files if the Borrower fails to deliver the report under §3.2?",
            ["2.2"],
        ),
        (
            "If the Borrower fails to deliver the report under §3.1, who must inspect the files?",
            ["2.1"],
        ),
        (
            "Must the Guarantor inspect the files "
            "if the Borrower fails to deliver the report under §3.2?",
            [],
        ),
        ("Who must inspect the files if the Borrower fails to deliver the report?", ["2.1", "2.2"]),
        (
            "Under clause 2.2, who must inspect the files "
            "if the Borrower fails to deliver the report?",
            ["2.2"],
        ),
    ],
)
def test_open_question_keeps_report_and_inspection_clauses_separate(terms, question, expected):
    _answer(terms, question, expected)
