# SPDX-License-Identifier: MIT
"""Repayment of identified loans can also be the means of releasing a guarantee."""

import re

import pytest

from lexnext.graph import Facts, Term, describe

from .helpers import at, clause, norm, party
from .test_duty_terms import saved

ACTION = "discharge the bank guarantee on those loans by repaying them according to their terms"
EVENT = "If Pike fails to repay the Harbour Loans according to their terms"


def financing(
    *,
    mention="Harbour Loans",
    borrower="Pike",
    actor="Pike",
    action=ACTION,
    command="and shall",
    event=EVENT,
    kind="obligation",
    defined=True,
):
    definition = "Harbour Loans means the advances made for the ferry"
    source = f"{borrower} agrees to keep records for the {mention}, {command} {action}"
    costs = "pay Orla all resulting damages"
    remedy = f"{event}, {actor} shall {costs}"
    first, second = f"1 {source}.", f"2 {remedy}."
    text = f"Orla and Pike agree. {definition}. {first} {second}"
    start, end = at(text, definition)
    uses = tuple(m.span() for m in re.finditer(r"\bHarbour Loans\b", text) if m.start() > end)
    debt = Term(id="debt", term="Harbour Loans", start=start, end=end, uses=uses)
    return saved(
        Facts(
            doc="ferry",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            terms=(debt,) if defined else (),
            clauses=(clause(text, "1", first), clause(text, "2", second)),
            norms=(
                norm(text, "repay", source, bearer=borrower, kind=kind, action=action),
                norm(text, "charge", remedy, bearer=actor, action=costs, conditions=[event]),
            ),
        )
    )


@pytest.mark.parametrize(
    "action",
    [
        ACTION,
        "repay those loans in accordance with their terms",
        "repay the Harbour Loans according to their terms",
    ],
)
def test_the_same_term_names_the_loans_in_the_promise_and_in_the_failure(action):
    graph = financing(action=action)
    (edge,) = graph.into("charge", "on_breach")
    assert edge.source == "repay"
    assert edge.rule == "defined_repayment"
    assert edge.attrs["certain"]
    trigger, definition, promise = (graph.quote(s) for s in edge.evidence)
    assert trigger == EVENT
    assert definition.startswith("Harbour Loans means")
    assert promise.endswith(action)
    (result,) = describe(graph, "repay").consequences
    assert [q.text for q in result.why] == [trigger, definition, promise]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mention": "Bridge Loans"},
        {"mention": "Bridge Loans and the Harbour Loans"},
        {"action": "record the Harbour Loans according to their terms"},
        {"action": "repay other loans according to their terms"},
        {"action": "ask a broker to repay the Harbour Loans according to their terms"},
        {"action": "discharge the guarantee by transferring the Harbour Loans"},
        {"command": "but shall not"},
        {"event": EVENT.replace("Pike", "Orla")},
        {"event": EVENT.replace("Harbour", "Bridge")},
        {"event": EVENT.replace("repay", "report")},
        {"borrower": "Orla"},
        {"actor": "Orla"},
        {"defined": False},
        {"kind": "prohibition"},
    ],
)
def test_a_loan_mention_or_a_different_party_does_not_confirm_a_default(kwargs):
    graph = financing(**kwargs)
    assert not any(e.attrs["certain"] for e in graph.into("charge", "on_breach"))
