# SPDX-License-Identifier: MIT
"""Read duties that are named by a definition and an explicit clause reference."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, build_graph, describe

from .test_graph_links import contract, duty

DATE = "Due Date means the date by which Pike must pay the invoice under clause 2"
LATE = "If Pike fails to make any payment by the Due Date"


def charges(*, date=DATE, condition=LATE, extra=False, resolved=True):
    first = "1 Pike shall pay the service invoice."
    second = "2 Pike must pay the invoice. Pike shall pay rent. Orla shall pay the filing invoice."
    third = "3 Pike must pay a deposit."
    claim = f"{condition}, Orla may claim interest"
    items = [
        duty(
            "service",
            "Pike shall pay the service invoice",
            "Pike",
            action="pay the service invoice",
        ),
        duty("invoice", "Pike must pay the invoice", "Pike", action="pay the invoice"),
        duty("rent", "Pike shall pay rent", "Pike", action="pay rent"),
        duty(
            "filing", "Orla shall pay the filing invoice", "Orla", action="pay the filing invoice"
        ),
        duty("deposit", "Pike must pay a deposit", "Pike", action="pay a deposit"),
        duty("claim", claim, "Orla", kind="right", action="claim interest", conditions=[condition]),
    ]
    if extra:
        second += " Pike shall pay each repair invoice."
        items.append(
            duty(
                "repair",
                "Pike shall pay each repair invoice",
                "Pike",
                action="pay each repair invoice",
            )
        )
    refs = [(f"clause {i}", f"c{i}") for i in (1, 2, 3) if f"clause {i}" in date]
    facts = contract(
        f"{first} {second} {third} 4 {date}. 5 {claim}.",
        items,
        clauses=[
            ("1", first),
            ("2", second),
            ("3", third),
            ("4", f"4 {date}."),
            ("5", f"5 {claim}."),
        ],
        terms=[("Due Date", date)],
        refs=refs,
    )
    if resolved:
        return facts
    return replace(facts, references=tuple(replace(r, targets=()) for r in facts.references))


def saved(facts):
    return ContractGraph.from_json(build_graph(facts).to_json())


def test_a_named_payment_date_points_to_its_own_invoice_and_debtor():
    facts = charges()
    graph = saved(facts)
    (edge,) = graph.into("claim", "on_breach")
    assert edge.source == "invoice"
    assert edge.rule == "defined_payment_date"
    assert edge.attrs == {"scope": "duty", "certain": True}
    assert [graph.quote(s) for s in edge.evidence] == [LATE, "Due Date", DATE, "clause 2"]
    assert edge.evidence[1].start == facts.text.index("Due Date", facts.text.index(LATE))
    assert edge.evidence[2].start == facts.text.index(DATE)
    for other in ("service", "rent", "filing", "deposit"):
        assert not any(c.stated for c in describe(graph, other).consequences)


@pytest.mark.parametrize(
    "details",
    [
        {"resolved": False},
        {"extra": True},
        {"date": DATE + " or clause 3"},
        {"date": DATE.replace("pay the invoice", "deliver a copy of the invoice")},
        {"date": DATE.replace("Pike", "Orla")},
        {"date": DATE.replace("invoice", "deposit")},
        {"date": DATE.replace("under", "other than under")},
        {"date": DATE.replace("under", "and issue notice under")},
        {"date": DATE.replace("under", "without delay. See")},
        {"condition": LATE.replace("Pike", "Orla")},
        {"condition": LATE.replace("any payment", "the rent payment")},
        {"condition": LATE.replace("make any payment", "pay rent")},
    ],
)
def test_an_uncertain_or_conflicting_definition_never_applies_to_all_payments(details):
    facts = charges(**details)
    graph = saved(facts)
    assert not any(e.attrs["certain"] for e in graph.into("claim", "on_breach"))
    for item in facts.norms:
        assert not any(c.stated for c in describe(graph, item.id).consequences)


def test_an_unresolved_second_reference_is_not_a_single_payment_clause():
    facts = charges(date=DATE + " or clause 3")
    partial = replace(facts, references=facts.references[:1])
    assert not any(e.attrs["certain"] for e in saved(partial).into("claim", "on_breach"))


def test_a_due_date_on_the_remedy_does_not_change_an_independent_failure():
    act = "Pike must return the keys"
    failure = "If Pike fails to return the keys"
    text = f"2 {act}. {DATE}. {failure}, Orla may recover costs by the Due Date."
    facts = contract(
        text,
        [duty("keys", act, "Pike", action="return the keys")],
        clauses=[("2", f"2 {act}.")],
        terms=[("Due Date", DATE)],
        refs=[("clause 2", "c2")],
    )
    assert any(c.stated for c in describe(saved(facts), "keys").consequences)


def test_due_date_without_a_cited_definition_remains_an_ordinary_time_limit():
    facts = charges(date="Due Date means the last day of each month")
    graph = saved(facts)
    assert {e.source for e in graph.into("claim", "on_breach")} == {
        "service",
        "invoice",
        "rent",
        "deposit",
    }
