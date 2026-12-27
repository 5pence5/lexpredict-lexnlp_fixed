# SPDX-License-Identifier: MIT
"""A creditor's listed remedies can share a default defined in the preceding clause."""

from dataclasses import replace

import pytest

from lexnext.graph import Norm, describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

DEBT = "Pike promises to pay to the order of Orla the principal and interest under this Note"
MISSED = (
    "Pike is in default under this Note if Pike does not make a payment when due under this Note"
)
TITLE = "Orla\u2019s Remedies"
EVENT = "If There Is a Default"
GRANT = "Orla may"
LOAN = "Pike defaults on any other loan"


def note(
    *,
    debt=DEBT,
    definition=MISSED,
    title=TITLE,
    event=EVENT,
    grant=GRANT,
    extra="",
    prior="DEFAULT",
    duplicate=False,
    separated=False,
    trailing="",
    qualified="",
):
    acts = ["Accelerate the debt", "Collect the principal", "Take possession of the security"]
    promise = f"1. Repayment: {debt}."
    details = "2. Terms: Pike shall make payments at Orla's office. Pike shall pay local taxes."
    defaults = f"3. {prior}: {definition}{trailing}, or if {LOAN}."
    heading = f"{title} {event}"
    rights = (
        f"4. {heading}: {extra}{grant}: A. {acts[0]}; B. {qualified}{acts[1]}; or C. {acts[2]}."
    )
    parts = [("1", promise, "Repayment"), ("2", details, "Terms"), ("3", defaults, prior)]
    if separated:
        parts.append(("3B", "3B. Other mortgages: The schedule applies.", "Other mortgages"))
    parts.append(("4", rights, heading))
    items = [
        duty("debt", debt, "Pike", action=debt[debt.index("pay ") :]),
        duty(
            "place",
            "Pike shall make payments at Orla's office",
            "Pike",
            action="make payments at Orla's office",
        ),
        duty("taxes", "Pike shall pay local taxes", "Pike", action="pay local taxes"),
    ]
    if duplicate:
        other = debt.replace("principal", "balance")
        parts.insert(1, ("1B", f"1B. Repayment: {other}.", "Repayment"))
        items.append(duty("second", other, "Pike", action=other[other.index("pay ") :]))
    facts = contract(
        "\n".join(quote for _, quote, _ in parts),
        items,
        clauses=[(label, quote) for label, quote, _ in parts],
    )
    text = facts.text
    labels = {label: caption for label, _, caption in parts}
    clauses = tuple(replace(c, heading=labels[c.label]) for c in facts.clauses)
    # A list item can carry a heading and a bearer that occur outside its own quote.
    remedies = tuple(
        Norm(
            id=f"right{i}",
            kind="permission",
            start=at(text, act)[0],
            end=at(text, act)[1],
            action=at(text, act),
            bearer=at(text, grant.split()[0], text.index(grant)),
            conditions=(at(text, event), at(text, LOAN)),
        )
        for i, act in enumerate(acts)
    )
    return replace(facts, clauses=clauses, norms=(*facts.norms, *remedies))


def charges(graph):
    return {(e.source, e.target) for e in graph.edges("on_breach") if e.attrs["certain"]}


@pytest.mark.parametrize(
    ("debt", "definition", "event", "extra"),
    [
        (DEBT, MISSED, EVENT, "Without notice or demand, "),
        (
            DEBT.replace("to the order of ", "").replace("Note", "Loan Agreement"),
            MISSED.replace("does not", "fails to").replace("Note", "Loan Agreement"),
            "Upon Default",
            "",
        ),
    ],
)
def test_an_explicit_definition_connects_the_debt_to_the_list_without_covering_taxes(
    debt, definition, event, extra
):
    facts = note(debt=debt, definition=definition, event=event, extra=extra)
    graph = saved(facts)
    assert charges(graph) == {("debt", f"right{i}") for i in range(3)}
    for edge in graph.out("debt", "on_breach"):
        assert edge.rule == "payment_default"
        assert edge.attrs == {"scope": "duty", "certain": True}
        assert [graph.quote(s) for s in edge.evidence] == [definition, event, GRANT]
        assert [s.start for s in edge.evidence] == [
            facts.text.index(q) for q in (definition, event, GRANT)
        ]
    assert not any(c.stated for c in describe(graph, "debt").consequences)


@pytest.mark.parametrize(
    "change",
    [
        {"definition": MISSED.replace("Pike", "Orla")},
        {"definition": MISSED.replace("if Pike", "if Orla")},
        {"definition": MISSED.replace("if Pike", "if the guarantor")},
        {"definition": MISSED.replace("does not", "does")},
        {"definition": MISSED.replace("a payment", "an inspection")},
        {"definition": MISSED.replace("this Note", "the other note")},
        {"definition": MISSED.replace("this Note", "this Loan Agreement")},
        {"definition": MISSED.replace("is in", "is not in")},
        {"debt": DEBT.replace("Orla", "another lender")},
        {"debt": DEBT.replace("this Note", "the second note")},
        {"debt": DEBT.replace("promises", "does not promise")},
        {"title": "Pike's Remedies"},
        {"title": "Orla's Annual Report"},
        {"grant": "Pike may"},
        {"grant": "Orla may not"},
        {"extra": "If Orla has given notice, "},
        {"extra": "Without a default, "},
        {"extra": "Without notice only if damages are proved, "},
        {"prior": "Default Rates"},
        {"separated": True},
        {"duplicate": True},
        {"trailing": " and fails to cure the breach"},
        {"trailing": " unless the tax is disputed"},
    ],
)
def test_same_instrument_debtor_creditor_and_unqualified_default_are_required(change):
    graph = saved(note(**change))
    assert not charges(graph)
    assert not any(c.stated for c in describe(graph, "debt").consequences)


def test_an_item_specific_condition_is_not_supplied_by_the_shared_default():
    facts = note(qualified="Subject to consent, ")
    assert charges(saved(facts)) == {("debt", "right0"), ("debt", "right2")}


def test_only_the_actual_shared_heading_can_link_separately_tagged_items():
    facts = note()
    first, second, third = facts.norms[-3:]
    first = replace(first, exceptions=(at(facts.text, "local taxes"),))
    second = replace(
        second, conditions=(*second.conditions, at(facts.text, "payments at Orla's office"))
    )
    third = replace(third, conditions=third.conditions[1:])
    graph = saved(replace(facts, norms=(*facts.norms[:-3], first, second, third)))
    assert not charges(graph)


def test_two_default_clauses_do_not_share_one_heading():
    facts = note()
    definition = next(c for c in facts.clauses if c.heading == "DEFAULT")
    start = len(facts.text) + 1
    text = facts.text + "\n5. DEFAULT: Orla defaults if it is insolvent."
    another = replace(definition, id="d5", label="5", start=start, end=len(text))
    graph = saved(replace(facts, text=text, clauses=(*facts.clauses, another)))
    assert not charges(graph)


def test_an_independent_grant_ends_the_creditors_list():
    graph = saved(note(qualified="Pike may: "))
    assert charges(graph) == {("debt", "right0")}
