# SPDX-License-Identifier: MIT
"""Distinguish the party seeking a remedy from the party whose duty failed."""

import copy
from dataclasses import asdict
from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Edge,
    FactPicker,
    Facts,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
    to_markdown,
)

from .helpers import norm, party


@pytest.fixture(scope="module")
def exchange():
    rows = (
        ("mine", "Orla", "must deliver the records", "obligation"),
        ("theirs", "Pike", "must deliver the records", "obligation"),
        ("review", "Orla", "shall inspect the records", "obligation"),
        ("return", "Pike", "may demand their return", "right"),
        ("cancel", "Orla", "may cancel the licence", "permission"),
    )
    text = " ".join(f"{actor} {action}." for _, actor, action, _ in rows)
    graph = build_graph(
        Facts(
            doc="exchange",
            text=text,
            parties=(
                party(text, "o", "Orla", "Maker", "Company"),
                party(text, "p", "Pike", "Dealer", "Company"),
            ),
            norms=tuple(
                norm(text, key, f"{actor} {action}.", bearer=actor, kind=kind)
                for key, actor, action, kind in rows
            ),
        )
    )
    for source, target in (("mine", "return"), ("theirs", "cancel")):
        graph.add_edge(
            Edge(
                source,
                target,
                "on_breach",
                "previous_duty",
                attrs={"scope": "duty", "certain": False},
            )
        )
    return ContractGraph.from_json(graph.to_json())


@pytest.mark.parametrize(
    "question",
    [
        "What can Pike do if Orla fails to deliver the records?",
        "What can the Dealer do if the Maker doesn't deliver the records?",
        "What could we do if the Maker cannot deliver the records?",
        "If Orla fails to deliver the records, what can Pike do?",
        "What follows if Orla is unable to deliver the records?",
        "What are Pike's options if Orla refuses to deliver the records?",
        "Which remedies can the Dealer seek when Orla neglects to deliver the records?",
        "If Orla forgot to deliver the records, is there any penalty?",
        "Which remedies are available to Pike if Orla does not deliver the records?",
        "What are the consequences of a failure by Orla to deliver the records?",
        "What happens if the Maker delivers the records late?",
        "What can Orla do if we fail to deliver the records?",
    ],
)
def test_the_duty_and_its_link_stay_on_the_correct_side(exchange, question):
    answer = ask(exchange, question, asked_by="p")
    reverse = "if we fail" in question
    assert answer.query.party == ("p" if reverse else "o")
    assert answer.query.consequences
    assert answer == find(exchange, Query(**asdict(answer.query)))
    (duty,) = answer.matches
    assert duty.duty == ("theirs" if reverse else "mine")
    (effect,) = duty.consequences
    assert effect.duty == ("cancel" if reverse else "return")
    assert not effect.stated


@pytest.mark.parametrize(
    "question",
    [
        "What can the Company do if Orla fails to deliver the records?",
        "If Orla fails to deliver the records, what can the Company do?",
        "What options does Pike have if the Company fails to deliver the records?",
        "What can Northpoint do if Orla fails to deliver the records?",
    ],
)
def test_neither_an_unknown_party_nor_a_shared_role_is_silently_discarded(exchange, question):
    answer = ask(exchange, question)
    assert not answer.matches
    assert "Northpoint" in answer.reason or answer.query.ambiguous_party == "Company"


@pytest.mark.parametrize(
    "question",
    [
        "What must Pike do if Orla fails to deliver the records?",
        "What is Pike permitted to do if Orla fails to deliver the records?",
        "What choices does Pike have when Orla notifies the employees?",
    ],
)
def test_a_direct_conditional_request_retains_its_own_subject(exchange, question):
    query = read_question(exchange, question)
    assert query.party == "p"
    assert not query.consequences


def credit_terms(*remedies):
    debt = "Orla must pay the bill."
    stop = "Tor may suspend the service."
    cancel = "Pike may cancel the agreement."
    pay = "Orla shall refund Pike."
    restore = "If Orla pays the late fee, Pike may restore access."
    notify = "Tor may notify Pike of the suspension."
    text = " ".join((debt, stop, cancel, pay, restore, notify))
    graph = build_graph(
        Facts(
            doc="credit",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike"), party(text, "t", "Tor")),
            norms=(
                norm(text, "debt", debt, bearer="Orla"),
                norm(text, "stop", stop, bearer="Tor", kind="permission"),
                norm(text, "cancel", cancel, bearer="Pike", kind="right"),
                norm(text, "pay", pay, bearer="Orla", counterparties=("Pike",)),
                norm(
                    text,
                    "restore",
                    restore,
                    bearer="Pike",
                    kind="permission",
                    conditions=("If Orla pays the late fee",),
                ),
                norm(
                    text,
                    "notify",
                    notify,
                    bearer="Tor",
                    kind="permission",
                    counterparties=("Pike",),
                ),
            ),
        )
    )
    for key in remedies:
        graph.add_edge(
            Edge("debt", key, "on_breach", "names_duty", attrs={"scope": "duty", "certain": True})
        )
    return graph


@pytest.mark.parametrize(
    "question",
    [
        "What can Pike do if Orla fails to pay?",
        "What options do we have if Orla doesn't pay?",
        "If Orla fails to pay, what are Pike's remedies?",
        "Which remedies are available to Pike when Orla pays late?",
    ],
)
def test_a_right_for_a_third_party_is_only_a_pointer_to_read(question):
    graph = credit_terms("stop", "notify")
    answer = ask(graph, question, asked_by="p")
    assert answer.query.remedy_for == "p"
    assert answer.query.party == "o"
    assert answer == find(graph, Query(**asdict(answer.query)))
    assert not answer.matches
    assert not answer.unnamed
    assert not answer.query.event_problem
    assert "No remedy for Pike" in answer.reason
    assert "debt" in {m.duty for m in answer.closest}
    assert "Tor may suspend the service." in {q.text for q in answer.look_at}
    assert "If not done" not in to_markdown(answer)


def test_the_recipient_of_a_payment_can_also_have_a_direct_right():
    graph = credit_terms("stop", "cancel", "pay", "notify")
    (debt,) = ask(graph, "What can Pike do if Orla fails to pay the bill?").matches
    assert {c.duty for c in debt.consequences} == {"cancel", "pay"}
    assert all(c.stated for c in debt.consequences)
    (other,) = ask(graph, "What can Tor do if Orla fails to pay the bill?").matches
    assert {c.duty for c in other.consequences} == {"stop", "notify"}
    (everyone,) = ask(graph, "What happens if Orla fails to pay the bill?").matches
    assert {c.duty for c in everyone.consequences if c.stated} == {
        "stop",
        "cancel",
        "pay",
        "notify",
    }


def test_a_paid_late_fee_is_a_condition_for_a_permission():
    graph = credit_terms("stop", "cancel")
    question = "What can Pike do if Orla pays the late fee?"
    answer = ask(graph, question)
    assert answer.query.party == "p"
    assert not answer.query.consequences
    assert not answer.query.event_problem
    assert [m.duty for m in answer.matches] == ["restore"]
    assert not ask(graph, "What can Tor do if Orla pays the late fee?")


def test_a_filter_for_the_remedy_holder_requires_a_known_party_and_a_remedy_search(exchange):
    with pytest.raises(ValueError, match="no party has the id"):
        find(exchange, Query(remedy_for="missing", consequences=True))
    with pytest.raises(ValueError, match="requires consequences"):
        find(exchange, Query(remedy_for="o"))


@pytest.mark.parametrize(
    "trigger",
    [
        "does not fail to pay",
        "doesn\u2019t fail to pay",
        "never fails to pay",
        "was not late paying",
        "did not miss a payment",
        "is not in default",
        "fails not to pay",
        "fails to not pay",
    ],
)
def test_a_negated_failure_is_not_a_missed_payment(trigger):
    graph = credit_terms("stop", "pay")
    question = f"What can Pike do if Orla {trigger}?"
    answer = ask(graph, question)
    assert answer == find(graph, read_question(graph, question))
    assert answer.query.event_problem == answer.reason
    assert not answer.query.consequences
    assert not answer.matches
    assert not answer.closest
    assert not answer.look_at


def test_the_picker_also_leaves_a_negated_failure_unanswered():
    result = extract(
        "If the Buyer fails to pay the fee, the Seller may cancel the sale.", locale="en"
    )
    picker = FactPicker(result)
    assert not picker.choose("What can the Seller do if the Buyer does not fail to pay the fee?")


def test_a_positive_fee_condition_in_a_saved_graph_cannot_establish_a_remedy():
    graph = credit_terms("stop")
    graph.drop_edges("debt", "on_breach")
    (condition,) = graph.targets("restore", "if")
    graph.add_edge(
        Edge(
            "debt",
            "restore",
            "on_breach",
            "same_subject",
            evidence=condition.spans,
            attrs={"scope": "duty", "certain": True},
        )
    )
    stored = ContractGraph.from_json(graph.to_json())
    answer = ask(stored, "What can Pike do if Orla fails to pay the bill?")
    assert not answer.matches
    assert "No remedy for Pike" in answer.reason
    assert any("late fee" in quote.text for quote in answer.look_at)


def test_a_charge_for_lateness_is_distinct_from_failure_to_pay_that_charge():
    graph = credit_terms("stop")
    unclear = ask(graph, "What happens if Orla pays the late fee?")
    assert unclear.query.event_problem == unclear.reason
    assert not unclear.matches
    late = read_question(graph, "What happens if Orla fails to pay the late fee?")
    assert late.consequences
    assert not late.event_problem
    direct = read_question(graph, "When must Orla pay the late fee?")
    assert not direct.consequences
    assert not direct.event_problem


def test_the_query_keeps_older_positional_dictionary_and_saved_state_layouts():
    due = date(2028, 6, 30)
    current = Query("o", consequences=True, payee="p", due_by=due, remedy_for="p")
    assert copy.deepcopy(current) == current
    old = asdict(current)
    del old["remedy_for"], old["event_problem"]
    expected = Query("o", consequences=True, payee="p", due_by=due)
    assert Query(**old) == expected
    prefix = ["o", current.kinds, None, None, frozenset(), None, False, True, 0.4]
    restored = Query.__new__(Query)
    restored.__setstate__([*prefix, None, (), False, None, "p", False, None, due])
    assert restored == expected
    assert Query(*prefix, (), False, None, "p", due) == expected


def test_a_party_name_cannot_turn_a_real_failure_into_a_double_negative(exchange):
    graph = copy.deepcopy(exchange)
    graph.mark("o", aliases=["Never Late Ltd"])
    answer = ask(graph, "What can Pike do if Never Late Ltd fails to deliver the records?")
    assert not answer.query.event_problem
    assert [m.duty for m in answer.matches] == ["mine"]


def _unlinked_condition(condition):
    text = f"{condition}, Pike may suspend access."
    graph = build_graph(
        Facts(
            doc="condition",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=(
                norm(
                    text,
                    "right",
                    text,
                    kind="permission",
                    bearer="Pike",
                    conditions=(condition,),
                ),
            ),
        )
    )
    assert not graph.into("right", "on_breach")
    return ContractGraph.from_json(graph.to_json())


@pytest.mark.parametrize(
    "condition",
    [
        "If Orla pays the late fee",
        "If Orla pays a late payment charge",
        "If Orla pays all late-payment fees",
        "If Orla pays the outstanding balance",
    ],
)
def test_a_fee_or_balance_in_a_positive_condition_does_not_state_a_failure(condition):
    graph = _unlinked_condition(condition)
    for question in (
        "What can Pike do if Orla fails to pay?",
        "What happens if Orla does not pay?",
        "What happens if we fail to pay?",
    ):
        answer = ask(graph, question)
        assert not answer.matches
        assert not answer.unnamed
        assert not find(graph, answer.query).matches


@pytest.mark.parametrize(
    "condition",
    [
        "If Orla fails to pay the late fee",
        "If Orla does not pay the late payment charge",
        "If Orla pays the late fee after the due date",
        "If Orla fails to pay the outstanding balance",
    ],
)
def test_a_separate_failure_in_the_same_condition_can_still_supply_a_remedy(condition):
    graph = _unlinked_condition(condition)
    answer = ask(graph, "What can Pike do if Orla fails to pay?")
    (right,) = answer.matches
    assert right.duty == "right"
    assert right.notes[0].startswith("Its own words describe the failure.")


def test_a_lowercase_company_suffix_still_names_the_holder_of_the_remedy():
    text = (
        'This Agreement is between Oak Limited (the "Operator") and '
        'Fern Services plc (the "Client").\n\n'
        "1. Oak Limited shall file the safety report.\n"
        "2. If Oak Limited fails to file the safety report, Fern Services plc may suspend access."
    )
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    event = "if the Operator fails to file the safety report?"
    for holder in ("the Client", "Fern Services plc"):
        (match,) = ask(graph, f"What can {holder} do {event}").matches
        assert match.who == ("Oak Limited",)
        (effect,) = match.consequences
        assert effect.stated
        assert effect.who == ("Fern Services plc",)
    assert not ask(graph, f"What can Oak Limited do {event}")
