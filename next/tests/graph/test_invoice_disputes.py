# SPDX-License-Identifier: MIT
"""Keep the right to dispute a bill and its payment qualification together."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Edge,
    FactPicker,
    Facts,
    Length,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import clause, norm, party

_TEXT = """SERVICES AGREEMENT

This Agreement is between Joto Limited (the "Client") and Ulna Limited (the "Consultant").

1. INVOICES
1.1 The Client shall pay each valid invoice within 25 days of receipt.
1.2 The Client may dispute an invoice by written objection within 5 days of receipt.
It shall pay the undisputed part of the invoice within 25 days of receipt.
1.3 The Client may dispute a late delivery.
1.4 The Consultant shall pay the disputed amount of an invoice.
1.5 The Consultant shall settle the invoice dispute by arbitration.
"""


@pytest.fixture(scope="module")
def terms():
    result = extract(_TEXT, locale="en")
    graph = build_graph(facts_from_result(result))
    return ContractGraph.from_json(graph.to_json()), FactPicker(result)


@pytest.mark.parametrize(
    "question",
    [
        "Can we dispute an invoice?",
        "Are we allowed to challenge a wrong bill?",
        "May the Client contest the invoice?",
        "Is the Client allowed to dispute a bill?",
    ],
)
def test_invoice_challenge_includes_the_undisputed_payment(terms, question):
    graph, picker = terms
    answer = ask(graph, question)
    assert find(graph, Query.from_json(read_question(graph, question).to_json())) == answer
    right, payment = answer.matches
    assert right.kind == "permission"
    assert payment.kind == "obligation"
    assert payment.who == right.who == ("Joto Limited",)
    assert "undisputed amount" in payment.notes[0]
    assert [d.text for d in payment.deadlines] == ["25 days of receipt"]
    passages = picker.choose(question)
    assert [p.clause for p in passages] == ["1.2", "1.2"]
    assert all(p.text == _TEXT[p.start : p.end] for p in passages)


def test_qualification_respects_limits_and_manual_action_filters(terms):
    graph, _ = terms
    q = read_question(graph, "Can the Client dispute the invoice?")
    right, payment = find(graph, q).matches
    for query in (
        replace(q, action_verb="dispute"),
        replace(q, kinds=frozenset({"permission"})),
        replace(q, passages=(right.quote.span,)),
        replace(q, within=Length(7, "day")),
    ):
        assert find(graph, Query.from_json(query.to_json())).matches == (right,)
    assert not find(graph, replace(q, clause="1.3"))
    assert not find(graph, replace(q, passages=(payment.quote.span,)))
    changed = ContractGraph.from_json(graph.to_json())
    changed.drop_edges(payment.duty, "bound")
    assert find(changed, q).matches == (right,)


def test_paying_or_settling_a_dispute_does_not_confer_the_right_to_dispute(terms):
    graph, picker = terms
    question = "Can the Consultant dispute an invoice?"
    assert not ask(graph, question)
    assert not picker.choose(question)


def test_matching_invoice_deadlines_are_shown_once_in_an_open_timing_question(terms):
    graph, _ = terms
    question = "When is payment due and what happens if we are late?"
    answer = ask(graph, question)
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    (invoice,) = answer.matches
    assert invoice.quote.clause == "1.1"
    assert "clause 1.2" in invoice.notes[0]
    dues = ask(graph, "Which payments are due?")
    assert {"1.1", "1.2"} <= {m.quote.clause for m in dues.matches}
    (part,) = ask(graph, "When is payment due in clause 1.2?").matches
    assert part.quote.clause == "1.2"


@pytest.mark.parametrize("change", ["deadline", "payee", "remedy"])
def test_a_different_deadline_payee_or_remedy_preserves_both_payments(terms, change):
    graph = ContractGraph.from_json(terms[0].to_json())
    question = "When is payment due?"
    query = read_question(graph, question)
    (invoice,) = find(graph, query).matches
    right, part = ask(graph, "Can the Client dispute an invoice?").matches
    if change == "deadline":
        graph.drop_edges(part.duty, "due")
        target = graph.out(right.duty, "due")[0].target
        graph.add_edge(Edge(part.duty, target, "due", "review"))
    elif change == "payee":
        other = next(n for n in graph.nodes("party") if "Ulna" in n.label)
        graph.add_edge(Edge(part.duty, other.id, "owed_to", "review"))
    else:
        graph.add_edge(Edge(part.duty, right.duty, "on_breach", "review"))
    answer = find(graph, Query.from_json(query.to_json()))
    assert [m.duty for m in answer.matches] == [invoice.duty, part.duty]
    assert ask(graph, question) == answer


@pytest.mark.parametrize(
    ("payer", "act", "gap", "both"),
    [
        ("Joto", "pay the undisputed amount", ", in which case ", True),
        ("Joto", "pay the uncontested portion of the bill", ". ", True),
        ("Ulna", "pay the undisputed amount", ". ", False),
        ("Joto", "pay the disputed portion of the bill", ". ", False),
        ("Joto", "pay the undisputed amount of a tax claim", ". ", False),
        ("Joto", "pay the undisputed balance", ". This clause also covers rent. ", False),
    ],
)
def test_only_an_adjacent_payment_of_the_balance_by_the_same_party(payer, act, gap, both):
    first = "Joto may challenge a bill"
    second = f"{payer} shall {act}"
    text = "Joto and Ulna agree. " + first + gap + second + "."
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "j", "Joto"), party(text, "u", "Ulna")),
            clauses=(clause(text, "1", first + gap + second),),
            norms=(
                norm(
                    text, "ask", first, bearer="Joto", kind="permission", action="challenge a bill"
                ),
                norm(text, "pay", second, bearer=payer, action=act),
            ),
        )
    )
    answer = ask(graph, "Can Joto dispute an invoice?")
    assert [m.duty for m in answer.matches] == (["ask", "pay"] if both else ["ask"])


@pytest.mark.parametrize(
    ("quote", "action", "kind"),
    [
        ("An invoice may be challenged.", "challenged", "permission"),
        ("Invoices shall not be disputed.", "be disputed", "prohibition"),
        ("Joto has the right to contest a bill.", "has the right to contest a bill", "right"),
    ],
)
def test_a_passive_challenge_and_an_express_right_remain_searchable(quote, action, kind):
    text = "Joto and Ulna agree. " + quote
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            norms=(norm(text, "ask", quote, action=action, kind=kind),),
        )
    )
    (duty,) = ask(graph, "Can we dispute an invoice?").matches
    assert duty.kind == kind
    assert duty.quote.text == quote
