# SPDX-License-Identifier: MIT
"""A clause may be evidence for several duties without answering the same questions."""

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    ContractGraph,
    Facts,
    Query,
    Term,
    ask,
    build_graph,
    facts_from_result,
    find,
    to_markdown,
)

from .helpers import at, norm


def read(text):
    facts = facts_from_result(extract(text, locale="en"))
    return ContractGraph.from_json(build_graph(facts).to_json())


@pytest.fixture(scope="module")
def promises():
    return read(
        "The Buyer agrees to pay the rent within 10 days and to maintain insurance "
        "and to deliver the Goods within 30 days."
    )


@pytest.mark.parametrize(
    ("question", "actions"),
    [
        ("Who must pay the rent?", ["pay the rent"]),
        ("What must the Buyer pay?", ["pay the rent"]),
        ("Who must maintain insurance?", ["maintain insurance"]),
        ("Who must deliver the Goods?", ["deliver the Goods"]),
        ("What must the Buyer do?", ["pay the rent", "maintain insurance", "deliver the Goods"]),
    ],
)
def test_match_each_action_separately(promises, question, actions):
    matches = ask(promises, question).matches
    assert [promises.node(m.duty).label for m in matches] == actions
    for m in matches:
        assert m.quote.text == promises.quote(m.quote.span)
        assert m.quote.text.startswith("The Buyer agrees")
        assert m.matched_action.text == promises.node(m.duty).label
        assert promises.quote(m.matched_action.span) == m.matched_action.text
        assert m.quote.span.contains(m.matched_action.span)


def test_the_reader_can_verify_a_match_even_if_the_quote_contains_a_ban():
    text = "The Buyer agrees not to sell the Goods and to insure them."
    answer = ask(read(text), "Who must insure them?")
    (match,) = answer.matches
    assert match.quote.text == text.rstrip(".")
    assert match.matched_action.text == "insure them"
    assert 'Matched action: "insure them"' in to_markdown(answer)


def test_the_trigger_may_belong_to_an_earlier_action():
    graph = read("The Buyer agrees not to sell the Goods and to insure them.")
    assert not ask(graph, "Who must sell the Goods?").matches
    assert [graph.node(m.duty).label for m in ask(graph, "Who must insure them?").matches] == [
        "insure them"
    ]


def test_a_heading_can_supply_the_actor_without_a_party_declaration():
    graph = read(
        "The Buyer shall: (a) pay the rent; (b) maintain insurance; and (c) deliver goods."
    )
    assert not list(graph.nodes("party"))
    assert [graph.node(m.duty).label for m in ask(graph, "What must the Buyer do?").matches] == [
        "pay the rent",
        "maintain insurance",
        "deliver goods",
    ]
    assert not ask(graph, "What must the Supplier do?").matches


def test_a_defined_fee_is_only_due_under_the_action_that_names_it():
    definition = "The Rent means USD 500."
    first = "The Tenant agrees to pay the Rent"
    whole = f"{first} and to pay the deposit"
    text = f"{definition} {whole}."
    start, end = at(text, "USD 500")
    facts = Facts(
        doc="terms",
        text=text,
        terms=(
            Term(
                id="r",
                start=0,
                end=len(definition),
                term="Rent",
                uses=(at(text, "Rent", len(definition)),),
            ),
        ),
        amounts=(Amount(id="a", start=start, end=end, kind="fixed", value="500", currency="USD"),),
        norms=(
            norm(text, "deposit", whole, action="pay the deposit", bearer="The Tenant"),
            norm(text, "rent", first, action="pay the Rent", bearer="The Tenant"),
        ),
    )
    graph = build_graph(facts)
    assert [(m.duty, [q.text for q in m.amounts]) for m in find(graph, Query()).matches] == [
        ("rent", ["USD 500"]),
        ("deposit", []),
    ]
    assert [e.source for e in graph.into("r", "uses")] == ["rent"]


def test_only_the_first_promise_uses_the_named_deadline():
    from lexnext import DateValue

    from .test_read_result import Builder, Named

    meaning = '"Closing Date" means 1 May 2026'
    first = "The Buyer agrees to pay by the Closing Date"
    whole = f"{first} and to maintain insurance"
    b = Builder(f"{meaning}. {whole}.")
    term = b.add("term.definition", "Closing Date", Named("Closing Date"), meaning=meaning)
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    b.link("term.refers_to", b.add("term.use", "the Closing Date"), term)
    pay = b.add("obligation", first, action="pay")
    insure = b.add("obligation", whole, action="maintain insurance")
    facts = b.facts()
    assert {n.id: n.timing for n in facts.norms} == {
        pay: (b.at("by the Closing Date"),),
        insure: (),
    }
    graph = build_graph(facts)
    assert [e.source for e in graph.into(term, "uses")] == [pay]
    assert graph.out(pay, "due")
    assert not graph.out(insure, "due")


def test_same_sentence_can_supply_two_prices_and_two_dates():
    from lexnext.graph import Deadline

    text = "The Buyer agrees to pay USD 500 within 5 days and to pay USD 800 within 8 days."
    amounts, deadlines, norms = [], [], []
    for days in (5, 8):
        price = f"USD {days}00"
        start, end = at(text, price)
        amounts.append(
            Amount(
                id=f"a{days}", start=start, end=end, kind="fixed", value=f"{days}00", currency="USD"
            )
        )
        start, end = at(text, f"within {days} days")
        deadlines.append(
            Deadline(id=f"d{days}", start=start, end=end, relation="within", value=days, unit="day")
        )
        norms.append(norm(text, f"n{days}", text, action=f"pay {price}", bearer="The Buyer"))
    facts = Facts(
        doc="sale",
        text=text,
        amounts=tuple(amounts),
        deadlines=tuple(deadlines),
        norms=tuple(reversed(norms)),
    )
    matches = find(build_graph(facts), Query()).matches
    assert [
        (m.duty, [q.text for q in m.amounts], [q.text for q in m.deadlines]) for m in matches
    ] == [
        ("n5", ["USD 500"], ["within 5 days"]),
        ("n8", ["USD 800"], ["within 8 days"]),
    ]


def test_a_flattened_list_can_put_an_earlier_action_inside_the_next_subject():
    from lexnext.graph import Deadline, Length

    pay = "The Buyer will pay USD 30"
    subject = f"{pay} • The Bank"
    when = "Within 3 days of payment"
    opening = f"{subject} will hold the funds • Shipping • {when} the Seller shall"
    text = f"{opening} ship the goods."
    # The second quote includes the opening of the third item. Only the
    # shipping duty uses that deadline, despite their overlapping quotes.
    norms = (
        norm(text, "pay", pay, bearer="The Buyer", action="pay USD 30"),
        norm(text, "hold", opening, bearer=subject, action="hold the funds"),
        norm(
            text,
            "ship",
            text[text.index("the funds") :],
            bearer="the Seller",
            action="ship the goods",
        ),
    )
    start, end = at(text, when)
    limit = Deadline(id="d", start=start, end=end, relation="within", value=3, unit="day")
    graph = build_graph(Facts(doc="orders", text=text, norms=norms, deadlines=(limit,)))
    (hit,) = find(graph, Query(within=Length(3, "day"))).matches
    assert hit.duty == "ship"
    assert hit.deadlines[0].text == when
    assert not graph.out("hold", "due")
    assert not graph.out("pay", "due")


@pytest.mark.parametrize("opening", ["The Buyer agrees to", "The Buyer shall"])
def test_the_bearer_alone_does_not_answer_an_action_question(opening):
    graph = read(f"{opening} insure the Goods. The Buyer must not sell the Goods.")
    assert not ask(graph, "What must the Buyer sell?").matches
    assert ask(graph, "What must the Buyer do?").matches
    assert ask(graph, "What must the Buyer insure?").matches
    assert ask(graph, "What must the Buyer do about insurance?").matches


def test_delivery_and_payment_under_one_shall_have_separate_due_dates():
    text = (
        'This agreement is between Orla Ltd ("Seller") and Pike Ltd ("Buyer"). '
        "The Seller shall ship the Goods by 1 July 2030 and pay the Buyer $100 by 15 July 2030."
    )
    graph = read(text)
    (delivery,) = ask(graph, "What must the Seller do by 1 July 2030?").matches
    assert delivery.matched_action.text == "ship the Goods"
    assert [q.text for q in delivery.deadlines] == ["by 1 July 2030"]
    assert not delivery.amounts
    assert not ask(graph, "What must the Seller pay by 1 July 2030?").matches
    (payment,) = ask(graph, "Who must pay the Buyer?").matches
    assert payment.matched_action.text == "pay the Buyer $100"
    assert [q.text for q in payment.deadlines] == ["by 15 July 2030"]
    assert [q.text for q in payment.amounts] == ["$100"]
    for match in (delivery, payment):
        for part in (match.quote, match.matched_action, *match.deadlines, *match.amounts):
            assert graph.quote(part.span) == part.text


def test_local_negative_does_not_turn_into_a_duty_to_disclose():
    graph = read("The Seller must inspect the files and not disclose the results.")
    (inspect,) = ask(graph, "Who must inspect the files?").matches
    assert inspect.matched_action.text == "inspect the files"
    assert not ask(graph, "Who must disclose the results?").matches
    (ban,) = ask(graph, "Who is prohibited from disclosing the results?").matches
    assert ban.matched_action.text == "disclose the results"
    assert "not disclose" in ban.quote.text
