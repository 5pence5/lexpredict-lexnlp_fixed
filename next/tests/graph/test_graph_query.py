# SPDX-License-Identifier: MIT
from dataclasses import replace
from decimal import Decimal

import pytest

from lexnext.graph import (
    ContractGraph,
    Deadline,
    Facts,
    Length,
    Node,
    Query,
    Term,
    ask,
    build_graph,
    cost_of_delay,
    find,
    read_question,
    to_markdown,
    to_mermaid,
)
from lexnext.graph.look import glimpse
from lexnext.graph.timing import read_date, read_length, read_relation

from .helpers import at, load, norm, party
from .test_graph_links import adrift, contract, duty


@pytest.fixture(scope="module")
def services():
    return build_graph(load("services_uk"))


@pytest.fixture(scope="module")
def supply():
    return build_graph(load("supply_ld"))


def test_the_question_this_was_built_for(services):
    answer = ask(
        services, "What must the Supplier do within 30 days, and what does it cost if they don't?"
    )
    assert {m.duty for m in answer.matches} == {
        "n-3.2(c)-1", "n-3.3-1", "n-5.1(a)-1", "n-5.1(b)-1", "n-8.1-2", "n-11.4-1",
    }  # fmt: skip
    call_out = next(m for m in answer.matches if m.duty == "n-5.1(a)-1")
    assert call_out.who == ("Halden Facilities Services Limited",)
    remedy = call_out.consequences[0]
    assert (remedy.scope, remedy.quote.clause) == ("duty", "5.2")
    assert [q.text for q in remedy.amounts] == ["£400"]
    assert [q.text for q in remedy.limits] == ["£750,000"]


def test_every_quote_is_in_the_contract(services):
    text = services.documents["services_uk"]
    for match in find(services, Query(consequences=True)).matches:
        quotes = [match.quote, *match.deadlines, *match.amounts, *match.conditions]
        for item in match.consequences:
            quotes += [item.quote, *item.why, *item.amounts, *item.limits]
        for quote in quotes:
            assert text[quote.span.start : quote.span.end] == quote.text
            assert quote.clause


def test_a_limit_reached_through_a_defined_term(services):
    answer = find(services, Query(party="p1", within=Length(30, "day")))
    assert "n-4.2-1" in {m.duty for m in answer.matches}


def test_no_answer_when_there_is_none(services):
    assert not ask(services, "Does the Supplier have to use low-emission vehicles?")
    stranger = ask(services, "What must Halden Property Services do about lifts?")
    assert not stranger
    assert "Halden Property Services" in stranger.reason
    assert not find(services, Query(clause="99"))


def test_a_remedy_leads_back_to_the_duty(supply):
    answer = ask(supply, "What if they fail to pay and what interest does it cost?")
    assert "n-4.1-1" in {m.duty for m in answer.matches}


def test_by_clause(services):
    answer = find(services, Query(clause="5.1"))
    assert {m.duty for m in answer.matches} == {"n-5.1(a)-1", "n-5.1(b)-1"}


def test_cost_of_delay(supply):
    base = Decimal(100_000)
    assert cost_of_delay(supply, "a-8.1-1", 12, base) == 6_000
    assert cost_of_delay(supply, "a-8.1-1", 40, base) == 10_000  # the 10% cap
    assert cost_of_delay(supply, "a-8.1-1", 12) is None  # the price is not known
    with pytest.raises(ValueError, match="negative"):
        cost_of_delay(supply, "a-8.1-1", -1, base)


def test_output_for_people(services):
    answer = ask(services, "What must the Supplier do within 5 days, and what if they don't?")
    said = to_markdown(answer)
    assert "£400" in said
    assert "(clause 5.2)" in said
    assert "on_breach" in to_mermaid(services)


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [("within thirty (30) days", 30, "day"), ("inside a month", 1, "month"),
     ("ten working days", 10, "business_day"), ("forty-eight hours", 48, "hour"),
     ("2.5 years", 2.5, "year")],
)  # fmt: skip
def test_lengths(text, value, unit):
    found = read_length(text)
    assert found
    assert (found[0].value, found[0].unit) == (value, unit)


def test_lengths_compare_by_the_calendar():
    month = Length(1, "month")
    assert Length(30, "day").fits(month) == "depends"
    assert Length(28, "day").fits(month) == "yes"
    assert Length(5, "business_day").fits(Length(1, "week")) == "yes"
    assert Length(5, "business_day").fits(Length(6, "day")) == "no"


def test_dates_and_relations():
    found = read_date("by 29 August 2025")
    assert found
    assert found[0].isoformat() == "2025-08-29"
    assert read_date("31 February 2025") is None
    assert read_relation("at least 30 days' notice") == "at_least_before"
    assert read_relation("on or before the Delivery Date") == "by"


def test_remedies_that_could_not_be_tied_are_shown_apart():
    graph = build_graph(adrift())
    answer = ask(graph, "What must Pike do about bees, and what happens if it fails?")
    assert [m.duty for m in answer.matches] == ["bees"]
    assert not answer.matches[0].consequences
    assert [m.duty for m in answer.check] == ["vines"]
    text = to_markdown(answer)
    head, tail = text.split("which could not be tied to one duty:")
    assert "vines" not in head
    assert "vines" in tail


def test_a_failure_of_the_other_party_is_not_shown():
    graph = build_graph(adrift())
    assert ask(graph, "What must Orla buy, and what happens if it doesn't?").check == ()
    assert ask(graph, "What must Pike keep?").check == ()  # consequences were not asked for


@pytest.mark.parametrize(
    "tail",
    ["and what follows if it does not", "and is there a penalty for failing",
     "and what is the consequence of missing it", "and what happens if that is not done"],
)  # fmt: skip
def test_the_second_half_of_a_question_adds_no_topic(services, tail):
    plain = read_question(services, "What must the Supplier do within 30 days?")
    query = read_question(services, f"What must the Supplier do within 30 days, {tail}?")
    assert query.consequences
    assert (query.topic, query.within, query.party) == (plain.topic, plain.within, plain.party)


def test_it_stands_for_what_the_duty_before_speaks_of():
    facts = contract(
        "Orla shall send a parcel. Pike shall return it by noon. Pike shall smile.",
        [
            duty("send", "Orla shall send a parcel", "Orla"),
            duty("return", "Pike shall return it by noon", "Pike"),
            duty("smile", "Pike shall smile", "Pike"),
        ],
    )
    answer = ask(build_graph(facts), "What must Pike do with a parcel?")
    assert [m.duty for m in answer.matches] == ["return"]


def test_another_partys_duty_is_no_answer_to_what_must_x_pay():
    facts = contract(
        "Orla shall pay the grant. Pike shall smile.",
        [
            duty("grant", "Orla shall pay the grant", "Orla"),
            duty("smile", "Pike shall smile", "Pike"),
        ],
    )
    assert not ask(build_graph(facts), "What must Pike pay towards the grant?")


def pair():
    """Return a contract where the two parties have duties that are easy to mix up."""
    text = [
        ("invoice", "Pike", "obligation", "Pike shall pay each invoice within 30 days", 30),
        ("rebate", "Orla", "obligation", "Orla shall pay Pike a rebate within 5 days", 5),
        ("stop", "Orla", "permission", "If Pike fails to pay an invoice, Orla may stop", None),
        ("insure", "Pike", "obligation", "Pike shall keep insurance", None),
        ("sub", "Orla", "prohibition", "Orla shall not subcontract within 20 days", 20),
        ("bill", "Orla", "permission", "Orla may send bills within 15 days", 15),
        ("late", "Orla", "obligation", "Orla shall sweep up after the Works Period", None),
    ]
    facts = contract(
        ". ".join(row[3] for row in text) + ". Works Period means within 9 days of today.",
        [
            duty(
                name, said, who, kind=kind,
                **({"timing": [f"within {days} days"]} if days else {}),
                **({"conditions": ["If Pike fails to pay an invoice"]} if name == "stop" else {}),
                **({"timing": ["after the Works Period"]} if name == "late" else {}),
            )
            for name, who, kind, said, days in text
        ],
    )  # fmt: skip
    limits = [(d, f"within {d} days") for *_, d in text if d] + [(9, "within 9 days of today")]
    use = facts.text.index("Works Period")
    start = facts.text.index("Works Period means")
    return build_graph(
        replace(
            facts,
            deadlines=tuple(
                Deadline(id=f"d{n}", start=at(facts.text, q)[0], end=at(facts.text, q)[1],
                         relation="within", value=n, unit="day")
                for n, q in limits
            ),
            terms=(
                Term(id="t", start=start, end=len(facts.text) - 1, term="Works Period",
                     uses=((use, use + 12),)),
            ),
        )
    )  # fmt: skip


def found(question, **rest):
    return {m.duty for m in ask(pair(), question, **rest).matches}


@pytest.mark.parametrize(
    ("question", "duties"),
    [
        ("What happens if Pike doesn't pay Orla?", {"invoice"}),
        ("What are Pike's obligations within 60 days?", {"invoice"}),
        ("What are the obligations of Orla within 60 days?", {"rebate"}),
        ("What must Orla not do within 60 days?", {"sub"}),
        ("What may Orla do within 60 days?", {"bill"}),
        ("What is Orla allowed to do within 60 days?", {"bill"}),
        ("What must Pike do in 1,000 days?", {"invoice"}),
        ("What must Pike do within one hundred and twenty days?", {"invoice"}),
        ("What must Orla do within the next month?", {"rebate"}),
    ],
)
def test_who_and_what_a_question_is_about(question, duties):
    assert found(question) == duties


def test_our_obligations_are_those_of_whoever_asks():
    assert found("What are our obligations within 60 days?", asked_by="p") == {"invoice"}
    assert found("What are our obligations within 60 days?") == {"invoice", "rebate"}


@pytest.mark.parametrize(
    "question", ["Must Orla have insurance?", "Can Pike subcontract?", "What must the sweeper pay?"]
)
def test_what_binds_somebody_else_is_no_answer(question):
    answer = ask(pair(), question)
    assert not answer
    assert "was not found for" in answer.reason or "the sweeper" in answer.reason


@pytest.mark.parametrize("tail", ["", " within 30 days"])
def test_what_a_party_is_owed_names_who_is_bound(tail):
    answer = ask(pair(), f"Does Pike get a rebate{tail}?")
    assert answer.query.party == "p"
    assert [m.duty for m in answer.matches] == ["rebate"]
    assert answer.matches[0].notes == ("This binds Orla Ltd, not Pike Ltd.",)


@pytest.mark.parametrize(
    "question",
    ["What must Pike do in no less than 30 days?", "What must Pike do within several days?"],
)
def test_a_time_limit_that_cannot_be_used_is_not_dropped(question):
    answer = ask(pair(), question)
    assert not answer
    assert "time limit" in answer.reason


def test_a_party_that_is_not_in_the_contract_is_an_error():
    with pytest.raises(ValueError, match="no party has the id"):
        find(pair(), Query(party="Orla"))
    with pytest.raises(ValueError, match="no party has the id"):
        ask(pair(), "What must we do?", asked_by="Orla")


def test_a_breach_of_a_clause_leads_to_that_clause():
    facts = contract(
        "1 Pike shall keep records. 2 If clause 1 is breached, Pike shall pay a fine. "
        "3 Pike shall repay the loan.",
        [
            duty("keep", "Pike shall keep records", "Pike"),
            duty("fine", "If clause 1 is breached, Pike shall pay a fine", "Pike",
                 conditions=["If clause 1 is breached"]),
            duty("loan", "Pike shall repay the loan", "Pike"),
        ],
        clauses=[("1", "1 Pike shall keep records."), ("2", "2 If clause 1 is breached"),
                 ("3", "3 Pike shall repay the loan.")],
        refs=[("clause 1", "c1")],
    )  # fmt: skip
    graph = build_graph(facts)
    for question in (
        "What happens if clause 1 is breached?",
        "What happens if Pike breaches clause 1?",
        "What is the penalty for breach of clause 1?",
    ):
        matches = ask(graph, question).matches
        assert [m.duty for m in matches] == ["keep"]
        assert [c.duty for c in matches[0].consequences] == ["fine"]
    assert [m.duty for m in ask(graph, "When must the loan be repaid?").matches] == ["loan"]


def test_the_word_the_is_not_a_party():
    text = "The Royal Bank plc shall lend. Jones Ltd shall repay the loan."
    graph = build_graph(
        Facts(
            doc="d",
            text=text,
            parties=(party(text, "b", "The Royal Bank plc"), party(text, "j", "Jones Ltd")),
            norms=(
                norm(text, "lend", "The Royal Bank plc shall lend", bearer="The Royal Bank plc"),
                norm(text, "repay", "Jones Ltd shall repay the loan", bearer="Jones Ltd"),
            ),
        )
    )
    answer = ask(graph, "What does the agreement say about how to repay the loan?")
    assert (answer.query.party, [m.duty for m in answer.matches]) == (None, ["repay"])
    assert ask(graph, "What must the Royal Bank do?").query.party == "b"


@pytest.mark.parametrize(
    ("amount", "late", "cost"),
    [
        ({"kind": "rate", "value": "1", "per": "day", "cap": "5000", "cap_unit": "currency"},
         100, 5000),
        ({"kind": "rate", "value": "1", "per": "day", "cap": "5000", "cap_unit": "currency"},
         2, 2000),
        ({"kind": "percent", "value": "1", "per": "day", "cap": "10", "cap_unit": "percent"},
         50, 10_000),
        ({"kind": "rate", "value": "1", "per": "day", "cap": "5"}, 100, None),
        ({"kind": "fixed", "value": "500", "per": "day"}, 3, None),
        ({"kind": "rate", "value": "500", "currency": "GBP"}, 5, None),
        ({"kind": "fixed", "value": "500", "currency": "GBP"}, 0, 0),
        ({"kind": "fixed", "value": "500", "currency": "GBP"}, 5, 500),
        ({"kind": "fixed", "value": "NaN", "currency": "GBP"}, 1, None),
        ({"kind": "fixed", "value": "Infinity", "per": "day", "currency": "GBP"}, 0, None),
    ],
)  # fmt: skip
def test_what_a_delay_costs(amount, late, cost):
    graph = ContractGraph({"d": "text"})
    graph.add_node(Node("a", "amount", "x", attrs=amount))
    assert cost_of_delay(graph, "a", late, Decimal(100_000)) == cost


def test_a_liability_cap_is_not_shown_as_no_liability(services):
    said = to_markdown(ask(services, "What is the most the Supplier can be made to pay?"))
    assert "has limited liability" in said
    assert "not bound" not in said


# -- not found is not the same as not there --------------------------------------


def lawn():
    """Return a contract with a remedy and a ban that were not extracted."""
    text = (
        "1 Pike shall mow the lawn. "
        "2 The Client Data and any Personal Data must never leave the shed. "
        "3 If the lawn is not mown, Orla is entitled to a refund of the price. "
        "4 Pike sings at noon each day."
    )
    clauses = [(t[0], t.rstrip(".") + ".") for t in text.split(". ")]
    return build_graph(
        contract(
            text,
            [
                duty("mow", "Pike shall mow the lawn", "Pike"),
                duty("sing", "Pike sings at noon each day", None),
            ],
            clauses=clauses,
        )
    )


def test_a_consequence_that_was_not_found_is_not_said_to_be_missing():
    answer = ask(lawn(), "What must Pike mow, and what happens if it does not?")
    (match,) = answer.matches
    assert not match.consequences
    assert match.look_at[0].clause == "3"
    said = to_markdown(answer)
    assert (
        "no consequence was confirmed for this duty. That does not mean there is none. Check:"
        in said
    )
    assert "entitled to a refund of the price" in said
    assert "stated" not in said


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("What refund does the price give?", "3"),
        ("What must Pike never do with the Client Data and Personal Data?", "2"),
        ("What must Halden Services do about the refund?", "3"),
    ],
)
def test_an_answer_that_was_not_found_comes_with_places_to_check(question, clause):
    answer = ask(lawn(), question)
    assert not answer
    assert "not found" in answer.reason or "No answer was found" in answer.reason
    assert answer.look_at[0].clause == clause
    assert answer.look_at[0].text in to_markdown(answer)


def test_names_joined_in_a_question_are_looked_up_one_by_one():
    answer = ask(lawn(), "What must Pike never do with the Client Data and Personal Data?")
    assert "Client Data" not in answer.reason
    owned = ask(lawn(), "What must Pike do about Orla's Client Data?")
    assert "Client Data" not in owned.reason
    assert (
        "Barn Data" in ask(lawn(), "What must Pike do with the Barn Data and Client Data?").reason
    )


def test_nobody_found_is_not_nobody_named():
    said = to_markdown(ask(lawn(), "What must Pike sing at noon?"))
    assert "It is not clear who must do these. Check the text:" in said
    assert "does not say" not in said


def test_a_missing_clause_was_only_not_found():
    assert find(lawn(), Query(clause="99")).reason == "Clause 99 was not found."


def test_a_long_passage_is_cut_only_in_what_people_read():
    long = "If the lawn is not mown, Orla is entitled to " + "a very " * 160 + "big refund"
    facts = contract(
        f"Pike shall mow the lawn. {long}.", [duty("mow", "Pike shall mow the lawn", "Pike")]
    )
    answer = find(build_graph(facts), Query(consequences=True))
    assert answer.matches[0].look_at[0].text == f"{long}."
    assert ' ..." (' in to_markdown(answer)


# -- asking in other words --------------------------------------------------------


def house():
    """Return a contract about a house, to ask about in words it does not use."""
    said = [
        ("sub", "Pike", "prohibition", "Pike shall not sublet the house"),
        ("pets", "Pike", "prohibition", "Pike shall not keep pets in the house"),
        ("leave", "Pike", "obligation", "Pike shall obtain consent before it paints the house"),
        ("cost", "Orla", "obligation", "Orla shall allocate the cost of the defense"),
        ("report", "Pike", "obligation",
         "Pike shall send a report at least 3 weeks before the fair"),
        ("publish", "Pike", "obligation", "Pike shall publish the report"),
        ("stop", "Orla", "right", "If Pike has not signed the copy, Orla may suspend funding"),
    ]  # fmt: skip
    facts = contract(
        ". ".join(row[3] for row in said) + ".",
        [
            duty(
                name, words, who, kind=kind,
                **({"conditions": ["If Pike has not signed the copy"]} if name == "stop" else {}),
                **({"timing": ["at least 3 weeks before the fair"]} if name == "report" else {}),
            )
            for name, who, kind, words in said
        ],
    )  # fmt: skip
    start, end = at(facts.text, "at least 3 weeks before the fair")
    limit = Deadline(id="d", start=start, end=end, relation="at_least_before", value=3, unit="week")
    return build_graph(replace(facts, deadlines=(limit,)))


@pytest.mark.parametrize(
    ("question", "duties"),
    [
        ("What must Pike not do with the house?", {"sub", "pets", "leave"}),
        ("Who must divide the cost of the defence?", {"cost"}),
        ("What must Pike do at least three weeks before the report?", {"report"}),
        ("What must Pike do at least two weeks before the report?", set()),
        ("What happens if Pike fails to sign the copy within 9 days?", {"stop"}),
    ],
)
def test_a_question_may_use_other_words_than_the_contract(question, duties):
    assert {m.duty for m in ask(house(), question).matches} == duties


def test_a_remedy_found_only_by_the_failure_it_describes_says_so():
    (match,) = ask(house(), "What happens if Pike fails to sign the copy?").matches
    assert match.who == ("Orla Ltd",)
    assert match.notes[0].startswith("Its own words describe the failure.")
    assert not ask(house(), "What happens if Orla fails to sign the bill?").matches


def test_a_consequence_comes_with_a_warning_to_read_it(services):
    warning = "Read each consequence in the text"
    question = "What must the Supplier do within 30 days, and what does it cost if they do not?"
    answer = ask(services, question, confirm=lambda _: True)
    assert any(match.consequences for match in answer.matches)
    assert warning in to_markdown(answer)
    assert warning not in to_markdown(ask(lawn(), "What must Pike mow, and what if not?"))
    assert warning not in to_markdown(ask(services, "What must the Supplier do within 30 days?"))


@pytest.mark.parametrize(
    ("then", "known"),
    [
        ("Failure to do so will result in the loss of the prize", True),
        ("If it does not, the prize is lost", True),
        ("In the event of such failure the prize is lost", True),
        ("Failing which the prize is lost", True),
        ("If Orla fails to pay the rent, the prize is lost", False),
        ("Failure to pay the rent will result in the loss of the prize", False),
        ("The prize is a cup", False),
    ],
)
def test_the_next_sentence_says_what_a_failure_leads_to(then, known):
    facts = contract(
        f"Pike shall mow the lawn by noon. {then}.",
        [duty("mow", "Pike shall mow the lawn by noon", "Pike")],
    )
    (match,) = find(build_graph(facts), Query(consequences=True)).matches
    assert [c.quote.text for c in match.consequences] == ([f"{then}."] if known else [])
    assert all(c.stated for c in match.consequences)


def test_a_sentence_between_a_duty_and_its_failure_breaks_the_link():
    facts = contract(
        "Pike shall mow. Orla shall feed the hens. Failure to do so will cost a pound.",
        [duty("mow", "Pike shall mow", "Pike")],
    )
    (match,) = find(build_graph(facts), Query(consequences=True)).matches
    assert not match.consequences


def test_a_long_passage_is_cut_around_the_failure():
    said = glimpse(
        "the garden and " * 60 + "if Pike fails to mow, Orla may leave " + "at once " * 90
    )
    assert said.startswith("... ")
    assert said.endswith(" ...")
    assert "if Pike fails to mow, Orla may leave" in said


def test_an_event_named_in_the_question_is_answered_by_what_it_triggers():
    said = "If a Red Notice is not complied with, Orla may stop work"
    facts = contract(
        f"Pike shall mow the lawn. {said}.",
        [
            duty("mow", "Pike shall mow the lawn", "Pike"),
            duty("stop", said, "Orla", kind="right",
                 conditions=["If a Red Notice is not complied with"]),
        ],
    )  # fmt: skip
    answer = ask(build_graph(facts), "What happens if a Red Notice is not complied with?")
    assert answer.matches[0].duty == "stop"
    assert "If not done" not in to_markdown(answer)


def test_who_acts_is_read_from_the_sentence_when_it_is_no_party():
    facts = contract(
        "The Hens Board must publish a list. The Lawn Report must be signed.",
        [
            duty("list", "The Hens Board must publish a list", None),
            duty("sign", "The Lawn Report must be signed", None),
        ],
    )
    said = to_markdown(find(build_graph(facts), Query()))
    assert "**The Hens Board (not one of the parties found)** must" in said
    assert '**Not clear who** must: "The Lawn Report' in said


@pytest.mark.parametrize("mark", ["'", "\u2019"])
def test_an_apostrophe_does_not_make_a_name_unknown(mark):
    facts = contract(
        "Pike shall not poach Acme Tools\u2019 customers. The Tenant leaves on the Exit Date.",
        [
            duty(
                "ban", "Pike shall not poach Acme Tools\u2019 customers", "Pike", kind="prohibition"
            )
        ],
    )
    graph = build_graph(facts)
    for name in (f"Acme Tools{mark} customers", f"Acme Tools{mark} staff and customers"):
        assert (
            "was not found in this contract"
            not in ask(graph, f"What must Pike not do with {name}?").reason
        )
    asked = ask(graph, f"What must Pike do before the Tenant{mark}s Exit Date?")
    assert "Exit Date" not in asked.reason


def test_a_duty_in_a_passage_to_check_is_shown_with_who_and_when():
    text = "Pike shall send the yearly garden report to the council of Rowe by noon"
    facts = contract(
        f"{text}.", [duty("send", text, "Pike", timing=["by noon"])],
    )  # fmt: skip
    answer = ask(build_graph(facts), "Who hands the big blue secret garden folder over?")
    assert not answer
    assert [m.duty for m in answer.closest] == ["send"]
    assert "Check whether they answer the question" in to_markdown(answer)


def test_all_bans_of_one_list_are_given():
    items = ["(a) sell the barn", "(b) burn hay", "(c) keep bees"]
    text = "2 Pike shall not " + ", ".join(items) + "."
    facts = contract(
        text,
        [duty(i[1], i[4:], None, kind="prohibition") for i in items],
        clauses=[("2", text), *((f"2{i[:3]}", i, "c2") for i in items)],
    )
    who = at(facts.text, "Pike shall")[0]
    facts = replace(facts, norms=tuple(replace(n, bearer=(who, who + 4)) for n in facts.norms))
    answer = ask(build_graph(facts), "What must Pike not do with the barn?")
    assert {m.duty for m in answer.matches} == {"a", "b", "c"}


def test_remedies_can_accompany_an_ordinary_search_without_changing_it(services):
    question = "What must the Supplier do within 30 days?"
    plain = ask(services, question)
    answer = ask(services, question, show_remedies=True)
    assert answer.query.show_remedies
    assert not answer.query.consequences
    assert answer.query == read_question(services, question, show_remedies=True)
    assert find(services, answer.query) == answer
    stripped = tuple(replace(m, consequences=()) for m in answer.matches)
    assert replace(answer, matches=stripped, query=plain.query) == plain
    assert not any(m.consequences for m in plain.matches)
    by_id = {m.duty: m for m in answer.matches}
    callout = by_id["n-5.1(a)-1"].consequences[0]
    assert callout.stated
    assert callout.quote.clause == "5.2"
    assert [q.text for q in callout.amounts] == ["£400"]
    assert [q.text for q in callout.limits] == ["£750,000"]
    possible = by_id["n-3.3-1"].consequences[0]
    assert possible.scope == "duty"
    assert not possible.stated
    assert any(c.scope == "agreement" for m in answer.matches for c in m.consequences)
    assert "Read each consequence" in to_markdown(answer)


def test_explicit_breach_question_is_not_read_or_confirmed_twice(services):
    text = "What must the Supplier do within 30 days, and what does it cost if they don't?"
    once, twice = [], []
    plain = ask(services, text, confirm=once.append)
    answer = ask(services, text, show_remedies=True, confirm=twice.append)
    assert once
    assert once == twice
    assert replace(answer, query=plain.query) == plain
    assert to_markdown(plain) == to_markdown(answer)


def test_adding_remedies_preserves_refusals_and_does_not_pick_unrelated_passages():
    graph = build_graph(adrift())
    for question in ("What must I do?", "What must Orla file?", "What must Pike keep?"):
        plain = ask(graph, question)
        result = ask(graph, question, show_remedies=True)
        assert replace(result, query=plain.query) == plain
        assert not result.check
    assert result.matches[0].duty == "bees"
    assert "no consequence was confirmed" in to_markdown(result)
    assert "vines" not in to_markdown(result)


def test_showing_remedies_does_not_treat_a_right_or_a_cap_as_a_duty(services):
    calls = []
    for query in (Query(kinds=frozenset({"permission", "right"})), Query(caps=True)):
        plain = find(services, query)
        assert plain.matches or plain.unnamed
        answer = find(services, replace(query, show_remedies=True), confirm=calls.append)
        assert replace(answer, query=query) == plain
        assert to_markdown(answer) == to_markdown(plain)
    assert not calls


def test_an_unnamed_ban_is_breached_by_doing_the_act():
    graph = build_graph(
        contract(
            "Parking is prohibited.",
            [duty("ban", "Parking is prohibited", None, kind="prohibition")],
        )
    )
    answer = ask(graph, "What is prohibited for Pike?", show_remedies=True)
    assert [m.duty for m in answer.unnamed] == ["ban"]
    assert "If breached" in to_markdown(answer)
    assert "If not done" not in to_markdown(answer)
    assert find(graph, Query(party="p", show_remedies=True)).unnamed == answer.unnamed
