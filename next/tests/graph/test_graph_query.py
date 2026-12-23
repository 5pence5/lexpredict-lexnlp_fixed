# SPDX-License-Identifier: MIT
from decimal import Decimal

import pytest

from lexnext.graph import (
    Length,
    Query,
    ask,
    build_graph,
    cost_of_delay,
    find,
    read_question,
    to_markdown,
    to_mermaid,
)
from lexnext.graph.timing import read_date, read_length, read_relation

from .helpers import load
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
