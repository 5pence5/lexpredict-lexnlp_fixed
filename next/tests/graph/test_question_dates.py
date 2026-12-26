# SPDX-License-Identifier: MIT
"""Calendar cutoffs in both exact and plain questions."""

from dataclasses import asdict
from datetime import date, datetime

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Deadline,
    Facts,
    Query,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import at, norm, party
from .test_read_result import only

JUNE = date(2027, 6, 30)


@pytest.fixture(scope="module")
def graph():
    terms = {
        "fee": ("pay Pike the fee", "by 1 May 2027", "by", "2027-05-01"),
        "rent": ("pay Pike the rent", "on 30 June 2027", "on", "2027-06-30"),
        "report": ("file a report", "before 1 July 2027", "before", "2027-07-01"),
        "balance": ("pay Pike the balance", "by 1 July 2027", "by", "2027-07-01"),
        "start": ("start work", "after 1 June 2027", "after", "2027-06-01"),
    }
    text = " ".join(f"Orla shall {act} {limit}." for act, limit, _, _ in terms.values())
    duties, dates = [], []
    for key, (act, limit, relation, day) in terms.items():
        duties.append(
            norm(
                text,
                key,
                f"Orla shall {act} {limit}.",
                bearer="Orla",
                action=act,
                timing=[limit],
                counterparties=["Pike"] if act.startswith("pay") else [],
            )
        )
        a, b = at(text, limit)
        dates.append(Deadline(id=f"d-{key}", start=a, end=b, relation=relation, date=day))
    return build_graph(
        Facts(
            doc="lease",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=tuple(duties),
            deadlines=tuple(dates),
        )
    )


@pytest.mark.parametrize(
    "wording",
    [
        "by 30 June 2027",
        "no later than June 30, 2027",
        "on or before 2027-06-30",
        "not later than 30/06/2027",
        "before July 1, 2027",
        "prior to 1st July 2027",
    ],
)
def test_only_the_duty_deadline_counts_toward_the_cutoff(graph, wording):
    question = f"What must Orla do {wording}?"
    query = read_question(graph, question)
    assert query == Query("o", frozenset({"obligation"}), due_by=JUNE)
    assert Query(**asdict(query)) == query
    answer = ask(graph, question)
    assert answer == find(graph, query) == find(ContractGraph.from_json(graph.to_json()), query)
    assert [m.duty for m in answer.matches] == ["fee", "rent", "report"]


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What is due by 2027-06-30?", ["fee", "rent", "report"]),
        ("By June 30, 2027, what must Orla do?", ["fee", "rent", "report"]),
        ("Which payments fall due by June 30, 2027?", ["fee", "rent"]),
        ("What does Orla owe Pike before 1 July 2027?", ["fee", "rent"]),
        ("What must I do by June 29, 2027?", ["fee"]),
        ("What is due by 2027-07-01?", ["fee", "rent", "report", "balance"]),
        ("What is due by 2027-04-30?", []),
    ],
)
def test_calendar_questions_keep_the_topic_party_and_recipient(graph, question, wanted):
    answer = ask(graph, question, asked_by="o")
    assert [m.duty for m in answer.matches] == wanted
    if "owe" in question:
        assert (answer.query.party, answer.query.payee) == ("o", "p")


def test_a_month_in_a_cutoff_does_not_have_to_appear_in_the_contract(graph):
    answer = ask(graph, "What must Orla do by August 31, 2027?")
    assert [m.duty for m in answer.matches] == ["fee", "rent", "report", "balance"]
    stranger = ask(graph, "What must Cedric do by August 31, 2027?")
    assert not stranger.matches
    assert "Cedric" in stranger.reason


@pytest.mark.parametrize("cutoff", ["2027-06-30", datetime(2027, 6, 30, 10), 20270630])
def test_an_exact_calendar_query_requires_a_plain_date(graph, cutoff):
    with pytest.raises(TypeError, match="due_by"):
        find(graph, Query(due_by=cutoff))


@pytest.mark.parametrize(
    "words",
    [
        "by 04/07/2027",
        "by 1/2/27",
        "by 31 June 2027",
        "by May 1",
        "by June 2027",
        "by 2027",
        "by the end of 2027",
        "before 0001-01-01",
        "by May 1, 2027 or 1 June 2027",
        "between 1 May 2027 and 1 July 2027",
        "on or after May 1, 2027",
        "not prior to 2027-04-01",
        "within five days before 2027-06-30",
        "by 2027-06-30 at noon",
        "if Pike has paid by 2027-06-30",
    ],
)
def test_an_unclear_or_unsupported_date_never_returns_an_unfiltered_list(graph, words):
    question = f"What must Orla do {words}?"
    answer = ask(graph, question)
    assert not answer.matches
    assert answer.reason
    query = read_question(graph, question)
    assert query.due_by is None
    assert query.kinds == {"obligation"}
    assert query.party == "o"
    assert query.calendar_problem == answer.reason
    assert find(graph, query) == answer


@pytest.mark.parametrize(
    "when",
    [
        "on or after 1 May 2027",
        "not before May 1, 2027",
        "as of 1 May 2027",
        "within 30 days of 1 May 2027",
        "on the last day of the period beginning May 1, 2027",
        "on June 15, 2027 or within 30 days after notice",
        "by June 15, 2027 or July 15, 2027",
        "by 04/05/2027",
    ],
)
def test_a_calendar_reference_does_not_always_set_a_due_date(when):
    text = f"The Buyer shall pay the fee {when}."
    facts = facts_from_result(extract(text, locale="en"))
    assert facts.norms
    assert facts.deadlines
    assert not find(build_graph(facts), Query(due_by=JUNE)).matches


@pytest.mark.parametrize(
    ("when", "matches"),
    [
        ("by the Closing Date", True),
        ("before the Closing Date", True),
        ("after the Closing Date", False),
        ("not before the Closing Date", False),
        ("within 15 days after the Closing Date", False),
        ("30 days before the Closing Date", False),
    ],
)
def test_the_use_of_a_defined_day_supplies_the_direction(when, matches):
    text = f'"Closing Date" means June 30, 2027. The Buyer shall pay {when}.'
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    assert bool(find(graph, Query(due_by=JUNE)).matches) is matches


def test_the_clock_can_allow_performance_on_the_named_day():
    text = "The Buyer shall pay before 17:00 on July 1, 2027."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    assert not find(graph, Query(due_by=JUNE)).matches
    assert find(graph, Query(due_by=date(2027, 7, 1))).matches


def test_a_schedule_preserves_the_other_due_dates_and_identifies_the_match():
    text = "The Buyer shall pay on June 15 and July 15, 2027."
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    payment = only(ask(graph, "Which payments are due by June 30, 2027?").matches)
    assert [q.text for q in payment.deadlines] == ["on June 15", "July 15, 2027"]
    assert "2027-06-15" in " ".join(payment.notes)
    assert "2027-07-15" not in " ".join(payment.notes)


@pytest.mark.parametrize("day", ["0001-01-01", "2027-02-29", "2027", "20270601"])
def test_malformed_or_underflowing_graph_deadlines_do_not_match(day):
    text = f"Orla must file before {day}."
    start, end = at(text, f"before {day}")
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            norms=(norm(text, "file", text, timing=[f"before {day}"]),),
            deadlines=(Deadline(id="d", start=start, end=end, relation="before", date=day),),
        )
    )
    assert not find(graph, Query(due_by=date.max)).matches
