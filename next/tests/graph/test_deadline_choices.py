# SPDX-License-Identifier: MIT
"""An alternative deadline can fall outside a reader's evidence for one branch."""

from datetime import date

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Length, Query, build_graph, facts_from_result, find

from .test_read_result import only


def _payment(when):
    name = '"Closing Date" means June 15, 2027. ' if "Closing Date" in when else ""
    text = f"{name}The Buyer shall pay {when}."
    return build_graph(facts_from_result(extract(text, locale="en")))


@pytest.mark.parametrize(
    "when",
    [
        "by June 1, 2027 or within 30 days after delivery",
        "within 30 days after delivery or on or before June 1, 2027",
        "by the earlier of May 1, 2027 and 10 days after delivery",
        "by the later of 10 days after delivery and June 1, 2027",
        "within 10 days after delivery or 30 days after approval",
        "within 10 days after delivery or within 30 days after approval",
        "within 10 days after delivery or, if delayed, within 30 days after delivery",
        "either (a) within 10 days of delivery or (b) within 30 days of approval",
        "either (i) within 10 days of delivery; or (ii) if delayed, by June 15, 2027",
        "either (a) by June 1, 2027; or (b) within 30 days of approval",
        "either (1) by June 1, 2027; or (2) within 30 days of approval",
        "either (1) within 10 days of demand; or (2) if delayed, within 30 days of approval",
        "either (a) within 10 days of receipt or (b) within the period set by the Buyer",
        "within 10 days of receipt or, if earlier, the date when the goods arrive",
        "within 30 days (or 60 days if extended) of delivery",
        "within 10 days or such longer period as the Seller may direct",
        "within 10 days after delivery or before the Closing Date",
        "by the Closing Date or within 10 days after delivery",
        "at least 10 days before delivery or at least 30 days before approval",
        "upon 10 days\u2019 notice or upon 30 days\u2019 notice",
        "within 30 days after delivery or upon at least 10 days\u2019 notice",
    ],
)
def test_a_question_cannot_choose_between_competing_limits(when):
    graph = ContractGraph.from_json(_payment(when).to_json())
    match = only(find(graph, Query()).matches)
    assert when in match.quote.text
    assert match.deadlines
    assert all(q.text == graph.quote(q.span) for q in match.deadlines)
    assert any("competing limits" in note for note in match.notes)
    assert not find(graph, Query(due_by=date.max)).matches
    assert not find(graph, Query(within=Length(365, "day"))).matches
    for n in (10, 30):
        assert not find(graph, Query(ahead=Length(n, "day"))).matches


@pytest.mark.parametrize(
    "event",
    [
        "delivery or acceptance",
        "delivery or the Seller's approval",
        "the earlier of delivery or cancellation",
        "the later of June 1, 2027 or July 1, 2027",
        "receipt of an invoice dated June 1, 2027 or July 1, 2027",
        "either (a) delivery or (b) acceptance",
        "payment in cash or by bank transfer",
        "delivery or receipt of an invoice, whichever occurs first",
    ],
)
def test_one_offset_can_apply_to_either_trigger(event):
    graph = _payment(f"within 30 days after {event}")
    match = only(find(graph, Query(within=Length(30, "day"))).matches)
    assert not match.notes
    assert not find(graph, Query(within=Length(29, "day"))).matches
    assert not find(graph, Query(due_by=date.max)).matches


def test_the_notice_length_applies_to_both_events():
    graph = _payment("at least 30 days before delivery or cancellation")
    assert find(graph, Query(ahead=Length(30, "day"))).matches


def test_a_fallback_duration_is_not_an_unconditional_time_limit():
    graph = _payment(
        "when requested either (a) within any time limit specified in the request; "
        "or (b) if no time is specified, within four weeks of the request"
    )
    match = only(find(graph, Query()).matches)
    assert [quote.text for quote in match.deadlines] == [
        "within any time limit specified in the request",
        "four weeks of the request",
    ]
    assert "competing limits" in only(match.notes)
    assert not find(graph, Query(within=Length(30, "day"))).matches


def test_numbered_instalments_can_both_be_due():
    graph = _payment("(a) $10 within 10 days; and (b) $12 within 15 days")
    match = only(find(graph, Query(within=Length(10, "day"))).matches)
    assert [q.text for q in match.deadlines] == ["10 days", "15 days"]
    assert not any("competing limits" in note for note in match.notes)


@pytest.mark.parametrize(
    ("first", "query"),
    [
        ("on or before June 1, 2027", Query(due_by=date(2027, 6, 1))),
        ("within 30 days after delivery", Query(within=Length(30, "day"))),
    ],
)
def test_a_separate_limit_still_matches_beside_an_unresolved_choice(first, query):
    graph = _payment(f"{first} and within 5 days of payment or by the Closing Date")
    match = only(find(graph, query).matches)
    assert any("competing limits" in note for note in match.notes)
    assert not find(graph, Query(within=Length(5, "day"))).matches


@pytest.mark.parametrize(
    "when",
    [
        "by 1 June 2027, 1 July 2027 or 1 August 2027",
        "by 1 June 2027, by 1 July 2027, or by 1 August 2027",
        "on June 1, 2027, July 1, 2027, August 1, 2027 or September 1, 2027",
        "by 1 June 2027 or, if delayed, by 1 July 2027",
        "either (i) by 1 June 2027; or (ii) if delayed, by 1 July 2027",
        "by 1 June 2027 or on or before 1 July 2027",
        "by 1 June 2027 or by noon on 1 July 2027",
        "by 1 June 2027 or such later date as 1 July 2027",
    ],
)
def test_every_date_in_a_choice_needs_review_including_the_first(when):
    graph = _payment(when)
    match = only(find(graph, Query()).matches)
    assert match.deadlines
    assert all(n.attrs.get("date") is None for n in graph.targets(match.duty, "due"))
    assert "which date" in only(match.notes)
    assert not find(graph, Query(due_by=date.max)).matches


@pytest.mark.parametrize(
    ("first", "second", "relation"),
    [
        ("by June 1, 2027", "by July 1, 2027", "by"),
        ("on or before June 1, 2027", "on July 1, 2027", "on"),
        ("no later than June 1, 2027", "before July 1, 2027", "before"),
        ("by June 1, 2027", "at noon on July 1, 2027", "on"),
        ("by 15:00 on June 1, 2027", "by 15:00 on July 1, 2027", "by"),
    ],
)
def test_separate_instalments_keep_their_own_date_and_direction(first, second, relation):
    graph = _payment(f"{first} and again {second}")
    assert not find(graph, Query(due_by=date(2027, 5, 31))).matches
    match = only(find(graph, Query(due_by=date(2027, 6, 1))).matches)
    assert [q.text for q in match.deadlines] == [first, second]
    a, b = graph.targets(match.duty, "due")
    assert (a.attrs["date"], a.attrs["relation"]) == ("2027-06-01", "by")
    assert (b.attrs["date"], b.attrs["relation"]) == ("2027-07-01", relation)
    assert "2027-06-01" in match.notes[0]
    assert "2027-07-01" not in match.notes[0]
    assert not any("which date" in note for note in match.notes)


def test_a_repeated_cue_can_end_a_comma_list_of_instalments():
    graph = _payment("by 1 June 2027, 1 July 2027 and again by 1 August 2027")
    match = only(find(graph, Query(due_by=date(2027, 7, 1))).matches)
    assert [q.text for q in match.deadlines] == [
        "by 1 June 2027",
        "1 July 2027",
        "by 1 August 2027",
    ]
    assert "2027-06-01 and 2027-07-01" in only(match.notes)


def test_a_date_needing_review_never_quotes_the_next_instalment_as_its_trigger():
    text = "The Buyer shall pay by 01/06/2027 and again by 15/07/2027."
    limits = facts_from_result(extract(text, locale="en")).deadlines
    first, second = sorted(limits, key=lambda d: d.start)
    assert text[slice(*first.trigger)] == "01/06/2027"
    assert first.date is None
    assert first.end <= second.start
    assert second.date == "2027-07-15"


def test_the_choice_belongs_to_the_second_instalment():
    graph = _payment("by 1 June 2027 and again by 1 July 2027 or by 1 August 2027")
    match = only(find(graph, Query(due_by=date.max)).matches)
    # A deadline reader can quote the alternatives together or one at a time.
    # Both dates must be visible for review and neither may meet the cutoff.
    first, *alternatives = graph.targets(match.duty, "due")
    assert first.attrs["date"] == "2027-06-01"
    assert len(alternatives) == len(match.deadlines) - 1
    assert all(n.attrs.get("date") is None and n.attrs.get("caution") for n in alternatives)
    assert [q.text for q in match.deadlines] in (
        ["by 1 June 2027", "by 1 July 2027", "by 1 August 2027"],
        ["by 1 June 2027", "by 1 July 2027 or by 1 August 2027"],
    )
    assert "2027-06-01" in match.notes[0]
    assert "2027-07-01" not in match.notes[0]
    assert "2027-08-01" not in match.notes[0]
    assert any("which date" in note for note in match.notes)
