# SPDX-License-Identifier: MIT
"""Duties that repeat, that have only a manner of speed, or that point at a list of days."""

import pytest

import lexnext
from lexnext.graph import build_graph, facts_from_result
from lexnext.graph.regular import regular_times


def times(sentence):
    return [sentence[a:b] for a, b in regular_times(sentence, [(0, len(sentence))])]


@pytest.mark.parametrize(
    ("sentence", "found"),
    [
        ("The Keeper shall report monthly.", ["monthly"]),
        ("The Keeper shall report on a quarterly basis to the Owner.", ["on a quarterly basis"]),
        ("The Keeper shall count the boats each year.", ["each year"]),
        ("The Keeper shall reply in a timely manner.", ["in a timely manner"]),
        ("The Keeper shall reply as soon as possible.", ["as soon as possible"]),
        ("The Keeper shall pay the monthly fee.", []),
        ("The Keeper shall pay interest compounded monthly.", []),
        ("The Keeper shall give help seven days each week.", []),
        ("The Keeper shall pay on the 5th day of each month.", []),
    ],
)
def test_words_that_say_when_without_a_date(sentence, found):
    assert times(sentence) == found


def due(text):
    facts = facts_from_result(lexnext.extract(text, locale="en-GB"))
    graph = build_graph(facts)
    limits = {d.id: text[d.start : d.end] for d in facts.deadlines}
    return [[limits[e.target] for e in graph.out(n.id, "due")] for n in facts.norms]


PARTIES = (
    'This Agreement is made on 1 January 2031 between Elm Ltd ("Keeper") and Oak plc ("Owner").\n\n'
)


def test_a_regular_duty_has_a_time():
    assert due(PARTIES + "The Keeper shall inspect the boats monthly.") == [["monthly"]]


LIST = "1 March 2031\n1 June 2031\n1 September 2031\n"


def test_each_day_of_a_list_belongs_to_the_duty_that_announces_it():
    text = f"{PARTIES}The Owner shall pay the Keeper £500 on the following dates:\n{LIST}"
    assert due(text) == [["1 March 2031", "1 June 2031", "1 September 2031"]]


def test_a_list_that_nobody_announces_belongs_to_nobody():
    text = f"{PARTIES}The Owner shall pay the Keeper £500.\n{LIST}"
    assert due(text) == [[]]
