# SPDX-License-Identifier: MIT
"""Purposes, conditions and reports that sound like rules, and relief that sounds like a ban."""

import pytest

from lexnext.extractors.obligations import extract


def rules(text):
    return [(n.kind, n.bearer and n.bearer.text, n.verb.text) for n in extract(text).norms]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "In order that members can attend, meetings shall be held in the evening.",
            [("obligation", None, "held")],
        ),
        ("This is to confirm that the goods were sent.", []),
        (
            "If the State grants to any person the right to explore, the Holder shall be told.",
            [("obligation", None, "told")],
        ),
        (
            "The State grants the Holder the right to explore the area.",
            [("right", "the Holder", "explore")],
        ),
    ],
)
def test_words_that_lay_down_no_rule(text, expected):
    assert rules(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The Bank shall bear no responsibility for late transfers.",
        "The Bank shall not assume any responsibility for damage.",
        "The Bank shall be exempt in the Host Country from customs duties.",
        "The Bank shall enjoy immunity from arrest.",
    ],
)
def test_relief_is_an_exemption(text):
    [(kind, bearer, _)] = rules(text)
    assert (kind, bearer) == ("exemption", "The Bank")


def test_a_ban_that_mentions_responsibility_later_stays_a_ban():
    text = "The Bank shall not assume the lease without responsibility for repairs."
    assert rules(text) == [("prohibition", "The Bank", "assume")]


def test_the_verb_before_a_list_is_the_verb():
    text = (
        "The Borrower may at any time request:\n(a) a change of the loan currency; or\n"
        "(b) a new interest basis."
    )
    assert rules(text) == [("right", "The Borrower", "request")]


def test_they_are_the_person_in_the_condition():
    text = "The Importer shall keep records. If a member is ill, they may send a deputy."
    [_, norm] = extract(text).norms
    assert norm.bearer.text == "they"
    assert norm.bearer_resolved.text == "a member"
