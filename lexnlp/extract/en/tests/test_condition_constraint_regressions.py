"""Conditions, constraints and definitions which used to be reversed, incomplete or missed."""

import pytest

from lexnlp.extract.en.conditions import get_condition_annotation_list, get_condition_list
from lexnlp.extract.en.constraints import get_constraint_annotation_list
from lexnlp.extract.en.definitions import get_definitions
from lexnlp.nlp.en.segments.sentences import get_sentence_list


def test_condition_at_the_start_of_a_sentence():
    text = "Rent is due. If the Tenant fails to pay, the Lease ends."
    ant = get_condition_annotation_list(text)[0]
    assert (ant.condition, ant.pre, ant.post) == ("if", "", "the Tenant fails to pay, the Lease ends.")
    assert text[slice(*ant.coords)] == "If"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Closing is conditioned upon approval", ["conditioned upon"]),
        ("In the  event\nthat it rains, no rent is due.", ["in the event that"]),
        ("Rent is due, provided, however, that it may be reduced.", ["provided, however, that"]),
        ("Notwithstanding Section 2, so long as A pays, B stays.", ["notwithstanding", "so long as"]),
        ("Liable to the extent permitted by law, except as stated here.", ["to the extent", "except as"]),
        ("The what-if analysis is attached.", []),
    ],
)
def test_condition_phrases(text, expected):
    assert [c for c, _, _ in get_condition_list(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("with not less than 30 days notice", "not less than"),
        ("the rent shall not be more than $5", "not more than"),
        ("the fee shall not exceed $5", "not exceed"),
        ("in no event later than June", "in no event later than"),
        ("with less than 30 days notice", "less than"),
        ("no fewer than 30 people", "no fewer than"),
    ],
)
def test_negated_constraints_are_not_reversed(text, expected):
    assert [a.constraint for a in get_constraint_annotation_list(text)] == [expected]


def test_constraint_coords_are_relative_to_the_document():
    text = "This is a sentence. The fee is at least five dollars."
    ant = get_constraint_annotation_list(text)[0]
    assert text[slice(*ant.coords)] == "The fee is at least"
    assert ant.post == "five dollars."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("“Losses” has the meaning set forth in Section 8.2.", {"Losses"}),
        ("“Losses” and “Claims” have the respective meanings given in Section 2.", {"Losses", "Claims"}),
    ],
)
def test_definitions_by_reference(text, expected):
    assert set(get_definitions(text)) == expected


def test_sentences_are_not_split_at_capitalized_abbreviations():
    text = "This is dated Jan. 5, 2010 by Prof. Smith. See Sec. 5 of the Act. The Company agrees."
    assert get_sentence_list(text) == [
        "This is dated Jan. 5, 2010 by Prof. Smith.",
        "See Sec. 5 of the Act.",
        "The Company agrees.",
    ]
