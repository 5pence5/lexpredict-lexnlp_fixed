"""Tests for the finder of people. All people are invented."""

import time

import pytest

from lexnlp.extract.en.entities.nltk_maxent import get_person_annotations, get_persons
from lexnlp.extract.en.entities.person_names import find_person_names


def names(text: str) -> list[str]:
    return [person.text for person in find_person_names(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('and Orla B. Quimbleton (the "Executive") agree', ["Orla B. Quimbleton"]),
        ("By: /s/ Zebulon Ftarri______\nName: Zebulon Ftarri\nTitle: President", ["Zebulon Ftarri"] * 2),
        ("Attention: Maria van der Voorbeeld, General Counsel", ["Maria van der Voorbeeld"]),
        ("signed by JOHN Q. SAMPLETON, JR. as Trustee", ["JOHN Q. SAMPLETON, JR."]),
        ("Copies go to Peter Samplewood and Vica Hartmann.", ["Peter Samplewood", "Vica Hartmann"]),
        ("Dear Orla:", ["Orla"]),
        ("Orla resigned in May.", ["Orla"]),
        ("signed by J. Hartmann in May", ["J. Hartmann"]),
        ("/s/ Orla Martin Orla Martin", ["Orla Martin", "Orla Martin"]),
        ("/s/ S. E. Hayden S. R. Curtis", ["S. E. Hayden", "S. R. Curtis"]),
        (
            "By: /s/ Orla Hartmann\n\nGeorge F. Hayden Orla Hartmann",
            ["Orla Hartmann", "George F. Hayden", "Orla Hartmann"],
        ),
        ("signed by ORLA HARTMANN", ["ORLA HARTMANN"]),
        ('Quibb Hartmann (the "Executive")', ["Quibb Hartmann"]),
        ("signed for Michael Lee, who agrees", ["Michael Lee"]),
        ("to Don E. Marsh in May", ["Don E. Marsh"]),
        ('Orla Hartmann ("Orla") agrees', ["Orla Hartmann"]),
        ("William “Bill” Hartmann", ["William “Bill” Hartmann"]),
        ("D. Craig Example, an individual", ["D. Craig Example"]),
    ],
)
def test_names(text, expected):
    assert names(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The Purchase Agreement and the Credit Agreement are Loan Documents.",
        "Morgan Stanley and Goldman Sachs act as underwriters.",
        "governed by the laws of the State of North Carolina",
        "Morgan Samplewood Holdings LLC, a Delaware limited liability company",
        "at 12 Martin Luther Example Drive, Springfield, IL 62701",
        "By: /s/ Orla Peter George Martin James Robert Mary",
        "ORLA MARKET PRICE",
        "in San Jose and in Santa Ana",
        "“Anti-Corruption Laws” means any law or regulation",
    ],
)
def test_text_without_a_person(text):
    assert names(text) == []


def test_a_person_named_in_full_is_found_again_by_surname():
    text = "Orla Quimbleton is the Executive. The Company pays Quimbleton monthly."
    assert names(text) == ["Orla Quimbleton", "Quimbleton"]


def test_a_title_is_kept_apart_and_joined_to_a_lone_surname():
    text = "The Company pays Mr. Quimbleton. Dr. Orla Sampleton agrees."
    assert [(person.title, person.text) for person in find_person_names(text)] == [
        ("Mr.", "Quimbleton"),
        ("Dr.", "Orla Sampleton"),
    ]
    assert list(get_persons(text)) == ["Mr. Quimbleton", "Orla Sampleton"]


def test_annotations_give_positions():
    text = "It is agreed that the Company named above pays Mr. Peter\nSamplewood monthly."
    (person,) = get_person_annotations(text)
    assert text[slice(*person.coords)] == person.text == "Peter\nSamplewood"
    assert (person.name, person.title) == ("Peter Samplewood", "Mr.")
    assert person.to_dictionary()["tags"]["Extracted Entity Name"] == "Peter Samplewood"
    assert person.get_cite_value_parts() == ["Peter Samplewood"]


def test_return_source_gives_the_sentence_of_each_person():
    text = "Orla Quimbleton resigned. Peter Samplewood joined."
    assert list(get_persons(text, return_source=True)) == [
        ("Orla Quimbleton", "Orla Quimbleton resigned."),
        ("Peter Samplewood", "Peter Samplewood joined."),
    ]
    assert list(get_persons("", return_source=True)) == []


@pytest.mark.parametrize(
    "piece", ["Aa ", "A ", "ACME CORP ", "John Smith ", "Aa-", "Aa'", "Aa, ", "Aa\n", "1 Aa Street "]
)
def test_repeated_capitals_do_not_hang(piece):
    """Such text, as in tables, once took seconds for 2,000 characters; 8,000 now take a fraction of one."""
    text = (piece * 8000)[:8000]
    started = time.perf_counter()
    list(find_person_names(text))
    assert time.perf_counter() - started < 5
