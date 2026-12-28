# SPDX-License-Identifier: MIT
"""An explicit statement about the speakers can identify a partnership's own commitments."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import Facts, Query, Term, build_graph, facts_from_result, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party

INTRO = "This partnership agreement is between Amber Office, Blue Harbour and Green Fields."
VOICE = "We are made up of three organisations."
ROSTER = (
    "- Green Fields (GF): maintain the gardens.\n\n"
    "- Amber Office (AO): coordinate requests.\n\n"
    "- Blue Harbour (BH): support the programme."
)


def _contract(intro=INTRO, voice=VOICE, roster=ROSTER, subject="We"):
    early = "We must inspect the books."
    late = f"{subject} must deliver the report."
    text = f"{intro}\n\n{early}\n\n{voice}\n\n{roster}\n\nViolet Trust monitors the work. {late}"
    return Facts(
        text=text,
        doc="partnership",
        parties=(
            party(text, "v", "Violet Trust"),
            party(text, "g", "Green Fields", "GF"),
            party(text, "b", "Blue Harbour", "BH"),
            party(text, "a", "Amber Office", "AO"),
        ),
        norms=(
            norm(text, "books", early, bearer="We"),
            norm(text, "report", late, bearer=subject),
        ),
    )


@pytest.mark.parametrize(
    ("voice", "subject"),
    [
        (VOICE, "We"),
        (VOICE, "The three organisations"),
        ("We consist of three companies:", "The three companies"),
        ("We are composed of three partners:", "We"),
        ("Though we are a group of three organizations, we have different roles.", "We"),
    ],
)
def test_two_complete_lists_must_name_the_same_partners(voice, subject):
    facts = _contract(voice=voice, subject=subject)
    graph = build_graph(facts)
    assert [e.target for e in graph.out("report", "bound")] == ["a", "b", "g"]
    assert not graph.out("books", "bound")
    assert not find(graph, Query(party="v")).matches
    assert [m.duty for m in find(graph, Query(party="a")).matches] == ["report"]


@pytest.mark.parametrize(
    "change",
    [
        {"intro": INTRO.replace("between", "is supported by")},
        {"intro": INTRO.replace("Fields.", "Fields and Violet Trust.")},
        {"voice": "We need help from three organisations."},
        {"voice": "They are made up of three organisations."},
        {"voice": "We are not made up of three organisations."},
        {"voice": VOICE.replace("three", "two")},
        {"voice": VOICE.replace("three", "four")},
        {"voice": f"{VOICE}\n\n{ROSTER}\n\n{VOICE}"},
        {"voice": f"{VOICE}\n\nDifferent programme:"},
        {"voice": f"{VOICE} Different programme:"},
        {"roster": ROSTER.split("\n\n", 1)[1]},
        {"roster": ROSTER + "\n- Violet Trust: monitors."},
        {"roster": ROSTER.replace("Amber Office (AO)", "Violet Trust")},
        {"roster": ROSTER.replace("Amber Office (AO)", "Blue Harbour (BH)")},
        {"roster": ROSTER.replace("Amber Office", "Amber Office Personnel")},
        {"roster": ROSTER.replace("(AO)", "(GF)")},
        {"subject": "The three companies"},
        {"subject": "Their representatives"},
        {"subject": "All organisations"},
        {"subject": "One of the three organisations"},
        {"subject": "The three organisations' staff"},
    ],
)
def test_a_description_or_inconsistent_lists_are_insufficient(change):
    facts = _contract(**change)
    assert not build_graph(facts).out("report", "bound")


def test_an_explicit_first_person_alias_takes_priority_over_a_roster():
    facts = _contract()
    first, *others = facts.parties
    facts = replace(facts, parties=(replace(first, aliases=("we",)), *others))
    assert [e.target for e in build_graph(facts).out("report", "bound")] == ["v"]
    assert Parties(facts).lookup("we") == "v"


@pytest.mark.parametrize(
    "prefix",
    [
        "Violet Trust says: “",
        'The contractor writes, "As our firm, ',
        "The contractor declares that ",
        "How ",
    ],
)
def test_a_heading_or_someone_elses_statement_is_not_a_partnership_promise(prefix):
    facts = _contract()
    text = f"{facts.text}\n\n{prefix}We shall reconsider."
    extra = norm(text, "extra", "We shall reconsider", bearer="We")
    graph = build_graph(replace(facts, text=text, norms=(*facts.norms, extra)))
    assert not graph.out("extra", "bound")


def test_a_supplied_mention_wins_over_an_inferred_speaker():
    facts = _contract()
    first, *others = facts.parties
    first = replace(first, mentions=(facts.norms[1].bearer,))
    facts = replace(facts, parties=(first, *others))
    assert [e.target for e in build_graph(facts).out("report", "bound")] == ["v"]


def test_a_specific_definition_of_we_blocks_the_roster():
    facts = _contract()
    definition = "“We” means the trustee in this part."
    text = f"{facts.text}\n\n{definition}"
    start, end = at(text, definition)
    term = Term(id="we", term="We", start=start, end=end)
    facts = replace(facts, text=text, terms=(term,))
    assert not build_graph(facts).out("report", "bound")


def test_a_report_delivered_by_the_partnership_from_raw_text():
    text = (
        "This partnership agreement is between Amber Freight Ltd, Blue Harbour Ltd "
        "and Green Fields Ltd.\n\n"
        "We must inspect the books.\n\n"
        "We are made up of three organisations.\n\n"
        "- Green Fields Ltd: maintain the gardens.\n\n"
        "- Amber Freight Ltd: coordinate requests.\n\n"
        "- Blue Harbour Ltd: support the programme.\n\n"
        "We must deliver the report."
    )
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    assert len(facts.parties) == 3
    early, late = sorted(facts.norms, key=lambda n: n.start)
    assert not graph.out(early.id, "bound")
    assert {e.target for e in graph.out(late.id, "bound")} == {p.id for p in facts.parties}
    assert text[slice(*late.bearer)] == "We"
