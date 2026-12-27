# SPDX-License-Identifier: MIT
"""An inspection of goods differs from an inspection of paperwork about the goods."""

from dataclasses import asdict, replace

import pytest

from lexnext.graph import Facts, Query, Term, ask, build_graph, find, read_question

from .helpers import at, norm, party


def terms(*rows, failed=""):
    text = "This agreement binds Kirk and Roan."
    duties = []
    for key, actor, action in rows:
        quote = f"{actor} must {action}."
        text += " " + quote
        duties.append(norm(text, key, quote, bearer=actor, action=action))
    if failed:
        quote = f"{failed}, Roan may refuse a claim."
        text += " " + quote
        duties.append(
            norm(
                text,
                "refuse",
                quote,
                bearer="Roan",
                kind="permission",
                action="refuse a claim",
                conditions=(failed,),
            )
        )
    return build_graph(
        Facts(
            doc="machines",
            text=text,
            parties=(party(text, "k", "Kirk"), party(text, "r", "Roan")),
            norms=tuple(duties),
        )
    )


@pytest.fixture
def machinery():
    return terms(
        ("goods", "Kirk", "inspect the motors within five days after delivery"),
        ("records", "Kirk", "inspect the service records before renewal"),
        ("store", "Kirk", "retain motor and shipment inspection records"),
        ("before", "Roan", "check the motors before shipment"),
        failed="If Kirk fails to inspect the motors within five days",
    )


@pytest.mark.parametrize(
    "question",
    [
        "What if Kirk skips inspection?",
        "If Kirk misses the inspection window, what happens?",
        "What are the consequences of Kirk missing the inspection deadline?",
        "What if Kirk misses the chance to inspect the motors?",
        "Could we lose our right to reject by not examining the motors in time?",
        "Do we lose the right to object if we skip the inspection?",
        "What if Kirk fails to check the motors on time?",
        "What if Kirk checks the motors late?",
    ],
)
def test_find_the_actual_inspection_and_replay_the_result(machinery, question):
    answer = ask(machinery, question, asked_by="k")
    assert answer.query.party == "k"
    assert answer.query == read_question(machinery, question, asked_by="k")
    assert answer == find(machinery, Query(**asdict(answer.query)))
    assert [m.duty for m in answer.matches] == ["goods"]
    assert [c.duty for c in answer.matches[0].consequences] == ["refuse"]


def test_distinguish_the_stage_and_the_object_of_a_check(machinery):
    before = ask(machinery, "What if Roan misses the pre-shipment inspection?")
    assert [m.duty for m in before.matches] == ["before"]
    assert not before.matches[0].consequences
    after = ask(machinery, "What is the consequence of not checking a shipment?")
    assert [m.duty for m in after.matches] == ["goods"]
    assert any("Check that the item" in note for note in after.matches[0].notes)
    other = ask(machinery, "What if Kirk fails to inspect the service records?")
    assert [m.duty for m in other.matches] == ["records"]
    assert not other.matches[0].consequences


def test_only_the_question_about_failure_asks_for_a_remedy(machinery):
    when = ask(machinery, "When must Kirk inspect the motors?")
    assert any(m.duty == "goods" for m in when.matches)
    assert not any(m.consequences for m in when.matches)
    query = read_question(machinery, "What if Kirk skips inspection?")
    changed = replace(query, topic=frozenset({"retain", "record"}))
    assert [m.duty for m in find(machinery, changed).matches] == ["store"]


@pytest.mark.parametrize(
    "question",
    [
        "What happens if Kirk fails to inspect the heaters after shipment?",
        "What happens if Roan misses the deadline to inspect the service records?",
        "What if Kirk did not fail to inspect the motors?",
        "What if Kirk has not missed the inspection?",
        "Can Kirk lose the right to object by not examining the accounts?",
        "What if Kirk forgets to check the shipping labels?",
        "What if Kirk misses the pre-shipment inspection?",
    ],
)
def test_an_absent_item_or_a_negated_failure_is_not_a_default(machinery, question):
    answer = ask(machinery, question)
    assert not answer.matches
    assert not answer.unnamed


@pytest.mark.parametrize(
    ("question", "act"),
    [
        ("the motors", "inspect motor records"),
        ("the motors", "inspect motor housings"),
        ("the motors", "inspect the warehouse and unload the motors"),
        ("the shipment", "inspect the shipment details"),
        ("the shipment", "inspect the warehouse after delivery"),
        ("the shipment", "inspect invoices upon delivery"),
        ("the shipment", "archive shipment and inspection records"),
        ("the shipment", "pay for inspection of the shipment"),
        ("shipment records", "inspect service records"),
    ],
)
@pytest.mark.parametrize("unlinked", [True, False])
def test_the_object_must_be_inspected_in_the_command_or_the_unlinked_trigger(
    question, act, unlinked
):
    graph = terms(failed=f"If Kirk fails to {act}") if unlinked else terms(("d", "Kirk", act))
    answer = ask(graph, f"What if Kirk fails to inspect {question}?")
    assert not answer.matches
    assert not answer.unnamed


@pytest.mark.parametrize(
    ("trigger", "question"),
    [
        ("If Kirk does not check the goods", "What if Kirk fails to inspect the goods?"),
        ("If Kirk misses the inspection", "What if Kirk skips the inspection?"),
    ],
)
def test_a_remedy_can_still_describe_a_failure_directly(trigger, question):
    graph = terms(failed=trigger)
    answer = ask(graph, question)
    assert [m.duty for m in answer.matches] == ["refuse"]
    assert "own words" in answer.matches[0].notes[0]


def test_consult_the_definition_of_the_item_without_taking_every_word_as_an_item():
    definition = "Goods means the engines listed in the certificate."
    quote = "Kirk must inspect the Goods."
    text = f"{definition} {quote}"
    term = Term(
        id="t",
        term="Goods",
        start=0,
        end=len(definition),
        uses=(at(text, "Goods", len(definition)),),
    )
    graph = build_graph(
        Facts(
            doc="parts",
            text=text,
            parties=(party(text, "k", "Kirk"),),
            norms=(norm(text, "d", quote, bearer="Kirk", action="inspect the Goods"),),
            terms=(term,),
        )
    )
    answer = ask(graph, "What if Kirk fails to inspect the engines?")
    assert [m.duty for m in answer.matches] == ["d"]
    assert not ask(graph, "What if Kirk fails to inspect the certificate?").matches
