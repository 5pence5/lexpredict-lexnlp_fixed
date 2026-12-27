# SPDX-License-Identifier: MIT
"""Replaying a stored query must still check what triggers the requested duty."""

import copy
import pickle
from dataclasses import asdict, replace
from datetime import date

import pytest

from lexnext.graph import (
    ContractGraph,
    Deadline,
    Facts,
    Query,
    ask,
    build_graph,
    find,
    read_question,
)

from .helpers import at, clause, norm, party, query_before

_WEEK = "If Orla fails to sign the lease within 7 days"


@pytest.fixture(scope="module")
def terms():
    rows = (
        ("late", _WEEK, "Pike", "sign the release", "within 2 days"),
        ("signed", "If Orla signs the lease within 7 days", "Pike", "sign the release", ""),
        ("other", _WEEK.replace("Orla", "Tor"), "Pike", "sign the release", ""),
        ("long", _WEEK.replace("7", "14"), "Pike", "sign the release", ""),
        ("owner", _WEEK, "Flint", "sign the release", ""),
        ("report", _WEEK, "Pike", "send a report", "within 5 days"),
        ("sale", _WEEK, "Pike", "sign the transfer", "by 15 June 2029"),
    )
    text = ""
    norms, clauses, deadlines = [], [], []
    for number, (key, event, actor, act, timing) in enumerate(rows, 1):
        body = f"{event}, {actor} must {act} {timing}".strip()
        text += f"{number}. {body}.\n"
        clauses.append(clause(text, str(number), body))
        duty = norm(
            text,
            key,
            body,
            bearer=actor,
            action=act,
            conditions=(event,),
            timing=(timing,) if timing else (),
        )
        norms.append(duty)
        if timing:
            start, end = at(text, timing, duty.start)
            deadlines.append(
                Deadline(
                    id="t" + key,
                    start=start,
                    end=end,
                    relation="by" if timing.startswith("by") else "within",
                    date="2029-06-15" if timing.startswith("by") else None,
                    value=int(timing.split()[1]) if timing.startswith("within") else None,
                    unit="day" if timing.startswith("within") else None,
                )
            )
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(
                party(text, "p", "Pike", "Buyer"),
                party(text, "f", "Flint", "Owner"),
                party(text, "o", "Orla", "Seller", "Agent"),
                party(text, "t", "Tor", "Agent"),
            ),
            norms=tuple(norms),
            clauses=tuple(clauses),
            deadlines=tuple(deadlines),
        )
    )


@pytest.mark.parametrize(
    ("question", "speaker", "expected"),
    [
        (
            "What must Pike sign if Orla fails to sign the lease within 7 days?",
            None,
            ["late", "sale"],
        ),
        ("What must Pike do if Orla signs the lease within 7 days?", None, ["signed"]),
        ("What must Pike do if Orla fails to sign the lease within 14 days?", None, ["long"]),
        ("What must Pike do if Orla fails to sign the lease within 8 days?", None, []),
        ("What must Pike do if Orla fails to sign the lease in under 7 days?", None, []),
        (
            "What must Pike do within 2 days if Orla fails to sign the lease within 7 days?",
            None,
            ["late"],
        ),
        (
            "What must Pike do in under 2 days if Orla fails to sign the lease within 7 days?",
            None,
            [],
        ),
        (
            "What must Pike sign by 15 June 2029 if Orla fails to sign the lease within 7 days?",
            None,
            ["sale"],
        ),
        (
            "What must Pike do under clause 6 if Orla fails to sign the lease within 7 days?",
            None,
            ["report"],
        ),
        (
            "What must Pike do under clause 2 if Orla fails to sign the lease within 7 days?",
            None,
            [],
        ),
        (
            "Can the Buyer sign the release if the Seller fails to sign the lease within 7 days?",
            None,
            ["late"],
        ),
        ("If Orla fails to sign the lease within 7 days, must I sign the release?", "f", ["owner"]),
        ("Must Pike sign the release if we fail to sign the lease within 7 days?", "o", ["late"]),
        ("Must Pike sign the release if we fail to sign the lease within 7 days?", "t", ["other"]),
        ("Must Pike sign the release if we fail to sign the lease within 7 days?", "f", []),
        ("What must Pike do if the Agent fails to sign the lease?", None, []),
        ("What must Pike do if Oren fails to sign the lease?", None, []),
        ("What must Oren do if Orla fails to sign the lease?", None, []),
        ("Can Oren sign the release if Pike fails to sign the lease?", None, []),
        ("Can the caretaker sign the release if Pike fails to sign the lease?", None, []),
        ("What must Pike do if Orla does not fail to sign the lease?", None, []),
        ("What must Pike do if Orla fails to sign the lease within several days?", None, []),
        ("What must Pike do if Orla fails to sign the lease by 15 June 2029?", None, []),
    ],
)
def test_replay_after_reading_copying_and_saving_the_question(terms, question, speaker, expected):
    answer = ask(terms, question, asked_by=speaker)
    assert [m.duty for m in answer.matches] == expected
    query = read_question(terms, question, asked_by=speaker)
    assert query.condition is not None
    assert query == answer.query
    assert find(terms, answer.query) == answer
    assert find(terms, copy.deepcopy(query)) == answer
    stored = ContractGraph.from_json(terms.to_json())
    assert find(stored, pickle.loads(pickle.dumps(query))) == answer


def test_the_condition_round_trips_through_a_query_dictionary(terms):
    question = "What must Pike sign if I fail to sign the lease within 7 days?"
    answer = ask(terms, question, asked_by="o")
    restored = Query(**asdict(answer.query))
    assert restored == answer.query
    assert find(terms, restored) == answer


def test_opposite_conditions_and_different_speakers_are_distinct_queries(terms):
    prompt = "What must Pike do if I {} sign the lease?"
    yes = read_question(terms, prompt.format("do"), asked_by="o")
    no = read_question(terms, prompt.format("do not"), asked_by="o")
    other = read_question(terms, prompt.format("do not"), asked_by="t")
    assert yes.topic == no.topic == other.topic
    assert len({yes, no, other}) == 3
    assert prompt.format("do not") not in repr(no)


def test_narrowing_a_replayed_query_respects_both_the_old_and_the_new_constraints(terms):
    query = read_question(
        terms, "What must Pike sign if Orla fails to sign the lease within 7 days?"
    )
    assert not find(terms, replace(query, clause="2"))
    assert not find(terms, replace(query, due_by=date(2029, 6, 14)))
    (owner,) = find(terms, replace(query, party="f")).matches
    assert owner.duty == "owner"
    (late,) = find(terms, replace(query, clause="1")).matches
    assert late.duty == "late"


def test_an_older_saved_query_has_no_condition():
    current = Query("p", consequences=True, remedy_for="o")
    old = asdict(current)
    del old["condition"]
    assert Query(**old) == current
    restored = Query.__new__(Query)
    restored.__setstate__(query_before(current, "condition"))
    assert restored == current
    assert restored.condition is None
    assert "condition=" not in repr(restored)


def test_replay_rejects_a_missing_speaker_and_a_malformed_condition(terms):
    query = read_question(terms, "What must Pike do if I fail to sign the lease?", asked_by="x")
    with pytest.raises(ValueError, match="no party has the id"):
        find(terms, query)
    with pytest.raises(TypeError, match="condition"):
        find(terms, Query("p", condition=""))


def test_showing_remedies_preserves_the_trigger_and_caller_across_replay(terms):
    question = "Must Pike sign the release if we fail to sign the lease within 7 days?"
    answer = ask(terms, question, asked_by="t", show_remedies=True)
    assert [m.duty for m in answer.matches] == ["other"]
    assert answer.query.condition
    assert answer.query.show_remedies
    query = read_question(terms, question, asked_by="t", show_remedies=True)
    assert answer.query == query
    assert find(terms, Query(**asdict(query))) == answer
