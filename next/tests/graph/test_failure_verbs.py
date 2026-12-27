# SPDX-License-Identifier: MIT
"""An act in a remedy cannot supply the missing verb in its own trigger."""

import pickle
from dataclasses import asdict, replace

import pytest

from lexnext.graph import Facts, Query, ask, build_graph, find, read_question

from .helpers import norm, party, query_before


def records(*exclude):
    rows = (
        ("retain", "Orla", "retain the records", ""),
        ("other", "Pike", "retain the records", ""),
        ("copy", "Orla", "copy the records", ""),
        ("close", "Pike", "close the account", "If Orla fails to retain the records"),
        ("deposit", "Tor", "retain the deposit", "If Orla fails to copy the records"),
    )
    text = "This agreement binds Orla, Pike and Tor."
    norms = []
    for key, who, act, condition in rows:
        if key in exclude:
            continue
        sentence = f"{condition}, {who} may {act}." if condition else f"{who} must {act}."
        text += " " + sentence
        norms.append(
            norm(
                text,
                key,
                sentence,
                action=act,
                bearer=who,
                kind="permission" if condition else "obligation",
                conditions=(condition,) if condition else (),
            )
        )
    return build_graph(
        Facts(
            doc="records",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike"), party(text, "t", "Tor")),
            norms=tuple(norms),
        )
    )


@pytest.mark.parametrize(
    ("question", "duties", "result"),
    [
        ("What if they fail to retain the records?", ["retain", "other"], "close"),
        ("What if they cannot retain the records?", ["retain", "other"], "close"),
        ("What if they can't retain the records?", ["retain", "other"], "close"),
        ("What if they never retain the records?", ["retain", "other"], "close"),
        ("What happens if Orla doesn't retain the records?", ["retain"], "close"),
        ("If Orla neglects to retain the records, what can Pike do?", ["retain"], "close"),
        ("What happens if we fail to copy the records?", ["copy"], "deposit"),
        ("What can Tor do if Orla does not copy the records?", ["copy"], "deposit"),
    ],
)
def test_a_verb_in_the_remedy_cannot_be_borrowed_by_its_trigger(question, duties, result):
    graph = records()
    answer = ask(graph, question, asked_by="o")
    assert answer.query == read_question(graph, question, asked_by="o")
    assert answer.query.failed_verb == duties[0]
    assert not answer.query.action_verb
    assert [m.duty for m in answer.matches] == duties
    assert [c.duty for m in answer.matches for c in m.consequences] == [result]
    assert find(graph, Query(**asdict(answer.query))) == answer
    assert find(graph, pickle.loads(pickle.dumps(answer.query))) == answer


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("event", ["Orla fails to", "someone does not"])
def test_no_match_even_when_only_a_partial_duty_or_unlinked_remedy_is_available(linked, event):
    absent = ("retain", "other", "close")
    graph = records(*absent) if linked else records(*absent, "copy")
    assert bool(graph.into("deposit", "on_breach")) is linked
    assert not ask(graph, f"What happens if {event} retain the records?").matches
    question = "Can Tor retain the deposit if Orla fails to copy the records?"
    assert [m.duty for m in ask(graph, question).matches] == ["deposit"]


def test_an_unlinked_remedy_can_still_state_the_right_failure():
    graph = records("retain", "other", "copy")
    answer = ask(graph, "What if Orla fails to retain the records?")
    assert [m.duty for m in answer.matches] == ["close"]


@pytest.mark.parametrize("extra", [False, True])
def test_other_parties_cannot_suppress_a_paraphrase_or_weaken_an_explicit_action(extra):
    first = "Orla must notify the inspector."
    second = "Pike shall appoint the inspector."
    event = "If Pike fails to appoint the inspector"
    last = f"{event}, Tor may send a demand."
    text = " ".join([first, second, last])
    norms = (
        norm(text, "notify", first, action="notify the inspector", bearer="Orla"),
        norm(text, "appoint", second, action="appoint the inspector", bearer="Pike"),
        norm(
            text,
            "send",
            last,
            action="send a demand",
            bearer="Tor",
            kind="permission",
            conditions=(event,),
        ),
    )
    graph = build_graph(
        Facts(
            doc="orders",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike"), party(text, "t", "Tor")),
            norms=norms if extra else norms[:1],
        )
    )
    answer = ask(graph, "What if Orla fails to send notice to the inspector?")
    assert [m.duty for m in answer.matches] == ["notify"]
    assert not find(graph, replace(answer.query, action_verb="send"))


def test_a_changed_search_does_not_keep_a_stale_constraint():
    graph = records()
    query = read_question(graph, "What if they fail to retain the records?")
    for new in (
        replace(query, consequences=False),
        replace(query, topic=frozenset({"copy", "record"})),
    ):
        assert find(graph, new).matches == find(graph, replace(new, failed_verb=None)).matches


@pytest.mark.parametrize(
    "question",
    [
        "What if Orla fails to copy and retain the records?",
        "What must Orla retain, and what if they don't?",
        "Can Tor retain the deposit if Orla fails to copy the records?",
        "What if Orla fails to pay the invoice?",
    ],
)
def test_the_check_is_limited_to_a_single_plain_failure(question):
    assert read_question(records(), question).failed_verb is None


def test_the_new_field_defaults_to_none_in_older_saved_queries():
    old = dict(asdict(Query("p", consequences=True)))
    del old["failed_verb"]
    query = Query(**old)
    assert query.failed_verb is None
    assert "failed_verb" not in repr(query)
    restored = Query.__new__(Query)
    restored.__setstate__(query_before(query, "failed_verb"))
    assert restored == query
    restored.__setstate__(query_before(query, "condition"))
    assert restored == query
