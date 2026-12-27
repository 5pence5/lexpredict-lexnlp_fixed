# SPDX-License-Identifier: MIT
"""Replay who receives an item and who provides it without saving a second question."""

import copy
import pickle
from dataclasses import asdict, replace
from inspect import Parameter, signature

import pytest

from lexnext.graph import (
    ContractGraph,
    Deadline,
    Edge,
    Facts,
    Length,
    Query,
    ask,
    build_graph,
    find,
    read_question,
)

from .helpers import at, clause, norm, party, query_before

_QUESTION = "Does the Buyer receive a rebate from the Vendor?"
_TRIGGER = "If Tor approves the statement"


@pytest.fixture(scope="module")
def terms():
    rows = (
        ("rebate", "Orla", "pay Pike a rebate", "Pike"),
        ("bonus", "Tor", "pay Pike a bonus", "Pike"),
        ("other", "Orla", "pay Tor a rebate", "Tor"),
        ("fee", "Pike", "receive a fee from Orla", ""),
        ("refund", "Orla", "pay Pike a refund", "Pike"),
    )
    text = "Orla, Pike and Tor agree.\n"
    duties, clauses, deadlines = [], [], []
    for number, (key, actor, act, recipient) in enumerate(rows, 1):
        event = _TRIGGER if key == "refund" else ""
        limit = "within 14 days" if key == "rebate" else ""
        body = (f"{event}, " if event else "") + f"{actor} must {act} {limit}".strip()
        text += f"{number}. {body}.\n"
        clauses.append(clause(text, str(number), body))
        duties.append(
            norm(
                text,
                key,
                body,
                bearer=actor,
                action=act,
                counterparties=(recipient,) if recipient else (),
                conditions=(event,) if event else (),
                timing=(limit,) if limit else (),
            )
        )
        if limit:
            start, end = at(text, limit)
            deadlines.append(
                Deadline(id="timer", start=start, end=end, value=14, unit="day", relation="within")
            )
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(
                party(text, "p", "Pike", "Buyer"),
                party(text, "o", "Orla", "Vendor", "Company"),
                party(text, "t", "Tor", "Agent", "Company"),
            ),
            norms=tuple(duties),
            clauses=tuple(clauses),
            deadlines=tuple(deadlines),
        )
    )


@pytest.mark.parametrize(
    ("question", "speaker", "keys"),
    [
        (_QUESTION, None, ["rebate"]),
        ("Does Pike receive a fee from Orla?", None, ["fee"]),
        ("Must Pike receive a fee from the Vendor?", None, ["fee"]),
        ("Must Pike receive a fee from the Agent?", None, []),
        ("Does Pike get a fee from Tor?", None, []),
        ("Does Pike get a rebate from Tor?", None, []),
        ("Do we get a rebate from Orla?", "t", ["other"]),
        ("Do we get a rebate from Orla?", None, []),
        ("Does Pike receive a rebate from us?", "o", ["rebate"]),
        ("Does Pike receive a rebate from us?", "t", []),
        ("Does Pike receive a rebate from us?", None, []),
        ("Does Pike receive a rebate from the Buyer?", None, []),
        ("Does Pike receive a rebate from the Company?", None, []),
        ("Does Pike receive a rebate from Orla Services?", None, []),
        ("Does Pike receive a rebate from Orla or Tor?", None, []),
        ("Does Pike receive a rebate from Orla or us?", "t", []),
        ("Does Halden receive a rebate from Orla?", None, []),
        ("Does the Company receive a rebate from Halden?", None, []),
        ("Does Pike get a rebate from clause 1?", None, ["rebate"]),
        ("Does Pike get a rebate under clause 3?", None, []),
        ("Does Pike get a rebate from Orla within 14 days?", None, ["rebate"]),
        ("Does Pike get a rebate from Orla within 7 days?", None, []),
        ("Does Pike receive a rebate in no less than 14 days?", None, []),
        ("Does Pike receive a fee within 14 days or within 21 days?", None, []),
        ("Does Pike get a refund from us if Tor approves the statement?", "o", ["refund"]),
        ("Does Pike get a refund from us if Tor approves the statement?", "t", []),
        ("Does Pike get a refund from Orla if Pike approves the statement?", None, []),
        ("Does Pike get a refund from Orla if Tor rejects the statement?", None, []),
    ],
)
def test_the_original_query_and_its_saved_copies_have_the_same_answer(
    terms, question, speaker, keys
):
    query = read_question(terms, question, asked_by=speaker)
    answer = ask(terms, question, asked_by=speaker)
    assert query == answer.query
    assert [m.duty for m in answer.matches] == keys
    assert find(terms, query) == answer
    assert find(terms, copy.deepcopy(query)) == answer
    restored = ContractGraph.from_json(terms.to_json())
    assert find(restored, pickle.loads(pickle.dumps(query))) == answer


def test_sender_and_search_direction_survive_a_query_dictionary(terms):
    query = read_question(terms, _QUESTION)
    wrong = read_question(terms, _QUESTION.replace("Vendor", "Agent"))
    own = read_question(terms, _QUESTION.replace("Does", "Must"))
    assert len({query, wrong, own}) == 3
    assert query.topic == wrong.topic == own.topic
    assert query.receipt.sender == "o"
    assert query.receipt.search_sender
    assert not own.receipt.search_sender
    assert query.condition is None
    assert "receipt=" not in repr(query)
    assert _QUESTION not in repr(asdict(query))
    assert signature(Query).parameters["receipt"].kind == Parameter.KEYWORD_ONLY
    for saved in (query, wrong, own):
        restored = Query(**asdict(saved))
        assert restored == saved
        assert find(terms, restored) == find(terms, saved)
    assert not find(terms, own)
    assert not find(terms, wrong)


def test_older_and_manual_queries_remain_restricted_to_the_named_bearer(terms):
    query = read_question(terms, _QUESTION)
    manual = Query("p", topic=query.topic, action_verb="receive")
    data = asdict(query)
    del data["receipt"]
    old = Query.__new__(Query)
    old.__setstate__(query_before(query, "receipt"))
    assert Query(**data) == old == replace(query, receipt=None) == manual
    assert old.receipt is None
    assert not find(terms, old)
    assert find(terms, query)


def test_older_conditional_queries_already_have_the_source_in_the_command(terms):
    for source, keys in (("Orla", ["refund"]), ("Tor", [])):
        question = f"Does Pike get a refund from {source} if Tor approves the statement?"
        answer = ask(terms, question)
        assert [m.duty for m in answer.matches] == keys
        older = replace(answer.query, receipt=None)
        assert find(terms, older) == replace(answer, query=older)


def test_replay_respects_changes_in_the_graph_and_the_query(terms):
    graph = ContractGraph.from_json(terms.to_json())
    query = read_question(graph, _QUESTION)
    (payment,) = find(graph, query).matches
    assert payment.duty == "rebate"
    assert not find(graph, replace(query, kinds=frozenset({"permission"})))
    assert not find(graph, replace(query, within=Length(7, "day")))
    assert not find(graph, replace(query, clause="2"))
    assert not find(graph, replace(query, passages=graph.node("other").spans))
    assert not find(graph, replace(query, party="o"))
    assert not find(graph, replace(query, action_verb="charge"))
    (other,) = find(graph, replace(query, party="t")).matches
    assert other.duty == "other"
    graph.drop_edges("rebate", "bound")
    graph.add_edge(Edge("rebate", "t", "bound", "edited"))
    assert not find(graph, query)
    graph.drop_edges("rebate", "bound")
    graph.add_edge(Edge("rebate", "o", "bound", "edited"))
    assert find(graph, query).matches == (payment,)
    graph.documents["terms"] = graph.documents["terms"].replace(
        "pay Pike a rebate", "pay Wolf a rebate"
    )
    assert not find(graph, query)


def test_replay_validates_party_ids_and_rejects_untyped_contexts(terms):
    query = read_question(terms, _QUESTION)
    bad = read_question(terms, "Does Pike receive a rebate from us?", asked_by="missing")
    with pytest.raises(ValueError, match="no party has the id"):
        find(terms, bad)
    with pytest.raises(ValueError, match="no party has the id"):
        find(terms, replace(query, party="missing"))
    for malformed in (tuple(query.receipt), query.receipt._replace(search_sender=1)):
        with pytest.raises(TypeError, match="receipt"):
            find(terms, replace(query, receipt=malformed))


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("receive a rebate from Orla", True),
        ("be paid a rebate by Orla", True),
        ("receive a rebate approved by Orla", False),
        ("receive a rebate from Orla Services", False),
        ("receive a rebate from Orla and Tor", False),
        ("receive a rebate for a purchase from Orla", False),
    ],
)
def test_a_sender_must_provide_the_requested_item(action, expected):
    text = f"Orla, Pike and Tor agree. Pike must {action}."
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "p", "Pike"), party(text, "o", "Orla"), party(text, "t", "Tor")),
            norms=(norm(text, "fee", f"Pike must {action}.", bearer="Pike", action=action),),
        )
    )
    answer = ask(graph, "Does Pike get a rebate from Orla?")
    assert bool(answer.matches) is expected
    assert find(graph, answer.query) == answer
