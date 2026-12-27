# SPDX-License-Identifier: MIT
"""Read back the complete filters emitted by the command, including nested values."""

import json
from dataclasses import asdict
from datetime import date, datetime

import pytest

from lexnext.graph import (
    ContractGraph,
    Edge,
    Length,
    Query,
    Span,
    ask,
    build_graph,
    find,
    read_question,
)
from lexnext.graph.__main__ import _encode

from .test_graph_links import contract, duty
from .test_graph_query import pair


@pytest.fixture(scope="module")
def graph():
    return pair()


@pytest.mark.parametrize(
    "question",
    [
        "What must Pike do within 30 days?",
        "What must Pike do in under 30 days?",
        "What must Pike do by 15 June 2029?",
        "What must Pike do by 31 February 2029?",
        "What must Pike do within -10 days?",
        "Who must pay Pike?",
        "What does Pike receive from Orla?",
        "What if Pike fails to pay an invoice?",
        "What may Orla do if Pike fails to pay an invoice?",
        "What can we do if Pike fails to pay an invoice?",
        "What must Oren pay?",
        "What is prohibited?",
        "What are our rights?",
    ],
)
@pytest.mark.parametrize("remedies", [False, True])
def test_query_dictionary_and_json_keep_all_search_constraints(graph, question, remedies):
    query = read_question(graph, question, asked_by="o", show_remedies=remedies)
    fields = query.to_dict()
    command = json.loads(json.dumps(query, default=_encode))
    assert fields == command
    assert fields == json.loads(query.to_json())
    assert Query.from_dict(asdict(query)) == query
    assert Query.from_dict(command) == query
    saved = Query.from_json(query.to_json(indent=2))
    assert saved == query
    assert find(graph, saved) == find(graph, query)
    assert query == ask(graph, question, asked_by="o", show_remedies=remedies).query


def test_passages_calendar_and_lengths_restore_their_own_types():
    query = Query(
        party="p",
        topic=frozenset({"pièce", "tax"}),
        kinds=frozenset({"obligation", "prohibition"}),
        passages=(Span("a", 1, 12), Span("b", 3, 29)),
        due_by=date(2028, 2, 29),
        within=Length(2.5, "hour"),
        ahead=Length(10, "business_day"),
        minimum_topic=0.5,
        strict_within=True,
        show_remedies=True,
    )
    assert Query.from_dict(asdict(query)) == query
    encoded = query.to_json()
    assert "pièce" in encoded
    assert "2028-02-29" in encoded
    assert Query.from_json(encoded) == query
    assert Query.from_json(encoded).to_json() == encoded
    assert Query.from_json(Query().to_json()) == Query()


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("party", 1),
        ("payee", []),
        ("within", {"value": 3, "unit": "fortnight"}),
        ("within", {"value": 3, "unit": "day", "or": 30}),
        ("within", {"value": True, "unit": "day"}),
        ("ahead", {"value": -1, "unit": "day"}),
        ("ahead", {"value": float("inf"), "unit": "day"}),
        ("ahead", "five weeks"),
        ("passages", None),
        ("passages", [{}]),
        ("passages", [{"doc": "a", "start": False, "end": 2}]),
        ("passages", [{"doc": "a", "start": 2, "end": 2}]),
        ("due_by", "2027-02-29"),
        ("due_by", datetime(2020, 1, 1)),
        ("kinds", "obligation"),
        ("topic", None),
        ("topic", ["book", 1]),
        ("strict_within", "false"),
        ("consequences", 0),
        ("show_remedies", None),
        ("minimum_topic", float("nan")),
        ("minimum_topic", True),
        ("minimum_topic", -1),
        ("minimum_topic", 1.1),
        ("condition", ["what", "lease", "p"]),
        ("condition", ["what", [], 1]),
        ("receipt", [None, 0, "time"]),
        ("receipt", ["p", True, "unknown"]),
        ("prefer_dated", 1),
        ("recipient_fallback", "always"),
        ("refusal", ["", False]),
        ("refusal", ["stop", "true"]),
    ],
)
def test_invalid_values_cannot_lose_a_restriction_or_trigger_a_broader_search(key, invalid):
    data = Query().to_dict()
    data[key] = invalid
    with pytest.raises(ValueError, match=r"saved query|span"):
        Query.from_dict(data)


def test_an_omitted_or_unrecognized_field_is_not_an_invitation_to_search_everything():
    data = Query().to_dict()
    for field in data:
        with pytest.raises(ValueError, match="every field"):
            Query.from_dict({k: v for k, v in data.items() if k != field})
    with pytest.raises(ValueError, match="every field"):
        Query.from_dict({**data, "unless": "paid"})
    for text in ("{}", "[]", "null", "false", '"a question"'):
        with pytest.raises(ValueError, match="every field"):
            Query.from_json(text)


def test_nested_json_keys_cannot_overwrite_a_filter():
    saved = Query(within=Length(3, "day")).to_json()
    repeated = saved.replace('"value": 3', '"value": 3, "value": 30')
    with pytest.raises(ValueError, match="Repeated"):
        Query.from_json(repeated)


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("When must Pike do it?", ["invoice"]),
        ("How soon must Pike pay?", ["invoice"]),
        ("When must Pike keep insurance?", ["insure"]),
        ("What must Pike do?", ["invoice", "insure"]),
        ("Must Orla have insurance?", []),
        ("Can Pike subcontract?", []),
    ],
)
@pytest.mark.parametrize("show", [False, True])
def test_replaying_when_preserves_the_deadline_preference_and_other_party_notes(
    graph, question, wanted, show
):
    answer = ask(graph, question, show_remedies=show)
    assert [m.duty for m in answer.matches] == wanted
    query = read_question(graph, question, show_remedies=show)
    assert query == answer.query
    assert query.prefer_dated == question.startswith(("When", "How soon"))
    if not wanted:
        assert "was not found for" in answer.reason
        assert query.recipient_fallback == "named"
    assert find(graph, Query.from_json(query.to_json())) == answer


def test_manual_deadline_preference_keeps_undated_matches_when_none_have_dates(graph):
    both = Query("p", kinds=frozenset({"obligation"}))
    assert [m.duty for m in find(graph, both).matches] == ["invoice", "insure"]
    query = Query("p", kinds=both.kinds, prefer_dated=True)
    assert [m.duty for m in find(graph, query).matches] == ["invoice"]
    with pytest.raises(ValueError, match="recipient_fallback"):
        find(graph, Query(recipient_fallback="any"))


def test_overriding_clauses_appear_in_source_order_before_and_after_graph_storage():
    clauses = [
        ("1", "1 Pike shall send annual reports."),
        ("2", "2 Orla may cancel a report."),
        ("3", "3 Orla may postpone a report."),
    ]
    graph = build_graph(
        contract(
            " ".join(body for _, body in clauses),
            [
                duty("send", "Pike shall send annual reports", "Pike"),
                duty("cancel", "Orla may cancel a report", "Orla", kind="permission"),
                duty("wait", "Orla may postpone a report", "Orla", kind="permission"),
            ],
            clauses=clauses,
        )
    )
    graph.add_edge(Edge("c3", "c1", "overrides", "explicit"))
    graph.add_edge(Edge("c2", "c1", "overrides", "explicit"))
    answer = ask(graph, "What must Pike send?")
    (send,) = answer.matches
    assert [q.clause for q in send.gives_way_to] == ["2", "3"]
    assert answer == find(ContractGraph.from_json(graph.to_json()), answer.query)
