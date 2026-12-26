# SPDX-License-Identifier: MIT
from dataclasses import replace

import pytest

from lexnext.graph import (
    Edge,
    Facts,
    Length,
    Node,
    Query,
    Span,
    ask,
    build_graph,
    find,
    read_question,
)
from lexnext.graph.words import content

from .helpers import at, clause, norm, party


@pytest.fixture
def graph():
    a = "Pike shall inspect the pipes."
    b = "Pike shall repair the pipes."
    c = "Pike shall deliver the parts."
    main = f"2. Work\n(a) (i) {a}\n(b) {b}"
    schedule = f"Schedule 1\n2. {c}"
    text = f"{main}\n\n{schedule}"
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "p", "Pike"),),
            clauses=(
                clause(text, "2", main),
                clause(text, "2(a)", "(a) (i) " + a, "c2"),
                clause(text, "2(a)(i)", "(i) " + a, "c2(a)"),
                clause(text, "2(b)", "(b) " + b, "c2"),
                clause(text, "Schedule 1", schedule),
                replace(clause(text, "2", "2. " + c, "cSchedule 1"), id="other"),
            ),
            norms=tuple(
                norm(text, key, quote, bearer="Pike")
                for key, quote in zip(("a", "b", "c"), (a, b, c), strict=True)
            ),
        )
    )


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ("clause 2", ["a", "b"]),
        ("section 2(a)", ["a"]),
        ("§2 (a) (i)", ["a"]),
        ("paragraph 2(b)", ["b"]),
        ("article 2(a)(ii)", []),
        ("Schedule 1", ["c"]),
        ("schedule 1, 2", ["c"]),
        ("Schedule 1 paragraph 2", ["c"]),
        ("clause 2 of Schedule 1", ["c"]),
        ("section 2 in the schedule 1", ["c"]),
    ],
)
def test_plain_question_keeps_the_full_reference(graph, where, expected):
    answer = ask(graph, f"What must Pike do under {where}?")
    assert [m.duty for m in answer.matches] == expected
    if expected == ["c"]:
        assert answer.matches[0].quote.clause == "Schedule 1, 2"


def test_scope_for_caps_and_ordinary_words(graph):
    query = read_question(graph, "What is the liability cap in section 2(a)(i)?")
    assert query.caps
    assert query.clause == "2(a)(i)"
    assert read_question(graph, "Who must schedule a meeting?").clause is None
    assert read_question(graph, "Who must follow the schedule of fees?").clause is None


def test_attachments_never_supply_an_unqualified_paragraph(graph):
    query = Query(clause="2")
    assert [m.duty for m in find(graph, query).matches] == ["a", "b"]
    found = find(graph, Query(clause="SCHEDULE 1,2"))
    assert [m.duty for m in found.matches] == ["c"]
    assert found.matches[0].quote.clause == "Schedule 1, 2"


def test_passages_select_the_whole_duty_in_the_right_document(graph):
    text = graph.documents["terms"]
    a = Span("terms", *at(text, "Pike shall inspect the pipes."))
    b = Span("terms", *at(text, "Pike shall repair the pipes."))
    c = Span("terms", *at(text, "Pike shall deliver the parts."))
    query = Query(passages=(a, replace(b, end=b.end - 1), c))
    assert [m.duty for m in find(graph, query).matches] == ["a", "c"]
    assert [m.duty for m in find(graph, replace(query, clause="2")).matches] == ["a"]
    assert not find(graph, Query(passages=(replace(a, doc="another"),)))


def test_fallback_does_not_recommend_the_wrong_clause(graph):
    answer = find(graph, Query(clause="2", topic=frozenset(content("deliver parts"))))
    assert not answer
    assert not answer.look_at
    assert not answer.closest


def test_extra_containment_edges_do_not_repeat_the_family(graph):
    graph.add_edge(Edge("c2(a)(i)", "c2(a)", "contains", "import"))
    assert [m.duty for m in find(graph, Query(clause="2")).matches] == ["a", "b"]


def due(graph, duty, value, unit):
    key = f"{duty}-{value}-{unit}"
    attrs = {"value": value, "unit": unit, "relation": "within"}
    graph.add_node(Node(key, "deadline", key, graph.node(duty).spans, attrs=attrs))
    graph.add_edge(Edge(duty, key, "due", "timing"))


def test_nearby_prohibitions_still_have_to_fit_the_limits(graph):
    for key in ("a", "b"):
        graph.mark(key, kind="prohibition")
    graph.drop_edges("c2(a)", "contains")
    graph.drop_edges("c2(a)(i)", "contains")
    graph.add_edge(Edge("c2(a)", "a", "contains", "position"))
    query = Query(kinds=frozenset({"prohibition"}), topic=frozenset({"inspect"}))
    assert [m.duty for m in find(graph, query).matches] == ["a", "b"]
    assert [m.duty for m in find(graph, replace(query, clause="2(a)")).matches] == ["a"]
    due(graph, "a", 3, "day")
    due(graph, "b", 2, "month")
    query = replace(query, within=Length(7, "day"))
    assert [m.duty for m in find(graph, query).matches] == ["a"]


def test_related_duties_cannot_replace_a_match_outside_the_scope(graph):
    graph.add_edge(Edge("a", "c", "on_breach", "example", attrs={"scope": "duty"}))
    query = Query(topic=frozenset(content("deliver")), consequences=True)
    assert [m.duty for m in find(graph, query).matches] == ["a"]
    assert [m.duty for m in find(graph, replace(query, clause="Schedule 1")).matches] == ["c"]
    due(graph, "a", 3, "week")
    due(graph, "c", 2, "day")
    assert [m.duty for m in find(graph, replace(query, within=Length(7, "day"))).matches] == ["c"]


def test_a_definite_time_match_beats_an_earlier_uncertain_one(graph):
    query = Query(within=Length(30, "day"))
    due(graph, "a", 1, "month")
    assert "calendar" in find(graph, query).matches[0].notes[0]
    due(graph, "a", 2, "week")
    assert not find(graph, query).matches[0].notes


def test_the_other_partys_failure_does_not_count_against_pike(graph):
    graph.add_node(Node("o", "party", "Orla"))
    graph.drop_edges("a", "bound")
    graph.add_edge(Edge("a", "o", "bound", "actor"))
    graph.add_edge(Edge("a", "c", "on_breach", "example", attrs={"scope": "duty"}))
    query = Query(party="p", topic=frozenset(content("deliver")), consequences=True)
    assert not find(graph, query).matches


def test_non_topic_searches_do_not_read_every_duty(graph, monkeypatch):
    calls = []
    original = graph.quote

    def quote(span):
        calls.append(span)
        return original(span)

    monkeypatch.setattr(graph, "quote", quote)
    (result,) = find(graph, Query(clause="2(b)")).matches
    assert calls == [result.quote.span]
    assert result.duty == "b"


def test_an_unlinked_failure_cannot_add_a_match_from_another_schedule(graph):
    graph.add_node(Node("breach", "condition", "If Pike fails to inspect", graph.node("c").spans))
    graph.add_edge(Edge("c", "breach", "if", "trigger"))
    query = Query(topic=frozenset({"inspect"}), consequences=True)
    assert {m.duty for m in find(graph, query).matches} == {"a", "c"}
    assert [m.duty for m in find(graph, replace(query, clause="2")).matches] == ["a"]
    due(graph, "a", 3, "day")
    assert [m.duty for m in find(graph, replace(query, within=Length(5, "day"))).matches] == ["a"]
