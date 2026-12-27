# SPDX-License-Identifier: MIT
"""Do not assign one action's deadline to an adjacent duty to confirm it."""

import json
from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Deadline,
    Length,
    Query,
    build_graph,
    facts_from_result,
    find,
    to_markdown,
)
from lexnext.graph.__main__ import _encode

from .helpers import at
from .test_graph_links import contract, duty

_REMOVE = "The files must be erased within seven days"
_CONFIRM = "Pike must confirm in writing that this has been done"
_QUERY = Query(party="p", within=Length(7, "day"))


def related_words(second=_CONFIRM, gap=" and ", *, reverse=False, split=False):
    text = _REMOVE + gap + second + "."
    duties = [
        duty("remove", _REMOVE, None, action="erased", timing=["within seven days"]),
        duty("confirm", second, "Pike"),
    ]
    clauses = [("2", _REMOVE), ("3", second)] if split else [("2", text)]
    facts = contract(text, duties[::-1] if reverse else duties, clauses=clauses)
    start, end = at(facts.text, "within seven days")
    due = Deadline(id="due", start=start, end=end, relation="within", value=7, unit="day")
    return build_graph(replace(facts, deadlines=(due,)))


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "second",
    [
        _CONFIRM,
        "Pike shall certify that the foregoing has been performed",
        "Pike will send written confirmation that it has been completed",
    ],
)
def test_the_confirmation_is_quoted_without_binding_the_first_duty(second, reverse):
    graph = related_words(second, reverse=reverse)
    a = find(graph, _QUERY)
    assert not a.matches
    (m,) = a.unnamed
    assert not m.who
    assert m.quote.text == _REMOVE
    assert [q.text for q in m.deadlines] == ["within seven days"]
    (note,) = m.related
    assert graph.quote(note.span) == note.text == second
    assert note.clause == "2"
    assert "may not apply" in m.notes[-1]
    assert second in to_markdown(a)
    saved = json.loads(json.dumps(a, default=_encode))
    assert saved["unnamed"][0]["related"][0]["text"] == second
    assert a == find(ContractGraph.from_json(graph.to_json()), Query.from_json(_QUERY.to_json()))
    assert not graph.out("confirm", "due")
    assert not graph.out("remove", "bound")
    assert not find(graph, replace(_QUERY, party="o")).unnamed[0].related
    assert not find(graph, replace(_QUERY, passages=(m.quote.span,))).unnamed[0].related
    assert not find(graph, replace(_QUERY, within=Length(6, "day"))).unnamed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"second": "Pike must confirm the address"},
        {"second": "Pike must confirm that the rent has been paid"},
        {"second": "Pike must confirm that this has been done within a month"},
        {"second": "if requested Pike must certify that it has been done"},
        {"second": "Pike may confirm that this has been done"},
        {"gap": " or "},
        {"gap": ". "},
        {"gap": " and\n\n"},
        {"gap": " and the archive closed and "},
        {"split": True},
    ],
)
def test_skip_separate_subjects_dates_and_alternatives(kwargs):
    graph = related_words(**kwargs)
    (m,) = find(graph, _QUERY).unnamed
    assert not m.related


def test_a_shared_opening_in_raw_text_does_not_hide_the_second_actor():
    text = (
        'This agreement is between Gray Inc (the "Supplier") and Kestrel Ltd (the "Buyer").\n\n'
        "1. When this agreement ends, the copies must be removed within seven days "
        "and the Buyer must confirm in writing that this has been done."
    )
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    key = next(p.id for p in graph.nodes("party") if "Buyer" in p.attrs["aliases"])
    answer = find(graph, replace(_QUERY, party=key, show_remedies=True))
    assert not answer.matches
    (first,) = answer.unnamed
    (second,) = first.related
    assert graph.quote(second.span) == "the Buyer must confirm in writing that this has been done"
    assert first.quote.span.end < second.span.start
    assert not first.who
