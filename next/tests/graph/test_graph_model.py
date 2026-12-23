# SPDX-License-Identifier: MIT
import copy
import pickle

import pytest

from lexnext.graph import ContractGraph, Edge, Node, Span, build_graph
from lexnext.graph.facts import Facts, Norm, Reference

from .helpers import load


def small():
    graph = ContractGraph({"d": "The Supplier shall pay."})
    graph.add_node(Node("a", "party", "Supplier", (Span("d", 4, 12),)))
    graph.add_node(Node("b", "duty", "pay", (Span("d", 0, 22),), attrs={"kind": "obligation"}))
    return graph


def test_quotes_are_literal_slices():
    graph = small()
    assert graph.quote(graph.node("a").spans[0]) == "Supplier"


def test_rejects_what_it_could_not_trace():
    graph = small()
    with pytest.raises(ValueError, match="past the end"):
        graph.add_node(Node("c", "duty", "x", (Span("d", 0, 99),)))
    with pytest.raises(ValueError, match="unknown document"):
        graph.add_node(Node("c", "duty", "x", (Span("other", 0, 1),)))
    with pytest.raises(ValueError, match="does not exist"):
        graph.add_edge(Edge("b", "nobody", "bound", "test"))
    with pytest.raises(ValueError, match="duplicate"):
        graph.add_node(Node("a", "party", "again"))


def test_repeat_links_are_ignored_and_links_can_be_dropped():
    graph = small()
    assert graph.add_edge(Edge("b", "a", "bound", "first"))
    assert not graph.add_edge(Edge("b", "a", "bound", "second"))
    assert [e.rule for e in graph.into("a", "bound")] == ["first"]
    graph.drop_edges("b", "bound")
    assert not graph.into("a")
    assert graph.add_edge(Edge("b", "a", "bound", "third"))


@pytest.mark.parametrize("name", ["services_uk", "supply_ld", "software_licence", "mutual_nda"])
def test_survives_json(name):
    facts = load(name)
    assert Facts.from_json(facts.to_json()) == facts
    graph = build_graph(facts)
    assert ContractGraph.from_json(graph.to_json()).to_dict() == graph.to_dict()


def test_facts_are_checked():
    norm = Norm(id="n", start=0, end=99, kind="obligation")
    with pytest.raises(ValueError, match="not inside the text"):
        build_graph(Facts(doc="d", text="short", norms=(norm,)))
    ref = Reference(id="r", start=0, end=2, targets=("gone",))
    with pytest.raises(ValueError, match="does not exist"):
        build_graph(Facts(doc="d", text="short", references=(ref,)))


def test_an_empty_contract_is_fine():
    assert len(build_graph(Facts(doc="d", text=""))) == 1


def test_nothing_handed_out_can_change_the_graph():
    graph = ContractGraph({"d": "text"})
    given = ["X"]
    graph.add_node(Node("p", "party", "X", attrs={"aliases": given, "more": {"a": [1]}}))
    given.append("Y")
    graph.to_dict()["nodes"][0]["attrs"]["aliases"].append("Z")
    assert graph.node("p").attrs["aliases"] == ("X",)
    assert graph.to_dict()["nodes"][0]["attrs"] == {"aliases": ["X"], "more": {"a": [1]}}


def test_a_graph_can_be_copied_and_sent_to_another_process():
    graph = ContractGraph({"d": "text"})
    for name in ("a", "b"):
        graph.add_node(Node(name, "clause", name, (Span("d", 0, 4),), attrs={"x": [1, 2]}))
    graph.add_edge(Edge("a", "b", "contains", "test", attrs={"scope": "duty"}))
    for twin in (copy.deepcopy(graph), pickle.loads(pickle.dumps(graph))):
        assert twin.to_dict() == graph.to_dict()


def test_facts_keep_their_own_metadata():
    given = {"by": "me"}
    facts = Facts.from_dict({"doc": "d", "text": "t", "metadata": given})
    given["by"] = "you"
    assert facts.metadata["by"] == "me"
