# SPDX-License-Identifier: MIT
"""A signer can disclose one file and receive another under the same agreement."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Reference, Term, build_graph, describe

from .helpers import at, clause, norm, party

_RECEIVER = "Receiving Party"
_SENDER = "Disclosing Party"
_ACT = "secure the copies"


def mutual(condition, *, first=True, known=True):
    text = "This agreement binds Cairn, Linden and Rowan."
    terms = []
    for i, (name, verb) in enumerate(((_RECEIVER, "receives"), (_SENDER, "discloses"))):
        definition = f'"{name}" means a party that {verb} data.'
        text += " " + definition
        start, end = at(text, definition)
        terms.append(Term(id=f"t{i}", start=start, end=end, term=name))
    left, right = (f"The {name} shall {_ACT}." for name in (_RECEIVER, _SENDER))
    third = "Cairn shall register the transfer."
    section = f"3. Safeguards\n{left} {right} {third}"
    relief = "Rowan may end the exchange"
    remedy = f"{condition}, {relief}." if first else f"{relief} {condition}."
    text += f"\n{section}\n4. Remedies\n{remedy}"
    refs = ()
    if "Section 3" in condition:
        a, b = at(text, "Section 3")
        refs = (Reference(id="ref", start=a, end=b, targets=("c3",)),)
    parties = tuple(
        party(text, f"p{i}", name) for i, name in enumerate(("Cairn", "Linden", "Rowan"))
    )
    return Facts(
        doc="data",
        text=text,
        parties=parties if known else (),
        clauses=(clause(text, "3", section), clause(text, "4", remedy)),
        terms=tuple(
            replace(t, uses=tuple(m.span() for m in re.compile(t.term).finditer(text, t.end)))
            for t in terms
        ),
        references=refs,
        norms=(
            norm(text, "receive", left, bearer=_RECEIVER, action=_ACT),
            norm(text, "disclose", right, bearer=_SENDER, action=_ACT),
            norm(text, "file", third, bearer="Cairn", action="register the transfer"),
            norm(
                text,
                "end",
                remedy,
                kind="permission",
                bearer="Rowan",
                action="end the exchange",
                conditions=(condition,),
            ),
        ),
    )


@pytest.mark.parametrize(
    ("trigger", "first", "which"),
    [
        ("If a Receiving Party breaches Section 3", True, "receive"),
        ("if the Disclosing Party materially breaches Section 3", False, "disclose"),
        ("If a Disclosing Party commits a breach of Section 3", True, "disclose"),
        ("On breach of Section 3 by the Receiving Party", True, "receive"),
        ("In the event of a Disclosing Party\u2019s breach of Section 3", True, "disclose"),
        ("If the Receiving Party fails to secure the copies", True, "receive"),
        ("if the Disclosing Party fails to secure the copies", False, "disclose"),
    ],
)
def test_shared_party_ids_do_not_transfer_a_remedy_between_roles(trigger, first, which):
    graph = build_graph(mutual(trigger, first=first))
    other = "receive" if which == "disclose" else "disclose"
    assert len(graph.out(which, "bound")) == len(graph.out(other, "bound")) == 3
    assert any(c.stated for c in describe(graph, which).consequences)
    assert not describe(graph, other).consequences
    assert not any(c.stated for c in describe(graph, "file").consequences)
    restored = ContractGraph.from_json(graph.to_json())
    for key in ("receive", "disclose", "file"):
        assert describe(restored, key) == describe(graph, key)


def test_the_party_who_receives_notice_is_not_the_named_defaulter():
    condition = (
        "If a Receiving Party receives notice of a breach of Section 3 by a Disclosing Party"
    )
    graph = build_graph(mutual(condition))
    assert describe(graph, "disclose").consequences
    assert not describe(graph, "receive").consequences


@pytest.mark.parametrize(
    "condition",
    [
        "If the Receiving Party's agent breaches Section 3",
        "If an employee of the Disclosing Party breaches Section 3",
        "Upon a breach of Section 3 by the Receiving Party\u2019s contractor",
        "Upon breach by a consultant for the Disclosing Party of Section 3",
        "If the Receiving Party\u2019s representatives fail to secure the copies",
    ],
)
def test_a_representatives_own_breach_does_not_identify_the_role_as_in_default(condition):
    graph = build_graph(mutual(condition))
    assert not graph.into("end", "on_breach")
    for key in ("receive", "disclose"):
        assert not any(c.stated for c in describe(graph, key).consequences)


@pytest.mark.parametrize(
    "condition",
    [
        "If a party breaches Section 3",
        "If a Receiving Party or a Disclosing Party breaches Section 3",
    ],
)
def test_a_trigger_covering_both_roles_stays_broad(condition):
    graph = build_graph(mutual(condition))
    for key in ("receive", "disclose"):
        assert any(c.stated for c in describe(graph, key).consequences)


def test_no_parties_are_created_from_a_role_definition():
    graph = build_graph(mutual("If the Disclosing Party breaches Section 3", known=False))
    for key in ("receive", "disclose"):
        assert not graph.out(key, "bound")
        assert not any(c.stated for c in describe(graph, key).consequences)


def test_a_saved_graph_without_role_fields_is_still_readable():
    graph = build_graph(mutual("If the Receiving Party breaches Section 3"))
    data = graph.to_dict()
    for node in data["nodes"]:
        for remedy in node["attrs"].get("remedies", []):
            remedy.pop("role", None)
    for edge in data["edges"]:
        edge["attrs"].pop("role", None)
    restored = ContractGraph.from_dict(data)
    assert describe(restored, "receive").consequences
