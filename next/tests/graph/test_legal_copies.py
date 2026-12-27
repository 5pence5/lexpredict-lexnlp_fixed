# SPDX-License-Identifier: MIT
"""The copy held for legal reasons can have its own retention rule."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, Reference, ask, build_graph, find

from .helpers import at, clause, norm, party


def retention(
    *,
    dispose="return or destroy all protected information",
    keep="retain a single file copy with its counsel",
    prefix="Despite Section 8",
    holder="Ash",
):
    order = f"Ash must {dispose}."
    confirm = "Ash must confirm compliance in writing."
    condition = "while required by law"
    permission = f"{holder} may {keep} {condition}."
    rule = f"{prefix}, {permission}"
    text = f"Agreement between Ash and Elm.\n8. {order} {confirm}\n9. {rule}"
    start, end = at(text, "Section 8")
    return build_graph(
        Facts(
            doc="archive",
            text=text,
            parties=(party(text, "a", "Ash"), party(text, "e", "Elm")),
            clauses=(clause(text, "8", f"8. {order} {confirm}"), clause(text, "9", f"9. {rule}")),
            references=(Reference(id="ref", start=start, end=end, targets=("c8",)),),
            norms=(
                norm(text, "duty", order, bearer="Ash", action=dispose),
                norm(
                    text, "confirm", confirm, bearer="Ash", action="confirm compliance in writing"
                ),
                norm(
                    text,
                    "copy",
                    permission,
                    kind="permission",
                    bearer=holder,
                    action=keep,
                    conditions=(condition,),
                ),
            ),
        )
    )


@pytest.mark.parametrize(
    "question",
    [
        "Can our lawyers keep one archive copy?",
        "Do we need to destroy the legal department's copy too?",
        "Must we return the copy held by our lawyers?",
        "Must we delete counsel's file copy?",
        "Can Ash retain an archival copy in its legal department?",
        "Do we have to destroy the legal file copy as well?",
        "May we keep the copy in our legal files?",
        "What about the copy kept by our attorneys? Do we need to destroy it?",
    ],
)
def test_specific_retention_permission_qualifies_the_cited_disposal_duty(question):
    graph = retention()
    answer = ask(graph, question, asked_by="a")
    assert [m.duty for m in answer.matches] == ["duty", "copy"]
    assert answer.matches[1].conditions[0].text == "while required by law"
    assert any("who may keep" in note for note in answer.matches[0].notes)
    assert answer.query.party == "a"
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    assert [m.duty for m in find(graph, replace(answer.query, clause="8")).matches] == ["duty"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"prefix": "Notwithstanding Section 8"}, ["duty", "copy"]),
        ({"prefix": "As described in Section 8"}, ["copy"]),
        ({"dispose": "return all confidential information"}, ["copy"]),
        ({"dispose": "destroy all laboratory samples"}, ["copy"]),
        ({"keep": "retain an archive copy of the invoices"}, []),
        ({"keep": "retain an archive copy in its marketing department"}, []),
        ({"holder": "Elm"}, []),
    ],
)
def test_link_only_an_explicit_exception_to_the_same_partys_relevant_duty(change, expected):
    graph = retention(**change)
    answer = ask(graph, "Must we destroy the copy in our legal files?", asked_by="a")
    assert [m.duty for m in answer.matches] == expected


def test_keep_an_express_duty_to_destroy_the_copy_itself():
    graph = retention(dispose="destroy the copy held by its lawyers", keep="keep the receipts")
    answer = ask(graph, "Must Ash destroy the legal copy?")
    assert [m.duty for m in answer.matches] == ["duty"]
