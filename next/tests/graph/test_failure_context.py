# SPDX-License-Identifier: MIT
"""A shared definition and clause heading can make different duties sound alike."""

from dataclasses import replace

import pytest

from lexnext.graph import Clause, Edge, Facts, Term, ask, build_graph, find, read_question

from .helpers import at, norm, party


@pytest.fixture(scope="module")
def dispatch():
    definition = "“Goods” means ceramic vials."
    duties = (
        ("send", "shall deliver the Goods to Pike"),
        ("pack", "shall pack the Goods securely"),
        ("inspect", "shall inspect the Goods"),
    )
    remedies = (
        ("cancel", "may cancel the order"),
        ("replace", "may demand replacement"),
        ("charge", "may charge a fee"),
    )
    text = (
        definition
        + "\n2. DELIVERY\n"
        + " ".join(f"Orla {act}." for _, act in duties)
        + "\n3. REMEDIES\n"
        + " ".join(f"Pike {act}." for _, act in remedies)
    )
    graph = build_graph(
        Facts(
            doc="dispatch",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            clauses=(
                Clause(
                    id="dispatch",
                    label="2",
                    heading="Delivery",
                    start=text.index("2. DELIVERY"),
                    end=text.index("3. REMEDIES"),
                ),
            ),
            terms=(
                Term(
                    id="t",
                    term="Goods",
                    start=0,
                    end=len(definition),
                    uses=tuple(at(text, "Goods", text.index(act)) for _, act in duties),
                ),
            ),
            norms=(
                *(norm(text, key, f"Orla {act}.", bearer="Orla") for key, act in duties),
                *(
                    norm(text, key, f"Pike {act}.", bearer="Pike", kind="permission")
                    for key, act in remedies
                ),
            ),
        )
    )
    for (source, _), (target, _) in zip(duties, remedies, strict=True):
        graph.add_edge(
            Edge(
                source, target, "on_breach", "names_duty", attrs={"scope": "duty", "certain": True}
            )
        )
    return graph


@pytest.mark.parametrize(
    ("failure", "expected", "remedy"),
    [
        ("ships the vials late", "send", "cancel"),
        ("delivers the vials late", "send", "cancel"),
        ("fails to inspect the vials", "inspect", "charge"),
        ("fails to pack the vials", "pack", "replace"),
    ],
)
def test_a_stronger_match_to_a_specific_failure_keeps_its_own_remedy(
    dispatch, failure, expected, remedy
):
    question = f"What happens if Orla {failure}?"
    answer = ask(dispatch, question)
    assert find(dispatch, answer.query) == answer
    (duty,) = answer.matches
    assert duty.duty == expected
    assert [c.duty for c in duty.consequences] == [remedy]


def test_a_general_topic_search_still_uses_headings_and_defined_terms(dispatch):
    query = read_question(dispatch, "What happens if Orla ships the vials late?")
    search = replace(query, consequences=False)
    assert [m.duty for m in find(dispatch, search).matches] == ["send", "pack", "inspect"]
    search = replace(query, topic=frozenset({"vial"}))
    assert [m.duty for m in find(dispatch, search).matches] == ["send", "pack", "inspect"]
