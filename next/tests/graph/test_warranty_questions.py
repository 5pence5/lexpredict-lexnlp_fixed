# SPDX-License-Identifier: MIT
"""A damaged product prompts a search for the warranty and actual repair terms."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Query,
    Span,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import at
from .test_graph_links import contract, duty

_PROMISE = "Pike warrants that the kiln doors will be free from defects in manufacture for one year"
_IF = "If the kiln doors fail to meet the warranty in Section 2"
_CURE = "repair or replace them"
_CLAIM = "Pike shall indemnify Orla against losses arising from a defect in the kiln doors"
_FAULT = "A kiln door cracked after two years. Who has to fix it and how fast?"


def pottery(*, cure=_CURE, action=True, promise=_PROMISE):
    repair = f"{_IF}, Pike shall {cure} within ten days after notice"
    entries = [
        duty("promise", promise, "Pike"),
        duty("repair", repair, "Pike", conditions=[_IF], **({"action": cure} if action else {})),
        duty("claims", _CLAIM, "Pike"),
        duty("inspection", "Orla shall inspect the kiln doors for defects", "Orla"),
        duty(
            "other",
            "Orla shall replace defective kiln hinges",
            "Orla",
            action="replace defective kiln hinges",
        ),
    ]
    clauses = [(str(i), f"{i}. {s}.") for i, (_, s, _) in enumerate(entries, 2)]
    f = contract(
        "\n".join(s for _, s in clauses),
        entries,
        clauses=clauses,
        refs=[("Section 2", "c2")],
    )
    return build_graph(f)


@pytest.mark.parametrize("action", [False, True])
@pytest.mark.parametrize(
    "question",
    [
        _FAULT,
        "The kiln doors are broken. Who must fix them?",
        "If a kiln door is defective, who must replace it?",
        "Our kiln door stopped working. How quickly must Pike repair it?",
        "Who is required to replace a damaged kiln door?",
        "A door has failed. Who is responsible for repairing it?",
    ],
)
def test_the_fault_search_keeps_the_repair_with_its_warranty(action, question):
    g = pottery(action=action)
    answer = ask(g, question)
    assert not answer.unnamed
    assert {m.duty for m in answer.matches} == {"promise", "repair"}
    assert all(m.who == ("Pike Ltd",) for m in answer.matches)
    assert all(g.quote(m.quote.span) == m.quote.text for m in answer.matches)
    repair = next(m for m in answer.matches if m.duty == "repair")
    assert any("choice" in n for n in repair.notes)
    assert any("coverage" in n for n in repair.notes)
    assert answer.query.within is None
    assert read_question(g, question) == answer.query
    assert (
        find(ContractGraph.from_json(g.to_json()), Query.from_json(answer.query.to_json()))
        == answer
    )


@pytest.mark.parametrize(
    ("question", "ids"),
    [
        ("A kiln door broke. How quickly must Orla replace it?", []),
        ("A kiln door broke. How quickly must Willow replace it?", []),
        ("A kiln door broke. How quickly must we replace it?", []),
        ("A kiln broke. Who must replace it?", []),
        ("An oven door broke. Who must repair it?", []),
        ("Who must fix a defective hinge?", ["other"]),
        ("Who must repair a defective hinge?", []),
        ("A kiln door cracked. Who must indemnify Orla?", ["claims"]),
        ("A kiln door cracked. Who must indemnify Pike?", []),
        ("A kiln door cracked. Who must indemnify Elm?", []),
        ("A kiln hinge cracked. Who must indemnify Orla?", []),
    ],
)
def test_require_the_right_object_action_and_beneficiary(question, ids):
    answer = ask(pottery(), question)
    assert [m.duty for m in answer.matches] == ids
    assert not answer.unnamed


@pytest.mark.parametrize("show_remedies", [False, True])
def test_the_speaker_can_be_the_repairer_or_the_protected_party(show_remedies):
    g = pottery()
    ask_about = "A kiln door broke. How fast must we repair it?"
    maker = ask(g, ask_about, asked_by="p", show_remedies=show_remedies)
    assert {m.duty for m in maker.matches} == {"promise", "repair"}
    assert not ask(g, ask_about, asked_by="o").matches
    claim = "A door failed. Who must indemnify us?"
    answer = ask(g, claim, asked_by="o", show_remedies=show_remedies)
    (match,) = answer.matches
    assert match.duty == "claims"
    assert match.who == ("Pike Ltd",)
    assert any("claim" in n for n in match.notes)
    assert not ask(g, claim, asked_by="p").matches
    assert not ask(g, claim).matches


@pytest.mark.parametrize("cure", ["replace the kiln hinges", "inspect them", "not repair them"])
def test_a_citation_does_not_make_an_unrelated_action_a_repair(cure):
    assert not ask(pottery(cure=cure), _FAULT).matches


def test_the_warranty_is_not_itself_a_repair_deadline():
    g = pottery()
    question = read_question(g, _FAULT)
    for number, expected in [("2", "promise"), ("3", "repair")]:
        (match,) = find(g, replace(question, clause=number)).matches
        assert match.duty == expected
        (same,) = find(g, replace(question, passages=(match.quote.span,))).matches
        assert same == match
    clipped = Span("d", *at(g.documents["d"], _CURE))
    assert not find(g, replace(question, passages=(clipped,))).matches
    assert not find(g, replace(question, kinds=frozenset({"permission"}))).matches


def test_action_specific_requests_respect_the_choice_in_the_contract():
    g = pottery(cure="replace them")
    assert not ask(g, "Who must repair a defective kiln door?").matches
    answer = ask(g, "Who must replace a defective kiln door?")
    assert {m.duty for m in answer.matches} == {"promise", "repair"}
    assert all("choice" not in n for m in answer.matches for n in m.notes)


@pytest.mark.parametrize(
    "promise",
    [
        _PROMISE.replace("warrants", "does not warrant"),
        _PROMISE.replace("kiln doors", "hinges"),
        _PROMISE.replace("free from defects", "free from defects except cracks"),
    ],
)
def test_the_pronoun_requires_one_positive_warranty_on_the_product(promise):
    assert not ask(pottery(promise=promise), _FAULT).matches


_RAW = """EQUIPMENT AGREEMENT
This Agreement is made between Willow Works Inc. ("Supplier") and Tern LLC ("Buyer").

1. "Units" means the copper batteries and valve housings described in Appendix B.
2. The Supplier warrants that the Units will be free from defects in workmanship for one year.
3. If the Units do not meet the warranty in Section 2, the Supplier shall repair or replace
them within six days after notice.
4. The Buyer shall check the Units for visible defects within two days.
5. The Supplier shall indemnify the Buyer against claims caused by a defect in the Units.
6. The Buyer shall repair defective wheels within seven days.
"""


@pytest.fixture(scope="module")
def raw():
    result = extract(_RAW, locale="en")
    return build_graph(facts_from_result(result)), FactPicker(result)


def test_the_issuer_need_not_be_the_repairer():
    text = _RAW.replace("the Supplier shall repair", "the Buyer shall repair")
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    question = "A battery failed. How quickly must the {} repair it?"
    assert not ask(graph, question.format("Supplier")).matches
    (m,) = ask(graph, question.format("Buyer")).matches
    assert m.who == ("Tern LLC",)
    assert m.quote.clause == "3"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Units do not meet", "wheels do not meet"),
        ("repair or replace\nthem", "repair or replace the wheels"),
        ("shall repair or replace", "may repair or replace"),
        ("shall repair or replace", "need not repair or replace"),
        ("2. The Supplier", '1.1 "Units" means the wheels.\n2. The Supplier'),
        ("copper batteries and valve housings", "housings only, excluding batteries"),
    ],
)
def test_a_citation_alone_cannot_establish_a_repair_duty(before, after):
    assert before in _RAW
    text = _RAW.replace(before, after)
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    answer = ask(graph, "A battery failed. Who must fix it?")
    assert not answer.matches
    assert not answer.unnamed


def test_defending_a_party_and_indemnifying_it_are_separate_actions():
    text = _RAW.replace("shall indemnify", "shall defend the Buyer and indemnify")
    graph = build_graph(facts_from_result(extract(text, locale="en")))
    (m,) = ask(graph, "A battery broke. Who must indemnify the Buyer?").matches
    assert m.quote.clause == "5"
    assert graph.node(m.duty).label.lower().startswith("indemnify")


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("A battery failed after three years. Who has to sort it out?", ["2", "3"]),
        ("A valve housing has cracked. Who must replace it?", ["2", "3"]),
        ("Who must repair a faulty wheel?", ["6"]),
        ("Who must replace a faulty wheel?", []),
        ("Who must repair a faulty valve?", []),
        ("Who must fix a defective copper housing?", []),
        ("A battery failed. Who must indemnify the Buyer?", ["5"]),
        ("A battery failed. Who must indemnify the Supplier?", []),
        ("A battery failed. Who must indemnify the Installer?", []),
    ],
)
def test_defined_products_and_passages_are_consistent(raw, question, clauses):
    g, picker = raw
    answer = ask(g, question)
    assert sorted(m.quote.clause for m in answer.matches) == clauses
    assert sorted(p.clause for p in picker.choose(question)) == clauses
    if "3" in clauses:
        repair = next(m for m in answer.matches if m.quote.clause == "3")
        assert any("six days" in q.text for q in repair.deadlines)
