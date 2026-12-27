# SPDX-License-Identifier: MIT
"""A missing enclosure does not imply a breach of a duty to store or check it."""

from dataclasses import asdict, replace

import pytest

from lexnext.graph import Facts, Query, ask, build_graph, find, read_question

from .helpers import clause, norm, party

_PACK = "pack the goods in foam"
_DOC = "enclose a certificate of origin with each shipment"
_FAIL = "If a shipment arrives without its certificate of origin"


def sale(*rows, trigger=None, separate=False):
    text = "This contract binds Vale and Dune."
    norms = []
    clauses = []
    for number, (key, name, action) in enumerate(rows, 1):
        exempt = key.startswith("except")
        quote = f"{name} {'need not' if exempt else 'shall'} {action}."
        text += " " + quote
        norms.append(
            norm(
                text,
                key,
                quote,
                bearer=name,
                action=action,
                kind="exemption" if exempt else "obligation",
            )
        )
        if separate:
            clauses.append(clause(text, str(number), quote))
    if trigger:
        quote = f"{trigger}, Dune may refuse delivery."
        text += " " + quote
        norms.append(
            norm(
                text,
                "refuse",
                quote,
                bearer="Dune",
                kind="permission",
                action="refuse delivery",
                conditions=(trigger,),
            )
        )
    return build_graph(
        Facts(
            doc="goods",
            text=text,
            parties=(party(text, "v", "Vale"), party(text, "d", "Dune")),
            norms=tuple(norms),
            clauses=tuple(clauses) if separate else (clause(text, "1", text),),
        )
    )


@pytest.fixture(scope="module")
def shipments():
    return sale(
        ("pack", "Vale", _PACK),
        ("origin", "Vale", _DOC),
        ("archive", "Vale", "retain all certificates of origin"),
        ("slip", "Vale", "include a packing slip in every shipment"),
        ("test", "Vale", "attach a test report to each delivery"),
        ("spare", "Vale", "pack the files for storage"),
        ("return", "Dune", "pack the goods for return"),
        ("check", "Dune", "inspect every shipment and check the certificate of origin"),
        ("except", "Vale", "enclose a certificate of origin for replacement shipments"),
        ("except-other", "Dune", "enclose a certificate of origin for returned shipments"),
        trigger=_FAIL,
    )


@pytest.mark.parametrize(
    ("question", "duties"),
    [
        ("What if Vale forgets the origin certificate?", ["origin"]),
        ("If we leave out the certificate of origin, what follows?", ["origin"]),
        ("What if Vale ships without the origin cert?", ["origin"]),
        ("What if the shipment is missing its origin certificate?", ["origin"]),
        ("What happens if a shipment arrives without the certificate of origin?", ["origin"]),
        (
            "Will forgetting the origin cert cost us money? What about inadequate packaging?",
            ["pack", "origin"],
        ),
        (
            "What if Vale omits the origin certificate? What if the goods are badly packed?",
            ["pack", "origin"],
        ),
        (
            "What if we fail to pack the goods and enclose the origin certificate?",
            ["pack", "origin"],
        ),
        ("What if Vale packages the goods poorly?", ["pack"]),
        ("What happens if Vale forgets the packing slip?", ["slip"]),
        ("What if Vale omits the packing slip? What about poor packing?", ["pack", "slip"]),
        ("What if we forget to include the test report with a shipment?", ["test"]),
    ],
)
def test_separate_the_missing_document_from_the_packing_question(shipments, question, duties):
    answer = ask(shipments, question, asked_by="v")
    assert answer.query == read_question(shipments, question, asked_by="v")
    assert find(shipments, Query(**asdict(answer.query))) == answer
    assert find(shipments, Query.from_json(answer.query.to_json())) == answer
    assert [m.duty for m in answer.matches] == duties
    for match in answer.matches:
        remedies = [c.duty for c in match.consequences]
        if match.duty == "origin":
            assert "refuse" in remedies
            assert any("replacement shipments" in note for note in match.notes)
            assert not any("returned shipments" in note for note in match.notes)
        else:
            assert "refuse" not in remedies


@pytest.mark.parametrize(
    "question",
    [
        "What happens if the shipment is missing a calibration certificate?",
        "What happens if we omit the shipping certificate?",
        "What if we forget the packing certificate? What about poor packing?",
        "What if a shipment arrives without the inspection report?",
        "What if Dune leaves out the origin certificate?",
        "What if Vale does not forget the origin certificate?",
        "What if Vale has not failed to pack the goods?",
        "What if Green forgot the origin certificate?",
    ],
)
def test_missing_item_wrong_actor_or_negated_failure(shipments, question):
    answer = ask(shipments, question, asked_by="v")
    assert not answer.matches
    assert not answer.unnamed
    assert answer == find(shipments, answer.query)


@pytest.mark.parametrize(("name", "separate"), [("Vale", True), ("Dune", False)])
def test_a_follow_up_does_not_borrow_a_different_packing_task(name, separate):
    graph = sale(("pack", name, _PACK), ("origin", "Vale", _DOC), separate=separate)
    answer = ask(graph, "What if we forget the origin certificate? What about bad packing?")
    assert [m.duty for m in answer.matches] == ["origin"]


@pytest.mark.parametrize(
    ("trigger", "wanted"),
    [
        (_FAIL, True),
        ("If Vale fails to include the origin certificate in the shipment", True),
        ("If Vale fails to check the certificate of origin before shipment", False),
        ("If a shipment arrives without an insurance certificate", False),
        ("If a shipment arrives without the origin certificate records", False),
        ("If Vale fails to include a certificate of origin in its application", False),
    ],
)
def test_an_unlinked_trigger_must_name_the_missing_document(trigger, wanted):
    graph = sale(trigger=trigger)
    answer = ask(graph, "What if Vale forgets the origin certificate?")
    assert [m.duty for m in answer.matches] == (["refuse"] if wanted else [])


def test_other_questions_and_a_changed_search_keep_their_own_limits(shipments):
    graph = sale(("file", "Vale", "include a test report in the application"))
    answer = ask(graph, "What if Vale fails to include the test report in the application?")
    assert [m.duty for m in answer.matches] == ["file"]
    assert not ask(graph, "What if Vale forgets to attach the test report to the shipment?")
    query = read_question(shipments, "What if Vale forgets the origin certificate?")
    assert not find(shipments, replace(query, party="d"))
    assert not find(shipments, replace(query, kinds=frozenset({"permission"})))
    changed = replace(query, topic=frozenset({"retain", "origin"}))
    assert [m.duty for m in find(shipments, changed).matches] == ["archive"]


def test_an_exemption_stops_applying_when_its_actor_is_removed():
    graph = sale(
        ("main", "Vale", _DOC),
        ("except", "Vale", "enclose a certificate of origin for sample shipments"),
    )
    query = read_question(graph, "What if Vale forgets the certificate of origin?")
    assert any("sample shipments" in note for note in find(graph, query).matches[0].notes)
    graph.drop_edges("except", "bound")
    assert not find(graph, query).matches[0].notes


@pytest.mark.parametrize(
    ("action", "question"),
    [
        (_DOC, "What if Vale forgets the certificate of origin?"),
        (_PACK, "What if Vale fails to pack the goods?"),
        ("inspect the motors", "What if Vale does not inspect the motors?"),
    ],
)
def test_a_conditional_duty_can_itself_be_missed(action, question):
    first = "Vale must replace the packaging."
    condition = "If Vale does not replace the packaging"
    second = f"{condition}, Vale must {action}."
    text = f"{first} {second}"
    graph = build_graph(
        Facts(
            doc="shipping",
            text=text,
            parties=(party(text, "v", "Vale"),),
            norms=(
                norm(text, "replace", first, action="replace the packaging", bearer="Vale"),
                norm(text, "next", second, action=action, bearer="Vale", conditions=(condition,)),
            ),
        )
    )
    assert [edge.source for edge in graph.into("next", "on_breach")] == ["replace"]
    answer = ask(graph, question)
    assert [m.duty for m in answer.matches] == ["next"]
    assert answer.matches[0].conditions[0].text == condition
