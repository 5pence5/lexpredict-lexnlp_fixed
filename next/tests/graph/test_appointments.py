# SPDX-License-Identifier: MIT
"""A defined officer can have a duty without joining the contracting sides."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Facts, Query, ask, build_graph, facts_from_result, find
from lexnext.graph.model import Edge
from lexnext.graph.who import Parties
from lexnext.graph.words import content

from .test_read_result import Builder, Named, Record

_HEADER = 'This Agreement is between Orla Limited ("Orla") and Pike Limited ("Pike"). '
_CLAUSE = 'The Project shall be managed by Orla\u2019s Senior Director (the "Project Manager")'
_SUBJECT = "The Orla Project Manager"
_REPORT = "The Project Manager shall send the plans"


def _agreement(
    clause=_CLAUSE,
    *,
    title="Project Manager",
    subject=_SUBJECT,
    before="",
    after=".",
    tail="",
    kind="obligation",
    modal="must",
    declarations=True,
):
    duty = f"{subject} {modal} inspect the valves"
    b = Builder(
        f"{_HEADER}{before}{clause}{after} {duty}. {_REPORT}. Each party shall retain records. "
        "Both of the first two parties must keep accounts. The other party must reply. "
        f"Orla shall pay Pike. {tail}"
    )
    b.add("party", "Orla Limited", Record("Orla Limited", ("Orla",)))
    b.add("party", "Pike Limited", Record("Pike Limited", ("Pike",)))
    if declarations:
        b.add("term.definition", clause, Named(title))
    b.add(kind, duty, actor=subject, action="inspect the valves")
    b.add("obligation", _REPORT, actor="The Project Manager", action="send the plans")
    b.add("obligation", "Each party shall retain records", actor="Each party")
    b.add(
        "obligation",
        "Both of the first two parties must keep accounts",
        actor="Both of the first two parties",
    )
    b.add("obligation", "Orla shall pay Pike", actor="Orla", action="pay Pike")
    return b


@pytest.mark.parametrize(
    ("clause", "after", "kind", "modal"),
    [
        (_CLAUSE, ".", "obligation", "must"),
        (
            "The Project is supervised by Orla's Senior Director (“Project Manager”)",
            " as identified in Schedule A.",
            "prohibition",
            "shall not",
        ),
        (_CLAUSE.replace("shall", "will"), ".", "obligation", "will"),
    ],
)
def test_the_office_and_its_evidence_survive_storage_without_changing_signers(
    clause, after, kind, modal
):
    b = _agreement(clause, after=after, kind=kind, modal=modal)
    facts = b.facts()
    assert Facts.from_json(facts.to_json()) == facts
    orla, pike, officer = facts.parties
    inspect, send, retain, accounts, pay = sorted(facts.norms, key=lambda item: item.start)
    assert officer.rule == "graph.appointment"
    assert officer.name == "Project Manager"
    assert officer.mentions == (inspect.bearer, send.bearer)
    people = Parties(facts)
    assert people.ids == (orla.id, pike.id)
    assert people.lookup("Orla") == orla.id
    assert people.lookup("Project Manager") == people.lookup("Orla Project Manager") == officer.id
    assert people.lookup("Manager") is None
    assert people.resolve(b.at("The other party"), [inspect.bearer]).parties == ()
    assert people.resolve(b.at("The other party"), [pay.bearer]).parties == (pike.id,)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert graph.node(officer.id).attrs["contracting"] is False
    assert [n.id for n in graph.targets(facts.terms[0].id, "names")] == [officer.id]
    for duty in (inspect, send):
        (edge,) = graph.out(duty.id, "bound")
        assert edge.target == officer.id
        assert [graph.quote(s) for s in edge.evidence] == [
            b.text[slice(*duty.bearer)],
            clause,
        ]
    for duty in (retain, accounts):
        assert [e.target for e in graph.out(duty.id, "bound")] == [orla.id, pike.id]
    assert [e.target for e in graph.out(pay.id, "bound")] == [orla.id]
    assert [m.duty for m in find(graph, Query(officer.id)).matches] == [inspect.id, send.id]
    for name in ("Project Manager", "Orla Project Manager"):
        answer = ask(graph, f"What must the {name} do?")
        assert answer.query.party == officer.id
        assert find(graph, Query.from_json(answer.query.to_json())) == answer
    assert ask(graph, "What must the Project do?").query.party is None
    assert not ask(graph, "What must the Pike Project Manager do?").matches


@pytest.mark.parametrize(
    "options",
    [
        {"declarations": False},
        {"subject": "The Project Manager"},
        {"subject": "The Pike Project Manager"},
        {"kind": "permission", "modal": "may"},
        {"title": "Site Manager"},
        {"clause": _CLAUSE.replace("Orla", "Vega")},
        {"clause": _CLAUSE.replace("Senior Director", "former Director")},
        {"clause": _CLAUSE.replace("Senior Director", "Interim Director")},
        {"clause": _CLAUSE.replace("Senior Director", "Retired Director")},
        {"clause": _CLAUSE.replace("The Project", "The Site")},
        {"clause": _CLAUSE.replace("managed", "supported")},
        {"clause": _CLAUSE.replace("Orla\u2019s", "Orla\u2019s or Pike\u2019s")},
        {"clause": _CLAUSE.replace('Manager"', "Manager”")},
        {"before": "For example, "},
        {"before": "If the board agrees, "},
        {"before": "The Project Manager was previously named. "},
        {"before": "\nSchedule A\n1. "},
        {"before": "Schedule A. "},
        {"after": ", unless the Supplier objects."},
        {"after": " and Pike\u2019s investigator."},
        {"tail": "The Orla Project Manager is an additional party to this Agreement."},
        {"tail": "Pike's Director is also known as the Project Manager."},
        {"tail": "Pike will appoint a different Project Manager."},
        {"tail": "Orla may select a replacement for the Project Manager."},
        {"tail": "Orla may remove the Orla Project Manager."},
        {"tail": "Orla's Senior Director has resigned."},
        {"tail": "Signed by the Project Manager."},
        {"tail": "The Project Manager must file a report."},
    ],
)
def test_conditional_conflicting_or_unverified_roles_do_not_create_an_actor(options):
    assert len(_agreement(**options).facts().parties) == 2


@pytest.mark.parametrize(
    ("sentence", "tag"),
    [
        ("The Pike Project Manager must file the plans", "Project Manager"),
        ("The former Project Manager must send a copy", "Project Manager"),
        ("The Project Manager shall be replaced", "The Project Manager"),
        ("The Project Manager must  be appointed", "The Project Manager"),
        ("The Project Manager shall not be reappointed", "The Project Manager"),
        ("The Project Manager must resign", "The Project Manager"),
        ("The Project Manager shall sign the Agreement", "The Project Manager"),
        ("The Project Manager shall act as a party", "The Project Manager"),
        ("The Project Manager shall immediately step down", "The Project Manager"),
    ],
)
def test_even_a_tagged_duty_can_refer_to_a_different_holder(sentence, tag):
    b = _agreement(tail=sentence + ".")
    b.add("obligation", sentence, actor=tag)
    assert len(b.facts().parties) == 2


@pytest.mark.parametrize("conflict", ["Orla", "Project Manager", "Orla Project Manager"])
def test_a_second_possible_owner_or_a_registered_title_blocks_the_inference(conflict):
    b = _agreement()
    b.found[1] = replace(b.found[1], value=Record("Pike Limited", (conflict,)))
    assert len(b.facts().parties) == 2


def test_a_tagged_reference_to_an_existing_party_blocks_a_competing_appointment():
    b = _agreement()
    b.link("mention.refers_to", b.add("mention.party", "Orla Project Manager"), b.found[1].id)
    assert len(b.facts().parties) == 2


@pytest.mark.parametrize("everyone", ["All parties", "Each party", "The parties", "Both parties"])
def test_generic_duties_bind_the_same_signers_with_or_without_the_appointment(everyone):
    duty = f"{everyone} shall maintain insurance"
    for known in (True, False):
        b = _agreement(declarations=known, tail=duty + ".")
        action = b.add("obligation", duty, actor=everyone)
        facts = b.facts()
        assert len(facts.parties) == 2 + known
        graph = build_graph(facts)
        assert [e.target for e in graph.out(action, "bound")] == [p.id for p in facts.parties[:2]]


def test_a_duplicate_definition_or_an_existing_record_id_blocks_the_inference():
    b = _agreement()
    b.add("term.definition", _CLAUSE, Named("Project Manager"))
    assert len(b.facts().parties) == 2
    b = _agreement()
    b.found[0] = replace(b.found[0], id=f"appointment-{b.at(_CLAUSE)[0]}")
    assert len(b.facts().parties) == 2


def test_two_signers_can_still_owe_one_another_but_the_employee_is_not_a_default_recipient():
    b = _agreement(
        tail="Pike shall pay each invoice. Orla may suspend work. Pike must insure. Grebe files."
    )
    invoice = b.add("obligation", "Pike shall pay each invoice", actor="Pike")
    stop = b.add("permission", "Orla may suspend work", actor="Orla")
    insure = b.add("obligation", "Pike must insure", actor="Pike")
    facts = b.facts()
    orla, _, employee = facts.parties
    graph = build_graph(facts)
    graph.add_edge(
        Edge(invoice, stop, "on_breach", "unpaid", attrs={"scope": "duty", "certain": True})
    )
    (match,) = ask(graph, "What if Pike fails to pay Orla?").matches
    assert match.duty == invoice
    assert "does not name the payee" in " ".join(match.notes)
    assert not ask(graph, "What if Pike fails to pay the Project Manager?").matches

    def possible_recipient(who, topic):
        return find(graph, Query(who, topic=content(topic), recipient_fallback="two_party"))

    assert [m.duty for m in possible_recipient(orla.id, "insure").matches] == [insure]
    assert not possible_recipient(employee.id, "insure").matches
    assert not possible_recipient(orla.id, "valves").matches

    # A third participant who might receive money still blocks guessing the payee.
    for kind in ("parties.contract", "graph.agency"):
        start, end = b.at("Grebe")
        extra = replace(orla, id="team", start=start, end=end, rule=kind, name="Grebe", aliases=())
        graph = build_graph(replace(facts, parties=(*facts.parties, extra)))
        graph.add_edge(
            Edge(invoice, stop, "on_breach", "unpaid", attrs={"scope": "duty", "certain": True})
        )
        assert not ask(graph, "What if Pike fails to pay Orla?").matches
        assert not possible_recipient(orla.id, "insure").matches


def test_the_raw_reader_finds_one_defined_title_and_keeps_its_employer_separate():
    text = (
        'This Agreement is between Ember Forest Exchange (the "EFX") and Lark Ltd '
        '(the "Supplier"). The Project shall be managed by EFX\u2019s Principal Investigator '
        '(the "Project Manager"). '
        "The EFX Project Manager shall send the plans to Lark. Each party must report delays."
    )
    result = extract(text, locale="en")
    original = result.to_json()
    facts = facts_from_result(result)
    assert result.to_json() == original
    left, right, officer = facts.parties
    assert officer.name == "Project Manager"
    graph = build_graph(facts)
    manage, send, report = facts.norms
    for act in (manage, send):
        assert [edge.target for edge in graph.out(act.id, "bound")] == [officer.id]
    assert [edge.target for edge in graph.out(report.id, "bound")] == [left.id, right.id]
    other = text + " The Supplier Project Manager must check the report."
    assert len(facts_from_result(extract(other, locale="en")).parties) == 2
