# SPDX-License-Identifier: MIT
"""A defined officer can have a duty without joining the contracting sides."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import build_graph, facts_from_result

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
