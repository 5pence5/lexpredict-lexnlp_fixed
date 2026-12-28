# SPDX-License-Identifier: MIT
"""Signature defaults must identify both the signer and the document."""

from dataclasses import replace

import pytest

from lexnext import Document, extract
from lexnext.graph import ask, build_graph, describe, facts_from_result

from .test_duty_terms import saved
from .test_graph_links import contract, duty

DOCUMENTS = {
    "agreement": "sign this Agreement",
    "annex": "sign an annex to this Agreement",
    "a": "sign Annex A",
    "b": "sign Annex B",
    "change": "sign a contract amendment",
    "one": "sign Schedule 1",
    "two": "execute Schedule 2",
    "copy": "send the signed agreement",
    "work": "execute work under this Agreement",
}


def signing(event, *, documents=DOCUMENTS, clip=False, tagged=True):
    commands = [duty(k, f"Pike must {a}", "Pike", action=a) for k, a in documents.items()]
    remedy = f"{event}, Orla may suspend the service"
    text = ". ".join([*(c[1] for c in commands), remedy]) + "."
    if tagged:
        commands.append(
            duty(
                "hold",
                remedy,
                "Orla",
                kind="permission",
                action="suspend the service",
                conditions=[event[:-2] if clip else event],
            )
        )
    return saved(contract(text, commands))


def sources(graph):
    links = {e.source for e in graph.into("hold", "on_breach")}
    answers = {
        node.id
        for node in graph.nodes("duty")
        if node.id != "hold"
        and any("suspend" in c.quote.text for c in describe(graph, node.id).consequences)
    }
    return links, answers


@pytest.mark.parametrize(
    ("event", "target"),
    [
        ("If Pike fails to sign the agreement", "agreement"),
        ("If Pike does not execute the contract", "agreement"),
        ("If Pike fails to execute and deliver this Agreement", "agreement"),
        ("If Pike fails to sign a contract amendment", "change"),
        ("If Pike fails to sign an annex", "annex"),
        ("If Pike fails to sign Annex A", "a"),
        ("If Pike has not signed Annex B", "b"),
        ("If Pike fails to sign Schedule 1", "one"),
        ("When Pike has not executed Schedule 2", "two"),
        ("If Pike fails to execute work under the Agreement", "work"),
    ],
)
def test_direct_failure_keeps_only_the_signed_object(event, target):
    graph = signing(event)
    assert sources(graph) == ({target}, {target})
    if "and deliver" in event:
        (edge,) = graph.into("hold", "on_breach")
        assert not edge.attrs["certain"]
        assert not describe(graph, target).consequences[0].stated


@pytest.mark.parametrize(
    "event",
    [
        "If Pike reports that Orla fails to sign this Agreement",
        "If Orla fails to sign the Agreement",
        "If Pike signs the contract",
        "If Pike fails to sign the deed",
        "If Pike fails to sign Annex C",
        "If Pike fails to execute the order",
        "If Pike fails to sign the agreement and Annex B",
        "If Pike fails to sign Annex A or B",
        "Unless Pike fails to sign the agreement",
    ],
)
def test_no_association_from_nested_other_or_conditional_signatures(event):
    assert sources(signing(event)) == (set(), set())


@pytest.mark.parametrize("tagged", [False, True])
def test_even_a_sole_signature_cannot_replace_a_missed_amendment(tagged):
    graph = signing(
        "If Pike fails to sign the amendment",
        documents={"agreement": "sign this Agreement"},
        tagged=tagged,
    )
    assert not graph.out("agreement", "on_breach")
    assert not describe(graph, "agreement").consequences


def test_a_clipped_condition_cannot_reassign_annex_b_to_a_generic_annex():
    graph = signing(
        "If Pike fails to sign Annex B", documents={"annex": "sign the annex"}, clip=True
    )
    assert sources(graph) == (set(), set())


def test_two_signature_commands_leave_the_trigger_ambiguous():
    graph = signing(
        "If Pike fails to sign the agreement",
        documents={"first": "sign this Agreement", "second": "execute the contract"},
    )
    assert sources(graph) == (set(), set())


def test_a_clipped_action_does_not_confuse_an_amendment_with_a_contract():
    notice = "If Pike fails to sign the contract"
    levy = f"{notice}, Orla may suspend service"
    action = "Pike must sign the contract amendment"
    facts = contract(
        f"{action}. {levy}.",
        [
            duty("change", action, "Pike", action="sign the contract"),
            duty("hold", levy, "Orla", kind="permission", conditions=[notice]),
        ],
    )
    assert sources(saved(facts)) == (set(), set())


def test_a_condition_cannot_reach_back_across_a_new_numbered_item():
    event = "If Pike fails to sign Annex A"
    before = f"Pike must sign Annex B.\n1.4 {event}"
    facts = contract(
        f"Pike must sign Annex A. {before}, Orla may suspend service.",
        [
            duty("a", "Pike must sign Annex A", "Pike", action="sign Annex A"),
            duty("b", before, "Pike", action="sign Annex B.\n1.4", conditions=[event]),
        ],
    )
    assert not saved(facts).into("b", "on_breach")


def test_a_signed_schedule_can_be_a_cross_reference_without_being_the_duty_location():
    source = "Pike shall sign Schedule 2"
    schedule = "Schedule 2. Pike must keep records."
    event = "If Pike fails to sign Schedule 2"
    remedy = f"{event}, Orla may suspend service"
    text = f"1 {source}. {schedule} 3 {remedy}."
    facts = contract(
        text,
        [
            duty("sign", source, "Pike", action="sign Schedule 2"),
            duty("records", "Pike must keep records", "Pike", action="keep records"),
            duty("hold", remedy, "Orla", kind="permission", conditions=[event]),
        ],
        clauses=[("1", f"1 {source}."), ("2", schedule), ("3", f"3 {remedy}.")],
        refs=[("Schedule 2", "c2")],
    )
    # The last mention of the schedule occurs in the trigger.
    start = facts.text.rindex("Schedule 2")
    citation = replace(facts.references[0], start=start, end=start + len("Schedule 2"))
    graph = saved(replace(facts, references=(citation,)))
    assert sources(graph) == ({"sign"}, {"sign"})


def test_short_party_name_and_lettered_annex_survive_raw_extraction():
    text = """This Agreement is between Pike Limited (the "Client") and Orla Limited (the "Bank").

1. Documents
1.1 Pike must sign this Agreement.
1.2 Pike must sign Annex A by Monday.
1.3 Pike must sign Annex B by Friday.
1.4 If Pike fails to sign Annex A, Orla may suspend service."""
    facts = facts_from_result(extract(Document(text), locale="en"))
    graph = build_graph(facts)
    (link,) = graph.edges("on_breach")
    assert "sign Annex A" in graph.quote(graph.node(link.source).spans[0])
    assert "suspend service" in graph.quote(graph.node(link.target).spans[0])


@pytest.mark.parametrize(
    "ending",
    [
        " or Annex B",
        " and sign Annex B",
        " and/or B",
        " or B by Friday",
        " " * 120 + "or Annex B",
        " or " + " " * 120 + "B",
        ", B and C",
        ", Annex B or Annex C",
    ],
)
@pytest.mark.parametrize("clip_condition", [True, False])
def test_a_clipped_list_cannot_commit_the_remedy_to_its_first_document(ending, clip_condition):
    instruction = "sign Annex A"
    event = "If Pike fails to sign Annex A"
    source = "Pike must " + instruction + ("" if clip_condition else ending)
    remedy = event + (ending if clip_condition else "") + ", Orla may suspend service"
    facts = contract(
        f"{source}. {remedy}.",
        [
            duty("sign", source, "Pike", action=instruction),
            duty("hold", remedy, "Orla", kind="permission", conditions=[event]),
        ],
    )
    assert sources(saved(facts)) == (set(), set())


def test_a_later_request_to_sign_two_other_documents_does_not_change_this_one():
    action = "sign Annex A"
    source = f"Pike must {action}"
    event = "If Pike fails to sign Annex A"
    remedy = f"{event}, Orla may suspend service"
    facts = contract(
        f"{source}. Sign Annex B or C. {remedy}. Sign this agreement or an annex.",
        [
            duty("sign", source, "Pike", action=action),
            duty("hold", remedy, "Orla", kind="permission", conditions=[event]),
        ],
    )
    assert sources(saved(facts)) == ({"sign"}, {"sign"})


@pytest.mark.parametrize(
    ("event", "rest", "item"),
    [
        ("If Pike fails to sign Annex A", " or B", "Annex A"),
        ("If Pike fails to sign Annex A", " and Annex B", "Annex A"),
        ("If Pike fails to sign the contract", " amendment", "the contract"),
        ("If Pike fails to sign Schedule 2", ".1", "Schedule 2"),
    ],
)
def test_an_unlinked_remedy_still_needs_the_complete_condition(event, rest, item):
    for suffix in ("", rest):
        remedy = f"{event}{suffix}, Orla may suspend service"
        graph = saved(
            contract(
                f"{remedy}.",
                [duty("hold", remedy, "Orla", kind="permission", conditions=[event])],
            )
        )
        for question in (
            f"What if Pike fails to sign {item}?",
            f"Who may suspend service if Pike fails to sign {item}?",
        ):
            answer = ask(graph, question)
            assert [m.duty for m in answer.matches] == ([] if suffix else ["hold"])
            assert not answer.unnamed
