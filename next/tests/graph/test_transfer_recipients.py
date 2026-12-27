# SPDX-License-Identifier: MIT
"""Keep a transfer to one party separate from the same transfer to another."""

import pickle
from dataclasses import asdict, replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    FactPicker,
    Facts,
    Query,
    ask,
    build_graph,
    describe,
    find,
    read_question,
)
from lexnext.graph.query import BY_ITS_WORDS

from .helpers import clause, norm, party


def transfers(action="send the records to {}", *, condition="", omit=False, remedies=True):
    text = "Vale, Elm, Rowan and North are parties to this agreement.\n"
    norms = []
    clauses = []

    def add(key, bearer, act, trigger="", *, right=False):
        nonlocal text
        command = f"{bearer} {'may' if right else 'must'} {act}."
        quote = f"{trigger}, {command}" if trigger else command
        section = str(len(clauses) + 1)
        text += f"{section}. {quote}\n"
        clauses.append(clause(text, section, quote))
        named = norm(
            text,
            key,
            quote,
            bearer=bearer,
            action=act,
            kind="permission" if right else "obligation",
            conditions=(trigger,) if trigger else (),
        )
        norms.append(replace(named, action=None) if omit else named)

    add("one", "Vale", action.format("Elm"), condition)
    add("two", "Vale", action.format("Rowan"), condition)
    if remedies:
        add("stop", "Elm", "stop work", f"If Vale fails to {action.format('Elm')}", right=True)
        add(
            "end",
            "North",
            "end this agreement",
            f"If Vale does not {action.format('Rowan')}",
            right=True,
        )
    return Facts(
        doc="transfers",
        text=text,
        norms=tuple(norms),
        clauses=tuple(clauses),
        parties=(
            party(text, "v", "Vale", "Sender"),
            party(text, "e", "Elm", "Broker"),
            party(text, "r", "Rowan", "Buyer"),
            party(text, "n", "North", "Agent"),
        ),
    )


def replay(graph, question, *, asked_by=None, show_remedies=False):
    answer = ask(graph, question, asked_by=asked_by, show_remedies=show_remedies)
    query = read_question(graph, question, asked_by=asked_by, show_remedies=show_remedies)
    assert query == answer.query
    for saved in (
        Query.from_json(query.to_json()),
        Query.from_dict(asdict(query)),
        Query(**asdict(query)),
        pickle.loads(pickle.dumps(query)),
    ):
        assert answer == find(graph, saved)
    return answer


@pytest.mark.parametrize(
    "action",
    [
        "send the records to {}",
        "share the customer files with {}",
        "provide {} with the plans",
        "grant {} access",
        "give {} the keys",
        "issue a licence to {}",
        "submit the audit to {}",
        "transfer the shares to {}",
    ],
)
@pytest.mark.parametrize("omit", [False, True])
def test_omissions_match_the_recipient_in_the_trigger_even_when_the_remedy_belongs_to_another(
    action, omit
):
    facts = transfers(action, omit=omit)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert {(e.source, e.target) for e in graph.edges("on_breach")} == {
        ("one", "stop"),
        ("two", "end"),
    }
    for name, key, remedy in (("the Broker", "one", "stop"), ("Rowan", "two", "end")):
        event = action.format(name)
        answer = replay(graph, f"What if the Sender fails to {event}?")
        assert [m.duty for m in answer.matches] == [key]
        assert [c.duty for c in answer.matches[0].consequences] == [remedy]
        assert [m.duty for m in replay(graph, f"Must Vale {event}?").matches] == [key]


@pytest.mark.parametrize(
    "question",
    [
        "Who must send the records to the Broker?",
        "What must Vale send to Elm?",
        "When must the Sender send the records to Elm?",
        "Does Vale have to send Elm the records?",
        "What does the Sender have to send to us?",
    ],
)
def test_open_requests_and_pronouns_retain_the_direction(question):
    graph = build_graph(transfers())
    answer = replay(graph, question, asked_by="e", show_remedies=True)
    assert answer.query.to_dict()["receipt"] == ["to", "e"]
    assert [m.duty for m in answer.matches] == ["one"]
    assert [c.duty for c in answer.matches[0].consequences] == ["stop"]


def test_direction_recipient_and_item_must_all_agree():
    graph = build_graph(transfers())
    for question in (
        "Must Elm send the records to Vale?",
        "Must Vale send the records to North?",
        "Must Vale send the tickets to Elm?",
        "Must Vale forward the records to Elm?",
        "What can Elm do if Vale does not send the records to Rowan?",
    ):
        answer = replay(graph, question)
        assert not answer.matches
        assert not answer.unnamed
    answer = replay(graph, "What can North do if Vale fails to send the records to Rowan?")
    assert [m.duty for m in answer.matches] == ["two"]
    assert [c.duty for c in answer.matches[0].consequences] == ["end"]


def test_reciprocal_duties_do_not_swap_the_parties():
    facts = transfers(remedies=False)
    quote = "Elm must send the records to Vale."
    text = facts.text + quote
    reverse = norm(text, "back", quote, bearer="Elm", action="send the records to Vale")
    graph = build_graph(replace(facts, text=text, norms=(*facts.norms, reverse)))
    for sender, target, key in (("Vale", "Elm", "one"), ("Elm", "Vale", "back")):
        answer = replay(graph, f"Must {sender} send the records to {target}?")
        assert [m.duty for m in answer.matches] == [key]
        assert not replay(graph, f"Must {sender} send the records to {sender}?").matches


@pytest.mark.parametrize(
    "suffix",
    [
        "about a payment to Elm",
        "to Elm's representative",
        "if Rowan gives consent to Elm",
        "to Rowan after giving notice to Elm",
        "to Rowan and Elm",
    ],
)
def test_a_beneficiary_or_a_mention_elsewhere_cannot_prove_the_destination(suffix):
    facts = transfers(remedies=False)
    act = f"send the records {suffix}"
    quote = f"Vale must {act}."
    text = facts.text + quote
    duty = norm(text, "extra", quote, bearer="Vale", action=act, counterparties=("Elm",))
    graph = build_graph(replace(facts, text=text, norms=(duty,)))
    assert not replay(graph, "Must Vale send the records to Elm?").matches


def test_a_name_that_is_also_a_verb_does_not_hide_the_destination():
    facts = transfers()
    parties = tuple(replace(p, name="Post") if p.id == "v" else p for p in facts.parties)
    graph = build_graph(replace(facts, text=facts.text.replace("Vale", "Post"), parties=parties))
    assert [m.duty for m in replay(graph, "What must Post send to Elm?").matches] == ["one"]
    assert [e.target for e in graph.out("one", "on_breach")] == ["stop"]


def test_a_destination_immediately_after_the_action_is_still_inside_the_duty():
    facts = transfers()
    units = tuple(
        replace(n, action=(n.action[0], n.action[0] + len("send the records")))
        if n.id in {"one", "two"}
        else n
        for n in facts.norms
    )
    graph = build_graph(replace(facts, norms=units))
    answer = replay(graph, "What if Vale fails to send the records to Rowan?")
    assert [m.duty for m in answer.matches] == ["two"]
    assert [c.duty for c in answer.matches[0].consequences] == ["end"]


def test_a_standalone_remedy_keeps_only_the_recipient_named_in_its_failure():
    facts = transfers()
    graph = build_graph(replace(facts, norms=facts.norms[2:]))
    answer = replay(graph, "What happens if Vale does not send the records to the Buyer?")
    assert [m.duty for m in answer.matches] == ["end"]
    assert BY_ITS_WORDS in answer.matches[0].notes
    assert not answer.check


@pytest.mark.parametrize("failure", ["fails to", "omits to"])
def test_unsegmented_remedies_also_respect_the_failed_destination(failure):
    facts = transfers()
    graph = build_graph(
        replace(facts, text=facts.text.replace("fails to", failure), norms=facts.norms[:2])
    )
    for key, name in (("one", "Elm"), ("two", "Rowan")):
        (effect,) = describe(graph, key).consequences
        assert f"send the records to {name}" in effect.quote.text


def test_conditions_on_the_transfer_do_not_change_its_recipient():
    graph = build_graph(transfers(condition="If North approves", remedies=False))
    answer = replay(graph, "Must Vale send the records to Elm if North approves?")
    assert answer.query.condition
    assert [m.duty for m in answer.matches] == ["one"]
    assert not replay(graph, "Must Vale send the records to North if Elm approves?").matches
    assert not find(graph, replace(answer.query, clause="2")).matches


@pytest.mark.parametrize(
    "recipient", ["us", "them", "Elm or Rowan", "Elm and Rowan", "Elm's staff"]
)
def test_do_not_interpret_unclear_or_joint_recipients_as_a_single_party(recipient):
    answer = replay(build_graph(transfers()), f"Must Vale send the records to {recipient}?")
    assert not answer.matches
    assert not answer.unnamed
    assert answer.reason


def test_an_ambiguous_role_cannot_be_resolved_in_declaration_order():
    facts = transfers()
    parties = tuple(replace(p, aliases=("Buyer",)) if p.id == "e" else p for p in facts.parties)
    graph = build_graph(replace(facts, parties=parties))
    answer = replay(graph, "Must Vale send the records to the Buyer?")
    assert not answer.matches
    assert answer.reason


def test_saved_receipts_preserve_the_incoming_shape_and_reject_incomplete_outgoing_filters():
    graph = build_graph(transfers())
    incoming = replay(graph, "Does Rowan receive the records from Vale?")
    assert incoming.query.to_dict()["receipt"] == ["v", True, None]
    assert [m.duty for m in incoming.matches] == ["two"]
    query = read_question(graph, "Must Vale send the records to Elm?")
    data = query.to_dict()
    assert data["receipt"] == ["to", "e"]
    for value in (
        [],
        ["to"],
        ["to", None],
        ["to", ""],
        ["to", " "],
        ["to", True],
        ["from", "e"],
        ["e", "to"],
        ["to", "e", None],
    ):
        with pytest.raises(ValueError, match="receipt"):
            Query.from_dict(dict(data, receipt=value))
    with pytest.raises(ValueError, match="every field"):
        Query.from_dict({k: v for k, v in data.items() if k != "receipt"})
    for malformed in (
        tuple(query.receipt),
        query.receipt._replace(recipient=""),
        query.receipt._replace(direction="from"),
    ):
        with pytest.raises(TypeError, match="receipt"):
            find(graph, replace(query, receipt=malformed))
    with pytest.raises(ValueError, match="no party"):
        find(graph, replace(query, receipt=query.receipt._replace(recipient="unknown")))
    with pytest.raises(ValueError, match="transfer"):
        find(graph, replace(query, action_verb=None))


def test_picking_a_passage_keeps_the_direction_deadline_and_specific_remedy():
    text = """REPORTING AGREEMENT

This Agreement is made between Cascade Ledger Ltd, a company incorporated in England
(the "Seller"), Alpine Foods plc, a company incorporated in England (the "Buyer"),
and Northern Services Ltd, a company incorporated in England (the "Agent").

1. RECORDS
1.1 The Seller shall send the records to the Buyer within four days.
1.2 The Seller shall send the records to the Agent within two days.
1.3 The Buyer shall send the records to the Seller.
1.4 If the Seller fails to send the records to the Agent, the Agent may suspend services.
1.5 If the Seller fails to send the records to the Buyer, the Buyer may demand a refund.
"""
    picker = FactPicker(extract(text, locale="en"))

    def clauses(question):
        return [p.clause for p in picker.choose(question)]

    assert clauses("What must the Seller send to the Buyer?") == ["1.1"]
    assert clauses("Must the Buyer send the records to the Seller?") == ["1.3"]
    assert clauses("Must the Seller send the records to the Agent within three days?") == ["1.2"]
    assert not clauses("Must the Seller send the records to the Buyer within three days?")
    assert not clauses("What must the Seller send to them?")
    assert not clauses("What must the Seller send to the Agent or the Buyer?")
    assert not clauses("Must the Seller send the records to the Distributor?")
    assert clauses("What if the Seller fails to send the records to the Agent?") == ["1.2", "1.4"]
