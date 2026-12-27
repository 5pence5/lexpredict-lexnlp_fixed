# SPDX-License-Identifier: MIT
"""Match the requested act and the event that triggers it independently."""

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Facts, ask, build_graph, facts_from_result, read_question

from .helpers import norm, party


def terms(*rows):
    text = " ".join(f"{event}, Orla {action}." for _, event, action in rows)
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=tuple(
                party(text, name[0], name) for name in ("Orla", "Pike", "Tor") if name in text
            ),
            norms=tuple(
                norm(
                    text,
                    key,
                    f"{event}, Orla {action}.",
                    bearer="Orla",
                    kind="prohibition" if "shall not" in action else "obligation",
                    conditions=(event,) if not event.startswith("Unless") else (),
                    exceptions=(event,) if event.startswith("Unless") else (),
                )
                for key, event, action in rows
            ),
        )
    )


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What must Orla do if Pike fails to sign the lease?", ["file", "sign", "pay"]),
        ("What must Orla sign if Pike fails to sign the lease?", ["sign"]),
        ("If Pike does not sign the lease, what must Orla file?", ["file"]),
        ("What must Orla send if Pike fails to sign the lease?", []),
        ("What must Orla sign if Pike signs the lease?", []),
        ("What must Orla sign unless Pike signs the lease?", ["other"]),
        ("What must Orla deliver unless Pike signs the lease?", []),
        ("What must Orla not sign if Pike fails to sign the lease?", ["ban"]),
        ("What must Orla not pay if Pike fails to sign the lease?", []),
    ],
)
def test_the_trigger_cannot_supply_the_requested_act(question, wanted):
    event = "If Pike fails to sign the lease"
    graph = terms(
        ("file", event, "must file a report"),
        ("sign", event, "shall sign the guarantee"),
        ("pay", event, "shall pay the fee"),
        ("ban", event, "shall not sign the option"),
        ("stop", event, "shall not release the deposit"),
        ("other", "Unless Pike signs the lease", "must sign the renewal"),
        ("notice", "If Pike signs the lease", "must send a notice"),
    )
    answer = ask(graph, question)
    assert answer.query == read_question(graph, question)
    assert [m.duty for m in answer.matches] == wanted


@pytest.mark.parametrize(
    "question",
    [
        "What must Orla do if Pike inspects the records?",
        "If Pike inspects the records, what must Orla do?",
    ],
)
def test_an_exact_phrase_for_the_wrong_party_does_not_hide_a_valid_paraphrase(question):
    graph = terms(
        ("wrong", "If Tor inspects the records", "must pay a penalty"),
        ("right", "If Pike checks the documents", "must store the receipt"),
        ("negated", "If Pike does not inspect the records", "must return the fee"),
    )
    assert [m.duty for m in ask(graph, question).matches] == ["right"]


def test_the_event_can_name_a_different_party_than_the_one_that_owes_a_penalty():
    graph = terms(
        ("fee", "If Pike fails to supply the goods", "must pay a penalty"),
        ("report", "If Pike fails to supply the goods", "must file a report"),
    )
    answer = ask(graph, "What penalty must Orla pay if Pike fails to supply the goods?")
    assert not answer.query.consequences
    assert [m.duty for m in answer.matches] == ["fee"]


def test_a_stored_graph_preserves_both_actors_and_the_requested_action():
    text = (
        'This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").\n\n'
        "1. If the Seller fails to sign the lease, the Buyer must file a report.\n"
        "2. If the Seller fails to sign the lease, the Buyer must sign the guarantee."
    )
    stored = build_graph(facts_from_result(extract(text, locale="en"))).to_json()
    graph = ContractGraph.from_json(stored)
    (match,) = ask(graph, "If Pike fails to sign the lease, what must Orla sign?").matches
    assert match.who == ("Orla Limited",)
    assert (
        match.quote.text
        == "If the Seller fails to sign the lease, the Buyer must sign the guarantee"
    )
    assert [q.text for q in match.conditions] == ["If the Seller fails to sign the lease"]
