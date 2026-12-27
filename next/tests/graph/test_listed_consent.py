# SPDX-License-Identifier: MIT
"""The stated owner of a consent right need not be the party subject to the ban."""

from lexnext import extract
from lexnext.graph import ask, build_graph, facts_from_result


def test_a_question_about_one_listed_ban_finds_its_shared_qualification() -> None:
    text = (
        'This lease is between Oak Limited (the "Landlord") and Birch Limited (the "Tenant").\n\n'
        "The Tenant is not entitled without the prior written permission of the Landlord to:\n"
        "• alter the Premises\n• sublet the Flat. The Landlord shall pay $20."
    )
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    bans = {text[slice(*n.action)]: n for n in facts.norms if n.kind == "prohibition"}
    assert set(bans) == {"alter the Premises", "sublet the Flat"}
    for action, ban in bans.items():
        assert text[slice(*ban.bearer)] == "The Tenant"
        (exception,) = ban.exceptions
        assert text[slice(*exception)] == "without the prior written permission of the Landlord"
        answer = ask(graph, f"Can the Tenant {action}?")
        assert [match.duty for match in answer.matches] == [ban.id]
        assert not ask(graph, f"Can the Landlord {action}?").matches
    assert {m.duty for m in ask(graph, "What must the Tenant not do?").matches} == {
        ban.id for ban in bans.values()
    }


def test_a_numbered_option_stays_with_its_holder_and_its_condition() -> None:
    text = (
        'This contract is between Orla Limited (the "Seller") and Cedar Limited (the "Buyer").\n\n'
        "The Seller shall notify the Buyer and the Buyer may:\n"
        "2.a.1 require repairs;\n"
        "2.a.2 if the goods are damaged, demand a refund; and\n"
        "2.a.3 keep the goods."
    )
    facts = facts_from_result(extract(text, locale="en"))
    graph = build_graph(facts)
    options = {text[slice(*n.action)]: n for n in facts.norms if n.kind == "permission"}
    assert set(options) == {"require repairs", "demand a refund", "keep the goods"}
    assert {m.duty for m in ask(graph, "What may the Buyer do?").matches} == {
        n.id for n in options.values()
    }
    refund = options["demand a refund"]
    (condition,) = refund.conditions
    assert text[slice(*condition)] == "if the goods are damaged"
    answer = ask(graph, "Can the Buyer demand a refund if the goods are damaged?")
    assert [m.duty for m in answer.matches] == [refund.id]
    assert not ask(graph, "Can the Seller demand a refund?").matches
