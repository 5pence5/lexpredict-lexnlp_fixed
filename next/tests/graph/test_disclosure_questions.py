# SPDX-License-Identifier: MIT
"""Questions about the scope of an order and the duties alongside it."""

from dataclasses import replace

import pytest

from lexnext.graph import (
    Deadline,
    Facts,
    Length,
    Query,
    Term,
    ask,
    build_graph,
    find,
    read_question,
)

from .helpers import at, clause, norm, party


def ordered(
    *, authority="court", subject="disclose protected data", responder="Ash", clipped=False
):
    trigger = f"If a {authority} requires Ash to {subject}"
    part = f"{trigger}, Ash may disclose the minimum required."
    before = "Before making a disclosure of that kind"
    notice = f"{before}, {responder} must notify Elm within two days unless the law forbids it."
    assist = f"{before}, {responder} must cooperate in seeking a protective order."
    payment = "If a court requires Ash to pay damages"
    report = f"{payment}, Ash must notify its insurer."
    outside = f"{before}, Ash must notify the council."
    tail = f"1. Terms of disclosure\n(a) {part}\n(b) {notice} {assist}"
    text = f"Agreement between Ash and Elm.\n{tail}\n2. {outside}\n3. {report}"
    start, end = at(text, "within two days")
    return build_graph(
        Facts(
            doc="orders",
            text=text,
            parties=(party(text, "a", "Ash", "Recipient"), party(text, "e", "Elm")),
            deadlines=(
                Deadline(id="when", start=start, end=end, relation="within", value=2, unit="day"),
            ),
            clauses=(
                clause(text, "1", tail),
                clause(text, "1(a)", f"(a) {part}", parent="c1"),
                clause(text, "1(b)", f"(b) {notice} {assist}", parent="c1"),
                clause(text, "2", f"2. {outside}"),
                clause(text, "3", f"3. {report}"),
            ),
            norms=(
                norm(
                    text,
                    "limit",
                    part,
                    bearer="Ash",
                    kind="permission",
                    action="disclose the minimum required",
                    conditions=(trigger.partition(" Ash")[0] if clipped else trigger,),
                ),
                norm(
                    text,
                    "tell",
                    notice,
                    bearer=responder,
                    action="notify Elm",
                    conditions=() if clipped else (before,),
                    timing=("within two days",),
                    exceptions=("unless the law forbids it",),
                ),
                norm(
                    text,
                    "help",
                    assist,
                    bearer=responder,
                    action="cooperate in seeking a protective order",
                    conditions=(before,),
                ),
                norm(
                    text,
                    "far",
                    outside,
                    bearer="Ash",
                    action="notify the council",
                    conditions=(before,),
                ),
                norm(
                    text,
                    "other",
                    report,
                    bearer="Ash",
                    action="notify its insurer",
                    conditions=(payment,),
                ),
            ),
        )
    )


@pytest.mark.parametrize(
    "question",
    [
        "A judge ordered us to release customer records. What next?",
        "A court has ordered us to produce the documents. What are our obligations?",
        "We have been ordered by a court to disclose the files. What do we do now?",
        "What should we do if a judge orders us to hand over the reports?",
        "If the court compels us to turn over confidential data, what must we do?",
        "What if a court orders the Recipient to disclose a competitor's records?",
        "What must we do after a court order to disclose customer data?",
        "What happens if a court requires disclosure of the test results?",
    ],
)
@pytest.mark.parametrize("clipped", [False, True])
def test_order_includes_its_restriction_notice_and_assistance(question, clipped):
    graph = ordered(clipped=clipped)
    answer = ask(graph, question, asked_by="a")
    assert answer.query.party == "a"
    assert answer.query == read_question(graph, question, asked_by="a")
    assert [m.duty for m in answer.matches] == ["limit", "tell", "help"]
    assert [e.text for e in answer.matches[1].exceptions] == ["unless the law forbids it"]
    assert any("protected" in n for n in answer.matches[0].notes)
    assert find(graph, Query.from_json(answer.query.to_json())) == answer


@pytest.mark.parametrize(
    "question",
    [
        "What if a court orders Elm to release confidential data?",
        "What if a regulator orders us to disclose the documents?",
        "The judge did not order us to disclose the files. What now?",
        "What happens if a judge orders us not to disclose confidential information?",
        "What if the court refuses to order disclosure of the data?",
    ],
)
def test_do_not_replace_the_actor_authority_or_an_absent_order(question):
    answer = ask(ordered(), question, asked_by="a")
    assert not answer.matches + answer.unnamed


def test_the_trigger_must_call_for_disclosure_of_protected_information():
    question = "What if the court orders us to disclose confidential files?"
    for action in (
        "disclose salary bands",
        "not disclose private data",
        "disclose protected data policies",
        "pay a fine",
    ):
        assert not ask(ordered(subject=action), question).matches
    graph = ordered(authority="court or regulator", responder="Elm")
    answer = ask(graph, "What if a regulator orders us to release confidential information?")
    assert [m.duty for m in answer.matches] == ["limit"]


def test_query_replay_keeps_clause_party_kind_and_time_filters():
    graph = ordered()
    query = read_question(graph, "What if a court orders Ash to produce documents?")
    assert [m.duty for m in find(graph, replace(query, clause="1(b)")).matches] == ["tell", "help"]
    permitted = replace(query, kinds=frozenset({"permission"}))
    assert [m.duty for m in find(graph, permitted).matches] == ["limit"]
    assert not find(graph, replace(query, party="e")).matches
    assert [m.duty for m in find(graph, replace(query, within=Length(2, "day"))).matches] == [
        "tell"
    ]


def sharing(definition="officers and professional advisors", *, liable="Ash", group="Agents"):
    defined = f'"Agents" includes {definition}.'
    transfer = f"show protected information to its {group}"
    when = "provided they have signed confidentiality undertakings"
    rule = f"Ash may {transfer} {when}."
    acts = "the conduct of its Agents"
    liability = f"{liable} is responsible for {acts}."
    section = f"2. {rule} {liability}"
    fees = "Ash must pay its accountants for advice."
    other = "Elm may share confidential information with its accountants."
    text = f"Agreement between Ash and Elm.\n1. {defined}\n{section}\n3. {fees}\n4. {other}"
    start, end = at(text, defined)
    uses = (at(text, "Agents", end),) if group == "Agents" else ()
    return build_graph(
        Facts(
            doc="consultants",
            text=text,
            parties=(party(text, "a", "Ash"), party(text, "e", "Elm")),
            clauses=(clause(text, "2", section),),
            terms=(Term(id="agents", term="Agents", start=start, end=end, uses=uses),),
            norms=(
                norm(
                    text,
                    "show",
                    rule,
                    kind="permission",
                    bearer="Ash",
                    action=transfer,
                    conditions=(when,),
                ),
                norm(text, "risk", liability, bearer=liable, action=acts),
                norm(text, "fees", fees, bearer="Ash", action="pay its accountants for advice"),
                norm(
                    text,
                    "other",
                    other,
                    bearer="Elm",
                    kind="permission",
                    action="share confidential information with its accountants",
                ),
            ),
        )
    )


@pytest.mark.parametrize(
    "question",
    [
        "Do we breach the agreement by sharing the files with our accountants?",
        "Can we show research data to our solicitors?",
        "Is it a breach to disclose those records to our lawyers?",
        "Would showing the documents to our auditors breach the contract?",
        "Are we allowed to give our records to our legal counsel?",
        "Can Ash let its accountants see the files?",
        "May I send confidential information to my outside counsel?",
    ],
)
def test_permission_conditions_and_responsibility_stay_together(question):
    graph = sharing()
    answer = ask(graph, question, asked_by="a")
    assert [m.duty for m in answer.matches] == ["show", "risk"]
    assert "undertakings" in answer.matches[0].conditions[0].text
    assert any("recipient" in note for note in answer.matches[0].notes)
    assert find(graph, Query.from_json(answer.query.to_json())) == answer
    permissions = replace(answer.query, kinds=frozenset({"permission"}))
    assert [m.duty for m in find(graph, permissions).matches] == ["show"]


@pytest.mark.parametrize(
    "definition",
    [
        "employees and directors",
        "accounting software suppliers",
        "lawyers and auditors",
        "professional advisers other than accountants",
        "our directors but not our accountants",
        "officers, excluding external accountants",
    ],
)
def test_do_not_assume_all_representatives_are_accountants(definition):
    answer = ask(sharing(definition), "May we show the files to our accountants?", asked_by="a")
    assert not answer.matches + answer.unnamed


def test_a_named_recipient_and_the_person_responsible_are_independent():
    graph = sharing("employees and accountants", liable="Elm")
    question = "Can we share the records with our accountants?"
    assert [m.duty for m in ask(graph, question, asked_by="a").matches] == ["show"]
    assert [m.duty for m in ask(graph, question, asked_by="e").matches] == ["other"]
    assert not ask(graph, "May we show documents to our lawyers?", asked_by="a").matches
    assert not ask(graph, "May we show documents to our competitors?", asked_by="a").matches


def test_a_direct_permission_does_not_depend_on_an_unrelated_definition():
    graph = sharing("officers", group="auditors")
    answer = ask(graph, "May we send documents to our auditors?", asked_by="a")
    assert [m.duty for m in answer.matches] == ["show"]
