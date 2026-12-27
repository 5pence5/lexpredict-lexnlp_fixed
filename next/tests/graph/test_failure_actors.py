# SPDX-License-Identifier: MIT
"""The person receiving a report can have a remedy when its sender defaults."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, ask, build_graph, find, read_question

from .helpers import at, norm, party


def terms(*, linked=True, response="terminate the contract"):
    act = "send the report"
    duty = f"Orla shall {act} to Pike."
    trigger = f"If Orla fails to {act}"
    right = response == "terminate the contract"
    result = f"{trigger}, Pike {'may' if right else 'must'} {response}."
    text = f"{duty} {result}" if linked else result
    consequence = norm(
        text,
        "result",
        result,
        kind="permission" if right else "obligation",
        bearer="Pike",
        conditions=(trigger,),
    )
    consequence = replace(
        consequence, action=at(text, response, text.index(trigger) + len(trigger))
    )
    norms = [consequence]
    if linked:
        norms.insert(
            0,
            norm(
                text, "send", duty, bearer="Orla", action=act + " to Pike", counterparties=("Pike",)
            ),
        )
    return build_graph(
        Facts(
            doc="reports",
            text=text,
            norms=tuple(norms),
            parties=(
                party(text, "o", "Orla", "Agent", "Company"),
                party(text, "p", "Pike", "Principal", "Company"),
            ),
        )
    )


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize(
    ("question", "who"),
    [
        ("What if Pike fails to send the report?", None),
        ("If we forgot to send the report, what happens?", "p"),
        ("What if the Principal does not send the report?", None),
        ("What happens if Pike hasn't sent the report?", None),
        ("What happens if Pike had not sent the report?", None),
        ("What happens if Pike has never sent the report?", None),
        ("What if Pike never sends the report?", None),
        ("If Pike failed to send the report, what are the consequences?", None),
        ("What happens if the Principal sends the report late?", None),
    ],
)
def test_receiving_the_report_cannot_make_pike_its_sender(linked, question, who):
    graph = terms(linked=linked)
    if linked:
        assert [e.target for e in graph.out("send", "owed_to")] == ["p"]
    else:
        assert graph.node("result").attrs["at_fault"] == ("o",)
    answer = ask(graph, question, asked_by=who)
    assert answer.query.party == "p"
    assert answer.query.consequences
    assert answer == find(graph, read_question(graph, question, asked_by=who))
    assert not answer.matches
    assert not answer.unnamed
    assert "only for Pike" not in answer.reason


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize(
    "question",
    [
        "What if Orla never sends the report?",
        "If the Agent failed to send the report, what happens?",
        "What happens if Orla sends the report late?",
        "What can Pike do if Orla has not sent the report?",
    ],
)
def test_the_actual_senders_failure_still_identifies_the_right(linked, question):
    graph = terms(linked=linked)
    answer = ask(graph, question)
    assert answer.query.party == "o"
    assert find(graph, answer.query) == answer
    (duty,) = answer.matches
    if linked:
        assert duty.duty == "send"
        assert [c.duty for c in duty.consequences] == ["result"]
    else:
        assert duty.duty == "result"
        assert duty.notes


@pytest.mark.parametrize(
    "wording", ["is not sent", "has not been sent", "doesn't get", "was never given"]
)
def test_actual_questions_about_receipt_can_still_find_the_senders_duty(wording):
    answer = ask(terms(), f"What happens if Pike {wording} the report?")
    (duty,) = answer.matches
    assert duty.duty == "send"
    assert any("Orla" in note and "Pike" in note for note in duty.notes)


@pytest.mark.parametrize("response", ["send a notice", "review the report", "send the report"])
def test_a_distinct_conditional_duty_can_itself_be_the_action_in_question(response):
    graph = terms(linked=False, response=response)
    answer = ask(graph, f"What if Pike fails to {response}?")
    (duty,) = answer.matches
    assert duty.duty == "result"
    assert not duty.notes
    if response != "send the report":
        assert not ask(graph, "What if Pike fails to send the report?")


def test_a_shared_role_is_not_discarded_when_identifying_the_actor():
    answer = ask(terms(), "What if the Company never sends the report?")
    assert answer.query.ambiguous_party == "Company"
    assert not answer


@pytest.mark.parametrize(
    "noun",
    ["reports are late", "reports arrive late", "reports arrived late", "notices reach Orla late"],
)
def test_a_name_modifying_a_document_need_not_be_the_actor(noun):
    assert read_question(terms(), f"What if Pike {noun}?").party is None


def test_changing_the_topic_does_not_turn_an_old_verb_into_a_new_action_filter():
    graph = terms(linked=False, response="review the report")
    query = read_question(graph, "What if Pike fails to send the report?")
    review = replace(query, topic=frozenset({"review", "report"}))
    assert [m.duty for m in find(graph, review).matches] == ["result"]


@pytest.mark.parametrize(
    "action", ["submits reports", "issues a statement", "gives written notice"]
)
def test_the_subject_of_a_late_action_is_preserved(action):
    query = read_question(terms(), f"What happens if the Agent {action} late?")
    assert query.party == "o"
