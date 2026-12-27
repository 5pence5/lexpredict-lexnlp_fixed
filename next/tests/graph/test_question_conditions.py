# SPDX-License-Identifier: MIT
import pytest

from lexnext.graph import Facts, ask, build_graph, read_question

from .helpers import norm, party


@pytest.fixture(scope="module")
def graph():
    rows = [
        ("file", "obligation", "If Pike fails to pay", "Orla must file a report"),
        ("ban", "prohibition", "If Pike fails to pay", "Orla must not release the goods"),
        ("skip", "exemption", "If Pike fails to pay", "Orla need not store the goods"),
        ("keep", "right", "If Pike fails to pay", "Orla may keep the deposit"),
        ("sell", "obligation", "If Pike pays", "Orla must sell the goods"),
        ("waive", "obligation", "Unless Pike pays", "Orla must waive the fee"),
        ("other", "obligation", "If Halden fails to pay", "Orla must notify the council"),
        ("pack", "obligation", "If Pike accepts the order", "Orla must pack the goods"),
        ("check", "obligation", "If Halden accepts the order", "Orla must inspect the goods"),
    ]
    bare = "Orla must pay a fee."
    payer = "Pike must pay the invoice."
    text = f"{bare} {payer} " + " ".join(f"{when}, {body}." for _, _, when, body in rows)
    norms = [
        norm(text, "fee", bare, bearer="Orla"),
        norm(text, "invoice", payer, bearer="Pike"),
    ]
    for key, kind, when, body in rows:
        link = "exceptions" if when.startswith("Unless") else "conditions"
        norms.append(
            norm(text, key, f"{when}, {body}", kind=kind, bearer="Orla", **{link: (when,)})
        )
    return build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(
                party(text, "o", "Orla"),
                party(text, "p", "Pike", "Client"),
                party(text, "h", "Halden", "Client"),
            ),
            norms=tuple(norms),
        )
    )


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What must we do if Pike fails to pay?", "file"),
        ("If Pike fails to pay, what must I do?", "file"),
        ("Which obligations fall on me if Pike does not pay?", "file"),
        ("What must Orla never do if Pike fails to pay?", "ban"),
        ("What is Orla never permitted to do if Pike fails to pay?", "ban"),
        ("What is Orla not required to do if Pike fails to pay?", "skip"),
        ("What is Orla permitted to do if Pike fails to pay?", "keep"),
        ("What must Orla do if Pike pays?", "sell"),
        ("What must I do when Pike pays?", "sell"),
        ("What must Orla do unless Pike pays?", "waive"),
        ("What are our duties if Halden never pays?", "other"),
        ("What must Orla do if Pike accepts the order?", "pack"),
    ],
)
def test_the_actor_and_kind_come_from_the_command_and_the_event_must_match(graph, question, wanted):
    answer = ask(graph, question, asked_by="o")
    assert answer.query.party == "o"
    assert not answer.query.consequences
    assert [m.duty for m in answer.matches] == [wanted]


def test_the_condition_does_not_supply_the_requested_actor_or_time_limit(graph):
    question = "Who must file a report if Pike fails to pay within 10 days?"
    query = read_question(graph, question)
    assert query.party is None
    assert query.within is None
    assert query.kinds == {"obligation"}
    assert not query.consequences


def test_a_shared_role_in_the_event_cannot_identify_the_other_party(graph):
    answer = ask(graph, "What must Orla do if the Client accepts the order?")
    assert answer.query.ambiguous_party == "Client"
    assert not answer.matches


@pytest.mark.parametrize(
    "question",
    [
        "What must Orla do if Pike accepts the returns?",
        "What must Orla do if Pike defaults?",
        "What must Orla do if Pike pays late?",
        "What is Orla forbidden to do if Pike pays?",
        "What must Orla do if Halden pays?",
    ],
)
def test_an_unrelated_or_unconditional_duty_does_not_answer_a_conditional_question(graph, question):
    assert not ask(graph, question)


@pytest.mark.parametrize(
    "question",
    [
        "What happens if Pike fails to pay?",
        "What can we do if Pike fails to pay?",
        "What must Pike pay, and what if it doesn't?",
    ],
)
def test_a_consequence_question_still_asks_about_the_failure(graph, question):
    query = read_question(graph, question, asked_by="o")
    assert query.party == "p"
    assert query.consequences


@pytest.mark.parametrize("trigger", ["notifies Orla", "later pays the fee"])
def test_only_a_whole_word_signals_a_negative_or_late_event(graph, trigger):
    assert not read_question(graph, f"Does anything change if Pike {trigger}?").consequences


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        ("within 7 days", ["file"]),
        ("within 168 hours", ["file"]),
        ("within 14 days", ["cancel"]),
        ("in under 7 days", []),
        ("within several days", []),
    ],
)
def test_a_limit_in_the_event_must_match_the_event_not_the_deadline_to_act(limit, expected):
    week = "If Pike fails to pay within 7 days"
    fortnight = "If Pike fails to pay within 14 days"
    file = f"{week}, Orla must file a report."
    cancel = f"{fortnight}, Orla must cancel the order."
    text = f"{file} {cancel}"
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "p", "Pike"), party(text, "o", "Orla")),
            norms=(
                norm(text, "file", file, bearer="Orla", conditions=(week,)),
                norm(text, "cancel", cancel, bearer="Orla", conditions=(fortnight,)),
            ),
        )
    )
    answer = ask(graph, f"What must Orla do if Pike fails to pay {limit}?")
    assert answer.query.within is None
    assert [m.duty for m in answer.matches] == expected


def test_when_in_a_party_name_does_not_start_a_condition():
    text = "When Works Ltd must deliver."
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "w", "When Works Ltd"),),
            norms=(norm(text, "deliver", text, bearer="When Works Ltd"),),
        )
    )
    assert [m.duty for m in ask(graph, "What must When Works Ltd do?").matches] == ["deliver"]
