"""Tests for the notes on what counts as an answer."""

import pytest

from lexnext.ai import Request, ask
from lexnext.ai.guidance import guidance_for
from tests.ai.fakes import NOTHING, Fake, Said, points
from tests.ai.test_closest import FEE, FEE_ANSWER, LAW, TEXT, First, far_apart


@pytest.mark.parametrize(
    ("question", "words"),
    [
        ("Is there a cap on the supplier's liability?", "insurance sum"),
        ("Which law governs this agreement?", "disputes"),
        ("Who are the parties to this agreement?", "full name"),
        ("How long does this agreement last?", "lasts"),
        ("Can either side end it without a reason, and how much notice is needed?", "breach"),
        ("When must invoices be paid?", "main payments"),
        ("What interest is charged on late payments?", "rate"),
        ("What date is this agreement dated?", "bears"),
        ("What happens if the tenant does not repair the roof?", "follows"),
        ("Which clause deals with termination?", "heading"),
        ("What is the employee not allowed to do after leaving?", "not allowed"),
    ],
)
def test_common_questions_say_what_is_meant(question: str, words: str) -> None:
    assert words in guidance_for(question).counts


@pytest.mark.parametrize(
    "question",
    [
        'What does "Business Day" mean?',
        "What does clause 12 say about notices?",
        "What does the clause on delivery say?",
        "Who must keep the records?",
        "What must the buyer do before the end date?",
        "What colour is the van?",
    ],
)
def test_other_questions_have_no_note(question: str) -> None:
    assert guidance_for(question).counts == ""


def test_ending_early_is_no_part_of_how_long_it_lasts() -> None:
    assert (
        "nobody has done" not in guidance_for("How long does it last, without early ending?").counts
    )


def test_every_look_is_told() -> None:
    model = Fake(FEE_ANSWER)
    ask(TEXT, "When must the fee be paid?", model=model)
    whole, part = "when the main payments under", "when a payment under this document"
    assert len(model.reads) == len(model.completed) == len(model.blinded) == 1
    assert all(whole in request.task for request in (*model.reads, *model.completed))
    assert part in model.blinded[0].task
    assert part in model.judged[0].document


def test_what_is_spread_over_the_contract_is_looked_for_in_the_next_passages_too() -> None:
    text = far_apart(LAW, FEE)

    def adds(request: Request) -> Said:
        found = points(("The fee is lost.", FEE))
        return found(request) if FEE in request.document else NOTHING

    for question, times in (
        ("What happens if the Buyer does not pay?", 2),
        ("Which law governs this?", 1),
    ):
        model = Fake(points(("The law applies.", LAW)), adds=adds)
        answer = ask(text, question, model=model, search=First(LAW, "gardens 0", FEE), hints=None)
        assert len(model.completed) == times
        assert ("The fee is lost." in (answer.text or "")) == (times == 2)


def test_the_checks_take_the_law_or_the_courts() -> None:
    model = Fake(points(("English law governs it.", LAW)))
    question = "Which law governs this, and which courts decide disputes?"
    ask(TEXT, question, model=model)
    assert question in model.reads[0].task
    for shown in (model.judged[0].document, model.blinded[0].task):
        assert question not in shown
        assert "Which law governs this document, or who decides disputes" in shown
    assert guidance_for("Does English law apply, and are courts allowed?").asks == ""
    assert guidance_for("Which law governs this?").asks == ""
