"""Tests for facts given as hints, and shown as unconfirmed when there is no firm answer."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import pytest

from lexnext import Block, Document, Label, extract
from lexnext.ai import Asker, Mask, Request, ask, ask_many
from lexnext.ai.hints import described
from lexnext.ai.results import Unconfirmed
from lexnext.graph import FactPicker
from tests.ai.fakes import NOTHING, Fake, Said, filler, points
from tests.ai.test_closest import FEE, FEE_ANSWER, LAW, TEXT, far_apart

BLANK = "The term is [insert number] years."


@dataclass(frozen=True)
class Fact:
    """What a caller may pass: anything with these attributes."""

    kind: str
    start: int
    end: int
    text: str
    says: str | None = None
    clause: str | None = None
    score: float = 1.0


def fact(text: str, words: str, kind: str = "payment", says: str | None = None) -> Fact:
    start = text.index(words)
    return Fact(kind, start, start + len(words), words, says)


def shown(*facts: Fact) -> list[Unconfirmed]:
    return [Unconfirmed(f.kind, f.start, f.end, f.text, f.says, f.clause) for f in facts]


def test_the_model_is_told_before_the_question_and_the_checks_are_not() -> None:
    model = Fake(FEE_ANSWER)
    hint = fact(TEXT, "$5,000", says="the Buyer pays 5,000 US dollars")
    answer = ask(TEXT, "What is the fee?", model=model, hints=lambda q: [hint])
    line = '- payment: "$5,000" (the Buyer pays 5,000 US dollars)'
    task = model.reads[0].task
    assert task.index("They can be wrong") < task.index(line) < task.index("Question: What is")
    others = [r for r in model.requests if r not in model.reads]
    assert model.judged
    assert model.blinded
    assert model.completed
    assert not any("Notes from a program" in r.task or line in r.task for r in others)
    assert answer.status == "answered"
    assert answer.unconfirmed == ()
    assert answer.to_dict()["unconfirmed"] == []


def test_without_hints_nothing_is_said_about_them() -> None:
    model = Fake(FEE_ANSWER)
    ask(TEXT, "What is the fee?", model=model, hints=None)
    assert model.reads[0].task.startswith("Question: What is the fee?")


def test_the_facts_are_found_when_none_are_given() -> None:
    asker = Asker(Fake(FEE_ANSWER))
    question = "Which law governs this?"
    (request,) = asker.preview(TEXT, [question])
    chosen = FactPicker(extract(TEXT)).choose
    assert chosen(question)
    assert (request,) == asker.preview(TEXT, [question], hints=chosen)
    (other,) = asker.preview("Nothing is said here.", [question])
    assert "(it found nothing)" in other.task


def test_two_documents_with_the_same_words_can_number_their_clauses_differently() -> None:
    asker = Asker(Fake(NOTHING))
    text = f"{FEE}\n\n{LAW}"
    for number in (23, 54, 54, 23):
        label = Label(str(number), str(number), (number,))
        section = Block("s", "clause", 0, len(text), label=label)
        doc = Document(text, blocks=(section,))
        answer = asker.ask(doc, "When is the fee paid?")
        assert [h.clause for h in answer.unconfirmed] == [str(number)]


def test_whole_documents_are_read_without_facts() -> None:
    model = Fake(NOTHING)
    ask(TEXT, "What is the fee?", model=model, read="all")
    assert "Notes from a program" not in model.reads[0].task


def test_an_answer_that_rests_on_no_fact_counts_for_less() -> None:
    fee, law = fact(TEXT, "$5,000"), fact(TEXT, LAW)
    for hints, blind, status in (
        (None, "yes", "answered"),
        (None, "no", "check_the_text"),
        ((law, fee), "yes", "answered"),
        ((law, fee), "no", "check_the_text"),
        ((law,), "yes", "check_the_text"),
        ((law,), "no", "withheld"),
        ((), "yes", "check_the_text"),
        ((), "no", "withheld"),
    ):
        choose = None if hints is None else lambda q, found=hints: found
        model = Fake(FEE_ANSWER, "yes", blind=blind)
        answer = ask(TEXT, "What is the fee?", model=model, hints=choose)
        assert answer.status == status
        assert bool(answer.text) == (status != "withheld")
        doubted = hints in ((), (law,)) and blind == "yes"
        assert ("no_fact_agrees" in [issue.code for issue in answer.issues]) == doubted


def test_a_rejected_statement_cannot_lend_its_hint_to_the_remaining_answer() -> None:
    def judge(request: Request) -> Said:
        return {"verdicts": ["yes", "no"] if "Item 2" in request.document else ["no"]}

    read = points(("The fee is $5,000.", FEE), ("It is governed.", LAW))
    model = Fake(read, judge, blind="yes")
    hint = fact(TEXT, LAW, "law")
    answer = ask(TEXT, "What is the fee?", model=model, hints=lambda q: [hint])
    assert answer.text == "The fee is $5,000."
    assert [q.text for q in answer.quotes] == [FEE]
    assert answer.status == "check_the_text"
    assert "no_fact_agrees" in [issue.code for issue in answer.issues]


def test_the_model_is_told_when_nothing_was_found() -> None:
    model = Fake(NOTHING)
    answer = ask(TEXT, "What is the fee?", model=model, hints=lambda q: ())
    assert "(it found nothing)" in model.reads[0].task
    assert answer.unconfirmed == ()


def test_the_facts_are_kept_as_unconfirmed_without_a_firm_answer() -> None:
    hint = replace(fact(TEXT, "$5,000", says="5,000 US dollars"), clause="4.1")
    given = Unconfirmed("payment", hint.start, hint.end, "$5,000", "5,000 US dollars", "4.1")
    missed = ask(TEXT, "What is the fee?", model=Fake(NOTHING), hints=lambda q: [hint])
    assert missed.status == "not_found"
    assert missed.unconfirmed == (given,)
    assert missed.text is None
    assert missed.quotes == ()
    assert missed.to_dict()["unconfirmed"] == [
        {
            "kind": "payment",
            "start": hint.start,
            "end": hint.end,
            "text": "$5,000",
            "says": "5,000 US dollars",
            "clause": "4.1",
        }
    ]
    broken = ask(TEXT, "What is the fee?", model=Fake("no JSON"), hints=lambda q: [hint])
    assert broken.status == "failed"
    assert broken.unconfirmed == (given,)


@pytest.mark.parametrize(
    ("first", "blind", "status", "kept"),
    [
        ("yes", "yes", "answered", 0),
        ("yes", "no", "check_the_text", 1),
        ("no", "no", "withheld", 1),
    ],
)
def test_the_status_alone_decides(first: str, blind: str, status: str, kept: int) -> None:
    model = Fake(FEE_ANSWER, judge={"verdicts": [first]}, blind={"answer": blind})
    hint = fact(TEXT, "$5,000")
    answer = ask(TEXT, "Is there a fee?", model=model, hints=lambda q: [hint])
    assert answer.status == status
    assert len(answer.unconfirmed) == kept


def test_an_empty_space_is_a_firm_answer() -> None:
    model = Fake(points(("[insert number]", BLANK)))
    hint = fact(BLANK, "[insert number]", "term")
    answer = ask(BLANK, "How long is the term?", model=model, hints=lambda q: [hint])
    assert answer.status == "left_blank"
    assert answer.unconfirmed == ()


def test_passages_with_a_hint_are_read_first_and_the_best_hint_counts_most() -> None:
    text = far_apart(LAW, "Payable at once: 5,000 euros.", "Settled by 7,000 pesos.")
    hints = [fact(text, "7,000 pesos"), fact(text, "5,000 euros")]
    model = Fake(NOTHING)
    ask(text, "Which law governs?", model=model, hints=lambda q: hints, rounds=1)
    read = model.reads[0].document
    assert "7,000 pesos" in read
    # Nothing is shut out by a hint.
    assert LAW in read


def test_each_question_gets_its_own_hints() -> None:
    asked: list[str] = []

    def choose(question: str) -> Iterable[Fact]:
        asked.append(question)
        return [fact(TEXT, "England", "law")] if "law" in question else []

    model = Fake(NOTHING)
    questions = ["What is the fee?", "Which law governs?"]
    fee, law = ask_many(TEXT, questions, model=model, hints=choose)
    assert asked == questions
    assert fee.unconfirmed == ()
    assert [u.text for u in law.unconfirmed] == ["England"]


def test_at_most_five_are_used() -> None:
    words = ["Buyer", "fee", "$5,000", "30 days", "England", "1 March 2027"]
    hints = [fact(TEXT, w) for w in words]
    answer = ask(TEXT, "What is the fee?", model=Fake(NOTHING), hints=lambda q: hints)
    assert [u.text for u in answer.unconfirmed] == words[:5]


def test_the_list_stays_short() -> None:
    text = filler("gardens", 3000)
    long = [Fact("duty", n, n + 900, text[n : n + 900], "it means " * 90) for n in range(5)]
    lines = described(shown(*long), Mask(()))
    assert 1 <= len(lines) < 5
    assert sum(map(len, lines)) <= 900
    assert all("…" in line for line in lines)


def test_a_hint_from_another_document_is_refused() -> None:
    for wrong in (Fact("law", 0, 5, "Wrong"), Fact("law", 0, 9999, "x"), Fact("law", 3, 3, "")):
        model = Fake(NOTHING)
        some = [wrong]
        with pytest.raises(ValueError, match="another document"):
            Asker(model).ask(TEXT, "Which law?", hints=lambda q, given=some: given)
        assert model.requests == []


def test_names_are_hidden_in_hints() -> None:
    text = f"Acme Ltd is the Buyer. {FEE}"
    hint = fact(text, "Acme Ltd is the Buyer", "party", "Acme Ltd buys")
    model = Fake(NOTHING)
    asker = Asker(model, mask={"Acme Ltd": "Firm One"})
    answer = asker.ask(text, "Who buys?", hints=lambda q: [hint])
    assert '- party: "Firm One is the Buyer" (Firm One buys)' in model.reads[0].task
    assert not any("Acme" in r.task + r.document for r in model.requests)
    assert answer.unconfirmed[0].text == "Acme Ltd is the Buyer"


def test_the_preview_shows_the_hints() -> None:
    model = Fake(NOTHING)
    asker = Asker(model)
    hint = fact(TEXT, "$5,000")
    preview = asker.preview(TEXT, ["What is the fee?"], hints=lambda q: [hint])
    assert model.requests == []
    asker.ask(TEXT, "What is the fee?", hints=lambda q: [hint])
    assert tuple(model.reads) == preview


def test_hints_need_the_closest_passages() -> None:
    asker = Asker(Fake(NOTHING), read="all")
    with pytest.raises(ValueError, match="closest"):
        asker.ask(TEXT, "Which law?", hints=lambda q: ())
    with pytest.raises(ValueError, match="closest"):
        asker.preview(TEXT, ["Which law?"], hints=lambda q: ())
