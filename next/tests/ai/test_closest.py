"""Tests for reading the closest passages first, with quotes cut by the program."""

import json
from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lexnext.ai import (
    Asker,
    Claim,
    ContextOverflowError,
    Field,
    ModelError,
    Reply,
    Request,
    Verdict,
    ask,
    ask_many,
    fill,
    prompts,
)
from lexnext.ai.asking import _repeats
from lexnext.ai.evidence import is_empty_field
from lexnext.ai.quotes import clause_number, sentences
from lexnext.ai.reading import Passage, cost, split_passages
from lexnext.ai.results import Answer
from lexnext.ai.searching import WordSearch, contract_words, in_rounds
from lexnext.core.model import Extraction, Provenance, Span
from tests.ai.fakes import NOTHING, Fake, Said, filler, gives, in_turn, is_correction, points

FEE = "The Buyer shall pay a fee of $5,000 within 30 days."
LAW = "This Agreement is governed by the laws of England."
TERM = "This Agreement shall expire on 1 March 2027."
TEXT = f"{FEE} {LAW}\n\n{TERM}"
FEE_ANSWER = points(("The fee is $5,000.", FEE))


def codes(answer: Answer) -> list[str]:
    return [issue.code for issue in answer.issues]


def purposes(answer: Answer) -> list[str]:
    return [call.purpose for call in answer.calls]


def far_apart(*facts: str) -> str:
    """Facts with so much between them that one round cannot hold two."""
    blocks = [filler(f"gardens {n} {k}", 1400) for n in range(len(facts)) for k in range(8)]
    parts = [[fact, *blocks[n * 8 : n * 8 + 8]] for n, fact in enumerate(facts)]
    return "\n\n".join(p for some in parts for p in some)


def _fact(kind: str, start: int, text: str) -> Extraction[object]:
    return Extraction(
        id="1",
        kind=kind,
        start=start,
        end=start + len(text),
        text=text,
        value=text,
        alternatives=(),
        locale="en",
        confidence=None,
        raw_score=None,
        evidence=(),
        parts=(),
        attributes=(),
        provenance=Provenance("test", "1", None, "en", "source"),
    )


class First:
    """A search that puts passages with these words first, in this order."""

    def __init__(self, *words: str) -> None:
        self.words = words

    def scores(self, text: str, spans: Sequence[Span], query: str) -> list[float]:
        shown = [text[s.start : s.end] for s in spans]
        return [
            max([9.0 - n for n, w in enumerate(self.words) if w in s], default=0.0) for s in shown
        ]


# What comes back


def test_the_quote_is_the_sentence_pointed_at() -> None:
    answer = ask(TEXT, "What is the fee?", model=Fake(FEE_ANSWER))
    assert (answer.status, answer.text) == ("answered", "The fee is $5,000.")
    (quote,) = answer.quotes
    assert (quote.text, quote.exact, TEXT[quote.start : quote.end]) == (FEE, True, FEE)
    assert answer.statements[0].support == "judged"
    assert purposes(answer) == ["read", "complete", "write", "judge", "blind"]
    assert answer.read_all
    assert answer.issues == ()


def test_the_model_sees_numbered_sentences_between_the_markers() -> None:
    model = Fake(NOTHING)
    ask(TEXT, "What is the fee?", model=model)
    opening, *lines, closing = model.requests[0].document.splitlines()
    assert lines == [f"[101] {FEE}", f"[102] {LAW}", "", f"[103] {TERM}"]
    assert closing == f"{opening.removeprefix('<<<')}>>>"


def test_several_statements_are_checked_as_one_answer() -> None:
    model = Fake(points(("The fee is $5,000.", FEE), ("It is due within 30 days.", FEE)))
    answer = ask(TEXT, "What must be paid, and when?", model=model)
    assert answer.text == "The fee is $5,000. It is due within 30 days."
    assert purposes(answer) == ["read", "complete", "write", "judge", "blind"]
    assert len(answer.quotes) == 1


@pytest.mark.parametrize(
    ("reply", "code"),
    [
        ({"statements": [{"pieces": [99], "statement": "Yes."}]}, "no_such_piece"),
        ({"statements": [{"pieces": [0], "statement": "Yes."}]}, "no_such_piece"),
        ({"statements": [{"pieces": [], "statement": "Yes."}]}, "no_quote"),
        (points(("The fee is $6,000.", FEE)), "figure_not_in_quote"),
    ],
)
def test_an_answer_with_nothing_behind_it_is_withheld(reply: Said, code: str) -> None:
    model = Fake(reply)
    answer = ask(TEXT, "What is the fee?", model=model)
    assert (answer.status, answer.statements, codes(answer)) == ("withheld", (), [code])
    assert is_correction(model.requests[1])
    assert "6,000" not in answer.to_json()


@pytest.mark.parametrize(
    "reply",
    [
        "Hm.",
        {"statements": [{"pieces": ["1"], "statement": "Yes."}]},
        {"statements": [{"pieces": [True], "statement": "Yes."}]},
        {"statements": [{"pieces": [1]}]},
        {"statements": "none"},
        Reply("{", "fake-1", "length"),
        ModelError("timeout", ""),
        ContextOverflowError(),
    ],
)
def test_no_usable_reply_is_a_failure(reply: Said) -> None:
    answer = ask(TEXT, "What is the fee?", model=Fake(reply))
    assert (answer.status, answer.read, answer.read_all) == ("failed", (), False)


def test_saying_the_document_is_silent_is_not_an_answer() -> None:
    model = Fake(points(("The agreement does not mention a penalty.", FEE)))
    answer = ask(TEXT, "Is there a penalty?", model=model)
    assert (answer.status, codes(answer)) == ("not_found", ["said_absent"])


@pytest.mark.parametrize(
    ("first", "blind", "status"),
    [("yes", "no", "check_the_text"), ("no", "unclear", "withheld"), ("yes", "yes", "answered")],
)
def test_the_checks_decide(first: str, blind: str, status: str) -> None:
    answer = ask(TEXT, "What is the fee?", model=Fake(FEE_ANSWER, first, blind=blind))
    assert answer.status == status
    assert bool(answer.statements) == (status != "withheld")


def test_no_check_when_none_is_wanted() -> None:
    answer = ask(TEXT, "What is the fee?", model=Fake(FEE_ANSWER), second_look="never")
    assert (answer.statements[0].support, purposes(answer)) == (
        "unchecked",
        ["read", "complete", "write"],
    )


class Always:
    """A check that says the same about every claim."""

    def __init__(self, support: str) -> None:
        self.support = support
        self.claims: list[Claim] = []

    def check(self, claims: Sequence[Claim]) -> list[Verdict]:
        self.claims += claims
        return [Verdict(self.support) for _ in claims]


@pytest.mark.parametrize(
    ("support", "status"),
    [("yes", "answered"), ("unclear", "check_the_text"), ("no", "withheld")],
)
def test_another_check_can_take_the_place_of_the_model(support: str, status: str) -> None:
    check, model = Always(support), Fake(FEE_ANSWER)
    answer = ask(TEXT, "What is the fee?", model=model, check=check)
    assert answer.status == status
    assert model.judged == model.blinded == []
    (claim,) = check.claims
    assert (claim.asked, claim.said) == ("What is the fee?", "The fee is $5,000.")
    assert claim.quotes == (FEE,)
    field = Field("fee_due", "whether the Buyer pays a fee", "yes_no")
    found = fill(TEXT, [field], model=Fake(gives(fee_due=[(True, FEE)])), check=Always(support))
    assert found["fee_due"].status == status


def test_the_check_does_not_get_a_whole_list_of_definitions() -> None:
    terms = [f'"Term {n}" means the thing numbered {n} in the list of things;' for n in range(90)]
    text = "In this Agreement: " + " ".join(terms)
    model = Fake(points(("It is thing 40.", terms[40])))
    assert ask(text, 'What does "Term 40" mean?', model=model)
    assert terms[40] in model.judged[0].document
    assert len(model.judged[0].document) < 1000


@pytest.mark.parametrize(
    ("new", "old", "same"),
    [
        ("It is English law that governs.", "English law governs this Agreement.", True),
        ("The fee is $5,000", "The fee is $5,000, due on signing.", True),
        ("The fee is $6,000.", "The fee is $5,000.", False),
        ("It may not assign.", "It may assign.", False),
        ("It may assign.", "It may not assign.", False),
        ("The Seller pays the Buyer.", "The Buyer pays the Seller.", False),
        ("The fee is $5,000, due on signing.", "The fee is $5,000.", False),
    ],
)
def test_only_a_true_repeat_is_dropped(new: str, old: str, same: bool) -> None:
    assert _repeats(new, old) is same


# The number of the clause

NUMBERED = """1. Payment

1.1 The Buyer shall pay the fee.

2. Assignment

  This Agreement may not be assigned by the Buyer.

Schedule of Prices

Nothing is payable for delivery. 12 Units are free.
"""


@pytest.mark.parametrize(
    ("words", "number"),
    [
        ("1.1 The Buyer shall pay the fee.", "1.1"),
        ("The Buyer shall pay the fee.", "1.1"),
        ("shall pay the fee.", "1.1"),
        ("This Agreement may not be assigned by the Buyer.", "2"),
        ("Nothing is payable for delivery.", "2"),
    ],
)
def test_a_quote_knows_its_clause(words: str, number: str) -> None:
    start = NUMBERED.index(words)
    assert clause_number(NUMBERED, Span(start, start + len(words))) == number


def test_no_clause_number_is_made_up() -> None:
    text = "  This Agreement is short.\n\nThe Buyer pays 5% of the price."
    assert clause_number(text, Span(2, 26)) is None
    assert clause_number(text, Span(text.index("The B"), len(text))) is None


def test_the_clause_is_named_when_the_question_asks_for_it() -> None:
    rule = "This Agreement may not be assigned by the Buyer."
    model = Fake(points(("It deals with assignment.", rule)))
    answer = ask(NUMBERED, "Which clause deals with assignment?", model=model)
    assert answer.text == "Clause 2 (Assignment)."
    assert answer.quotes[0].clause == "2"
    assert answer.quotes[0].to_dict()["clause"] == "2"
    model = Fake(points(("Clause 2 deals with it.", rule)))
    answer = ask(NUMBERED, "Which clause deals with assignment?", model=model)
    assert answer.text == "Clause 2 (Assignment)."
    model = Fake(points(("The Buyer may not assign it.", rule)))
    assert ask(NUMBERED, "Who may not assign it?", model=model).text == (
        "The Buyer may not assign it."
    )


def test_the_same_thing_is_said_once_with_all_its_quotes() -> None:
    model = Fake(points(("The fee is $5,000.", FEE), ("The fee is $5,000.", [FEE, LAW])))
    answer = ask(TEXT, "What is the fee?", model=model)
    assert answer.text == "The fee is $5,000."
    assert [quote.text for quote in answer.quotes] == [FEE, LAW]


def test_a_figure_in_the_next_piece_brings_that_piece_along() -> None:
    text = f"The Seller is Acme Ltd., of Mill St., POB. 325, York.\n\n{FEE}\n\n{LAW}"
    model = Fake(points(("The Seller is Acme Ltd., of POB. 325.", "The Seller is Acme")))
    answer = ask(text, "Who is the Seller?", model=model)
    assert answer.status == "answered"
    assert "325" in " ".join(quote.text for quote in answer.quotes)


def test_a_figure_further_away_does_not_count() -> None:
    text = f"{LAW}\n\n{TERM}\n\n{FEE}"
    model = Fake(points(("English law asks for $5,000.", LAW)))
    answer = ask(text, "What is the fee?", model=model)
    assert answer.status == "withheld"
    assert "figure_not_in_quote" in codes(answer)


@pytest.mark.parametrize("named", [2, 5, 102, 103])
def test_the_quote_is_the_piece_whose_words_the_statement_uses(named: int) -> None:
    said = "The Buyer pays a fee of $5,000 within 30 days."
    model = Fake({"relevant": [], "statements": [{"pieces": [named], "statement": said}]})
    answer = ask(f"{FEE}\n\n{LAW}\n\n{TERM}", "What is the fee?", model=model)
    assert [quote.text for quote in answer.quotes] == [FEE]


# What was left out

BOTH = "Which law governs it, and what is the fee?"
LAW_ONLY = points(("English law governs it.", LAW))


def test_what_was_left_out_is_added_after_its_own_check() -> None:
    model = Fake(LAW_ONLY, adds=FEE_ANSWER)
    answer = ask(TEXT, BOTH, model=model)
    assert answer.text == "English law governs it. The fee is $5,000."
    assert purposes(answer) == ["read", "complete", "write", *["judge", "blind"] * 2]
    (request,) = model.completed
    assert "- English law governs it." in request.task
    assert request.document == model.reads[0].document


@pytest.mark.parametrize(
    ("marked", "told"),
    [
        ([101, 102, 103], "[101], [103]"),
        ([102, 103, 103, 199, 3, 0, -1], "[103]"),
        ([102], None),
        ([], None),
        (["3"], None),
        ("all", None),
        ([True], None),
        (None, None),
    ],
)
def test_what_was_marked_and_not_used_is_asked_about(marked: object, told: str | None) -> None:
    def reads(request: Request) -> dict[str, object]:
        return {"relevant": marked, **LAW_ONLY(request)}

    model = Fake(reads)
    assert ask(TEXT, BOTH, model=model).text == "English law governs it."
    (request,) = model.completed
    if told is None:
        assert "marked as relevant" not in request.task
    else:
        assert f"does not use them: {told}." in request.task


@pytest.mark.parametrize(
    "adds",
    [
        LAW_ONLY,
        points(("The fee is $6,000.", FEE)),
        points(("[date]", FEE)),
        points(("It is the English law that governs it.", LAW)),
        "Hm.",
        ModelError("timeout", ""),
        Reply("{", "fake-1", "length"),
    ],
)
def test_a_useless_addition_leaves_the_answer_as_it_was(adds: Said) -> None:
    answer = ask(TEXT, BOTH, model=Fake(LAW_ONLY, adds=adds))
    assert (answer.status, answer.text) == ("answered", "English law governs it.")
    assert "6,000" not in answer.to_json()


def test_a_doubtful_addition_is_dropped() -> None:
    def judge(request: Request) -> Said:
        return "no" if "The fee is" in request.document else "yes"

    answer = ask(TEXT, BOTH, model=Fake(LAW_ONLY, judge, adds=FEE_ANSWER))
    assert (answer.status, answer.text) == ("answered", "English law governs it.")


@pytest.mark.parametrize("failed", ["judge", "blind"])
def test_a_single_addition_is_dropped_when_its_check_fails(failed: str) -> None:
    # The first check succeeds. Both attempts to check the extra sentence time out.
    timeout = ModelError("timeout", "unavailable")
    check = in_turn("yes", timeout, timeout)
    model = Fake(
        LAW_ONLY,
        judge=check if failed == "judge" else "yes",
        blind=check if failed == "blind" else "yes",
        adds=FEE_ANSWER,
    )
    answer = ask(TEXT, BOTH, model=model, hints=None)
    assert (answer.status, answer.text) == ("answered", "English law governs it.")


def test_completing_can_be_turned_off() -> None:
    model = Fake(LAW_ONLY, adds=FEE_ANSWER)
    assert ask(TEXT, BOTH, model=model, complete=False).text == "English law governs it."
    assert model.completed == []


def test_an_addition_can_be_unchecked_when_checking_was_turned_off() -> None:
    model = Fake(LAW_ONLY, adds=FEE_ANSWER)
    answer = ask(TEXT, BOTH, model=model, hints=None, second_look="never")
    assert [s.support for s in answer.statements] == ["unchecked", "unchecked"]
    assert not model.judged


def test_the_heading_is_shown_and_its_number_may_be_in_the_answer() -> None:
    parts = [f"{n}. {t}\n\n{filler(t, 2500)}" for n, t in enumerate(("Gardens", "Rivers"), 1)]
    text = "\n\n".join([*parts, "3. Assignment", filler("lanterns", 2500), FEE])
    model = Fake(points(("Clause 3 deals with the fee.", FEE)))
    answer = ask(text, "Which clause deals with the fee?", model=model, rounds=1, search=First(FEE))
    assert "(in: 3. Assignment)" in model.reads[0].document
    assert answer.status == "answered"


# Spaces left open


@pytest.mark.parametrize(
    "space", ["[date]", "[insert date]", "____ 20__", "\u00a3[\u25cf]", "....."]
)
def test_a_space_left_open_is_no_answer(space: str) -> None:
    line = f"THIS LEASE is dated {space} and made between the parties."
    model = Fake(points((space, line)))
    answer = ask(line, "What is the date?", model=model)
    assert (answer.status, codes(answer)) == ("left_blank", ["left_blank"])
    assert not answer
    assert answer.quotes[0].text == line
    assert model.judged == []


@pytest.mark.parametrize("said", ["30 days", "The rent is $500.", "Within [14] days", "", "A"])
def test_what_is_not_an_empty_space(said: str) -> None:
    assert not is_empty_field(said)


# Rounds


def test_it_stops_at_a_sound_answer() -> None:
    text = far_apart(LAW, FEE, TERM)
    model = Fake(FEE_ANSWER)
    answer = ask(text, "What fee does the Buyer pay?", model=model, search=First(FEE))
    assert answer.status == "answered"
    assert len(model.reads) == 1
    assert not answer.read_all
    assert codes(answer) == ["read_in_part"]
    assert any(s.start <= text.index(FEE) < s.end for s in answer.read)


def test_it_reads_on_after_a_miss() -> None:
    text = far_apart(LAW, FEE)
    model = Fake(in_turn(NOTHING, FEE_ANSWER))
    search = First(LAW, "gardens 0", FEE)
    answer = ask(text, "What is the fee?", model=model, search=search, hints=None)
    assert FEE not in model.reads[0].document
    assert answer.status == "answered"
    assert purposes(answer) == ["read", "again", "complete", "write", "judge", "blind"]


def test_it_reads_on_after_an_answer_was_refused_but_not_after_a_doubtful_one() -> None:
    text = far_apart(LAW, FEE)
    search = First(LAW, "gardens 0", FEE)

    def judge(request: Request) -> Said:
        return "yes" if FEE in request.document else "no"

    model = Fake(in_turn(points(("It is governed.", LAW)), FEE_ANSWER), judge, blind=judge)
    answer = ask(text, "What is the fee?", model=model, search=search, hints=None)
    assert (answer.status, answer.text) == ("answered", "The fee is $5,000.")
    assert "not_supported" not in codes(answer)
    model = Fake(points(("It is governed.", LAW)), "yes", blind="no")
    answer = ask(text, "What is the fee?", model=model, search=search, hints=None)
    assert (answer.status, answer.text) == ("check_the_text", "It is governed.")
    assert len(model.reads) == 1


@pytest.mark.parametrize("bad", ["no", "unclear"])
def test_a_bad_statement_does_not_take_a_good_one_with_it(bad: str) -> None:
    def judge(request: Request) -> Said:
        return {"verdicts": ["yes", bad] if "Item 2" in request.document else [bad]}

    said = points(("The fee is $5,000.", FEE), ("It is governed.", LAW))
    answer = ask(TEXT, "What is the fee?", model=Fake(said, judge, blind="yes"))
    assert (answer.status, answer.text) == ("answered", "The fee is $5,000.")
    assert purposes(answer) == ["read", "complete", "write", "judge", "blind", "judge", "blind"]


@pytest.mark.parametrize(
    ("verdicts", "status"),
    [(["yes", "yes"], "answered"), (["yes", "no"], "check_the_text"), (["no", "no"], "withheld")],
)
def test_too_many_verdicts_on_one_statement_are_taken_together(
    verdicts: list[str], status: str
) -> None:
    blind = "no" if status == "withheld" else "yes"
    model = Fake(points(("The fee is $5,000.", FEE)), {"verdicts": verdicts}, blind=blind)
    assert ask(TEXT, "What is the fee?", model=model, hints=None).status == status


def test_questions_for_more_than_yes_or_no_have_their_own_instructions() -> None:
    model = Fake(FEE_ANSWER)
    ask(TEXT, "What is the fee?", model=model)
    ask(TEXT, "Is there a fee?", model=model)
    assert [r.system for r in model.blinded] == [prompts.BLIND_OPEN, prompts.BLIND]


@pytest.mark.parametrize(("rounds", "status"), [(1, "not_found_in_part_read"), (None, "not_found")])
def test_not_found_needs_the_whole_document(rounds: int | None, status: str) -> None:
    text = far_apart(LAW, FEE, TERM)
    model = Fake(NOTHING)
    answer = ask(text, "Is there a penalty?", model=model, rounds=rounds)
    assert answer.status == status
    assert answer.read_all == (rounds is None)
    if rounds is None:
        shown = "".join(r.document for r in model.reads)
        assert all(fact in shown for fact in (LAW, FEE, TERM))
    else:
        assert len(model.reads) == rounds


def test_facts_bring_a_passage_forward() -> None:
    text = far_apart(LAW, "Payable at once: 5,000 euros.")
    start = text.index("5,000 euros")
    fact = _fact("money.amount", start, "5,000 euros")
    model = Fake(NOTHING)
    ask(text, "How much is it?", model=model, facts=[fact], rounds=1)
    assert "5,000 euros" in model.reads[0].document


def test_a_search_must_score_every_span() -> None:
    class Short:
        def scores(self, text: str, spans: Sequence[Span], query: str) -> list[float]:
            return [1.0]

    with pytest.raises(ValueError, match="one score for each"):
        ask(far_apart(LAW, FEE), "Fee?", model=Fake(NOTHING), search=Short())


def test_options() -> None:
    for wrong in ({"rounds": 0}, {"read": "nearest"}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            Asker(Fake(NOTHING), **wrong)
    with pytest.raises(ValueError, match="max_requests"):
        ask(far_apart(LAW, FEE), "Fee?", model=Fake(NOTHING), max_requests=1)


def test_the_preview_shows_what_would_be_sent() -> None:
    text = far_apart(LAW, FEE)
    model = Fake(NOTHING)
    asker = Asker(model)
    shown = asker.preview(text, ["What is the fee?"])
    assert model.requests == []
    asker.ask(text, "What is the fee?")
    assert tuple(model.reads) == shown


def test_many_questions_and_workers() -> None:
    questions = ["What is the fee?", "Which law governs it?"]

    def read(request: Request) -> Said:
        law = "law governs" in request.task
        return (points(("English law.", LAW)) if law else FEE_ANSWER)(request)

    answers = ask_many(TEXT, questions, model=Fake(read), workers=2)
    assert [a.text for a in answers] == ["The fee is $5,000.", "English law."]
    json.loads(answers[1].to_json())


# Finding


def test_the_search_knows_the_words_of_contracts() -> None:
    texts = ["The garden party was a success.", TERM, LAW, FEE]
    joined = "\n\n".join(texts)
    spans = [Span(joined.index(t), joined.index(t) + len(t)) for t in texts]
    scores = WordSearch().scores(joined, spans, "How long does it last?")
    assert max(scores) == scores[1] > 0
    assert "indemnification" in contract_words("Which clause deals with indemnity?")
    assert contract_words("What colour is the door?") == "What colour is the door?"


def test_the_start_counts_for_parties_and_the_date() -> None:
    text = f"1 May 2020. Acme and Bolt.\n\n{'Rain fell on the roses. ' * 300}\n\nA list of parties."
    spans = [p.span for p in split_passages(text)]
    asked = "Who are the parties and what is each called?"
    scores = WordSearch().scores(text, spans, asked)
    assert scores[0] > max(scores[12:-1])


def test_rounds_share_out_every_passage_once() -> None:
    text = far_apart(LAW, FEE)
    passages = split_passages(text)
    scores = [float(n % 5) for n in range(len(passages))]
    windows = in_rounds(text, passages, scores, [700] * len(passages))
    shown = [p for w in windows for p in w.passages]
    assert sorted(p.number for p in shown) == [p.number for p in passages]
    assert all(
        [p.number for p in w.passages] == sorted(p.number for p in w.passages) for w in windows
    )


@given(
    st.lists(st.tuples(st.integers(1, 120), st.integers(-2, 2)), max_size=50),
    st.lists(st.integers(1, 120), max_size=16),
)
def test_the_best_passage_that_still_fits_is_chosen(
    items: list[tuple[int, int]], sizes: list[int]
) -> None:
    text = ""
    passages = []
    for number, (length, _) in enumerate(items, 1):
        start = len(text)
        text += "x" * length + "\n\n"
        passages.append(Passage(number, Span(start, len(text))))
    scores = [float(score) for _, score in items]
    windows = in_rounds(text, passages, scores, sizes)

    # Try every remaining passage in order, including equal scores and oversized ones.
    waiting = sorted(passages, key=lambda p: -scores[p.number - 1])
    expected = []
    for size in sizes:
        chosen = []
        room = size
        for p in waiting:
            if not chosen or cost(text, p) <= room:
                chosen.append(p.number)
                room -= cost(text, p)
        if chosen:
            expected.append(sorted(chosen))
        waiting = [p for p in waiting if p.number not in chosen]
    assert [[p.number for p in w.passages] for w in windows] == expected


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_search_scores_cannot_choose_the_reading_order(score: float) -> None:
    passages = split_passages(FEE)
    with pytest.raises(ValueError, match="finite"):
        in_rounds(FEE, passages, [score], [600])


def test_an_unnecessarily_large_round_limit_still_reads_each_passage_once() -> None:
    model = Fake(NOTHING)
    answer = ask(TEXT, "What is the fee?", model=model, rounds=10**25, hints=None)
    assert answer.read_all
    assert len(model.reads) == 1


def test_a_list_comes_with_the_line_that_introduces_it() -> None:
    items = "(a) theft, and\n\n(b) fraud."
    text = f"{far_apart(LAW)}\n\nCause means:\n\n{items}\n\n{far_apart(FEE)}"
    passages = split_passages(text)
    scores = [1.0 * text[p.span.start : p.span.end].startswith("Cause") for p in passages]
    (window,) = in_rounds(text, passages, scores, [400])
    shown = "".join(text[p.span.start : p.span.end] for p in window.passages)
    assert "Cause means:" in shown
    assert "(a) theft" in shown


# Sentences


def test_a_long_list_is_cut_into_its_items() -> None:
    items = [
        f"({c}) deal with the {c * 9} goods in any way not agreed in writing;" for c in "abcdef"
    ]
    text = "The Tenant must not: " + " ".join(items)
    found = [text[s.start : s.end] for s in sentences(text, Span(0, len(text)))]
    assert found == ["The Tenant must not:", *items]


def test_a_sentence_keeps_its_abbreviations_and_closing_marks() -> None:
    text = 'Acme Inc. shall pay under Sec. 4 of it. It is "final." The rest follows.'
    found = [text[s.start : s.end] for s in sentences(text, Span(0, len(text)))]
    assert found == [
        "Acme Inc. shall pay under Sec. 4 of it.",
        'It is "final."',
        "The rest follows.",
    ]


@given(st.text(alphabet='ab. \n;:(")1,[]', max_size=700))
def test_sentences_are_in_order_and_lose_no_word(text: str) -> None:
    for passage in split_passages(text):
        found = sentences(text, passage.span)
        ends = [passage.span.start, *(s.end for s in found)]
        assert all(s.start >= end and len(s) for s, end in zip(found, ends, strict=False))
        assert all(s.end <= passage.span.end for s in found)
        kept = "".join(text[s.start : s.end] for s in found)
        assert kept.count("a") == text[passage.span.start : passage.span.end].count("a")
