"""Tests for writing an answer again from the chosen sentences, and for naming clauses."""

import pytest

from lexnext.ai import ModelError, Request, ask, prompts
from lexnext.ai.places import Places
from lexnext.core.model import Span
from tests.ai.fakes import NOTHING, Fake, Said, Script, filler, in_turn, points

BAN = "The Tenant shall not keep pets, unless the Landlord agrees in writing."
SIGNS = "The Tenant shall not put up signs."
COST = "Each breach costs the Tenant $200."
TEXT = f"{BAN} {SIGNS} {COST}\n\n" + "\n\n".join(filler(f"garden {n}", 300) for n in range(3))
QUESTION = "What must the Tenant not do?"
SHORT = points(("Pets are banned.", BAN))


def _marks(answer: Script, *words: str) -> Script:
    """The same reply, with these pieces marked as relevant too."""

    def script(request: Request) -> Said:
        reply = answer(request)
        assert isinstance(reply, dict)
        lines = [line for line in request.document.splitlines() if line.startswith("[")]
        reply["relevant"] = [int(line[1:4]) for w in words for line in lines if w in line]
        return reply

    return script


def test_a_dropped_condition_comes_back() -> None:
    whole = "The Tenant shall not keep pets unless the Landlord agrees in writing."
    model = Fake(SHORT, writes=points((whole, BAN)))
    answer = ask(TEXT, QUESTION, model=model)
    assert (answer.status, answer.text) == ("answered", whole)
    (written,) = model.written
    assert BAN in written.document
    assert SIGNS not in written.document
    assert QUESTION in written.task
    assert "not allowed" in written.task
    assert whole in model.judged[0].document


def test_a_sentence_that_was_only_marked_gets_its_own_check() -> None:
    model = Fake(_marks(SHORT, BAN, SIGNS), writes=points((BAN, BAN), (SIGNS, SIGNS)))
    answer = ask(TEXT, QUESTION, model=model)
    assert [s.text for s in answer.statements] == [BAN, SIGNS]
    assert SIGNS in model.written[0].document
    assert SIGNS not in model.judged[0].document.split("Item 2")[0].split("<<<QUOTE")[0]
    assert len(model.judged) == 2


def test_nothing_is_written_again_when_nothing_was_dropped() -> None:
    model = Fake(points((BAN, BAN)))
    assert ask(TEXT, QUESTION, model=model).text == BAN
    assert model.written == []


def test_a_missing_not_requires_another_look_even_if_every_long_word_is_there() -> None:
    rule = "The Tenant shall not assign the licence to another company."
    model = Fake(points((rule.replace("not ", ""), rule)), writes=points((rule, rule)))
    answer = ask(rule, "Must the Tenant assign the licence?", model=model, hints=None)
    assert answer.text == rule
    assert len(model.written) == 1


def test_a_rewrite_cannot_erase_a_prohibition() -> None:
    rule = "The Tenant shall not keep pets."
    model = Fake(points((rule, BAN)), writes=points((rule.replace("not ", ""), BAN)))
    answer = ask(TEXT, QUESTION, model=model, hints=None)
    assert len(model.written) == 1
    assert answer.text == rule


@pytest.mark.parametrize("original", ["yes", "no"])
def test_if_the_rewrite_is_refused_the_original_has_to_pass_its_own_checks(original: str) -> None:
    model = Fake(
        SHORT,
        judge=in_turn("no", original),
        blind=in_turn("no", original),
        writes=points(("The Tenant must keep pets.", BAN)),
    )
    answer = ask(TEXT, QUESTION, model=model, hints=None)
    assert len(model.judged) == len(model.blinded) == 2
    assert "Pets are banned." in model.judged[1].document
    assert "must keep pets" not in answer.to_json()
    if original == "yes":
        assert (answer.status, answer.text) == ("answered", "Pets are banned.")
    else:
        assert (answer.status, answer.text) == ("withheld", None)


def test_a_figure_of_the_first_answer_is_never_lost() -> None:
    first = points(("Pets are banned.", BAN), ("A breach costs $200.", COST))
    model = Fake(first, writes=points((BAN, BAN)))
    texts = [s.text for s in ask(TEXT, QUESTION, model=model).statements]
    assert texts == [BAN, "A breach costs $200."]


@pytest.mark.parametrize(
    "bad", [NOTHING, "no JSON", ModelError("unreachable", "down"), points(("Pets cost $900.", BAN))]
)
def test_the_first_answer_stays_when_writing_fails(bad: Said | Script) -> None:
    answer = ask(TEXT, QUESTION, model=Fake(SHORT, writes=bad))
    assert (answer.status, answer.text) == ("answered", "Pets are banned.")


LEASE = (
    "1. Rent\nThe Tenant pays the rent each month.\n\n"
    "2. Transfer\n2.1 The Tenant shall not assign the lease.\n"
    "2.2 The Landlord may assign the lease.\n2.3 No sublease is allowed.\n\n"
    "3. Insurance\n(a) The Tenant insures the contents.\n(b) The Landlord insures the building.\n"
)


def _at(*words: str) -> list[Span]:
    return [Span(LEASE.index(w), LEASE.index(w) + len(w)) for w in words]


@pytest.mark.parametrize(
    ("words", "name"),
    [
        (["1. Rent"], "Clause 1 (Rent)"),
        (["The Tenant pays"], "Clause 1 (Rent)"),
        (["2.1 The"], "Clause 2.1 (Transfer)"),
        (["(b) The"], "Clause 3(b) (Insurance)"),
        (["2. Transfer", "2.1 The"], "Clause 2 (Transfer)"),
        (["2.1 The", "2.2 The", "2.3 No"], "Clause 2 (Transfer)"),
        (["2.2 The", "1. Rent"], "Clause 1 (Rent) and Clause 2.2 (Transfer)"),
    ],
)
def test_clauses_are_named_from_the_outline(words: list[str], name: str) -> None:
    assert Places(LEASE).name(_at(*words)) == name


def test_a_text_without_clauses_has_no_names() -> None:
    assert Places("The Tenant pays the rent.").name([Span(0, 10)]) is None
    assert Places("The Tenant pays the rent.").name([]) is None


def test_the_number_of_a_piece_never_passes_for_a_clause() -> None:
    model = Fake(points((f"Clause {prompts.FIRST_PIECE + 7} (Insurance)", "3. Insurance")))
    answer = ask(LEASE, "Which clause deals with insurance?", model=model)
    assert (answer.status, answer.text) == ("answered", "Clause 3 (Insurance).")


def test_a_clause_name_does_not_excuse_an_invalid_citation() -> None:
    def mixed(request: Request) -> Said:
        reply = points(("Clause 3", "3. Insurance"))(request)
        assert isinstance(reply, dict)
        reply["statements"][0]["pieces"].append(98765)
        return reply

    answer = ask(LEASE, "Which clause covers insurance?", model=Fake(mixed), correct=0, hints=None)
    assert answer.status == "withheld"
    assert "no_such_piece" in [issue.code for issue in answer.issues]


def test_a_short_clause_does_not_take_the_quote_of_the_next_clause() -> None:
    text = "1. Rent\n\n2. Insurance\n\n3. Costs\nThe Tenant pays the fees in full."
    model = Fake(points(("Clause 2", "2. Insurance")))
    answer = ask(text, "Which clause covers insurance?", model=model, hints=None)
    assert answer.text == "Clause 2."
    assert [q.text for q in answer.quotes] == ["2. Insurance"]


def test_a_number_on_its_own_keeps_the_following_sentence_of_its_clause() -> None:
    model = Fake(points(("Clause 1", "1.")))
    answer = ask(LEASE, "Which clause covers rent?", model=model, hints=None)
    assert answer.text == "Clause 1 (Rent)."
    assert [q.text for q in answer.quotes] == ["1.", "Rent\nThe Tenant pays the rent each month."]


def test_a_number_on_its_own_does_not_pull_in_a_distant_sentence() -> None:
    text = "1. Rent\nThe Tenant pays rent. It is due monthly."
    places = Places(text)
    number = Span(0, 2)
    assert places.continues(number, Span(3, text.index(" It")))
    assert not places.continues(number, Span(text.index("It"), len(text)))


def test_a_sentence_the_writer_did_not_use_needs_its_own_check() -> None:
    first = points(("Pets are banned.", BAN), ("Signs are banned.", SIGNS))
    model = Fake(first, writes=points((BAN, BAN)))
    assert [s.text for s in ask(TEXT, QUESTION, model=model).statements] == [
        BAN,
        "Signs are banned.",
    ]
    assert len(model.judged) == 2


def test_an_empty_space_is_not_lost() -> None:
    text = "This lease is made between Acme Ltd (the Landlord) and ________ (the Tenant)."
    first = points(("Acme Ltd is the Landlord. ________ is the Tenant.", text))
    model = Fake(first, writes=points(("Acme Ltd is the Landlord.", text)))
    answer = ask(text, "Who are the parties?", model=model)
    assert "________ is the Tenant" in str(answer.text)


def test_what_follows_a_breach_is_read_from_the_whole_clause() -> None:
    rule = "If the Tenant keeps pets, the Tenant pays $200."
    also = "The Landlord may then end the lease."
    text = f"1. Rent\nRent is due monthly.\n\n2. Pets\n2.1 {rule}\n2.2 {also}\n"
    question = "What happens if the Tenant keeps pets?"
    model = Fake(points((rule, rule)), writes=points((rule, rule), (also, also)))
    assert also in str(ask(text, question, model=model).text)
    assert also in model.written[0].document
    assert "Rent is due" not in model.written[0].document
    list_model = Fake(SHORT)
    ask(TEXT, QUESTION, model=list_model)
    assert SIGNS not in list_model.written[0].document


def test_a_party_of_the_first_answer_is_not_lost() -> None:
    text = "We refer to the agreement between Acme Ltd (the Company) and Brightwater Bank."
    first = points(("Acme Ltd is the Company and the other party is Brightwater Bank.", text))
    model = Fake(first, writes=points(("Acme Ltd is the Company.", text)))
    assert "Brightwater" in str(ask(text, "Who are the parties?", model=model).text)


@pytest.mark.parametrize("name", ["Acme Ltd", "ABC", "ABC LLC", "Élan", "3M", "eBay"])
def test_a_party_named_first_or_by_initials_is_kept(name: str) -> None:
    text = f"The contracting companies are {name} and Brightwater Bank of England."
    first = points((f"{name} and Brightwater Bank are the parties.", text))
    model = Fake(first, writes=points(("Brightwater Bank is one party.", text)))
    answer = ask(text, "Who are the parties?", model=model, hints=None)
    assert len(model.written) == 1
    assert name in str(answer.text)
    assert "Brightwater Bank" in str(answer.text)
    assert len(answer.statements) == 1


@pytest.mark.parametrize(
    ("terms", "short"),
    [
        ("Pay $5 within 5 days.", "Pay $5."),
        ("There is a 5% surcharge and a $5 fee.", "There is a 5% surcharge."),
        ("Delivery is due within ten working days.", "Delivery is due."),
        ("Rent is due on 5 March and 5 June.", "Rent is due on 5 June."),
        ("Pay the fee within one business day.", "Pay the fee."),
    ],
)
def test_rewriting_cannot_drop_a_unit_when_the_number_is_still_there(
    terms: str, short: str
) -> None:
    text = "The following terms apply to all orders placed in writing: " + terms
    model = Fake(points((terms, text)), writes=points((short, text)))
    answer = ask(text, "What terms apply?", model=model, hints=None)
    assert len(model.written) == 1
    assert answer.text == terms


def test_an_amount_in_another_sentence_does_not_make_up_for_a_dropped_amount() -> None:
    fee = "The Tenant who rents this property pays a fee of $5 for each set of keys."
    rent = "The Tenant also pays a rent of $5."
    first = points(("The fee is $5.", fee), ("Rent is $5.", rent))
    model = Fake(first, writes=points(("The Tenant pays a fee.", fee), ("Rent is $5.", rent)))
    answer = ask(f"{fee} {rent}", "What must be paid?", model=model, hints=None)
    assert len(model.written) == 1
    assert [s.text for s in answer.statements] == ["The fee is $5.", "Rent is $5."]


def test_a_title_above_a_number_belongs_to_the_clause_below() -> None:
    text = "1. Rent is due monthly.\n\nNOTICES\n\n2. Notices must be in writing.\n"
    start = text.index("NOTICES")
    assert str(Places(text).name([Span(start, len(text))])).startswith("Clause 2")
