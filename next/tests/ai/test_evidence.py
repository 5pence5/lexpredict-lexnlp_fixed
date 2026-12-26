"""Attacks on the check that quotes state what a model says they state."""

import time
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lexnext import Annotation, DateValue, Document, DurationValue, MoneyValue
from lexnext.ai.evidence import Checker, Verified, cuts_a_name, figures_agree, says_absent
from lexnext.ai.fields import Field, FieldType
from lexnext.ai.prompts import Item, Pointed
from lexnext.ai.reading import Mask
from lexnext.ai.results import Found, Statement
from lexnext.core.model import Span


def checker(text: str, names: dict[str, str] | None = None) -> Checker:
    mask = Mask(names or {})
    return Checker(mask.view(Document(text)), mask)


def state(text: str, quotes: list[str], said: str, question: str = "") -> Statement | list[str]:
    result = checker(text).statement(Item(tuple(quotes), said), [Span(0, len(text))], question)
    return result.result if isinstance(result, Verified) else [p.code for p in result]


def value(text: str, type_: FieldType, quotes: list[str], raw: object) -> Found | list[str]:
    field = Field("it", "the thing", type_)
    result = checker(text).value(field, Item(tuple(quotes), raw), [Span(0, len(text))])
    return result.result if isinstance(result, Verified) else [p.code for p in result]


@pytest.mark.parametrize("gap", ["\n\n", "\n\n[…]\n\n", "", " <PAGE> "])
@pytest.mark.parametrize("masked", [True, False])
def test_an_omitted_page_cannot_complete_a_sentence_or_a_field(gap: str, masked: bool) -> None:
    before, after = "Alder Labs shall pay ", "$500 on signing."
    doc = Document(
        before + gap + after,
        annotations=(Annotation("reading.gap", len(before), len(before + gap)),),
    )
    mask = Mask({"Alder Labs": "Buyer"} if masked else {})
    check = Checker(mask.view(doc), mask)
    all_text = check.view.text
    within = [Span(0, len(all_text))]
    item = Item((all_text,), "The price is $500.")
    result = check.statement(item, within, "What is owed?")
    assert isinstance(result, list)
    assert result[0].code == "reading_gap"
    pointed = check.pointed(Pointed((1,), "The price is $500."), within, "What is owed?")
    assert isinstance(pointed, list)
    assert pointed[0].code == "reading_gap"
    fee = check.value(Field("fee", "fee", "money"), Item((all_text,), money("500")), within)
    assert isinstance(fee, list)
    assert fee[0].code == "reading_gap"
    # The price is quotable on its own page, with original source offsets.
    right = check.statement(Item((after,), "The price is $500."), within, "What is owed?")
    assert isinstance(right, Verified)
    assert right.proofs[0].quote.span == Span(len(before + gap), len(doc.text))
    assert right.proofs[0].sentence.start >= len(mask.hide(before) + gap)


def test_a_missing_page_is_not_an_adjacent_piece_or_a_heading() -> None:
    left = "2. FEES\nThe Buyer pays"
    right = "$500, unless waived."
    doc = Document(
        left + "\n\n" + right, annotations=(Annotation("reading.gap", len(left), len(left) + 2),)
    )
    mask = Mask(())
    check = Checker(mask.view(doc), mask)
    pieces = [Span(8, len(left)), Span(len(left) + 2, len(doc.text))]
    claimed = check.pointed(Pointed((1,), "The fee is $500."), pieces, "How much?")
    assert isinstance(claimed, list)
    assert claimed[0].code == "figure_not_in_quote"
    both = check.pointed(Pointed((1, 2), "The fee is $500."), pieces, "How much?")
    assert isinstance(both, list)
    assert both[0].code == "reading_gap"
    joined = check.statement(Item(("Buyer pays", "$500"), "The fee is $500."), pieces, "How much?")
    assert isinstance(joined, list)
    assert joined[0].code == "reading_gap"
    assert check.heading(pieces[1]) is None
    price = check.statement(Item(("$500",), "The fee is $500."), pieces, "How much?")
    assert isinstance(price, Verified)
    assert price.proofs[0].quote.text == right
    assert price.proofs[0].quote.clause is None


def test_a_repeated_quote_can_have_a_good_occurrence_after_an_interrupted_one() -> None:
    text = "Pay\n\non signing. Pay on signing."
    doc = Document(text, annotations=(Annotation("reading.gap", 3, 5),))
    mask = Mask(())
    check = Checker(mask.view(doc), mask)
    result = check.statement(Item(("Pay on signing.",), "Pay."), [Span(0, len(text))], "When?")
    assert isinstance(result, Verified)
    assert result.proofs[0].quote.start == text.rindex("Pay")
    assert result.proofs[0].quote.places == 1


def test_independent_quotes_use_the_run_that_contains_them_both() -> None:
    left, right = "The Seller pays.", "The Seller pays. The price is $500."
    doc = Document(
        left + "\n\n" + right,
        annotations=(Annotation("reading.gap", len(left), len(left) + 2),),
    )
    mask = Mask(())
    check = Checker(mask.view(doc), mask)
    item = Item(("The Seller pays.", "The price is $500."), "The fee is $500.")
    result = check.statement(item, [Span(0, len(doc.text))], "How much?")
    assert isinstance(result, Verified)
    assert all(p.quote.start > len(left) for p in result.proofs)


def test_a_unit_on_an_unrelated_page_cannot_modify_a_price() -> None:
    doc = Document("Pay $500\n\nper share.", annotations=(Annotation("reading.gap", 8, 10),))
    mask = Mask(())
    check = Checker(mask.view(doc), mask)
    item = Item(("$500",), "The fee is $500.")
    result = check.statement(item, [Span(0, len(doc.text))], "What is owed?")
    assert isinstance(result, Verified)
    assert result.proofs[0].quote.text == "$500"


# Figures in a statement


@pytest.mark.parametrize(
    ("statement", "evidence"),
    [
        ("The fee is $5 million.", "a fee of $5,000,000"),
        ("The fee is $5,000,000.", "a fee of five million dollars"),
        ("The fee is $1.5 million.", "the sum of $1,500,000"),
        ("The fee is USD 5,000.", "a fee of $5,000"),
        ("It pays $5 to $7 million.", "between $5 million and $7 million"),
        ("The cap is $300.", "Cap ........ 300"),
        ("It starts on 1 March 2024.", "the first day of March, 2024"),
        ("It starts on March 1, 2024.", "from 03/01/2024 onwards"),
        ("It ends in March 2024.", "on 31 March 2024"),
        ("The notice is 30 days.", "within thirty (30) days"),
        ("The term is 18 months.", "eighteen (18) full calendar months"),
        ("The rate is 5.5%.", "at 5.50% per annum"),
        ("The interest is five percent.", "5% interest"),
        ("Sections 1, 2 and 3 survive.", "Sections 1,2,3 survive"),
        ("Two conditions apply.", "if A pays and B signs"),
        ("Rent is $2,000 a month for 3 years.", "monthly rent of $2,000 for three (3) years"),
        ("It lasts for a year.", "until the first anniversary"),
    ],
)
def test_the_same_figure_in_another_form_agrees(statement: str, evidence: str) -> None:
    assert figures_agree(statement, evidence, "")


@pytest.mark.parametrize(
    ("statement", "evidence"),
    [
        ("The fee is $5.", "a fee of $5 million"),
        ("The fee is $5 million.", "a fee of $5"),
        ("The fee is $5.", "a term of 5 years"),
        ("The rate is 5%.", "a term of 5 years"),
        ("The rate is 55%.", "at 5,5 %"),
        ("The fee is \u20ac5,000.", "a fee of $5,000"),
        ("The fee is CAD 5,000.", "a fee of $5,000"),
        ("The fee is ten million dollars.", "a fee of $5"),
        ("There are ninety directors.", "it has nine directors"),
        ("It pays $5,000,000 for 50 units.", "it pays $5 million for units"),
        ("On 1 March 2024 it had 3 directors.", "as of March 1, 2024 it had directors"),
        ("It starts on 2 March 2024.", "on 1 March 2024, in 2 copies"),
        ("The notice is 30 days.", "within thirty (30) business days"),
        ("The notice is 30 days.", "within thirty (30) trading days"),
        ("The notice is 30 business days.", "within thirty (30) days"),
        ("The term is one year.", "a term of twelve (12) months"),
        ("The term is 12 months.", "a term of one year"),
        ("The total is $15.", "$5 for A and $10 for B"),
        ("See Section 5.10.", "under Section 5.1"),
        ("Name5 pays 5 units.", "Name5 pays units"),
        ("Name7 pays.", "Name1 pays"),
    ],
)
def test_another_figure_does_not_agree(statement: str, evidence: str) -> None:
    assert not figures_agree(statement, evidence, "")


def test_a_figure_from_the_question_is_not_an_answer() -> None:
    question = "Is the notice period 30 days?"
    evidence = "on sixty (60) days' notice"
    assert not figures_agree("Yes, it is 30 days.", evidence, question)
    assert figures_agree("No, it is 60 days, not 30 days.", evidence, question)
    assert figures_agree("After 30 days it ends.", "it ends after that period", question)


@pytest.mark.parametrize(
    "statement",
    [
        "The agreement does not mention a cap.",
        "The document is silent on this.",
        "There is no governing law clause in the document.",
        "The term isn't specified.",
        "Governing law is not provided.",
        "The price was not found in the document.",
        "This cannot be determined.",
        "The passages contain no renewal clause.",
        "No information is given about fees.",
        "The contract doesn\u2019t state a price.",
        "N/A",
        "Not specified.",
    ],
)
def test_silence_is_recognised(statement: str) -> None:
    assert says_absent(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "No information may be disclosed to third parties.",
        "The Services are not provided on Sundays.",
        "The Buyer is not found liable.",
        "The agreement ends if a party that does not state its reasons leaves.",
        "The Seller does not provide a warranty.",
        "The Buyer shall not state that it owns the mark.",
        "None of the parties may assign.",
        "",
    ],
)
def test_a_negative_answer_is_not_silence(statement: str) -> None:
    assert not says_absent(statement)


# Statements


def test_a_statement_gets_the_words_of_the_source() -> None:
    text = "The  Buyer\nshall pay $5,000. It may sell."
    result = state(text, ["The Buyer shall pay $5,000."], "The Buyer pays $5,000.")
    assert isinstance(result, Statement)
    (quote,) = result.quotes
    assert (quote.text, quote.exact, quote.widened) == (
        "The  Buyer\nshall pay $5,000.",
        False,
        False,
    )


def test_one_bad_quote_spoils_a_statement() -> None:
    text = "The Buyer shall pay $5 million."
    assert state(text, ["The Buyer shall pay", "The Seller"], "It pays.") == ["not_in_text"]
    assert state(text, ["shall pay $5"], "It pays $5.") == ["cuts_a_word"]
    assert state(text, [], "It pays.") == ["no_quote"]
    assert state(text, ["The Buyer shall pay"], "It pays $6 million.") == ["figure_not_in_quote"]


def test_a_quote_without_its_not_is_shown_with_it() -> None:
    text = "Term. The Seller shall not:\n\n(a) sell the Goods;\n\n(b) lend them.\n\nOther text."
    result = state(text, ["sell the Goods"], "The Seller sells the Goods.")
    assert isinstance(result, Statement)
    assert result.quotes[0].widened
    assert result.quotes[0].text.startswith("The Seller shall not:")


def test_quotes_of_a_masked_text_come_from_the_source() -> None:
    masked = checker("Acme  Ltd shall pay 5 units.", {"Acme Ltd": "Name1"})
    result = masked.statement(
        Item(("Name1 shall pay 5 units.",), "Name1 pays 5."), [Span(0, 24)], ""
    )
    assert isinstance(result, Verified)
    assert result.result.quotes[0].text == "Acme  Ltd shall pay 5 units."
    assert result.result.text == "Acme Ltd pays 5."


# Values


def money(amount: str, currency: str | None = None) -> dict[str, str | None]:
    return {"amount": amount, "currency": currency}


def days(count: str, *, business: bool = False) -> dict[str, object]:
    return {"count": count, "unit": "day", "business_days": business}


@pytest.mark.parametrize(
    ("text", "type_", "quote", "raw"),
    [
        ("a fee of $5 million", "money", "a fee of $5 million", money("5", "USD")),
        ("a fee of $5,000", "money", "a fee of $5,000", money("5000", "CAD")),
        ("a fee of C$5,000", "money", "a fee of C$5,000", money("5000", "USD")),
        ("a fee of C$5,000", "money", "a fee of C$5,000", money("5000")),
        ("in 30 business days", "duration", "in 30 business days", days("30")),
        ("in 30 days", "duration", "in 30 days", days("30", business=True)),
        ("on 1 March 2024 it", "date", "March 2024 it", "2024-03"),
        ("on 1 March 2024; March 2024 it", "date", "March 2024;", "2024-03"),
        ("a rate of 5 years", "percent", "a rate of 5 years", "5"),
        ("Name1 and x", "number", "Name1 and x", "1"),
        ("the Buyer pays", "text", "the Buyer pays", "the Seller"),
        ("a non-exclusive right", "text", "a non-exclusive right", "exclusive right"),
    ],
)
def test_a_value_that_is_not_in_its_quote(
    text: str, type_: FieldType, quote: str, raw: object
) -> None:
    assert value(text, type_, [quote], raw) == ["value_not_in_quote"]


@pytest.mark.parametrize("part", ["Acme", "Holdings Ltd"])
def test_a_value_that_is_part_of_a_name(part: str) -> None:
    quote = "by Acme Holdings Ltd"
    assert value(quote, "text", [quote], part) == ["part_of_a_name"]


@pytest.mark.parametrize(
    "raw",
    [None, 5, True, [], {}, "", "abc", "1e5", "nan", {"amount": 5.5}, {"amount": "5", "x": 1}],
)
@pytest.mark.parametrize("type_", ["money", "duration", "date", "percent", "number", "choice"])
def test_a_value_of_the_wrong_form_is_a_problem(type_: FieldType, raw: object) -> None:
    text = "The Buyer pays."
    field = Field("it", "the thing", type_, ("yes", "no") if type_ == "choice" else ())
    result = checker(text).value(field, Item(("The Buyer pays.",), raw), [Span(0, len(text))])
    assert not isinstance(result, Verified)
    assert {p.code for p in result} <= {"bad_value", "value_not_in_quote"}


def test_a_bare_dollar_keeps_its_doubt() -> None:
    result = value("a fee of $5,000", "money", ["a fee of $5,000"], money("5000", "usd"))
    assert isinstance(result, Found)
    assert result.value == MoneyValue(Decimal(5000))
    assert result.other_readings == (MoneyValue(Decimal(5000), "USD"),)


def test_an_ambiguous_date_gives_both_readings() -> None:
    result = value("from 01/03/2024 on", "date", ["from 01/03/2024 on"], "2024-03-01")
    assert isinstance(result, Found)
    assert result.value == DateValue(2024, 3, 1)
    assert result.other_readings == (DateValue(2024, 1, 3),)


def test_values_that_are_stated() -> None:
    result = value(
        "in 30 business days", "duration", ["30 business days"], days("30", business=True)
    )
    assert isinstance(result, Found)
    assert result.value == DurationValue(Decimal(30), "day", business=True)
    # The name also stands alone, and that is the place given.
    text = "Acme Holdings Ltd (Acme) shall pay."
    named = value(text, "text", [text], "Acme")
    assert isinstance(named, Found)
    assert named.position == Span(19, 23)


@pytest.mark.parametrize(
    ("text", "name", "cut"),
    [
        ("between Acme, Inc. and", "Acme", True),
        ("between Acme & Sons Ltd and", "Acme", True),
        ("Acme Holdings Ltd and", "Acme Holdings Ltd", False),
        ("a Delaware Corporation", "Delaware", False),
        ("John Smith and Beta Ltd", "John Smith", False),
        ("John Smith, Trust Officer", "John Smith", False),
        ("The Company shall", "Company", False),
        ("the laws of New York. Acme Ltd", "New York", False),
    ],
)
def test_part_of_a_company_name(text: str, name: str, cut: bool) -> None:
    start = text.index(name)
    assert cuts_a_name(text, Span(start, start + len(name))) == cut


# Any text, and time


@given(st.text(), st.text(), st.text())
def test_no_text_raises(statement: str, evidence: str, question: str) -> None:
    figures_agree(statement, evidence, question)
    says_absent(statement)


@given(st.text(alphabet="$5.,0 %-/()million days Name\u0665\u00b2\uff15"))
def test_a_statement_agrees_with_itself(text: str) -> None:
    assert figures_agree(text, text, "")


@pytest.mark.parametrize(
    "unit",
    ["5,", "$5 million ", "a ", " no", "1,000,000,", "agreement ", "Section 5 ", "Acme ", "\ud800"],
)
def test_long_repeated_text_takes_no_longer_than_its_length(unit: str) -> None:
    text = unit * (100_000 // len(unit))
    started = time.perf_counter()
    figures_agree(text, "a fee of 7", "")
    figures_agree("The fee is $7.", text, "")
    says_absent(text)
    cuts_a_name(text, Span(0, 4))
    assert time.perf_counter() - started < 10


def test_a_quote_with_very_many_places_is_checked_quickly() -> None:
    text = "within 5 days " * 7000
    started = time.perf_counter()
    assert value(text, "duration", ["5 days"], days("6")) == ["value_not_in_quote"]
    assert time.perf_counter() - started < 5
