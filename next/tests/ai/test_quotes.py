"""Attacks on the quote check: a quote must be there, be whole, and leave nothing out."""

import re
import time
import unicodedata
from itertools import pairwise

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from lexnext.ai.quotes import (
    MAX_SENTENCE,
    Failure,
    QuoteFinder,
    merge_spans,
    near,
    omits_a_condition,
    sentence_around,
)
from lexnext.core.model import Span


def found(document: str, quote: str) -> list[str] | str:
    """What the source says at each place of the quote, or the code of the refusal."""
    result = QuoteFinder(document).find(quote)
    if isinstance(result, Failure):
        return result.code
    return [document[m.span.start : m.span.end] for m in result]


def shown(document: str, quote: str) -> str:
    """What a reader gets to see: the quote, or its sentence when it leaves out a condition."""
    result = QuoteFinder(document).find(quote)
    assert not isinstance(result, Failure), result
    span = result[0].span
    sentence = sentence_around(document, span)
    if omits_a_condition(document, span, sentence):
        span = sentence
    return document[span.start : span.end]


# Words that are not there


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("The Buyer shall pay.", "The Seller shall pay."),
        ("The Buyer shall pay.", "the Buyer shall pay."),
        ("The Buyer shall pay. The Seller shall sign.", "The Buyer shall pay ... shall sign."),
        ("The Buyer shall pay. It is due.", "The Buyer shall pay. The Buyer shall pay."),
        ("The Buyer shall not pay.", "The Buyer shall pay."),
        ("The Buyer shall pay.", "The B\u0443yer shall pay."),  # a Cyrillic letter
        ("The Buyer shall pay.", "The Buyer shall pay\u0301."),
        ("The Buyer shall pay.", "The Buyer shall p\x00ay."),
        ("The Buyer shall pay.", "The Buyer\ud800 shall pay."),
        ("The resign date", "The re-sign date"),
        ("They re-\nsign it", "They resign it"),
        ("thirty business days", "thirty days"),
    ],
)
def test_other_words_are_not_in_the_text(document: str, quote: str) -> None:
    assert found(document, quote) == "not_in_text"


@pytest.mark.parametrize("quote", ["", " ", "5", "$5", "\u200b\u200b", "...", '""', "\ud800"])
def test_a_quote_needs_two_letters_or_digits(quote: str) -> None:
    assert found('a "" $5 ...', quote) == "too_short"


# Cut words and figures


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("a non-exclusive licence", "exclusive licence"),
        ("a non\u2013exclusive licence", "exclusive licence"),
        ("a non-\n   exclusive licence", "exclusive licence"),
        ("a non exclusive licence", "exclusive licence"),
        ("the indemni-\nfication clause", "the indemni"),
        ("the indemni-\nfication clause", "fication clause"),
        ("they can't sell", "they can"),
        ("they can\u02bct sell", "they can"),
        ("they can`t sell", "they can"),
        ("they cannot sell", "they can"),
        ("by AT&T Inc", "by AT"),
        ("ex\u200bclusive right", "clusive right"),
        ("ex\u200bclusive right", "\u200bclusive right"),
        ("ex\u202cclusive right", "clusive right"),
        ("the cafe\u0301 is", "the cafe"),
        ("the caf\u00e9 is", "the cafe"),
        ("where AB =\u0338 CD", "where AB ="),
        ("the speci\x00c case", "the speci"),
    ],
)
def test_a_cut_word_is_refused(document: str, quote: str) -> None:
    assert found(document, quote) in ("cuts_a_word", "not_in_text")


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("within 130 days", "30 days"),
        ("a fee of $15,000", "5,000"),
        ("a fee of $5,000", "a fee of $5"),
        ("a fee of $5,000", "a fee of $5,"),
        ("a fee of $5,000", "5,000"),
        ("a fee of $ 5,000", "5,000"),
        ("a fee of C$5,000", "$5,000"),
        ("a fee of 5,000\u20ac", "a fee of 5,000"),
        ("a fee of USD 5,000", "5,000"),
        ("a fee of USD 5,000", "a fee of USD"),
        ("a fee of 5,000 CAD", "5,000"),
        ("a fee of 5,000 CAD", "CAD"),
        ("a fee of 5,000 TRY", "5,000"),
        ("a fee of USD\u00a0-500", "-500"),
        ("a fee of -USD 500", "USD 500"),
        ("a fee of +1,200 EUR", "1,200 EUR"),
        ("a fee of 500 US dollars", "500"),
        ("a fee of six dollars", "six"),
        ("a fee of US $200", "$200"),
        ("a fee of $5 M", "a fee of $5"),
        ("a fee of - 500", "500"),
        ("a fee of + $500", "$500"),
        ("a return of negative 5 percent", "5 percent"),
        ("a fee of minus $500", "$500"),
        ("a fee of USD - 500", "500"),
        ("a fee of $ - 500", "500"),
        ("a loss of -$5,000", "$5,000"),
        ("a loss of -5,000", "5,000"),
        ("a loss of − $500", "$500"),
        ("a loss of minus USD 500", "USD 500"),
        ("an adjustment of negative $500", "$500"),
        ("Fee\t($500)\nTax\t$12", "$500"),
        ("Fee | (USD 500) | Tax", "USD 500"),
        ("an amount of USD 500", "500"),
        ("an amount of 500 EUR", "500"),
        ("a holding of $500 per share", "$500"),
        ("a charge of $500/month", "a charge of $500"),
        ("a charge of $500 per user per month", "$500 per user"),
        ("a rate of 3.25% per annum", "3.25%"),
        ("a rate of five per cent per day", "five per cent"),
        ("a fee of $500 per\u200b calendar month", "$500"),
        ("a fee of $5 million", "a fee of $5"),
        ("a fee of $5\u00a0\nMillion", "a fee of $5"),
        ("a fee of $5\u200b million", "a fee of $5"),
        ("a fee of $5-million", "a fee of $5"),
        ("a fee of five (5) million", "a fee of five (5)"),
        ("a fee of five (5) million", "a fee of five"),
        ("a fee of $5 million dollars", "million dollars"),
        ("a fee of $5 to $7 million", "a fee of $5"),
        ("a fee of $1 000 000", "a fee of $1"),
        ("a fee of $1 000 000", "000 000"),
        ("a rate of 5.25%", "a rate of 5"),
        ("a rate of 5.25%", "a rate of 5."),
        ("a rate of 5.25%", ".25%"),
        ("a rate of .25%", "25%"),
        ("a share of 25 per cent", "a share of 25"),
        ("a share of 25%", "a share of 25"),
        ("a term of 5 1/2 years", "a term of 5"),
        ("a term of 5 1/2 years", "1/2 years"),
        ("a term of 5\u00bd years", "a term of 5"),
        ("a term of thirty five days", "five days"),
        ("a term of thirty five days", "a term of thirty"),
        ("a term of one hundred and five days", "five days"),
        ("within 5\u201310 days", "10 days"),
        ("within 5 to 10 days", "10 days"),
        ("within five to ten days", "within five"),
        ("on 01/12/2024", "12/2024"),
        ("at 10:30 sharp", "30 sharp"),
        ("a fee of 15\x00000", "a fee of 15"),
    ],
)
def test_a_cut_figure_is_refused(document: str, quote: str) -> None:
    assert found(document, quote) == "cuts_a_word"


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("the Buyer's duty", "the Buyer"),
        ("the greater of £250,000 and 150% of fees", "£250,000"),
        ("the lesser of $10 or 2 percent of fees", "$10"),
        ("the greater of USD 500 and 10%", "USD 500"),
        ("the terms apply to ALL 500 parcels", "500 parcels"),
        ("a fee of USD\u00a0-500", "USD\u00a0-500"),
        ("a fee of -USD 500", "-USD 500"),
        ("a fee of +1,200 EUR", "+1,200 EUR"),
        ("a fee of US $200", "US $200"),
        ("a fee of $5 M", "$5 M"),
        ("$300    $400", "$300"),
        ("USD 300    USD 400", "USD 400"),
        ("USD 300    USD 400", "USD 300"),
        ("Delivery fee - $500", "$500"),
        ("Allocation - - - 42 per cent", "42 per cent"),
        ("Fees and allowances:\n    -    20% of salary", "20% of salary"),
        ("Liability = $5,250 \u2212 $1,500", "$1,500"),
        ("Liability = $5,250 minus $1,500", "$1,500"),
        ("$10 selling price minus $4.25 in costs", "$4.25"),
        ("Sales $ - 0 % of revenue", "0 % of revenue"),
        ("Services\u2014The Seller shall", "The Seller shall"),
        ("Fees- The Buyer shall pay", "The Buyer shall pay"),
        ("within thirty (30) days", "thirty (30) days"),
        ("Section 5(a) applies", "Section 5"),
        ("Name: __John Smith__", "John Smith"),
        ("due in 2023 2022", "due in 2023"),
        ("between one and five days", "five days"),
        ("Section 5 Percentage Rent", "Section 5"),
        ("The price ($500) is fixed.", "$500"),
        ("Pay $500 per Section 5.", "$500"),
        ("Pay $500 per user per month.", "$500 per user per month"),
        ("Pay USD 500 per share.", "USD 500 per share"),
        ("A change of minus USD 500.", "minus USD 500"),
        ("A change of − $500.", "− $500"),
        ("Fee\t($500)\nTax\t$12", "($500)"),
    ],
)
def test_a_whole_word_or_figure_is_accepted(document: str, quote: str) -> None:
    assert found(document, quote) == [quote]


# The same words in another form


@pytest.mark.parametrize(
    ("document", "quote", "source"),
    [
        ("The  Buyer\n     shall\tpay.", "The Buyer shall pay.", "The  Buyer\n     shall\tpay."),
        ("the ``Buyer'' pays", "the \u201cBuyer\u201d pays", "the ``Buyer'' pays"),
        ("called the ``Buyer''", 'the "Buyer"', "the ``Buyer''"),
        ("called the ''Buyer`\u00b4", 'the "Buyer"', "the ''Buyer`\u00b4"),
        ("the Buyer\u2019s duty", "the Buyer's duty", "the Buyer\u2019s duty"),
        ("the term -- if any", "the term \u2014 if any", "the term -- if any"),
        ("a non-\n  exclusive right", "a non-exclusive right", "a non-\n  exclusive right"),
        ("a non-\n  exclusive right", "a non- exclusive right", "a non-\n  exclusive right"),
        ("Rent   $    5,000", "Rent $5,000", "Rent   $    5,000"),
        ("Loss $ (5,000 )", "Loss $(5,000)", "Loss $ (5,000 )"),
        ("a rate of 5 %", "a rate of 5%", "a rate of 5 %"),
        ("the o\ufb03ce", "the office", "the o\ufb03ce"),
        ("the ex\u00adclusive right", "the exclusive right", "the ex\u00adclusive right"),
        ("the \uff22uyer", "the Buyer", "the \uff22uyer"),
        ("the cafe\u0301", "the caf\u00e9", "the cafe\u0301"),
        ("The Buyer pays", '"The Buyer pays"', "The Buyer pays"),
        ("\u2612\ufe0e Yes, it is", "\u2612 Yes, it is", "\u2612\ufe0e Yes, it is"),
    ],
)
def test_spacing_and_glyphs_may_differ(document: str, quote: str, source: str) -> None:
    assert found(document, quote) == [source]


def test_every_place_is_given_also_when_places_overlap() -> None:
    assert len(found("ab ab ab", "ab ab")) == 2
    assert found("xab ab ab", "ab ab") == ["ab ab"]


def test_a_quote_must_be_in_the_part_that_was_shown() -> None:
    finder = QuoteFinder("The Buyer pays. The Seller signs.")
    assert finder.find("The Seller signs.", within=[Span(0, 16)]) == Failure("not_in_text")
    assert finder.find("pays. The", within=[Span(0, 16), Span(16, 33)]) != Failure("not_in_text")
    assert finder.find("pays. The", within=[Span(0, 15), Span(16, 33)]) == Failure("not_in_text")


def test_repeated_prices_in_different_contexts_keep_only_whole_amounts() -> None:
    line = "The fee is 25 today. The bonus is 25 million. The balance is $25."
    text = "\n".join([line] * 200)
    finder = QuoteFinder(text)
    offsets = [i * (len(line) + 1) + line.index("25") for i in range(200)]
    matches = finder.find("25")
    assert not isinstance(matches, Failure)
    assert [m.span for m in matches] == [Span(i, i + 2) for i in offsets]
    assert all(m.exact for m in matches)
    # The same finder may now be used on a differently restricted excerpt.
    assert finder.find("25", within=[Span(offsets[-1], offsets[-1] + 2)]) == matches[-1:]
    assert finder.find("25", within=[Span(len(line), len(line))]) == Failure("not_in_text")


@pytest.mark.parametrize(("left", "right"), [("a", " "), (" ", "b"), ("_", "9"), ("9", ".7")])
def test_word_boundaries_can_lie_beyond_a_long_invisible_run(left: str, right: str) -> None:
    gap = "\u200b" * 80
    invalid = f"{left}{gap}25{gap}{right}"
    valid = f" {gap}25{gap} "
    for text in (invalid + valid, valid + invalid):
        hits = QuoteFinder(text).find("25")
        assert not isinstance(hits, Failure)
        assert [m.span.start for m in hits] == [text.index(valid) + valid.index("25")]


@pytest.mark.parametrize("length", [2, 12, 47, 48, 49, 100])
def test_repeated_words_are_checked_at_both_edges(length: int) -> None:
    word = "A" * length
    parts = [word, "Z" + word, word + "Z", word + "-based", "non-" + word]
    text = (" ".join(parts) + " ") * 80
    assert found(text, word) == [word] * 80


# What a quote leaves out


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("The Buyer shall not, without consent, sell the Goods.", "sell the Goods"),
        ("The Buyer may sell the Goods, but only with consent.", "The Buyer may sell the Goods"),
        ("The Buyer may sell the Goods; provided that it pays.", "The Buyer may sell the Goods"),
        ("The Buyer may sell the Goods subject to Section 5.", "sell the Goods subject"),
        ("The Buyer may sell. However, it must ask first.", "The Buyer may sell."),
        ("The Buyer may sell.\n\nNotwithstanding this, it must ask.", "The Buyer may sell."),
        ("Neither Acme Inc. nor Beta Corp. shall sell the Goods.", "shall sell the Goods"),
        ("Acme Inc. The Buyer shall not sell the Goods.", "sell the Goods"),
        ("They do no\u00adt sell the Goods.", "sell the Goods"),
        ("They sell the Goods with-\nout delay.", "They sell the Goods"),
        ("They sell the Goods \uff45\uff58\uff43\uff45\uff50\uff54 toys.", "They sell the Goods"),
        ("They don\u02bct sell the Goods.", "sell the Goods"),
        ("The Buyer may sell\n\n     12\n\n<PAGE>\n\nunless told not to.", "The Buyer may sell"),
        ("The Buyer may sell\n\n- 12 -\n\nunless told not to.", "The Buyer may sell"),
        ("The Seller shall not:\n\n(a) sell the Goods;\n\n(b) lend them.", "sell the Goods"),
        ("The Seller shall not:\n\n(a) lend them;\n\n(b) sell the Goods.", "sell the Goods"),
        ("The Seller shall not:\n\n(a) Lend them.\n\n(b) Sell the Goods.", "Sell the Goods"),
        ("The Seller shall not: 1. Lend them. 2. Sell the Goods.", "Sell the Goods"),
        ("It does not include:\n\n(i) Loans.\n\n(ii) Gifts.\n\n(iii) The Goods.", "The Goods"),
    ],
)
def test_a_quote_without_its_condition_is_widened(document: str, quote: str) -> None:
    text = shown(document, quote)
    assert text != quote
    assert re.search(
        r"n.t\b|only|provided|subject to|However|Notwithstanding|Neither|no\u00adt|with-|unless"
        r"|\uff45",
        text,
    )


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("It shall not sell. The Buyer shall pay. It shall not lend.", "The Buyer shall pay."),
        ("NO WARRANTY\n\nThe Buyer shall pay.\n\nIt shall not sell.", "The Buyer shall pay."),
        ("Under Section No. 5 the Buyer shall pay.", "the Buyer shall pay"),
        ("The Seller may:\n\n(a) sell;\n\n(b) lend.", "lend"),
        ("It shall not:\n\n(a) Sell.\n\n(b) Lend.\n\nThe Buyer shall pay.", "The Buyer shall pay."),
        ("It shall not:\n\n(a) Sell.\n\n2. The Buyer shall pay.", "The Buyer shall pay."),
    ],
)
def test_a_condition_elsewhere_changes_nothing(document: str, quote: str) -> None:
    assert shown(document, quote) == quote


def test_a_very_long_sentence_is_cut_between_words() -> None:
    words = "word " * MAX_SENTENCE
    document = f"{words}not here {words}"
    start = document.index("here")
    sentence = sentence_around(document, Span(start, start + 4))
    assert set(document[sentence.start : sentence.end].split()) == {"word", "not", "here"}


# Properties

FOLDS = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019`\u00b4\uff07", "'"),
        **dict.fromkeys("\u201c\u201d\uff02", '"'),
        **dict.fromkeys("\u2010\u2011\u2013\u2014\u2212\uff0d", "-"),
        **dict.fromkeys("\u200b\u00ad\u202e\ufeff\ufe0f"),
        "\u2026": "...",
        "\uff15": "5",
        "\uff0c": ",",
        "\ufb01": "fi",
    }
)


def folded(text: str) -> str:
    """The text without white space and glyph variants. Written apart from the package."""
    text = unicodedata.normalize("NFD", text.translate(FOLDS).replace("''", '"'))
    return re.sub("-+", "-", "".join(text.split()))


pieces = st.sampled_from(
    [
        *("a", "b", "5", "0", "not", "The", "Inc", "fi", "e", "million", "$", "%", "(a)", "(", ")"),
        *(" ", " ", " ", "\n", "\n\n", ".", ",", ";", ":", "-", "'", '"', "`", "_", "&", "/"),
        *"\u2018\u2019\u00b4\u201c\u201d\u2010\u2013\u2014\u2212\u2026\ufb01\u00e9\u0301\u0338",
        *"\u200b\u00ad\u202e\ufeff\ufe0f\u00a0\uff15\uff0c\uff07\u0430\u00bd\x00\ud800",
    ]
)
texts = st.lists(pieces, max_size=30).map("".join)


@st.composite
def documents_with_quotes(draw: st.DrawFn) -> tuple[str, str]:
    """A text and a quote that is often in it, sometimes in other glyphs."""
    parts = draw(st.lists(pieces, min_size=1, max_size=30))
    low = draw(st.integers(0, len(parts)))
    high = draw(st.integers(low, len(parts)))
    quote = "".join(parts[low:high])
    if draw(st.booleans()):
        quote = " ".join(quote.translate(FOLDS).split())
    return "".join(parts), quote


@given(st.one_of(documents_with_quotes(), st.tuples(texts, texts), st.tuples(st.text(), st.text())))
@example(("cafe\u0301 ab", "cafe"))
@example(("ab''' ab", "ab''"))
def test_an_accepted_quote_is_in_the_source(case: tuple[str, str]) -> None:
    document, quote = case
    result = QuoteFinder(document).find(quote)
    if isinstance(result, Failure):
        return
    plain = quote.strip()
    allowed = {folded(plain), folded(plain[1:-1])}
    for match in result:
        text = document[match.span.start : match.span.end]
        assert folded(text) in allowed
        if match.exact:
            assert text in (plain, plain[1:-1].strip())
        for left, right in (
            (document[: match.span.start][-1:], text[0]),
            (text[-1], document[match.span.end :][:1]),
        ):
            assert not (left.isalnum() and right.isalnum())


@given(texts, st.data())
def test_a_sentence_holds_its_quote(document: str, data: st.DataObject) -> None:
    start = data.draw(st.integers(0, len(document)))
    span = Span(start, data.draw(st.integers(start, len(document))))
    sentence = sentence_around(document, span)
    assert sentence.contains(span)
    assert near(document, span).contains(span)
    omits_a_condition(document, span, sentence)


@given(st.lists(st.tuples(st.integers(0, 30), st.integers(0, 9)).map(lambda p: Span(p[0], sum(p)))))
def test_merged_spans_cover_the_same(spans: list[Span]) -> None:
    merged = merge_spans(spans)
    assert {i for s in merged for i in range(s.start, s.end)} == {
        i for s in spans for i in range(s.start, s.end)
    }
    assert all(a.end < b.start for a, b in pairwise(merged))


# Time


@pytest.mark.parametrize(
    ("unit", "quote"),
    [
        ("a ", "a " * 25_000 + "a"),
        ("a ", "a a"),
        ("a", "a" * 50_000 + "b"),
        ("'", "'" * 50_000 + "ab"),
        ("5,", "5,5"),
        ("5, ", "5, 5"),
        ("\n", "ab cd"),
        ("\u200b", "\u200b" * 50_000 + "ab"),
        ("5\u200b", "5" * 25_000),
        ("a-\n", "ab cd"),
        ("a\u0301", "a\u0301" * 25_000),
        (". ", ". " * 25_000 + "ab"),
        (".\n\n(a) ", "(a) .\n\n(a)"),
        ("not: (a) ", "not: (a)"),
        ("(", "((ab"),
        ("- ", "ab cd"),
        ("$ ", "ab cd"),
    ],
)
def test_long_repeated_text_takes_no_longer_than_its_length(unit: str, quote: str) -> None:
    half = unit * (50_000 // len(unit))
    document = f"{half} ab cd {half}"
    started = time.perf_counter()
    result = QuoteFinder(document).find(quote)
    places = [] if isinstance(result, Failure) else [m.span for m in result[:20]]
    middle = document.index("ab cd")
    for span in [*places, Span(middle, middle + 5)]:
        omits_a_condition(document, span, sentence_around(document, span))
        near(document, span)
    assert time.perf_counter() - started < 5


PAGE_BREAK = (
    "Page one.\n\n1\n\nThe Supplier shall deliver the goods within thirty\n\n2\n\n"
    "days of the order.\n\n3\n\nThe end."
)


def test_a_quote_may_pass_over_a_page_number() -> None:
    quote = "The Supplier shall deliver the goods within thirty days of the order."
    found = QuoteFinder(PAGE_BREAK).find(quote)
    assert not isinstance(found, Failure)
    (match,) = found
    assert match.over_page_break
    assert not match.exact
    assert PAGE_BREAK[match.span.start : match.span.end].split("\n\n")[1] == "2"


@pytest.mark.parametrize(
    "text",
    [
        # A figure alone on its line, with no pages numbered before or after it.
        "The Buyer shall pay the sum of\n\n5\n\nthousand dollars.",
        # Blanks to be filled in.
        "The Buyer shall pay the sum of ________ thousand dollars.",
        # A line that changes the meaning, however often it returns.
        "A\n\nnot applicable here\n\nB\n\nnot applicable here\n\nThe Buyer shall pay the sum of"
        "\n\nnot applicable here\n\nthousand dollars.",
        # A heading.
        "A\n\nExhibit 1\n\nB\n\nExhibit 2\n\nThe Buyer shall pay the sum of"
        "\n\nExhibit 3\n\nthousand dollars.",
    ],
)
def test_what_is_not_page_furniture_may_not_be_left_out(text: str) -> None:
    found = QuoteFinder(text).find("The Buyer shall pay the sum of thousand dollars.")
    assert found == Failure("not_in_text")


@pytest.mark.parametrize(
    "line",
    [
        "an additional $500",
        "EUR 5,000 per share",
        "while awaiting approval",
        "the Buyer shall pay",
        "Within Thirty Days",
        "CONFIDENTIAL ONLY",
        "Draft shall n\u200bot apply",
        "Draft — ＄５００",
        "Source: 20% interest",
        "Confidential if requested",
    ],
)
def test_repetition_does_not_make_terms_into_headers(line: str) -> None:
    text = f"A.\n\n{line}\n\nB.\n\n{line}\n\nThe Buyer shall pay\n\n{line}\n\non delivery."
    assert QuoteFinder(text).find("The Buyer shall pay on delivery.") == Failure("not_in_text")


@pytest.mark.parametrize("unit", ["thousand dollars", "percent", "EUR", "business days"])
def test_a_price_or_duration_between_page_numbers_must_stay_in_the_quote(unit: str) -> None:
    text = f"A.\n\n5\n\nThe total is\n\n6\n\n{unit}.\n\n7\n\nB."
    assert QuoteFinder(text).find(f"The total is {unit}.") == Failure("not_in_text")
    assert found(text, f"The total is 6 {unit}.") == [f"The total is\n\n6\n\n{unit}."]


def test_each_place_over_a_header_must_be_inside_a_single_reading() -> None:
    copies = [f"Deliver\n\nCONFIDENTIAL COPY {n}\n\non time." for n in range(1, 6)]
    text = "\n\n".join(copies)
    finder = QuoteFinder(text)
    lo, hi = text.index(copies[1]), text.index(copies[4])
    matches = finder.find("Deliver on time.", within=[Span(lo, hi)])
    assert not isinstance(matches, Failure)
    assert all(m.over_page_break for m in matches)
    assert [text[m.span.start : m.span.end] for m in matches] == copies[1:4]
    gap = text.index("COPY 3")
    assert finder.find("Deliver on time.", within=[Span(lo, gap), Span(gap + 1, hi)]) == (
        matches[0],
        matches[2],
    )


def test_repeated_exact_quotes_still_check_each_distinct_boundary() -> None:
    text = ("Pay $50 million. " * 30 + "Pay $50 now. " * 30) * 2
    assert found(text, "$50") == ["$50"] * 60
    hidden = "\u200b" * 100
    assert found(f"a{hidden}buyer {hidden}buyer.", "buyer") == ["buyer"]


@pytest.mark.parametrize(
    "between",
    ["\n\nSource: ACME, 10-K, 3/3/2006\n\n", "\n\n<PAGE>\n\n", "        ------------- "],
)
def test_a_quote_may_pass_over_headers_and_rules(between: str) -> None:
    other = "A.\n\nSource: ACME, 10-K, 3/3/2006\n\nB.\n\nSource: ACME, 10-K, 3/3/2006\n\n"
    text = f"{other}The term starts with the first race{between}of the season."
    found = QuoteFinder(text).find("The term starts with the first race of the season.")
    assert not isinstance(found, Failure)
    assert found[0].over_page_break


def test_a_quote_beside_a_page_break_is_an_ordinary_one() -> None:
    found = QuoteFinder(PAGE_BREAK).find("The Supplier shall deliver the goods")
    assert not isinstance(found, Failure)
    assert found[0].exact
    assert not found[0].over_page_break
