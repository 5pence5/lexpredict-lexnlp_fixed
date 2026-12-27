# SPDX-License-Identifier: MIT
"""Check the passages pointed out when no duty answers a question directly."""

import pytest

from lexnext.graph import ContractGraph, Node, Span
from lexnext.graph.look import Look, glimpse
from lexnext.graph.timing import Length
from lexnext.graph.topics import subject
from tests.clock import least_seconds


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("The maximum aggregate liability is five thousand dollars.", True),
        ("The damages payable are capped at the deposit.", True),
        ("Damages, damages for delay included, cannot exceed the fee.", True),
        ("The maximum liabilities of the Supplier are fixed.", True),
        ("The limit of one vehicle per driver applies; liability is separate.", False),
        ("Liability attaches on delivery. The maximum weight is ten tons.", False),
        ("Liability for any loss or damage is excluded.", False),
    ],
)
def test_the_limit_and_liability_belong_together(text, found):
    lookup = Look(ContractGraph({"d": text}))
    assert bool(lookup.about(set(), caps=True)) is found


@pytest.mark.parametrize(
    ("clause", "failure"),
    [
        ("if the fee is not paid", True),
        ("if the fee and, where relevant, interest are not received", True),
        ("should the Buyer be unable to comply", True),
        ("unless the Buyer doesn't comply", True),
        ("where no alternative exists", True),
        ("if requested; no action was taken", False),
        ("if requested. no action was taken", False),
        ("when asked for help", False),
    ],
)
def test_a_negative_condition_ends_at_a_clause_boundary(clause, failure):
    text = f"The Supplier may suspend the service {clause}."
    ((place, both, _, _),) = Look(ContractGraph({"d": text})).remedies()
    assert place.text == text
    assert both is failure


@pytest.mark.parametrize("first", ["if no replacement is sent", "on breach of this clause"])
def test_the_glimpse_starts_near_the_first_failure(first):
    text = f"{'part ' * 150}{first} {'item ' * 150}if not paid, a penalty is due on default."
    shown = glimpse(text)
    assert first in shown
    assert "penalty" not in shown


def test_padding_and_paragraphs_retain_the_original_positions():
    opening = "First the Buyer must pay the Supplier"
    closing = "Then the Supplier must ship the Goods."
    text = f"{opening}  \r\n  \t\r\n   {closing}"
    a, b = Look(ContractGraph({"terms": text})).places
    assert [a.text, b.text] == [opening, closing]
    for place in (a, b):
        assert text[place.span.start : place.span.end] == place.text


def test_a_distant_remedy_is_found_on_first_use_and_disappears_after_replacement():
    duty = "The Buyer must clean the boiler."
    remedy = "If the Buyer fails to clean the boiler the Supplier may suspend service."
    text = duty + " " + "The flowers grow in a field. " * 30 + remedy
    graph = ContractGraph({"d": text})
    node = Node("clean", "duty", duty, (Span("d", 0, len(duty)),))
    graph.add_node(node)
    look = Look(graph)
    expected = [(Span("d", text.index(remedy), len(text)), None)]
    assert look.after_failure(node) == expected
    assert look.about({"suspend"}) == expected
    assert look.after_failure(node) == expected
    graph.documents["d"] = duty
    assert not look.after_failure(node)
    assert not look.about({"suspend"})
    assert not look.remedies()


def test_the_following_sentence_belongs_to_the_same_document():
    duty = "The Buyer must clean the boiler."
    remedy = "Failure to do so will result in a penalty."
    graph = ContractGraph({"other": f"{duty} {remedy}", "d": duty})
    node = Node("clean", "duty", duty, (Span("d", 0, len(duty)),))
    look = Look(graph)
    assert look.next_says(node) is None
    graph.documents["d"] += " " + remedy
    assert look.next_says(node) == (Span("d", len(duty) + 1, len(duty) + 1 + len(remedy)), None)


def test_a_passage_can_match_a_synonym_or_a_separate_filter():
    first = "The Buyer must send an invoice."
    second = "The invoice may not be altered."
    limit = "The maximum aggregate liability is fixed."
    deadline = "The repairs will take 3 days."
    graph = ContractGraph({"one": f"{first} {limit}", "two": f"{second} {deadline}"})
    look = Look(graph)

    def read(topic, **kwargs):
        return [graph.quote(span) for span, _ in look.about(subject(topic), **kwargs)]

    assert read("bill") == [first, second]
    assert read("bill", prohibits=True) == [second, first]
    assert read("bill", caps=True) == [limit]
    assert read("warehouse", within=Length(3, "day")) == [deadline]
    assert read("", prohibits=True) == [second]
    assert read("") == []


@pytest.mark.parametrize("piece", [" ", "if ", "liability "])
def test_a_long_unfinished_passage_is_scanned_in_linear_time(piece):
    def time_for(n):
        text = f"The Buyer must pay on delivery {piece * n} each month."

        def run():
            look = Look(ContractGraph({"d": text}))
            look.remedies()
            look.about(set(), caps=True)

        return least_seconds(run)

    assert time_for(2400) < 9 * time_for(600)


@pytest.mark.parametrize(
    "clause",
    [
        "IF THE BUYER DOESN'T PAY, THE SELLER MAY TERMINATE THE AGREEMENT.",
        "WHERE THE BUYER IS UNABLE TO PAY, THE SELLER MAY SUSPEND DELIVERY.",
        "\u0130F THE BUYER DOE\u017fN\u2019T DEL\u0131VER, THE \u017fELLER MAY TERMINATE.",
        "ON NON-PAYMENT THE COMPANY MAY WITHHOLD ITS SERVICES.",
    ],
)
def test_uppercase_and_unicode_remedies_keep_the_original_words(clause):
    ((place, both, _, _),) = Look(ContractGraph({"d": clause})).remedies()
    assert both
    assert place.text == clause


@pytest.mark.parametrize(
    "first", ["ON DEFAULT", "\u0130F NO PAYMENT ARRIVES", "IF THE PARTY CAN\u2019T ACT"]
)
def test_long_uppercase_excerpt_is_centred_on_the_original_failure(first):
    text = "\u0130stanbul " * 130 + first + " item" * 140
    assert first in glimpse(text)


def test_uppercase_cap_and_contract_end_preserve_unicode_matching():
    text = "THE BUYER\u2019S L\u0131AB\u0131LITY SHALL NOT EXCEED TEN DOLLARS."
    lookup = Look(ContractGraph({"d": text}))
    assert lookup.about(set(), caps=True) == [(Span("d", 0, len(text)), None)]
    assert "contract" in subject("THE AGREEMENT MAY BE TERM\u0130NATED.")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pre-paid, pre-paid or unpaid", {"pay", "pre", "pre-paid", "unpaid"}),
        ("re-sign re-signs don't didn\u2019t", {"re", "sign", "re-sign"}),
        ("\u0130STANBUL'S invoice", {"i\u0307stanbul", "invoic"}),
        (
            "Stra\u00dfe \u00c5land \u039a\u038c\u03a3\u039c\u039f\u03a3",
            {"stra\u00df", "\u00e5land", "\u03ba\u03cc\u03c3\u03bc\u03bf\u03c2"},
        ),
    ],
)
def test_contract_words_case_and_hyphenated_terms(text, expected):
    assert subject(text) == expected


@pytest.mark.parametrize(
    ("mark", "following"),
    [
        (".  ", "The Seller will insure the goods."),
        ("; \t", "2.1 The Seller will insure the goods."),
        ("  \t\r\n \r\n\t", "the Seller will insure the goods."),
        (". \t\n\n   ", "the Seller will insure the goods."),
        ("; \n\t\n", '"The Seller will insure the goods."'),
    ],
)
def test_sentence_cuts_keep_punctuation_and_drop_only_the_intervening_space(mark, following):
    opening = "The Buyer has agreed to arrange carriage"
    text = opening + mark + following
    a, b = Look(ContractGraph({"d": text})).places
    assert a.text == opening + mark.rstrip()
    assert b.text == following
    assert a.span.start == 0
    assert a.span.end == len(a.text)
    assert b.span.start == len(opening) + len(mark)
    assert b.span.end == len(text)


def test_an_isolated_item_number_stays_outside_the_next_quote():
    text = "2. The Seller will insure the goods."
    (place,) = Look(ContractGraph({"d": text})).places
    assert place.text == text[3:]
    assert place.span == Span("d", 3, len(text))


@pytest.mark.parametrize(
    ("passage", "word"),
    [
        ("Turn up for the meeting.", "attend"),
        ("\u017fHOW UP FOR A HEARING.", "attend"),
        ("Approve or decl\u0130ne an offer.", "respond"),
        ("Accept or reject the order.", "respond"),
        ("PUT THE RATE UP.", "increas"),
        ("The prices have gone down.", "reduc"),
        ("The fee went up.", "increas"),
        ("End this agreement.", "contract"),
        ("Terminate the deal.", "contract"),
        ("The contract will be cancelled.", "contract"),
    ],
)
def test_phrase_checks_keep_each_way_of_saying_it(passage, word):
    assert word in subject(passage)


@pytest.mark.parametrize(
    "passage",
    [
        "Pay him.",
        "PA\u0130D TO THE ACCOUNT",
        "Send the payment to her.",
        "\u017fETTLE THE BILLS.",
        "The \u0130nvo\u0131ce shall be due.",
        "The bill becomes payable.",
        "The payments will be made.",
    ],
)
def test_payment_checks_keep_non_ascii_spellings_and_passives(passage):
    from lexnext.graph.payment_questions import pays

    assert pays(passage)


@pytest.mark.parametrize(
    ("opening", "any_breach", "late"),
    [
        ("On ANY BREACH OF TH\u0130S AGREEMENT", True, False),
        ("In the event of a material default", True, False),
        ("For delay in any of their OBL\u0131GATIONS", True, False),
        ("When a payment is not made", False, True),
        ("If an invoice is UNPA\u0130D", False, True),
        ("\u0130F no receipt is issued", False, False),
        ("\u017fHOULD no receipt arrive", False, False),
        ("Where the agency is unable to apply", False, False),
        ("Unless the work is not ready", False, False),
    ],
)
def test_remedy_scan_keeps_the_same_scope_and_payment_flags(opening, any_breach, late):
    text = opening + ", the Provider may suspend the service."
    ((place, both, general, unpaid),) = Look(ContractGraph({"d": text})).remedies()
    assert both
    assert general is any_breach
    assert unpaid is late
    assert place.text == text


def test_ascii_letters_and_word_boundaries_keep_their_original_meaning():
    from lexnext.graph.words import content, stem

    for code in range(128):
        middle = chr(code)
        joined = "BrIdGe" + middle + "WoRkS"
        expected = {stem("bridge"), stem("works")}
        if middle.isalpha():
            expected = {stem(joined)}
        elif middle == "-":
            expected.add(stem(joined))
        assert content(joined) == expected, repr(middle)


@pytest.mark.parametrize(
    ("words", "late"),
    [
        ("a fee is in arrears", True),
        ("the rent remains outstanding", True),
        ("charges are past-due", True),
        ("the debt is not settled", True),
        ("the price remains UNPA\u0130D", True),
        ("the invoice is late", True),
        ("they fail to make the payment", True),
        ("the instruction is late", False),
        ("the debt is settled", False),
        ("the fee is due", False),
    ],
)
def test_the_unpaid_filter_does_not_need_the_word_pay(words, late):
    text = f"If {words}, the owner may terminate the lease."
    ((place, _, _, unpaid),) = Look(ContractGraph({"d": text})).remedies()
    assert unpaid is late
    assert place.text == text


@pytest.mark.parametrize(
    ("words", "payment"),
    [
        ("The invoice must be PA\u0130D.", True),
        ("PAY A V\u0131SIT", False),
        ("The Bank issues the annual payment to Apex.", True),
        ("\u017fEND THE PAYMENT TO HER.", True),
        ("\u017fEND THE PAYMENT INSTRUCTIONS.", False),
        ("The bill is approved.", False),
        ("PAYMENT SHALL BE MADE.", True),
        ("The buyer shall pay attention.", False),
    ],
)
def test_payment_checks_distinguish_actions_from_instructions(words, payment):
    from lexnext.graph.payment_questions import pays

    assert pays(words) is payment
