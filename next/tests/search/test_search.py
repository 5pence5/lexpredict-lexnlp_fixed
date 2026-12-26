import math
import random

import pytest

from lexnext import Annotation, Document, Span
from lexnext.extractors.terms import Analysis, analyze
from lexnext.search import ClauseSearch
from lexnext.search.pieces import cut, place
from lexnext.search.words import WordIndex, legal_words, terms
from tests.clock import least_seconds

CONTRACT = """SERVICES AGREEMENT

1. Definitions
"Fees" means the sums set out in Schedule 1.
"Cause" means fraud, or a failure to pay for more than 60 days.

2. Payment
2.1 The Client shall pay the Fees within 30 days of the date of each invoice.
2.2 Overdue sums bear interest at 4% a year.

3. Ending this agreement
3.1 Subject to clause 5.2, either party may terminate this agreement on 90 days' written notice.
3.2 The Supplier may terminate this agreement at once for Cause.

4. Secrecy
The parties shall keep each other's confidential information secret for five years.

5. General
5.1 This agreement is governed by the laws of England.
5.2 No notice may be given in the first year.

SCHEDULE 1
The Client pays 500 pounds for each day worked.
"""


def shown(hits):
    return [CONTRACT[h.span.start : h.span.end] for h in hits]


def test_everyday_words_reach_legal_ones():
    hits = shown(ClauseSearch().search(CONTRACT, "How do we get out of this early?", limit=3))
    assert any("either party may terminate" in text for text in hits)


def test_what_a_clause_leans_on_scores_higher():
    linked = (
        "1. Ending. A party may give notice under clause 3.\n\n2. Pets. No dogs or cats live here."
    )
    text = linked + "\n\n3. Form. Letters go by post to the office."
    apart = text.replace("under clause 3", "under this deed")
    question = "Who may give notice?"

    def score(contract):
        hits = ClauseSearch().search(contract, question, limit=None)
        return next((h.score for h in hits if contract[h.span.start :].startswith("3.")), 0)

    assert score(text) > score(apart)


def test_a_definition_says_which_term_brought_it():
    text = (
        "1. Rent. The Tenant pays the Rental Sum.\n\n2. Pets. No dogs or cats live here.\n\n"
        '3. Words. "Rental Sum" means ten pounds each week.'
    )
    hits = ClauseSearch().search(text, "tenant", limit=None)
    third = next(h for h in hits if "ten pounds" in text[h.span.start : h.span.end])
    assert (third.reason, third.detail) == ("definition", "Rental Sum")


def test_a_link_is_the_reason_when_no_word_is_shared():
    text = (
        "1. Rent. The Tenant pays the Rent under clause 2.\n\n"
        "2. Sums. Ten pounds each week.\n\n3. Pets. No dogs or other animals are kept here."
    )
    hits = ClauseSearch().search(text, "tenant", limit=None)
    second = next(h for h in hits if text[h.span.start :].startswith("2."))
    assert second.reason in {"reference", "nearby"}


def test_shared_target_keeps_the_strongest_reference_and_the_first_on_a_tie():
    text = (
        "1. Use. The Agent sees new red labels under clause 5.\n\n"
        "2. Golf. The course will have six holes to play.\n\n"
        "3. Use. The Agent sees blue labels under clause 5.1.\n\n"
        "4. Care. The grass shall be kept green by watering.\n\n"
        "5. Form.\n5.1 The Council shall record all permitted activities."
    )
    search = ClauseSearch()
    tied = search.search(text, "Agent")
    assert tied[0].score == tied[1].score
    assert [text[h.span.start] for h in tied[:2]] == ["1", "3"]
    for hits, label in ((tied, "5"), (search.search(text, "blue"), "5.1")):
        target = next(h for h in hits if text[h.span.start] == "5")
        assert (target.reason, target.detail) == ("reference", label)


def test_hits_are_exact_and_in_order():
    hits = ClauseSearch().search(CONTRACT, "When must we pay the fees?", limit=None)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(CONTRACT[h.span.start : h.span.end].strip() for h in hits)
    assert any("within 30 days" in text for text in shown(hits[:2]))


def test_character_budget():
    hits = ClauseSearch().search(CONTRACT, "pay fees notice", limit=None, characters=200)
    assert hits
    assert sum(len(h.span) for h in hits) <= 200


def test_single_letter_lines_go_with_the_first_five_words():
    first = "A\n\nB\n\n" * 60 + "Fees due by this date"
    text = first + "\n\nOne two three four five.\n\nTail."
    pieces = cut(text, Analysis(text=text))
    assert [text[p.start : p.end] for p in pieces] == [first, "One two three four five.", "Tail."]


def test_a_list_introduction_is_shared_by_its_children_only():
    text = (
        "1. Duties\nThe Purchaser shall do the following:\n"
        "(a) Keep the property in good repair; and\n"
        "(b) Pay the rent each month."
    )
    analysis = analyze(text)
    parent, first, second = place(text, analysis, cut(text, analysis))
    assert parent.path == ""
    assert first.path == second.path == "Duties > The Purchaser shall do the following"


def test_nothing_shared_gives_nothing():
    assert ClauseSearch().search(CONTRACT, "zebra xylophone") == []
    assert ClauseSearch().search("", "anything") == []
    assert ClauseSearch().search(CONTRACT, "") == []


def test_scores_for_other_pieces():
    half = CONTRACT.index("3. Ending")
    spans = [Span(half, len(CONTRACT)), Span(0, half), Span(5, 5)]
    end, start, empty = ClauseSearch().scores(CONTRACT, spans, "terminate on notice")
    assert end > start >= 0
    assert empty == 0
    assert ClauseSearch().scores(CONTRACT, [], "notice") == []


class Last:
    """Prefers the passage about secrets."""

    def __init__(self):
        self.read = 0

    def scores(self, question, passages):
        self.read += len(passages)
        return [9.0 * ("secret" in p) for p in passages]


def test_a_ranker_decides():
    ranker = Last()
    hit = ClauseSearch(ranker).search(CONTRACT, "Who pays?", limit=1)[0]
    assert "secret" in CONTRACT[hit.span.start : hit.span.end]
    assert hit.reason == "model"


def test_a_ranker_reads_no_more_than_allowed():
    ranker = Last()
    ClauseSearch(ranker, most=3).search(CONTRACT, "Who pays?")
    assert ranker.read == 3


def test_an_unread_passage_needs_evidence_and_cannot_be_a_model_hit():
    ranker = Last()
    search = ClauseSearch(ranker, most=1)
    text = (
        "1. Secrecy. The Supplier must keep this design secret.\n\n"
        "2. Pets. The Tenant may bring a dog to work.\n\n"
        "3. Rent. The Tenant pays ten pounds each week.\n\n"
        "4. Plans. The plans and drawings of the house are secret."
    )
    hits = search.search(text, "secret", limit=None)
    assert ranker.read == 1
    assert {text[h.span.start]: h.reason for h in hits} == {
        "4": "model",
        "3": "nearby",
        "1": "words",
    }
    unrelated = text.index("2.")
    assert search.scores(text, [Span(unrelated, unrelated + 2)], "secret") == [0]


def test_an_empty_request_does_not_run_the_model():
    ranker = Last()
    search = ClauseSearch(ranker)
    assert search.search(CONTRACT, " \t\n") == []
    assert search.search(CONTRACT, "rent", limit=0) == []
    assert search.search(CONTRACT, "rent", characters=0) == []
    assert search.scores(CONTRACT, [], "rent") == []
    assert search.scores(CONTRACT, [Span(4, 4)], "rent") == [0]
    assert search.scores(CONTRACT, [Span(1, 12)], "") == [0]
    assert ranker.read == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_one_nonfinite_score_cannot_change_the_order_of_every_hit(bad):
    class Broken:
        def scores(self, question, passages):
            return [bad, *([0.0] * (len(passages) - 1))]

    with pytest.raises(ValueError, match="finite"):
        ClauseSearch(Broken()).search(CONTRACT, "Who pays?")


def test_a_ranker_with_the_wrong_count_is_refused():
    class Broken:
        def scores(self, question, passages):
            return [1.0]

    with pytest.raises(ValueError, match="one score"):
        ClauseSearch(Broken()).search(CONTRACT, "Who pays?")


def test_same_text_with_a_reader_document():
    question = "When must we pay?"
    plain = ClauseSearch().search(CONTRACT, question)
    assert ClauseSearch().search(Document(CONTRACT), question)[0].span == plain[0].span


def interrupted(left, right, separator="\n\n[…]\n\n"):
    gap = Annotation("reading.gap", len(left), len(left) + len(separator))
    return Document(left + separator + right, annotations=(gap,))


@pytest.mark.parametrize("separator", ["\n\n[…]\n\n", " ", ""])
def test_short_fragments_never_join_across_an_annotated_gap(separator):
    left = "Pay within"
    right = "ninety days of warranty."
    doc = interrupted(left, right, separator)
    search = ClauseSearch()
    literal = search.search(doc.text, "warranty")
    assert literal[0].span == Span(0, len(doc.text))
    assert [h.span for h in search.search(doc, "warranty")] == [
        Span(len(left) + len(separator), len(doc.text))
    ]
    scores = search.scores(
        doc, [Span(0, len(left)), Span(len(left) + len(separator), len(doc.text))], "warranty"
    )
    assert scores[0] == 0
    assert scores[1] > 0
    assert search.search(doc.text, "warranty") == literal


def test_a_gap_also_breaks_links_paths_and_neighbour_scores():
    left = '1. Definitions\n"Price" means a sum to be paid in advance.'
    right = "1. Services\nThe Tenant shall pay the Price every month."
    doc = interrupted(left, right)
    hits = ClauseSearch().search(doc, "tenant")
    assert hits
    assert all(h.span.start >= doc.text.index("1. Services") for h in hits)
    assert all("Definitions" not in h.path for h in hits)


def test_an_annotated_gap_and_its_marker_are_never_given_to_a_ranker():
    class Record:
        def scores(self, question, passages):
            assert list(passages) == ["First", "Second"]
            return [1.0, 1.0]

    doc = interrupted("First", "Second", " UNKNOWN ")
    hits = ClauseSearch(Record()).search(doc, "what?")
    assert {doc.text[h.span.start : h.span.end] for h in hits} == {"First", "Second"}


def test_links_within_the_second_section_keep_their_whole_document_offsets():
    left = "1. Setup\nThere are no charges for installation."
    doc = interrupted(left, CONTRACT)
    hits = ClauseSearch().search(doc, "supplier", limit=None)
    ref = [h for h in hits if h.reason == "definition" and h.detail == "Cause"]
    assert ref
    assert all("Cause" in doc.text[h.span.start : h.span.end] for h in ref)
    assert all(h.span.start >= doc.text.index("SERVICES AGREEMENT") for h in hits)


def test_cached_definitions_change_when_the_reader_marks_a_term_in_bold():
    text = (
        "1. Rent. The Tenant pays the Rental Sum for occupation.\n\n"
        "2. Pets. Nobody may keep dogs here.\n\n"
        "3. Definitions\nThe Client shall pay ten pounds per week (Rental Sum)."
    )
    start = text.rindex("Rental Sum")
    plain = Document(text)
    bold = Document(
        text, annotations=(Annotation("emphasis.bold", start, start + len("Rental Sum")),)
    )
    expected = ClauseSearch().search(bold, "tenant")
    assert any(h.reason == "definition" and h.detail == "Rental Sum" for h in expected)
    for first, second in ((plain, bold), (bold, plain)):
        search = ClauseSearch()
        initial = search.search(first, "tenant")
        assert search.search(second, "tenant") == ClauseSearch().search(second, "tenant")
        assert search.search(first, "tenant") == initial


def test_repeat_questions_give_the_same_answer():
    search = ClauseSearch(keep=1)
    first = search.search(CONTRACT, "interest on overdue sums")
    search.search("1. Other. Another contract entirely.", "contract")
    assert search.search(CONTRACT, "interest on overdue sums") == first


@pytest.mark.parametrize("bad", [{"keep": 0}, {"most": 0}])
def test_settings_are_checked(bad):
    with pytest.raises(ValueError, match="at least 1"):
        ClauseSearch(**bad)


def test_words():
    assert terms("The payments and the paying") == ["payment", "paying"]
    assert "terminate" in legal_words("get out early")
    assert legal_words("zebra") == []
    index = WordIndex(["notice of default", "rent"])
    first, second = index.scores(terms("default notice"))
    assert first > second == 0
    assert WordIndex([]).scores(["notice"]) == []


def test_word_scores_count_each_passage_once_and_every_use_inside_it():
    texts = ["notice rent rent fees", "rent notice", "rent", "tenant tenant", "the"]
    index = WordIndex(texts)
    query = terms("rent, fees, fees, tenant, notice and absent")
    words = [terms(text) for text in texts]
    average = sum(map(len, words)) / len(words)
    expected = []
    for passage in words:
        score = 0.0
        for word in sorted(set(query)):
            count = passage.count(word)
            present = sum(word in other for other in words)
            weight = math.log(1 + (len(words) - present + 0.5) / (present + 0.5))
            norm = 1.2 * (0.25 + 0.75 * len(passage) / average)
            score += weight * count * 2.2 / (count + norm)
        expected.append(score)
    assert index.scores(query) == expected
    assert index.scores(query[::-1]) == expected
    assert WordIndex(["", "the"]).scores(query) == [0.0, 0.0]


def test_awkward_text_does_not_break_it():
    rnd = random.Random(7)
    marks = [
        "\r",
        "\n\n",
        "\u2028",
        "1.",
        "(a)",
        '"',
        "Section 2",
        " ",
        "\x00",
        "Fees",
        "means",
        "é",
    ]
    for _ in range(60):
        text = "".join(rnd.choice(marks) for _ in range(rnd.randrange(200)))
        for hit in ClauseSearch().search(text, "fees section", limit=None):
            assert text[hit.span.start : hit.span.end].strip()


def test_cost_grows_with_length():
    def took(times):
        text = CONTRACT * times
        return least_seconds(lambda: ClauseSearch().search(text, "When must we pay?"))

    took(5)
    assert took(80) < 25 * max(took(10), 0.005)
