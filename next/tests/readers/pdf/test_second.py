"""Tests for mended amounts and for the second reader."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

from lexnext.readers.pdf._amounts import mend, mended
from lexnext.readers.pdf._second import said_words, settle
from lexnext.readers.pdf.doubt import DOUBTFUL, word_risk
from lexnext.readers.pdf.ocr import OcrWord

from .makepdf import pdf


@pytest.mark.parametrize(
    ("seen", "meant"),
    [
        ("$31.218.60", "$31,218.60"),
        ("S31.218.60", "$31,218.60"),
        ("(S2,601.55).", "($2,601.55)."),
        ("$7.314,387", "$7,314,387"),
        ("$71,989,68", "$71,989.68"),
        # These can be right as they stand.
        ("$1.125", "$1.125"),
        ("\u20ac1.234.567,89", "\u20ac1.234.567,89"),
        ("\u20ac1.234.567", "\u20ac1.234.567"),
        ("S1.234", "S1.234"),
        ("4.123.12", "4.123.12"),
        ("28.02.2025", "28.02.2025"),
    ],
)
def test_only_impossible_amounts_are_mended(seen: str, meant: str) -> None:
    assert mended(seen) == meant


def test_small_amounts_are_mended_beside_other_dollars() -> None:
    texts = [w.text for w in mend(page("$2.10", "$3.15", "S12.94", "S7.1"))]
    assert texts == ["$2.10", "$3.15", "$12.94", "S7.1"]
    assert mend(page("S12.94"))[0].text == "S12.94"


def page(*lines: str, rating: float = 0.8) -> list[OcrWord]:
    """Lay out words, each letter 10 wide."""
    out = []
    for number, line in enumerate(lines):
        x = 0
        for text in line.split():
            end = x + 10 * len(text)
            y = 40.0 * number
            corners = ((x, y), (end, y), (end, y + 20), (x, y + 20))
            out.append(OcrWord(text, rating, corners, number))
            x = end + 10
    return out


def said(text: str, sure: float = 0.99) -> list[tuple[str, float]]:
    """Cut a text into pieces of three letters, as a model does."""
    return [(text[i : i + 3], sure) for i in range(0, len(text), 3)]


@pytest.mark.parametrize("rating", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
def test_invalid_ratings_do_not_look_like_a_confident_reading(rating: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        page("amount", rating=rating)
    with pytest.raises(ValueError, match="confidence"):
        word_risk(rating)


def test_ocr_boxes_need_four_finite_corners() -> None:
    (word,) = page("amount")
    with pytest.raises(ValueError, match="corners"):
        OcrWord(word.text, 0.9, word.corners[:-1], word.line)
    with pytest.raises(ValueError, match="corners"):
        OcrWord(word.text, 0.9, ((float("nan"), 0), *word.corners[1:]), word.line)


def read(words: Sequence[OcrWord], text: str, sure: float = 0.99) -> list[OcrWord]:
    return settle(words, said_words(said(text, sure)))


def test_words_on_which_both_agree_become_sure() -> None:
    out = read(page("The Buyer shall pay"), "The Buyer shall pay")
    assert [w.confidence for w in out] == [0.999] * 4
    assert all(w.other is None for w in out)


def test_better_reading_is_taken_and_keeps_its_place() -> None:
    first = page("The Buvcr shall pay 518,644.04 at once")
    out = read(first, "The Buyer shall pay $18,644.04 at once")
    assert " ".join(w.text for w in out) == "The Buyer shall pay $18,644.04 at once"
    assert out[4].corners == first[4].corners
    assert out[4].other == "518,644.04"


def test_number_stays_doubtful_when_its_digits_differ() -> None:
    out = read(page("The price is $25,114.31 in all"), "The price is $25,414.31 in all", 1.0)
    assert out[3].text == "$25,414.31"
    assert out[3].confidence <= 0.85


def test_unsure_model_does_not_overrule_a_sure_engine() -> None:
    out = read(
        page("The price is $749.88 in all", rating=0.95), "The price is $749,888 in all", 0.5
    )
    assert out[3].text == "$749.88"
    assert out[3].confidence <= 0.6
    assert out[3].other == "$749,888"


def test_invented_text_is_not_added() -> None:
    first = page("The Buyer shall pay", "Interest runs from today")
    text = "The Buyer shall pay\n\nThe fee is $5,000.\n\nInterest runs from today\n\nSigned by both"
    assert [w.text for w in read(first, text)] == [w.text for w in first]
    assert read(first, "") == first


def test_spaces_are_mended() -> None:
    out = read(page("rent ispayable on eac h day"), "rent is payable on each day")
    assert [w.text for w in out] == ["rent", "is", "payable", "on", "each", "day"]
    assert out[1].corners[1][0] < out[2].corners[0][0]
    assert out[4].corners[1][0] == 230


@pytest.mark.parametrize("between", ["not", "$12345", "unless"])
def test_word_merges_cannot_delete_unmatched_text(between: str) -> None:
    words = page(f"The Buyer shall {between} pay today")
    out = read(words, "The Buyer shallpay today")
    assert [w.text for w in out] == [w.text for w in words]
    assert [w.corners for w in out] == [w.corners for w in words]


def test_a_merge_cannot_absorb_a_word_from_another_line() -> None:
    first, last, amount = page("Non agreement", "$12345")
    words = [first, amount, last]
    out = read(words, "Nonagreement $12345")
    assert [(w.text, w.line) for w in out] == [(w.text, w.line) for w in words]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("shallpay", "shall not pay"),
        ("cannot", "can"),
        ("can", "cannot"),
        ("may", "maynot"),
        ("must", "mustn't"),
        ("without", "with"),
    ],
)
def test_correcting_a_word_cannot_invent_or_reverse_a_negation(first: str, second: str) -> None:
    original = page(f"The Seller {first} agree today")
    out = read(original, f"The Seller {second} agree today")
    assert [w.text for w in out] == [w.text for w in original]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("USD150000", "USD"),
        ("£1250", "1250"),
        ("1250EUR", "1250"),
        ("USD1450", "1450"),
        ("USD", "USD45"),
        ("Fees", "Fees99"),
        ("1/4", "14"),
        ("12%", "%"),
        ("125%", "125"),
        ("-$200", "$200"),
        ("($100)", "$100"),
        ("$1.00", "$100"),
        ("$100", "$1.00"),
        ("1.5%", "15%"),
        ("1,5%", "15%"),
        ("USD1,250.00", "USD125000"),
        ("$100", "$10"),
        ("$100", "$1000"),
    ],
)
def test_the_second_reader_cannot_change_the_scale_or_sign(first: str, second: str) -> None:
    out = read(page(f"The price is {first} in all"), f"The price is {second} in all")
    assert out[3].text == first
    assert out[3].other == second
    assert word_risk(out[3].confidence) >= DOUBTFUL


def test_a_nearly_impossible_substitution_cannot_make_an_amount_disappear() -> None:
    original = page("The price is $450 per item", rating=0.76)
    out = read(original, "The price is $460 per item", sure=0.03)
    assert out[3].text == "$450"
    assert out[3].other == "$460"
    assert out[3].confidence >= 0.35  # below this the reader would discard the word


def test_the_preferred_grouping_does_not_hide_a_currency_disagreement() -> None:
    out = read(page("The price is €1,000 per item"), "The price is £1000 per item")
    assert out[3].text == "€1,000"
    assert out[3].other == "£1000"
    assert word_risk(out[3].confidence) >= DOUBTFUL


def test_cells_of_a_table_find_their_own_row() -> None:
    first = page("Item", "Rate", "Van", "5%", "Car", "5%", "Bus", "S%", rating=0.7)
    table = "<table><tr><td>Item</td><td>Rate</td></tr><tr><td>Van</td><td>5%</td></tr>"
    table += "<tr><td>Car</td><td>5%</td></tr><tr><td>Bus</td><td>8%</td></tr></table>"
    texts = [w.text for w in read(first, table)]
    assert texts == ["Item", "Rate", "Van", "5%", "Car", "5%", "Bus", "8%"]


def test_markup_is_taken_out() -> None:
    words = said_words(said("# **Rent** of \\$5 &amp; more | a<b"))
    assert [w.text for w in words] == ["Rent", "of", "$5", "&", "more", "a<b"]


class _Server(BaseHTTPRequestHandler):
    answer: Any = None
    asked: Any = None

    def do_POST(self) -> None:
        type(self).asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps(self.answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: Any) -> None:
        """Say nothing."""


@pytest.fixture
def server() -> Iterator[str]:
    http = HTTPServer(("127.0.0.1", 0), _Server)
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    thread.join()
    http.server_close()


class _Engine:
    name = "engine"

    def __init__(self, rating: float) -> None:
        self.rating = rating

    def read(self, picture: Any) -> list[OcrWord]:
        return page("The fee is S9", rating=self.rating)


def test_model_is_asked_only_about_hard_pages(server: str) -> None:
    np = pytest.importorskip("numpy")
    from lexnext.readers.pdf import LocalModel, SecondOpinion

    picture = np.zeros((40, 200, 3), np.uint8)
    pieces = [{"token": t, "logprob": -0.01} for t in ("The fee", " is", " $", "9")]
    _Server.answer = {"choices": [{"logprobs": {"content": pieces}}]}
    _Server.asked = None
    engine = SecondOpinion(LocalModel(server), _Engine(0.99))
    easy = engine.review(picture, engine.read(picture))
    assert _Server.asked is None
    assert easy[3].text == "S9"
    engine = SecondOpinion(LocalModel(server), _Engine(0.6))
    hard = engine.review(picture, engine.read(picture))
    assert _Server.asked["temperature"] == 0
    assert hard[3].text == "$9"


def test_answer_without_probabilities_is_an_error(server: str) -> None:
    np = pytest.importorskip("numpy")
    from lexnext.readers.pdf import LocalModel, SecondReaderError

    _Server.answer = {"choices": [{"logprobs": None}]}
    with pytest.raises(SecondReaderError):
        LocalModel(server).transcribe(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError, match="http"):
        LocalModel("file:///etc/passwd")


def test_invalid_token_scores_and_partial_readings_are_rejected(server: str) -> None:
    np = pytest.importorskip("numpy")
    from lexnext.readers.pdf import LocalModel, SecondReaderError

    picture = np.zeros((4, 4, 3), np.uint8)
    model = LocalModel(server)
    for score in [0.01, 1200, float("nan"), -float("inf"), True, "0"]:
        tokens = [{"token": "private", "logprob": score}]
        _Server.answer = {"choices": [{"logprobs": {"content": tokens}}]}
        with pytest.raises(SecondReaderError) as error:
            model.transcribe(picture)
        assert "private" not in str(error.value)
    for tokens in [
        [],
        [{"token": 100, "logprob": -0.1}],
        [{"token": "€", "logprob": -1, "bytes": [226]}],
    ]:
        _Server.answer = {"choices": [{"logprobs": {"content": tokens}}]}
        with pytest.raises(SecondReaderError):
            model.transcribe(picture)
    _Server.answer = {
        "choices": [
            {"finish_reason": "length", "logprobs": {"content": [{"token": "1", "logprob": 0}]}}
        ]
    }
    with pytest.raises(SecondReaderError):
        model.transcribe(picture)


def test_currency_split_across_utf8_tokens_keeps_the_lowest_confidence(server: str) -> None:
    np = pytest.importorskip("numpy")
    from lexnext.readers.pdf import LocalModel

    tokens = [
        {"token": "Pay �", "bytes": [80, 97, 121, 32, 226], "logprob": -0.7},
        {"token": "�", "bytes": [130], "logprob": -1.6},
        {"token": "�45", "bytes": [172, 52, 53], "logprob": -0.01},
        {"token": " today.", "logprob": 0.0},
    ]
    _Server.answer = {"choices": [{"logprobs": {"content": tokens}}]}
    words = said_words(LocalModel(server).transcribe(np.zeros((4, 4, 3), np.uint8)))
    assert [w.text for w in words] == ["Pay", "€45", "today."]
    assert [w.confidence for w in words] == pytest.approx([0.496585, 0.201897, 1.0], abs=1e-6)


def test_other_reading_reaches_the_document() -> None:
    pytest.importorskip("pypdfium2")
    pytest.importorskip("cv2")
    from lexnext.readers.pdf import read_pdf

    class Two:
        name = "two"

        def read(self, picture: Any) -> list[OcrWord]:
            first = page("1. The Buyer shall pay S18,644.04 to the Seller on time.")
            return read(first, "1. The Buyer shall pay $18,644.09 to the Seller on time.")

    doc = read_pdf(pdf(""), ocr="always", engine=Two())
    at = doc.text.index("$18,644.09")
    (origin,) = doc.origins_of(at, at + 10)
    assert dict(origin.attributes)["other_reading"] == "$18,644.04"
    assert "reading.doubtful" in [a.kind for a in doc.annotations if a.start == at]


def test_commas_win_over_full_stops_in_amounts() -> None:
    out = read(page("The price is \u00a378,328 in all"), "The price is \u00a378.328 in all")
    assert out[3].text == "\u00a378,328"


def test_clauses_that_sound_alike_keep_their_own_dates() -> None:
    lines = [
        "1. If the sum of $4,790 is not paid by",
        "December 3, 1964, the Company may end this Agreernent",
        "2. If the sum of $446 is not paid by",
        "November 15, 2021, the Company may end this Agreernent",
    ]
    text = " ".join(lines).replace("rn", "m")
    out = read(page(*lines), text)
    assert " ".join(w.text for w in out) == text


def test_number_that_looks_quite_different_is_not_taken_over() -> None:
    out = read(
        page("The Buyer shall pay by 3 April 2009 in full", rating=0.99),
        "The Buyer shall pay by 3 April 1965 in full",
    )
    assert out[7].text == "2009"
    assert word_risk(out[7].confidence) >= DOUBTFUL


def test_currency_sign_of_the_better_reading_is_taken() -> None:
    out = read(page("The price is \u20ac403,370 in all"), "The price is \u00a3403,370 in all")
    assert out[3].text == "\u00a3403,370"
    assert out[3].other == "\u20ac403,370"
    assert word_risk(out[3].confidence) >= DOUBTFUL


def test_formula_marks_are_taken_out() -> None:
    words = said_words(said("a fee (\\($10,000.00\\)) by Law\\(^{6}\\) {x}"))
    assert [w.text for w in words] == ["a", "fee", "($10,000.00)", "by", "Law6", "{x}"]


def test_neighbour_of_a_word_is_not_pulled_in() -> None:
    out = read(page('as amended. "Minimum wage'), "as amended. Minimum wage")
    assert [w.text for w in out] == ["as", "amended.", "Minimum", "wage"]


class _Elsewhere(_Server):
    paths: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        self.paths.append(self.path)
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(302)
        self.send_header("Location", "/stolen")
        self.end_headers()

    def do_GET(self) -> None:
        self.do_POST()


def test_the_page_goes_to_no_proxy_and_follows_no_redirect(monkeypatch: Any) -> None:
    np = pytest.importorskip("numpy")
    from lexnext.readers.pdf import LocalModel, SecondReaderError

    monkeypatch.setattr(_Elsewhere, "paths", [])
    http = HTTPServer(("127.0.0.1", 0), _Elsewhere)
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    here = f"http://127.0.0.1:{http.server_port}"
    picture = np.zeros((4, 4, 3), np.uint8)
    try:
        with pytest.raises(SecondReaderError):
            LocalModel(here).transcribe(picture)
        assert _Elsewhere.paths == ["/v1/chat/completions"]  # and not /stolen
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("http_proxy", here)
        with pytest.raises(SecondReaderError):
            LocalModel("http://127.0.0.1:1").transcribe(picture)
        assert len(_Elsewhere.paths) == 1
    finally:
        http.shutdown()
        thread.join()
        http.server_close()
