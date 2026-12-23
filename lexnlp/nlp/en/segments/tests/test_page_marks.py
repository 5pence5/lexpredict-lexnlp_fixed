"""Page breaks from the marks they leave in a text. All texts are made up."""

import time

import pytest

from lexnlp.nlp.en.segments.pages import get_model_pages, get_page_spans, get_pages

PAGE = "The tenant shall pay the rent on the first day of each month.\n" * 25
RULE = "-" * 80


def _joined(*parts: str) -> list[str]:
    return ["".join(part.split()) for part in parts]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"{PAGE}\f{PAGE}\f", [PAGE, PAGE]),
        (f"{PAGE}<PAGE> 2\n{PAGE}", [PAGE, f"<PAGE> 2\n{PAGE}"]),
        (f"{PAGE}\n1\n\n{PAGE}\n2\n\n{PAGE}", [f"{PAGE}1", f"{PAGE}2", PAGE]),
        (f"{PAGE}\n- i -\n\n{PAGE}\n- ii -\n\n{PAGE}", [f"{PAGE}-i-", f"{PAGE}-ii-", PAGE]),
        # A page without a number, and an exhibit which starts to count again
        (
            f"{PAGE}\n1\n{PAGE}\n2\n{PAGE}{PAGE}\n4\n{PAGE}\nA-1\n{PAGE}\nA-2\n",
            [f"{PAGE}1", f"{PAGE}2", f"{PAGE}{PAGE}4", f"{PAGE}A-1", f"{PAGE}A-2"],
        ),
        # Numbers at the top of the page
        (f"Page 1\n{PAGE}\nPage 2\n{PAGE}", [f"Page 1 {PAGE}", f"Page 2 {PAGE}"]),
        # Ruled lines
        (f"{PAGE}\n7\n\n{RULE}\n\n\n{PAGE}", [f"{PAGE}7{RULE}", PAGE]),
        # Rows of a table, one number, and the rule of a table are not page breaks
        (f"{PAGE}\n1\n\nRent\n\n2\n\nTax\n\n3\n{PAGE}", None),
        (f"{PAGE}\n12\n{PAGE}", None),
        (f"{PAGE}Item   Price\n{RULE}\nRent   10\n{PAGE}", None),
    ],
)
@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_breaks(text: str, expected: list[str] | None, line_end: str) -> None:
    expected = [text] if expected is None else expected
    text = text.replace("\n", line_end)
    assert _joined(*get_pages(text)) == _joined(*expected)
    assert all(text[start:end] == page for start, end, page in get_page_spans(text))


def test_settings_of_the_model_select_the_model() -> None:
    text = f"{PAGE}\n1\n\n{PAGE}\n2\n\n{PAGE}"
    assert list(get_pages(text, score_threshold=0.5)) == list(get_model_pages(text))


@pytest.mark.parametrize("unit", ["5\n\n", "\n", " ", f"{RULE}\n\n\n", "1\n" + "word " * 100 + "\n2\n"])
def test_time_is_linear(unit: str) -> None:
    text = unit * (100_000 // len(unit))
    start = time.perf_counter()
    list(get_page_spans(text))
    assert time.perf_counter() - start < 5
