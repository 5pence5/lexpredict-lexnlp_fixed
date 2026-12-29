# SPDX-License-Identifier: MIT
"""Page furniture, in invented pages."""

import pytest

from lexnext import extract
from lexnext.structure.furniture import footers, without_furniture
from tests.clock import check_growth

FILLER = "The Supplier shall deliver the Goods to the Depot in good order. " * 14


def _lines(text: str) -> list[str]:
    return [text[a:b] for a, b in footers(text)]


@pytest.mark.parametrize(
    "line",
    [
        "Page 4 of 12",
        "- Page 7 -",
        "Harbour Services Agreement    Page 3",
        "Printed from www.example.org on 4 May 2026",
        "Page last updated 3 June 2025",
        "Skip to main content",
        "Home | About us | Contact | Search | Site map",
        "© 2025 Birch Rail. All rights reserved.",
    ],
)
def test_lines_of_the_page(line: str) -> None:
    text = f"The Tenant shall pay the Rent.\n{line}\nThe Landlord shall insure the House."
    assert _lines(text) == [line]
    blank = without_furniture(text)
    assert len(blank) == len(text)
    assert line not in blank
    assert blank.index("The Landlord") == text.index("The Landlord")


@pytest.mark.parametrize(
    "line",
    [
        "Schedule 4",
        "4. Payment",
        "The Buyer shall sign page 4 of 12",
        "Search and Help Desk Services",
        "The website terms and conditions shall apply to the privacy notice.",
        "Signed on 3 June 2025",
        "https://www.example.org/prices",
    ],
)
def test_lines_of_the_contract_stay(line: str) -> None:
    text = f"The Tenant shall pay the Rent.\n{line}\nThe Landlord shall insure the House."
    assert footers(text) == ()
    assert without_furniture(text) == text


def test_a_reference_to_a_page_is_no_footer() -> None:
    assert footers("The plan is shown on\nPage 4 of 12\nof the brochure.") == ()


def test_a_running_head_comes_back_with_a_higher_number() -> None:
    pages = "".join(f"{FILLER}\nHarbour Lease Terms {n}\n" for n in range(1, 5))
    assert _lines(pages) == [f"Harbour Lease Terms {n}" for n in range(1, 5)]
    # The same words with the same number, or close together, are part of the text
    assert footers(f"{FILLER}\nHarbour Lease Terms 1\n" * 4) == ()
    assert footers("".join(f"Lease Plot {n}\n" for n in range(1, 9))) == ()


def test_a_sentence_goes_on_over_the_page() -> None:
    text = (
        "This Agreement shall be governed by the\nPage 4 of 12\nlaws of England and Wales.\n"
        "The Buyer shall pay."
    )
    (law,) = extract(text, locale="en", kinds={"contract.law"})
    assert text[law.start : law.end] == law.text
    assert "laws of England and Wales" in law.text


@pytest.mark.parametrize(
    "unit",
    ["Page 1 of 2\n", "Home | Search ", "page 1 ", "© ", "Lease Terms 1\n", " \n", "   ", "www. "],
)
def test_time_grows_with_the_text(unit: str) -> None:
    check_growth(footers, lambda size: unit * (size // len(unit)), 30_000, repr(unit))
