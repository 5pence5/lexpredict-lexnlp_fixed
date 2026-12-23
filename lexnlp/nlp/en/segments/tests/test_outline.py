"""Clauses, nesting and regions of contracts. All texts are made up."""

import time

import pytest

from lexnlp.nlp.en.segments import SegmentKind, segment_document
from lexnlp.nlp.en.segments.outline import Outline, get_clauses, get_outline
from lexnlp.nlp.en.segments.titles import get_titles

CONTRACT = """Exhibit 10.7

SUPPLY AGREEMENT

This Supply Agreement is made between Alpha Ltd and Beta Ltd.

RECITALS

A. Alpha makes widgets.

B. Beta wants widgets.

NOW, THEREFORE, the parties agree as follows:

ARTICLE I DEFINITIONS

1.1 Terms. In this Agreement, "Widget" means a widget.

ARTICLE II SUPPLY

2.1 Orders. Beta may order widgets:

(a) in writing;

(b) by email, if

(i) the order is signed, and

(ii) Alpha confirms it; or

(c) as set out in
Section 1.1 of this Agreement.

2.2 Delivery

Alpha shall deliver the widgets.

IN WITNESS WHEREOF, the parties have signed.

ALPHA LTD

By: ____________________
Name: A. Person

EXHIBIT A

PRICES

1. Widgets cost one pound.

2. Delivery is free.
"""


def paths(text: str) -> list[str]:
    return [" > ".join(clause.path) for clause in get_clauses(text)]


def test_contract() -> None:
    assert paths(CONTRACT) == [
        "RECITALS",
        "RECITALS > A",
        "RECITALS > B",
        "I",
        "I > 1.1",
        "II",
        "II > 2.1",
        "II > 2.1 > (a)",
        "II > 2.1 > (b)",
        "II > 2.1 > (b) > (i)",
        "II > 2.1 > (b) > (ii)",
        "II > 2.1 > (c)",
        "II > 2.2",
        "Exhibit A",
        "Exhibit A > 1",
        "Exhibit A > 2",
    ]


def test_headings_and_positions() -> None:
    clauses = {" > ".join(clause.path): clause for clause in get_clauses(CONTRACT)}
    assert clauses["I"].heading == "DEFINITIONS"
    assert clauses["II > 2.1"].heading == "Orders"
    assert clauses["II > 2.2"].heading == "Delivery"
    assert clauses["Exhibit A"].heading == "PRICES"
    assert clauses["II > 2.1 > (a)"].heading is None
    clause = clauses["II > 2.1"]
    assert CONTRACT[clause.start : clause.heading_end] == "2.1 Orders"
    assert CONTRACT[clause.start : clause.end].rstrip().endswith("Section 1.1 of this Agreement.")


def test_regions() -> None:
    outline = get_outline(CONTRACT)
    assert outline.title is not None
    assert CONTRACT[outline.title.start : outline.title.end] == "SUPPLY AGREEMENT"
    (signature,) = outline.signatures
    assert CONTRACT[signature.start :].startswith("IN WITNESS WHEREOF")
    assert CONTRACT[: signature.end].endswith("Name: A. Person")
    (attachment,) = outline.attachments
    assert attachment.marker == "Exhibit A"
    assert attachment.end == len(CONTRACT.rstrip())
    assert outline.contents == ()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A letter or a Roman numeral, depending on what comes before and after
        ("(g) One.\n(h) Two.\n(i) Three.\n(j) Four.", ["(g)", "(h)", "(i)", "(j)"]),
        ("(h) One:\n(i) Two.\n(ii) Three.\n(i) Four.", ["(h)", "(h) > (i)", "(h) > (ii)", "(i)"]),
        # All clauses on one line
        (
            "1. Fees. Beta pays. 1.1 Rate. It is ten pounds. 1.2 Tax. Beta pays it. 2. Term. One year. 3. Law. English law.",
            ["1", "1 > 1.1", "1 > 1.2", "2", "3"],
        ),
        # Page numbers and lost spaces
        ("1.FEES:\n1.1Rate. Ten pounds.\n7 ARTICLE 2 Term\n", ["1", "1 > 1.1", "2"]),
        ("ARTICLE ONE\nFees\n\nARTICLE TWO\nTerm", ["ONE", "TWO"]),
        # The same kind of number again, further down
        (
            "1. Fees\nA. Beta pays:\n1. rent;\n2. tax.\nB. Alpha pays nothing.\n2. Term",
            ["1", "1 > A", "1 > A > 1", "1 > A > 2", "1 > B", "2"],
        ),
        # A list below a clause of an article, and headings which start the numbers again
        (
            "ARTICLE I Fees\n1.1 Terms:\n1. Rent.\n2. Tax.\n1.2 Law.",
            ["I", "I > 1.1", "I > 1.1 > 1", "I > 1.1 > 2", "I > 1.2"],
        ),
        (
            "1. Fees\n\n2. Term\n\nGENERAL TERMS\n\n1. Law\n\n2. Notices",
            ["1", "2", "GENERAL TERMS", "GENERAL TERMS > 1", "GENERAL TERMS > 2"],
        ),
        ("1. Fees\n\nGENERAL TERMS\n\n2. Law\n\n3. Notices", ["1", "GENERAL TERMS", "2", "3"]),
        ("1. Fees. Beta agrees as follows: A. Pay. B. Insure.\n2. Term", ["1", "1 > A", "1 > B", "2"]),
        # Letters in numbers
        ("1. FEES\n\n1.A. RATE.\n\n1.B. TAX.\n\n2. TERM", ["1", "1 > 1.A", "1 > 1.B", "2"]),
        (
            "3. Supply.\n\n3A. Equipment.\n\n3A.1 Alpha owns it.\n\n4. Payment.",
            ["3", "3A", "3A > 3A.1", "4"],
        ),
        # Numbers without a dot need a heading
        ("1 Supply. Beta shall buy.\n\n2 Payment. Beta shall pay.", ["1", "2"]),
        ("5 Voicetones\n\n10 Wallpapers\n\n5 Voicetones", []),
        # Numbers which are not clauses
        ("Beta pays within thirty (30) days under Section 2(a) and (b) above, or 1.5 percent.", []),
        ("", []),
        ("\n \n", []),
    ],
)
def test_paths(text: str, expected: list[str]) -> None:
    assert paths(text) == expected


@pytest.mark.parametrize("line_end", ["\r\n", "\r"])
def test_line_ends_do_not_change_the_clauses(line_end: str) -> None:
    assert paths(CONTRACT.replace("\n", line_end)) == paths(CONTRACT)


def test_contents_are_not_clauses() -> None:
    contents = "TABLE OF CONTENTS\n\n1. Fees ........ 1\n2. Term ........ 2\n3. Law ........ 3\n\n"
    text = "LEASE AGREEMENT\n\n" + contents + "1. Fees\n\nBeta pays.\n\n2. Term\n\nOne year.\n\n3. Law\n\nEnglish law."
    outline = get_outline(text)
    (region,) = outline.contents
    assert text[region.start : region.end] == contents.strip()
    assert [clause.marker for clause in outline.clauses] == ["1", "2", "3"]


@pytest.mark.parametrize(
    ("text", "title"),
    [
        (
            "Exhibit 10.2 Execution Copy MARKETING AGREEMENT This Marketing Agreement is made today. " * 4,
            "MARKETING AGREEMENT",
        ),
        ("SERVICE\nAGREEMENT\n\nThe parties agree.", "SERVICE\nAGREEMENT"),
        ("The parties agree to keep this agreement.", None),
    ],
)
def test_title(text: str, title: str | None) -> None:
    region = get_outline(text).title
    assert (text[region.start : region.end] if region else None) == title


def test_get_titles_gives_the_name_first_and_once() -> None:
    assert list(get_titles(CONTRACT))[0] == "SUPPLY AGREEMENT"
    assert list(get_titles(CONTRACT)).count("SUPPLY AGREEMENT") == 1


def test_contract_profile_of_the_hierarchy() -> None:
    hierarchy = segment_document(CONTRACT, structure_profile="contract")
    assert hierarchy.reconstruct() == CONTRACT
    found = [dict(segment.attributes)["path"] for segment in hierarchy.segments(SegmentKind.LIST_ITEM)]
    assert found == [
        "II > 2.1 > (a)",
        "II > 2.1 > (b)",
        "II > 2.1 > (b) > (i)",
        "II > 2.1 > (b) > (ii)",
        "II > 2.1 > (c)",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "(a) " * 20_000,
        "1. Fees. " * 20_000,
        "1.1.1.1.1.1." * 10_000,
        "TABLE OF CONTENTS\n" + "Rent ... 5\n" * 20_000,
        "TABLE OF CONTENTS\n" * 10_000,
        "By: ____\n" * 20_000,
        "IN WITNESS WHEREOF\n" * 10_000,
        "Exhibit A " * 20_000,
        "SUPPLY AGREEMENT " * 20_000,
        "A" + " " * 200_000 + "Agreement",
        "Upper Case Words " * 20_000,
        "\n" * 200_000,
        "".join(f"({c})\n" * 50 for c in "abcdefghijklmnopqrstuvwxyz") * 10,
    ],
    ids=lambda text: repr(text[:12]),
)
def test_time_is_linear(text: str) -> None:
    started = time.perf_counter()
    assert isinstance(get_outline(text), Outline)
    assert time.perf_counter() - started < 8
