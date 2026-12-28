# SPDX-License-Identifier: MIT
"""Changes shown by striking out and underlining, on made-up contracts."""

from __future__ import annotations

import time

from lexnext import Annotation, Document, Origin
from lexnext.graph.marked import Marks, find_edits, without_struck
from lexnext.readers.html import read_html
from lexnext.readers.word import read_docx
from tests.readers.word.build import deleted, docx, inserted, para, run

BASE = """1. Price

The Buyer shall pay fifty dollars for each crate of flour that it orders from the Supplier.

2. Delivery

The Supplier shall deliver the crates to the bakery on the first Monday of each month.

3. Term

This agreement ends on the last day of December in the year after it was signed.
"""


def page(text: str) -> Document:
    """Read a page in which [words] are struck out and {words} are underlined twice."""
    for mark, tag in (
        ("[", "<strike>"),
        ("]", "</strike>"),
        ("{", '<u style="border-bottom:1pt double">'),
        ("}", "</u>"),
    ):
        text = text.replace(mark, tag)
    return read_html("".join(f"<p>{p}</p>" for p in text.split("\n\n")).encode())


def after(contract: str, copy: str) -> str:
    """Make the changes that a marked copy shows, from the last to the first."""
    document, marks = without_struck(page(copy))
    for edit in sorted(find_edits(contract, document.text, marks).edits, key=str, reverse=True):
        assert edit.at is not None, edit
    text = contract
    edits = find_edits(contract, document.text, marks).edits
    for edit in sorted(edits, key=lambda e: e.at or (0, 0), reverse=True):
        assert edit.at is not None
        text = text[: edit.at[0]] + document.text[slice(*edit.new)] + text[edit.at[1] :]
    return " ".join(text.split())


def test_struck_words_are_taken_out_and_remembered() -> None:
    document, marks = without_struck(page("Pay [fifty]{sixty} dollars"))
    assert document.text == "Pay sixty dollars"
    assert marks == Marks(struck=((4, "fifty"),), twice=((4, 9),), once=((4, 9),))
    assert not [a for a in document.annotations if a.kind == "emphasis.strike"]
    assert all(document.text[b.start : b.end] for b in document.blocks)


def test_a_document_without_marks_stays_the_same() -> None:
    document = page("Pay fifty dollars")
    assert without_struck(document) == (document, Marks())
    assert not Marks()


def test_struck_negation_in_an_html_fragment() -> None:
    for tag in ("s", "S", "del", "strike"):
        data = f"The Buyer shall <{tag}>not</{tag}> pay $50.".encode()
        source = read_html(data)
        assert source.text == "The Buyer shall not pay $50."
        current, marks = without_struck(source)
        assert " ".join(current.text.split()) == "The Buyer shall pay $50."
        assert marks.struck == ((source.text.index("not"), "not"),)


def test_removing_a_manual_strike_keeps_the_other_tracked_changes() -> None:
    data = docx(
        para(
            run("The Buyer ")
            + deleted("may")
            + inserted(run("shall"))
            + run(" not", "<w:strike/>")
            + run(" pay ")
            + deleted("$50")
            + inserted(run("$40."))
        )
    )
    d = read_docx(data, limits=None)
    current, marks = without_struck(d)
    assert current.text == "The Buyer shall pay $40.\n"
    assert marks.struck == ((15, " not"),)
    deleted_words = [a for a in current.annotations if a.kind == "revision.delete"]
    assert [(a.start, a.end, a.text) for a in deleted_words] == [(10, 10, "may"), (20, 20, "$50")]
    assert all(dict(a.attributes)["author"] == "Ann" for a in deleted_words)


def test_a_comment_and_a_tracked_insertion_keep_their_place_under_a_strike() -> None:
    source = Document(
        "Pay $500.",
        annotations=(
            Annotation("emphasis.strike", 5, 7),
            Annotation("comment", 5, 7, "Please check"),
            Annotation("revision.insert", 5, 7, attributes=(("author", "Lee"),)),
            Annotation("hidden", 9, 9, "Draft"),
            Annotation("emphasis.bold", 5, 7),
        ),
    )
    current, _ = without_struck(source)
    assert current.text == "Pay $0."
    assert current.annotations == (
        Annotation("comment", 5, 5, "Please check"),
        Annotation("revision.insert", 5, 5, "50", (("author", "Lee"),)),
        Annotation("hidden", 7, 7, "Draft"),
    )


def test_an_origin_with_a_run_offset_stays_accurate_across_strikes() -> None:
    where = "docx:word/document.xml#p=1;r=5"
    source = Document(
        "pay $150,000 now",
        annotations=(Annotation("emphasis.strike", 0, 4), Annotation("emphasis.strike", 6, 7)),
        origins=(Origin(0, 16, where, (("offset", 7),)),),
    )
    current, _ = without_struck(source)
    assert current.text == "$10,000 now"
    assert current.origins == (
        Origin(0, 2, where, (("offset", 11),)),
        Origin(2, 11, where, (("offset", 14),)),
    )


def test_marks_within_a_part() -> None:
    _, marks = without_struck(page("Pay {ten} [old] or {twenty}"))
    part = marks.within(8, 20)
    assert part.struck == ((0, "old"),)
    assert part.twice == ((4, 10),)
    assert marks.count(0, 99) == 3
    assert marks.last == 12


def test_words_are_replaced_added_and_taken_out() -> None:
    copy = (
        BASE.replace("fifty dollars", "[fifty]{sixty} dollars")
        .replace("to the bakery ", "[to the bakery ]")
        .replace("was signed.", "was signed{, unless the parties renew it in writing}.")
    )
    wanted = (
        BASE.replace("fifty", "sixty")
        .replace("to the bakery ", "")
        .replace("was signed.", "was signed, unless the parties renew it in writing.")
    )
    assert after(BASE, copy) == " ".join(wanted.split())


def test_a_new_clause_finds_its_place_by_its_neighbours() -> None:
    clause = "The Buyer may return a crate that is damaged within five days."
    copy = BASE.replace("3. Term", f"{{{clause}}}\n\n3. Term")
    assert " ".join(BASE.replace("3. Term", f"{clause} 3. Term").split()) == after(BASE, copy)


def test_headings_in_capitals_and_page_numbers_do_not_matter() -> None:
    copy = (
        BASE.replace("2. Delivery", "- 7 -\n\n2. DELIVERY")
        .replace("fifty dollars", "[fifty]{sixty} dollars")
        .replace("first Monday", "[first]{second} Monday")
    )
    result = after(BASE, copy)
    assert "sixty dollars" in result
    assert "second Monday" in result
    assert "2. Delivery" in result
    assert "- 7 -" not in result


def test_a_place_that_occurs_twice_is_not_guessed() -> None:
    contract = "\n\n".join(
        ["The fee is ten dollars.", "Other words stand here.", "The fee is ten dollars."]
    )
    document, marks = without_struck(page("The fee is [ten]{twelve} dollars."))
    assert all(e.at is None for e in find_edits(contract, document.text, marks).edits)


def test_a_copy_of_another_contract_is_hardly_known() -> None:
    other = "The Tenant may {not} keep [two]{three} dogs in the garden behind the old house."
    document, marks = without_struck(page(other))
    assert find_edits(BASE, document.text, marks).known < 0.5


def test_differences_without_a_mark_are_counted() -> None:
    copy = BASE.replace("each month", "every quarter").replace("fifty", "[fifty]{sixty}")
    document, marks = without_struck(page(copy))
    found = find_edits(BASE, document.text, marks)
    assert found.unmarked == 1
    assert len(found.edits) == 1


def test_time_grows_with_the_size_only() -> None:
    def seconds(times: int) -> float:
        parts = [
            BASE.replace("fifty", f"number{n}").replace("Monday", f"day{n}") for n in range(times)
        ]
        copy = "\n\n".join(p.replace("the bakery", "[the bakery]{the mill}") for p in parts)
        document, marks = without_struck(page(copy))
        begin = time.process_time()
        find_edits("\n\n".join(parts), document.text, marks)
        return time.process_time() - begin

    seconds(20)
    assert seconds(400) < 8 * seconds(100) + 0.5
