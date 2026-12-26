"""Format changes that may alter the deal even when the words are identical."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from lexnext import Annotation, Document, Span
from lexnext.compare import SecondLook, compare
from lexnext.compare.__main__ import main
from lexnext.compare.report import to_html, to_markdown
from lexnext.readers.html import read_html
from lexnext.readers.word import read_docx
from lexnext.readers.word.versions import Same
from tests.compare.test_second_look import Fake, say
from tests.readers.word.build import docx, para, run

if TYPE_CHECKING:
    from pathlib import Path

TEXT = "1. Fees. The Buyer shall not pay $500."


def struck(text: str, *phrases: str) -> Document:
    marks = tuple(
        Annotation("emphasis.strike", text.index(words), text.index(words) + len(words))
        for words in phrases
    )
    return Document(text, annotations=marks)


@pytest.mark.parametrize("added", [True, False])
@pytest.mark.parametrize("word", ["not", "5", "$500", "Fees", "The Buyer shall not pay $500."])
def test_striking_or_restoring_unchanged_words(word: str, added: bool) -> None:
    marked, plain = struck(TEXT, word), Document(TEXT)
    old, new = (plain, marked) if added else (marked, plain)
    result = compare(old, new, same=[Same(0, 0, len(TEXT))], judge=lambda _: False)
    [change] = result.substantive
    assert change.kind == "strike"
    assert change.explained
    assert not change.effects
    assert change.direction == ("added" if added else "removed")
    assert (change.old_value, change.new_value) == (
        ("plain", "struck") if added else ("struck", "plain")
    )
    assert change.old_text == change.new_text == word
    assert change.old == change.new == Span(TEXT.index(word), TEXT.index(word) + len(word))
    assert change.old_clause == change.new_clause == result.matches[0].old[0]
    assert change.old_clause.label == "1"
    assert "struck out" in change.summary
    assert ("no longer" in change.summary) != added
    assert "struck out" in to_markdown(result)
    assert to_html(result).count(f"<s>{word}</s>") == 1
    assert result.to_dict()["changes"][0]["new"]["value"] == change.new_value


def test_one_change_per_passage_without_repeating_nested_runs_or_empty_marks() -> None:
    a = struck(TEXT, "Buyer", "pay", " ")
    b = struck(TEXT, "Buyer shall ", "shall not", "hal", " ", "")
    result = compare(a, b)
    assert [(c.direction, c.old_text) for c in result.substantive] == [
        ("added", "shall not"),
        ("removed", "pay"),
    ]
    assert not compare(b, struck(TEXT, "Buyer shall not")).changes


def test_moving_a_clause_keeps_its_marks_with_the_words() -> None:
    other = "2. Delivery. The Seller shall ship the goods."
    a = struck(TEXT + "\n\n" + other, "not")
    b = struck(other + "\n\n" + TEXT, "not")
    assert not [c for c in compare(a, b).changes if c.kind == "strike"]
    result = compare(a, Document(b.text))
    [change] = [c for c in result.changes if c.kind == "strike"]
    assert change.old is not None
    assert change.old.start == a.text.index("not")
    assert change.new is not None
    assert change.new.start == b.text.index("not")


def test_a_changed_price_does_not_hide_the_struck_negation() -> None:
    new = TEXT.replace("1.", "7.").replace("$500", "$1,000")
    result = compare(TEXT, struck(new, "not"))
    assert {c.kind for c in result.substantive} == {"amount", "strike"}
    change = next(c for c in result.changes if c.kind == "strike")
    assert change.old_clause
    assert change.old_clause.label == "1"
    assert change.new_clause
    assert change.new_clause.label == "7"


def test_known_words_identify_which_repetition_survives() -> None:
    repeated = "The Buyer may not sell. "
    old = struck(repeated * 2, "not")
    same = [Same(len(repeated), 0, len(repeated))]
    result = compare(old, repeated, same=same)
    assert not [c for c in result.changes if c.kind == "strike"]
    result = compare(old, struck(repeated, "not"), same=same)
    [change] = [c for c in result.changes if c.kind == "strike"]
    assert change.old
    assert change.old.start == old.text.rindex("not")
    assert change.new
    assert change.new.start == repeated.index("not")


def test_markup_is_compared_at_each_clause_and_escaped_in_the_report() -> None:
    body = "The Buyer shall pay &lt;fees&gt;.</p><p>The sum includes VAT."
    old = read_html(f"<p>{body}</p>".encode())
    new = read_html(f"<div><del><p>{body}</p></del></div>".encode())
    assert old.text == new.text
    result = compare(old, new)
    assert [c.new_text for c in result.substantive] == [
        "The Buyer shall pay <fees>.",
        "The sum includes VAT.",
    ]
    report = to_html(result)
    assert "&lt;fees&gt;" in report
    assert "<fees>" not in report


def test_other_emphasis_is_not_a_deletion() -> None:
    emphasized = Document(
        TEXT,
        annotations=tuple(
            Annotation(f"emphasis.{kind}", 0, len(TEXT))
            for kind in ("bold", "italic", "underline", "double_underline")
        ),
    )
    assert not compare(TEXT, emphasized).changes


def test_a_plain_text_model_cannot_dismiss_a_strike() -> None:
    fake = Fake(lambda _: say("Same words.", 0))
    seen: list[tuple[int, int]] = []
    look = SecondLook(fake, progress=lambda done, total: seen.append((done, total)))
    result = compare(TEXT, struck(TEXT, "not"), second_look=look)
    [change] = result.substantive
    assert not change.set_aside
    assert change.rating is None
    assert not fake.requests
    assert seen == [(1, 1)]


@pytest.mark.parametrize("restored", [True, False])
def test_an_overlapping_synonym_does_not_cover_a_strike(restored: bool) -> None:
    plain = "The Buyer shall not sell goods."
    marked = struck("The Buyer must not sell goods.", "not")
    old, new = (marked, plain) if restored else (plain, marked)
    result = compare(old, new)
    assert [c.rule for c in result.neutral] == ["words.synonym"]
    page = to_html(result)
    assert page.count("<s>not</s>") == 1
    assert "struck out." in page.split("<s>not</s>")[0].rsplit("<mark", 1)[1]
    assert page.count("sell goods.") == 2


def test_html_links_keep_the_places_of_repeated_and_moved_passages() -> None:
    old = f"{TEXT}\n\n2. Delivery. The Buyer shall collect the goods."
    new = "7. Delivery. The Buyer shall collect the goods.\n\n" + TEXT.replace("1.", "8.")
    result = compare(old, struck(new, "not", "collect"))
    report = to_html(result)
    rows = report.split('<div class="row" id="c')
    for word in ("not", "collect"):
        [number] = [row.split('"', 1)[0] for row in rows[1:] if f"<s>{word}</s>" in row]
        entry = rows[0].split(f"“{word}” is now struck out.", 1)[1].split("</li>", 1)[0]
        assert f'href="#c{number}"' in entry


def test_word_files_change_the_exit_code_and_show_the_exact_strike(tmp_path: Path) -> None:
    old = tmp_path / "before.docx"
    new = tmp_path / "after.docx"
    report = tmp_path / "report.html"
    old.write_bytes(docx(para(run(TEXT))))
    new.write_bytes(
        docx(para(run("1. Fees. The Buyer shall ") + run("not ", "<w:strike/>") + run("pay $500.")))
    )
    assert read_docx(old).text == read_docx(new).text
    assert main([str(old), str(new), "--format", "html", "-o", str(report)]) == 1
    assert "<s>not</s>" in report.read_text(encoding="utf-8")
