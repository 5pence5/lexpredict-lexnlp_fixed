from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lexnext.portfolio import Journal, NotAJournalError, row_to_json

from .samples import row


def test_finished_rows_are_there_after_a_sudden_stop(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    book = Journal(path, "v1")
    book.add("one", row("one.txt"))
    # Never closed, as after a power cut. The next line was cut off half way.
    with path.open("a") as file:
        file.write('{"content": "two", "row": {"fi')
    again = Journal(path, "v1")
    assert again.get("one") == row("one.txt")
    assert again.get("two") is None
    again.add("three", row("three.txt"))
    again.close()
    book.close()
    last = Journal(path, "v1")
    assert last.get("one")
    assert last.get("three")
    last.close()


def test_rows_of_other_settings_are_not_used(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    with Journal(path, "v1") as book:
        book.add("one", row())
    with Journal(path, "v2") as book:
        assert book.get("one") is None


def test_a_damaged_amount_is_read_again_without_losing_its_neighbours(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    with Journal(path, "v1") as book:
        book.add("good", row())
    bad = row_to_json(row())
    bad["cells"]["largest"]["number"] = "not a number"
    with path.open("a", encoding="utf-8") as out:
        for key in ("bad", "good"):
            print(json.dumps({"content": key, "row": bad}), file=out)
    with Journal(path, "v1") as book:
        assert book.get("bad") is None
        assert book.get("good") == row()


def test_a_file_of_somebody_else_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    for text in (
        "my notes\n",
        '{"a": 1}\n',
        "[1]\n",
        "\n\nmy notes\n",
        "  \t\nmy notes\n",
        '{"format": "contract-progress/1"}\n',
        '{"format": "contract-progress/1", "settings": true}\n',
    ):
        path.write_text(text)
        with pytest.raises(NotAJournalError):
            Journal(path, "v1")
        assert path.read_text() == text


def test_bad_bytes_in_one_row_do_not_change_a_quote_or_hide_later_rows(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    with Journal(path, "v1") as book:
        book.add("bad", row("one.txt"))
        book.add("good", row("two.txt"))
    path.write_bytes(path.read_bytes().replace(b"made on", b"made \xffn", 1))
    with Journal(path, "v1") as book:
        assert book.get("bad") is None
        assert book.get("good") == row("two.txt")


def test_failed_cleanup_keeps_the_completed_work(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    with Journal(path, "v1") as book:
        book.add("one", row("one.txt"))
        book.add("two", row("two.txt"))
        before = path.read_bytes()
        with pytest.raises(KeyError):
            book.close(keep=["two", "missing"])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_in_memory_journal_can_forget_rows() -> None:
    with Journal(None, "v1") as book:
        book.add("one", row())
        book.close(keep=[])
        assert book.get("one") is None


def test_closing_forgets_what_is_gone_and_the_file_is_private(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    book = Journal(path, "v1")
    book.add("one", row("one.txt"))
    book.add("two", row("two.txt"))
    book.close(keep=["two"])
    assert book.get("one") is None
    assert book.get("two") == row("two.txt")
    assert "one.txt" not in path.read_text()
    assert [p.name for p in tmp_path.iterdir()] == ["p.jsonl"]
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
