from __future__ import annotations

import os
from pathlib import Path

import pytest

from lexnext.portfolio import Journal, NotAJournalError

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


def test_a_file_of_somebody_else_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    for text in ("my notes\n", '{"a": 1}\n', "[1]\n", "\n\nmy notes\n", "  \t\nmy notes\n"):
        path.write_text(text)
        with pytest.raises(NotAJournalError):
            Journal(path, "v1")
        assert path.read_text() == text


def test_closing_forgets_what_is_gone_and_the_file_is_private(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    book = Journal(path, "v1")
    book.add("one", row("one.txt"))
    book.add("two", row("two.txt"))
    book.close(keep=["two"])
    assert "one.txt" not in path.read_text()
    assert [p.name for p in tmp_path.iterdir()] == ["p.jsonl"]
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
