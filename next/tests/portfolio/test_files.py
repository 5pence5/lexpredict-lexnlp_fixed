from __future__ import annotations

from pathlib import Path

from lexnext.portfolio import list_contracts


def test_a_folder_is_sorted_into_read_reported_and_counted(tmp_path: Path) -> None:
    (tmp_path / "b" / "deep").mkdir(parents=True)
    (tmp_path / ".hidden").mkdir()
    for name in (
        "z.txt",
        "b/deep/a.docx",
        "b/old.DOC",
        "b/~$a.docx",
        ".hidden/x.txt",
        "sums.xls",
        "Makefile",
    ):
        (tmp_path / name).write_text("x")
    listing = list_contracts([tmp_path])
    assert [f.name for f in listing.files] == ["z.txt", "b/old.DOC", "b/deep/a.docx"]
    assert [f.problem for f in listing.files] == [
        None,
        ".doc files cannot be read: save it as .docx in Word",
        None,
    ]
    assert listing.passed_over == {".xls": 1, "(none)": 1}


def test_named_files_are_never_passed_over_in_silence(tmp_path: Path) -> None:
    (tmp_path / "sums.xls").write_text("x")
    listing = list_contracts([tmp_path / "sums.xls", tmp_path / "gone.txt"])
    assert [f.problem for f in listing.files] == [
        ".xls files cannot be read",
        "there is no such file",
    ]


def test_two_folders_with_the_same_names_stay_apart(tmp_path: Path) -> None:
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.txt").write_text("x")
    listing = list_contracts([tmp_path / "one", tmp_path / "two", tmp_path / "one"])
    assert [f.name for f in listing.files] == ["one/a.txt", "two/a.txt", "one/a.txt (again)"]
