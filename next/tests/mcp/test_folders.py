from __future__ import annotations

import os
from pathlib import Path

import pytest

from lexnext.mcp import Folders, RefusedError
from lexnext.mcp.show import file_name


@pytest.fixture
def allowed(tmp_path):
    folder = tmp_path / "contracts"
    (folder / "sub").mkdir(parents=True)
    for name in ("a.txt", "sub/b.txt", "sub/c.docx"):
        (folder / name).write_text("text")
    (tmp_path / "secret.txt").write_text("secret")
    return folder


def test_names_and_paths_lead_to_the_file(allowed):
    folders = Folders([allowed])
    assert [folders.name(p) for p in folders.files()] == ["a.txt", "sub/b.txt", "sub/c.docx"]
    for name in (
        "sub/b.txt",
        "b.txt",
        "B.TXT",
        str(allowed / "sub" / "b.txt"),
        "./sub/../sub/b.txt",
    ):
        assert folders.find(name) == (allowed / "sub/b.txt").resolve()


@pytest.mark.parametrize(
    "name",
    [
        "../secret.txt",
        "sub/../../secret.txt",
        "/etc/passwd",
        "nothing.txt",
        "",
        " ",
        "a.txt\0",
        "sub",
    ],
)
def test_nothing_outside_is_found(allowed, name):
    with pytest.raises(RefusedError):
        Folders([allowed]).find(name)
    with pytest.raises(RefusedError):
        Folders([allowed]).find(str(allowed / name) if name.strip() else name)


def test_a_file_outside_is_refused_like_one_that_is_not_there(allowed):
    said = set()
    for name in ("secret.txt", "missing.txt"):
        with pytest.raises(RefusedError) as caught:
            Folders([allowed]).find(str(allowed.parent / name))
        said.add(str(caught.value))
    assert len(said) == 1


def test_links_cannot_lead_out(allowed):
    (allowed / "link.txt").symlink_to(allowed.parent / "secret.txt")
    (allowed / "up").symlink_to(allowed.parent)
    (allowed / "fine.txt").symlink_to(allowed / "a.txt")
    folders = Folders([allowed])
    for name in ("link.txt", "up/secret.txt", str(allowed / "link.txt")):
        with pytest.raises(RefusedError):
            folders.find(name)
    assert folders.find("fine.txt") == (allowed / "a.txt").resolve()
    assert [p.name for p in folders.files()] == ["a.txt", "b.txt", "c.docx"]


def test_hidden_and_other_files_are_left_alone(allowed):
    (allowed / ".git").mkdir()
    for name in (".env", ".notes.txt", ".git/x.txt", "~$a.docx", "keys", "a.pem", "a.py"):
        (allowed / name).write_text("secret")
    folders = Folders([allowed])
    assert len(folders.files()) == 3
    for name in (".env", ".notes.txt", ".git/x.txt", "~$a.docx", "keys", "a.pem", "a.py"):
        with pytest.raises(RefusedError):
            folders.find(name)


def test_only_real_files_are_opened(allowed):
    names = ["folder.txt"]
    (allowed / "folder.txt").mkdir()
    if hasattr(os, "mkfifo"):  # Windows has no such pipes
        os.mkfifo(allowed / "pipe.txt")
        names.append("pipe.txt")
    for name in names:
        with pytest.raises(RefusedError):
            Folders([allowed]).find(name)


def test_paths_outside_are_not_even_looked_at(allowed, monkeypatch):
    """On Windows a look at a network path sends the person's sign-in to it."""
    folders = Folders([allowed])

    def touched(*_args, **_kwargs):
        raise AssertionError("the file system was asked")

    monkeypatch.setattr(Path, "resolve", touched)
    monkeypatch.setattr(Path, "stat", touched)
    with pytest.raises(RefusedError):
        folders.find("/somewhere/else/x.txt")


def test_whole_disks_and_homes_are_refused(allowed, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: allowed)
    for folder in ("/", allowed, tmp_path, allowed / "none", allowed / "a.txt"):
        with pytest.raises(RefusedError):
            Folders([folder])
    with pytest.raises(RefusedError):
        Folders([])
    assert Folders([allowed / "sub"]).files()


def test_several_folders(allowed, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.txt").write_text("text")
    folders = Folders([allowed, other, allowed / "sub"])
    names = [folders.name(p) for p in folders.files()]
    assert len(names) == 4
    assert all(folders.name(folders.find(name)) == name for name in names)
    with pytest.raises(RefusedError, match="several files"):
        folders.find("a.txt")


def test_names_with_unseen_characters_are_shown_and_found(allowed):
    (allowed / "a\u202etxt.txt").write_text("one")
    folders = Folders([allowed])
    names = {folders.name(p) for p in folders.files()}
    assert "a\ufffdtxt.txt" in names
    assert folders.find("a\ufffdtxt.txt").read_text() == "one"
    with pytest.raises(RefusedError, match="no contract"):
        folders.find("../\ufffd.txt")


def test_a_file_name_is_shown_in_one_line():
    # Tried without a file, because Windows does not allow such a name.
    assert file_name("two\nlines\u00ad and\tmore.txt") == "two\ufffdlines\ufffd and\ufffdmore.txt"


def test_names_that_look_the_same_are_refused(allowed):
    (allowed / "a\u202e.txt").write_text("one")
    (allowed / "a\ufffd.txt").write_text("two")
    with pytest.raises(RefusedError, match="look the same"):
        Folders([allowed]).find("a\ufffd.txt")
