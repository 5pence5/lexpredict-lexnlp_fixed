"""Runs every example in the documentation, and compares what it shows.

A ``text`` block under ``<!-- output -->`` is what the example above it prints. A
``console`` block is a command and what it writes. After a change that is meant to
change them, ``uv run python -m tests.test_docs`` writes them again. Read the differences.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path

import pytest

from lexnext import supported
from lexnext.cli import main

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(
    r"(?:<!-- (?P<note>[^\n]*?) -->\n)?```(?P<language>python|text|console)\n(?P<code>.*?)```",
    re.DOTALL,
)
TEXT = "The Supplier shall deliver the goods to the Buyer within 30 days of the order."
WIDTH = "100"


def _run_command(command: str) -> str:
    shown = io.StringIO()
    name, *arguments = shlex.split(command)
    assert name == "lexnext"
    with contextlib.redirect_stdout(shown):
        assert main(arguments) == 0, command
    return shown.getvalue()


def run(source: str, page: str, folder: Path) -> str:
    """Run a page in the current folder, and return it with the outputs as they are now."""
    # The examples are in English, and some kinds have readers for other languages only.
    kinds = {item.kind for item in supported() if {"en", "und"} & set(item.locales)}
    names = {"__name__": "docs", "text": TEXT, "SAMPLES": ["See REF-0001 and REF-0002."]}
    for example in (ROOT / "examples").glob("*.txt"):
        shutil.copy(example, folder)
    pieces: list[str] = []
    position = 0
    printed: str | None = None
    for match in BLOCK.finditer(source):
        note, code = match["note"] or "", match["code"]
        if match["language"] == "text":
            if note == "output":
                assert printed is not None, "an output needs an example that ran above it"
                pieces += [source[position : match.start("code")], printed]
                position = match.end("code")
            continue
        if match["language"] == "console":
            command, _, _ = code.partition("\n")
            output = _run_command(command.removeprefix("$ "))
            pieces += [source[position : match.start("code")], f"{command}\n{output}"]
            position = match.end("code")
            continue
        printed = None
        if note.startswith("no-run"):
            compile(code, page, "exec")
            continue
        if note.startswith("needs: ") and not set(note[7:].split(", ")) <= kinds:
            continue
        if note.startswith("file: ") and not (folder / note[6:]).exists():
            (folder / note[6:]).write_text(TEXT, encoding="utf-8")
        shown = io.StringIO()
        line = source[: match.start("code")].count("\n")
        with contextlib.redirect_stdout(shown):
            exec(compile("\n" * line + code, page, "exec"), names)
        printed = shown.getvalue()
    return "".join([*pieces, source[position:]])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_examples_run_and_show_what_they_say(page, tmp_path, monkeypatch):
    source = page.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", WIDTH)
    assert run(source, page.name, tmp_path).splitlines() == source.splitlines()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_point_to_places(page):
    for target, place in re.findall(r"\]\(([^)#]*)#?([^)]*)\)", page.read_text(encoding="utf-8")):
        if "://" in target:
            continue
        file = page.parent / target if target else page
        assert file.exists(), target
        if place and file.suffix == ".md":
            titles = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.MULTILINE)
            anchors = {re.sub(r"[^\w -]", "", t).strip().lower().replace(" ", "-") for t in titles}
            assert place in anchors, f"{target}#{place}"


def write() -> None:
    """Put the outputs as they are now into every page."""
    os.environ["COLUMNS"] = WIDTH
    for page in PAGES:
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            source = page.read_text(encoding="utf-8")
            page.write_text(run(source, page.name, Path(folder)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write()
