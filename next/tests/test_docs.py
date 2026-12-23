"""Runs every Python example in the documentation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lexnext import supported

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"(?:<!-- (?P<note>.*?) -->\n)?```python\n(?P<code>.*?)```", re.DOTALL)
TEXT = "The Supplier shall deliver the goods to the Buyer within 30 days of the order."


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_examples_run(page, tmp_path, monkeypatch, capsys):
    source = page.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # The examples are in English, and some kinds have readers for other languages only.
    kinds = {item.kind for item in supported() if {"en", "und"} & set(item.locales)}
    names = {"__name__": "docs", "text": TEXT, "SAMPLES": ["See REF-0001 and REF-0002."]}
    for match in BLOCK.finditer(source):
        note = match["note"] or ""
        if note.startswith("no-run"):
            compile(match["code"], page.name, "exec")
            continue
        if note.startswith("needs: ") and not set(note[7:].split(", ")) <= kinds:
            continue
        if note.startswith("file: "):
            (tmp_path / note[6:]).write_text(TEXT, encoding="utf-8")
        line = source[: match.start("code")].count("\n")
        exec(compile("\n" * line + match["code"], str(page), "exec"), names)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_point_to_files(page):
    for target in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text(encoding="utf-8")):
        if "://" not in target:
            assert (page.parent / target).exists(), target
