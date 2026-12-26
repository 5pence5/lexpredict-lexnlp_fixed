# SPDX-License-Identifier: MIT
"""Round-trip reviews against a tiny, isolated set of contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from .. import __main__ as commands
from .. import records, review, store, texts

TEXT = "The Buyer shall pay today."
DRAFT = {
    "parties": [{"id": "p1", "name": "Buyer", "at": "1|Buyer", "kind": "company", "standing": "contracting"}],
    "norms": [{"id": "n1", "trigger": "1|shall", "action": "1|pay", "bearers": ["p1"], "type": "obligation"}],
}


@pytest.fixture
def contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict]:
    sources = {name: {"title": name, "split": "dev"} for name in ("first", "second")}
    monkeypatch.setattr(texts, "sources", lambda: sources)
    for folder in ("TEXTS", "LABELS", "DRAFTS", "REVIEWS"):
        path = tmp_path / folder
        path.mkdir()
        monkeypatch.setattr(store, folder, path)
    answers = {}
    for name in sources:
        (store.TEXTS / f"{name}.txt").write_text(TEXT)
        (store.LABELS / f"{name}.json").write_text("previous file for " + name)
        for side in ("a", "b", "final"):
            (store.DRAFTS / f"{name}.{side}.json").write_text(json.dumps(DRAFT))
        layers, errors = records.build(DRAFT, TEXT)
        assert not errors
        answers[name] = {
            "id": name,
            "sha256": records.digest(TEXT),
            "by": "A Person",
            "on": "2026-12-23",
            "read_through": True,
            "answers": [
                {"record": key, "print": stamp, "right": True} for key, stamp in review.fingerprints(layers).items()
            ],
        }
    return answers


def _quick_for(full: dict) -> dict:
    return {
        "by": full["by"],
        "on": full["on"],
        "quick": [dict(answer, file=full["id"], sha256=full["sha256"], picked="random") for answer in full["answers"]],
    }


def test_finish_imports_full_and_partial_answers_once(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    quick = _quick_for(contracts["second"])
    quick["quick"][0]["print"] = "stale"
    for download in ("partial", "copy"):
        (store.REVIEWS / f"quick.{download}.json").write_text(json.dumps(quick))
    assert commands.finish(argparse.Namespace()) == 0
    assert "Picked at random: 1 right, 0 wrong, 0 not sure" in capsys.readouterr().out
    first, second = store.labels("first"), store.labels("second")
    assert first["labelled_by"] == "ai+human"
    assert first["review"]["checked"] == 2
    assert second["labelled_by"] == "ai"
    assert second["review"]["checked"] == 1
    assert len(store.reviews("second")) == 2
    old = {path: path.read_bytes() for path in store.LABELS.iterdir()}
    assert commands.finish(argparse.Namespace()) == 0
    assert {path: path.read_bytes() for path in store.LABELS.iterdir()} == old


@pytest.mark.parametrize(
    ("flaw", "message"),
    [
        ("wrong text", "current text of second"),
        ("malformed", "second.person.json"),
        ("wrong file", "contract id does not match"),
        ("unknown contract", "unknown contracts"),
        ("missing draft", "no draft second.final.json"),
    ],
)
def test_finish_preflights_the_entire_batch_before_replacing_any_file(
    contracts: dict[str, dict], flaw: str, message: str
) -> None:
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    last = store.REVIEWS / "second.person.json"
    if flaw == "wrong text":
        last.write_text(json.dumps(dict(contracts["second"], sha256="another version")))
    elif flaw == "malformed":
        last.write_text("{")
    elif flaw == "wrong file":
        last.write_text(json.dumps(contracts["first"]))
    elif flaw == "unknown contract":
        page = _quick_for(dict(contracts["second"], id="missing"))
        (store.REVIEWS / "quick.person.json").write_text(json.dumps(page))
    else:
        (store.DRAFTS / "second.final.json").unlink()
    old = {path: path.read_bytes() for path in store.LABELS.iterdir()}
    with pytest.raises(SystemExit, match=message):
        commands.finish(argparse.Namespace())
    assert {path: path.read_bytes() for path in store.LABELS.iterdir()} == old


def test_an_interrupted_save_leaves_the_original_file(
    contracts: dict[str, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(_path: Path, _target: Path) -> None:
        raise OSError("interrupted")

    old = {path: path.read_bytes() for path in store.LABELS.iterdir()}
    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        store.save(contracts["first"])
    assert {path: path.read_bytes() for path in store.LABELS.iterdir()} == old
