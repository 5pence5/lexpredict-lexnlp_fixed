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


def test_preview_checks_all_inputs_and_only_lists_files_with_different_bytes(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    before = {file: file.read_bytes() for file in store.LABELS.iterdir()}
    preview = argparse.Namespace(dry_run=True)
    assert commands.finish(preview) == 0
    report = capsys.readouterr().out
    assert "Would write first.json" in report and "Would write second.json" in report
    assert "Files to update: 2" in report
    assert {file: file.read_bytes() for file in store.LABELS.iterdir()} == before
    assert commands.finish(argparse.Namespace()) == 0
    capsys.readouterr()
    assert commands.finish(preview) == 0
    assert "Files to update: 0" in capsys.readouterr().out
    written = {file: file.read_bytes() for file in store.LABELS.iterdir()}
    (store.REVIEWS / "second.person.json").write_text(json.dumps(contracts["second"]))
    assert commands.finish(preview) == 0
    report = capsys.readouterr().out
    assert "Would write second.json" in report
    assert "Would write first.json" not in report
    assert {file: file.read_bytes() for file in store.LABELS.iterdir()} == written


def test_preview_does_not_create_the_labels_directory(contracts: dict[str, dict]) -> None:
    for path in store.LABELS.iterdir():
        path.unlink()
    store.LABELS.rmdir()
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    assert not store.LABELS.exists()


def test_finish_and_check_can_stay_in_one_split(contracts: dict[str, dict], capsys: pytest.CaptureFixture) -> None:
    texts.sources()["second"]["split"] = "test"
    (store.DRAFTS / "second.a.json").unlink()
    (store.TEXTS / "second.txt").unlink()
    held = (store.LABELS / "second.json").read_bytes()
    quick = _quick_for(contracts["first"])
    quick["quick"] += _quick_for(contracts["second"])["quick"]
    (store.REVIEWS / "quick.all.json").write_text(json.dumps(quick))
    assert commands.finish(argparse.Namespace(split="dev", dry_run=False)) == 0
    report = capsys.readouterr().out
    assert "Picked at random: 2 right" in report
    assert "Every label file is sound" in report
    assert (store.LABELS / "second.json").read_bytes() == held
    assert store.labels("first")["review"]["checked"] == 2
    assert commands.check(argparse.Namespace(split="test")) == 1


@pytest.mark.parametrize("preview", [False, True])
def test_find_multiple_broken_drafts_in_one_pass_before_saving_any_label(
    contracts: dict[str, dict], preview: bool
) -> None:
    before = {path: path.read_bytes() for path in store.LABELS.iterdir()}
    (store.DRAFTS / "first.a.json").write_text('{"parties": {}, "parties": []}')
    (store.DRAFTS / "first.b.json").write_text("[]")
    (store.DRAFTS / "second.final.json").write_text('{"norms": [')
    with pytest.raises(SystemExit) as caught:
        commands.finish(argparse.Namespace(dry_run=preview))
    message = str(caught.value)
    assert "first.a.json" in message and "duplicate JSON key 'parties'" in message
    assert "first.b.json" in message and "expected a JSON object" in message
    assert "second.final.json" in message and "not valid JSON" in message
    assert "No label files were written" in message
    assert {path: path.read_bytes() for path in store.LABELS.iterdir()} == before


@pytest.mark.parametrize("given", [{"disputed": []}, {"disputed": {"p1": True}}, {"disputed": {"n1": {"why": 0}}}])
def test_a_malformed_third_check_does_not_hide_a_dispute(contracts: dict[str, dict], given: dict) -> None:
    (store.DRAFTS / "second.check.json").write_text(json.dumps(given))
    with pytest.raises(SystemExit, match=r"second\.check\.json"):
        commands.finish(argparse.Namespace())
    assert (store.LABELS / "first.json").read_text() == "previous file for first"


def test_missing_or_corrupt_labels_are_reported_in_one_run(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    (store.LABELS / "first.json").unlink()
    assert commands.check(argparse.Namespace()) == 1
    report = capsys.readouterr().out
    assert "first.json" in report and "second.json" in report
    assert "Every label file is sound" not in report


def test_misfiled_labels_are_reported_even_if_the_text_is_the_same(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    (store.LABELS / "first.json").write_bytes((store.LABELS / "second.json").read_bytes())
    assert commands.check(argparse.Namespace()) == 1
    assert "id does not match" in capsys.readouterr().out


def test_draft_batch_reaches_the_good_file_after_bad_json_unknown_text_and_missing_paths(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    wrong = store.DRAFTS / "second.b.json"
    wrong.write_text('{"conditions": [{"id": "p1", "id":"p2"}]}')
    bad = store.DRAFTS / "second.a.json"
    bad.write_bytes(b"\xffBAD")
    absent = store.DRAFTS / "second.lost.json"
    unknown = store.DRAFTS / "elsewhere.a.json"
    unknown.write_text(json.dumps(DRAFT))
    good = store.DRAFTS / "first.final.json"
    good.write_text(json.dumps(DRAFT), encoding="utf-8-sig")
    assert commands.check_draft(argparse.Namespace(files=[wrong, bad, absent, unknown, good])) == 1
    report = capsys.readouterr().out
    for path in [wrong, bad, absent, unknown, good]:
        assert path.name in report
    assert "duplicate JSON key 'id'" in report
    assert report.rstrip().endswith("No problems.")


@pytest.mark.parametrize("value", ["Infinity", "-Infinity", "NaN"])
def test_non_json_numbers_cannot_enter_a_batch(contracts: dict[str, dict], value: str) -> None:
    raw = store.DRAFTS / "first.b.json"
    raw.write_text('{"notes": ' + value + ', "norms": []}')
    with pytest.raises(ValueError, match="not a JSON number"):
        store.read_json(raw)
