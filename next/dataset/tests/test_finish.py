# SPDX-License-Identifier: MIT
"""Round-trip reviews against a tiny, isolated set of contracts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from .. import __main__ as commands
from .. import export, quick, records, review, spans, store, texts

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


@pytest.mark.parametrize("value", ["1e999", "-1e999", "0.01E-999", "-82e-999"])
def test_an_unrepresentable_number_cannot_become_zero_or_infinity(contracts: dict[str, dict], value: str) -> None:
    path = store.DRAFTS / "first.b.json"
    path.write_text('{"amounts": [{"id": "a1", "value": ' + value + "}]}")
    with pytest.raises(ValueError, match=r"first\.b\.json.*outside the range"):
        store.read_json(path)


@pytest.mark.parametrize("bad", [r"\ud8ff", r"\udc01", r"\ud800a\udf00"])
def test_a_broken_escape_does_not_hide_the_next_draft(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture, bad: str
) -> None:
    path = store.DRAFTS / "first.a.json"
    path.write_text('{"norms": [{"id": "' + bad + '"}]}')
    assert commands.check_draft(argparse.Namespace(files=[path, store.DRAFTS / "second.final.json"])) == 1
    report = capsys.readouterr().out
    assert "first.a.json: $['norms'][0]['id']: unpaired Unicode surrogate" in report
    assert report.rstrip().endswith("No problems.")


def test_valid_escapes_and_numbers_still_round_trip(contracts: dict[str, dict]) -> None:
    path = store.DRAFTS / "first.b.json"
    path.write_text(r'{"note":"\ud83d\udcb3", "literal":"\\udfff", "values":[0e-999, -0.5, 1.25e1]}')
    assert store.read_json(path) == {"note": "\U0001f4b3", "literal": r"\udfff", "values": [0, -0.5, 12.5]}
    path.write_text(r'{"\udffa": true}')
    with pytest.raises(ValueError, match=r"key .*unpaired Unicode surrogate"):
        store.read_json(path)


@pytest.mark.parametrize(
    ("check", "message"),
    [
        ({"disputed": {"n1": {"why": "  "}}}, "explanation"),
        ({"disputed": {}, "not_shown": "n1"}, "list of record ids"),
        ({"disputed": {}, "guide": []}, "guide version"),
    ],
)
def test_a_damaged_check_stops_the_entire_rebuild(contracts: dict[str, dict], check: dict, message: str) -> None:
    (store.DRAFTS / "second.check.json").write_text(json.dumps(check))
    old = {p: p.read_bytes() for p in store.LABELS.iterdir()}
    with pytest.raises(SystemExit, match=r"second\.check\.json.*" + message):
        commands.finish(argparse.Namespace())
    assert {p: p.read_bytes() for p in store.LABELS.iterdir()} == old


def test_an_interrupted_third_check_cannot_silently_remove_existing_disputes(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    path = store.DRAFTS / "first.check.json"
    path.write_text(json.dumps({"guide": "1.4", "disputed": {"p1": {"why": "Is this the buyer?"}}}))
    assert commands.finish(argparse.Namespace()) == 0
    saved = store.labels("first")
    assert saved["guide"] == "1.4"
    path.unlink()
    with pytest.raises(SystemExit, match=r"missing first\.check\.json"):
        commands.finish(argparse.Namespace())
    assert store.labels("first") == saved
    path.write_text('{"disputed": {}}')
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    assert "first.json: removing disputes for p1" in capsys.readouterr().out
    assert store.labels("first") == saved


def test_preview_identifies_lost_review_downloads_and_checks(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    review_file = store.REVIEWS / "first.person.json"
    review_file.write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    review_file.unlink()
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    report = capsys.readouterr().out
    assert "no review downloads" in report
    assert "removing checks from 2 records: n1, p1" in report
    assert store.labels("first")["labelled_by"] == "ai+human"


def test_rebuilding_ai_drafts_does_not_replace_human_only_labels(contracts: dict[str, dict]) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    data = dict(store.labels("first"), labelled_by="human")
    store.save(data)
    with pytest.raises(SystemExit, match="cannot replace human labels"):
        commands.finish(argparse.Namespace())
    assert store.labels("first") == data


def test_impact_includes_changes_through_links_but_never_writes(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    capsys.readouterr()
    old = {p: p.read_bytes() for p in store.LABELS.iterdir()}
    candidate = store.LABELS.parent / "first.candidate.json"
    draft = store.draft("first", "final")
    assert draft
    draft["parties"][0]["kind"] = "person"
    candidate.write_text(json.dumps(draft))
    body = candidate.read_bytes()
    assert commands.check_draft(argparse.Namespace(files=[candidate], impact=True)) == 0
    report = capsys.readouterr().out
    assert "p1 would change: kind" in report
    assert "Changed through linked claims: n1" in report
    assert "Approvals that would no longer match: n1, p1" in report
    assert {p: p.read_bytes() for p in store.LABELS.iterdir()} == old
    assert candidate.read_bytes() == body


def test_json_check_reports_each_input_in_order_and_identifies_skipped_impact(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    capsys.readouterr()
    first = store.DRAFTS / "first.invalid.json"
    first.write_text('{"norms":[],"norms":[]}')
    unknown = store.DRAFTS / "no-source.json"
    unknown.write_text(json.dumps(DRAFT))
    bad = store.DRAFTS / "first.unresolved.json"
    bad.write_text(json.dumps({"parties": [dict(DRAFT["parties"][0], at="7|Buyer")]}))
    broken = store.DRAFTS / "second.final.json"
    (store.LABELS / "second.json").write_text("broken")
    valid = store.DRAFTS / "first.final.json"
    paths = [first, unknown, bad, broken, valid]
    previous = {p: p.read_bytes() for p in [*paths, *store.LABELS.iterdir()]}
    monkeypatch.setattr(sys, "argv", ["dataset", "check-draft", "--impact", "--json", *map(str, paths)])
    assert commands.main() == 1
    lines = capsys.readouterr().out.splitlines()
    rows = [json.loads(line) for line in lines]
    assert [row["file"] for row in rows] == [path.name for path in paths]
    assert {row["schema"] for row in rows} == {"draft-check/1"}
    assert [row["stage"] for row in rows] == ["input", "source", "records", "impact", "complete"]
    assert [row["impact_status"] for row in rows] == ["skipped", "skipped", "skipped", "error", "complete"]
    assert [row["ok"] for row in rows] == [False, False, False, False, True]
    assert all(row["problems"] and row["impact"] is None for row in rows[:-1])
    assert rows[0]["counts"] is None
    assert rows[1]["source_sha256"] is None
    assert rows[2]["quote_issues"] == [{"path": ["parties", 0, "at"], "problem": 0, "candidates": []}]
    assert rows[-1]["counts"]["norms"] == 1
    assert not any(rows[-1]["impact"].values())
    assert all(path.read_bytes() == body for path, body in previous.items())


def test_json_impact_names_only_affected_review_records(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    capsys.readouterr()
    path = store.DRAFTS / "first.change.json"
    path.write_text(json.dumps(dict(DRAFT, parties=[dict(DRAFT["parties"][0], kind="person")])))
    assert commands.check_draft(argparse.Namespace(files=[path], json=True, impact=True)) == 0
    output = capsys.readouterr().out
    row = json.loads(output)
    assert row["ok"] and row["source_sha256"] == records.digest(TEXT)
    assert row["contract"] == "first"
    assert row["impact"]["edits"] == {"p1": ["kind"]}
    assert row["impact"]["linked"] == ["n1"]
    assert row["impact"]["lost_checks"] == ["n1", "p1"]
    assert "A Person" not in output
    assert TEXT not in output


def test_json_quote_paths_follow_the_input_rows_and_offsets_are_unicode(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    text = "📄 Terms for “Côte”\r\n\r\nThe Buyer shall pay today. The Buyer shall pay tomorrow."
    (store.TEXTS / "first.txt").write_bytes(text.encode())
    repeated = dict(DRAFT["parties"][0], at="9|Buyer")
    candidate = {"parties": [None, repeated, repeated], "end": "9|tomorrow"}
    path = store.DRAFTS / "first.edit.json"
    path.write_text(json.dumps(candidate))
    assert commands.check_draft(argparse.Namespace(files=[path], json=True, suggest=True)) == 1
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 1
    assert output.isascii()
    row = json.loads(output)
    assert row["source_sha256"] == records.digest(text)
    assert row["impact_status"] == "not_requested"
    assert row["stage"] == "records"
    issues = row["quote_issues"]
    assert [issue["path"] for issue in issues] == [["parties", 1, "at"], ["parties", 2, "at"], ["end"]]
    assert len(issues[0]["candidates"]) == 2
    assert len(issues[-1]["candidates"]) == 1
    for issue in issues:
        message = row["problems"][issue["problem"]]
        assert "9|" in message and "Inspect" not in message
        for hint in issue["candidates"]:
            a, b = hint["start"], hint["end"]
            assert spans.Quotes(text).find(hint["reference"]) == (a, b)
            assert hint["reference"].partition("|")[2] == text[a:b]
            assert hint["before"] == text[max(a - 24, 0) : a]
            assert hint["after"] == text[b : b + 24]
    assert json.loads(path.read_text()) == candidate


def test_impact_uses_the_same_content_fingerprints_as_review_imports(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    current = store.labels("first")
    path = store.DRAFTS / "first.final.json"
    draft = store.read_json(path)
    assert commands.check_draft(argparse.Namespace(files=[path], impact=True)) == 0
    assert "No changes to current records" in capsys.readouterr().out
    draft["parties"][0]["note"] = "Keep the printed name."
    proposed, errors = records.build(draft, TEXT)
    assert not errors
    report = review.impact(current, proposed)
    assert report["edits"] == {"p1": ["note"]}
    assert not report["linked"]
    assert not report["lost_checks"]


def test_removed_disputes_are_visible_without_transferring_an_earlier_judgement(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    check = store.DRAFTS / "second.check.json"
    check.write_text(json.dumps({"disputed": {"n1": {"why": "Which buyer?"}}}))
    history = check.read_bytes()
    assert commands.finish(argparse.Namespace()) == 0
    path = store.DRAFTS / "second.final.json"
    draft = store.read_json(path)
    draft["norms"][0]["id"] = "new"
    path.write_text(json.dumps(draft))
    assert commands.check_draft(argparse.Namespace(files=[path], impact=True)) == 0
    report = capsys.readouterr().out
    assert "New records: new" in report
    assert "Removed records: n1" in report
    assert "Disputes that would lose their record: n1" in report
    for preview in (True, False, False):
        assert commands.finish(argparse.Namespace(dry_run=preview)) == 0
        assert "second.check.json: disputes without a current record: n1" in capsys.readouterr().out
    assert check.read_bytes() == history
    assert "disputed" not in store.labels("second")["norms"][0]


def test_impact_needs_a_valid_baseline_and_continues_the_batch(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    store.save(dict(store.labels("first"), sha256="out of date"))
    files = [store.DRAFTS / f"{name}.final.json" for name in ("first", "second")]
    assert commands.check_draft(argparse.Namespace(files=files, impact=True)) == 1
    report = capsys.readouterr().out
    assert "first.final.json: cannot compare against invalid current labels" in report
    assert "sha256 does not match" in report
    assert report.rstrip().endswith("No changes to current records.")


def test_impact_names_every_skipped_input_and_still_checks_valid_drafts(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    bad_json = store.DRAFTS / "second.bad.json"
    bad_json.write_bytes(b"{")
    no_text = store.DRAFTS / "absent.candidate.json"
    no_text.write_text(json.dumps(DRAFT), encoding="utf-8")
    bad_quote = store.DRAFTS / "first.candidate.json"
    bad_quote.write_text(json.dumps({"norms": [dict(DRAFT["norms"][0], action="1|refund")]}), encoding="utf-8")
    valid = store.DRAFTS / "second.final.json"
    inputs = [bad_json, no_text, bad_quote, valid]
    previous = {p: p.read_bytes() for p in [*inputs, *store.LABELS.iterdir()]}
    assert commands.check_draft(argparse.Namespace(files=inputs, impact=True, suggest=True)) == 1
    report = capsys.readouterr().out
    skipped = [row.split(":")[0] for row in report.splitlines() if "Impact comparison skipped" in row]
    assert skipped == [bad_json.name, no_text.name, bad_quote.name]
    assert report.rstrip().endswith("No changes to current records.")
    assert all(p.read_bytes() == data for p, data in previous.items())


@pytest.mark.parametrize("preview", [True, False])
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("text", r"second\.json.*text has changed"),
        ("contract", r"second\.json.*contract id"),
        ("empty", r"second\.final\.json.*no records"),
    ],
)
def test_rebuild_cannot_silently_replace_an_edition_or_clear_the_set(
    contracts: dict[str, dict], preview: bool, problem: str, message: str
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    if problem == "text":
        # Every named span still resolves, but this is now a prohibition.
        (store.TEXTS / "second.txt").write_text(TEXT.replace("shall", "shall not"))
    elif problem == "contract":
        (store.LABELS / "second.json").write_bytes((store.LABELS / "first.json").read_bytes())
    else:
        (store.DRAFTS / "second.final.json").write_text('{"norms": []}')
    before = {p: p.read_bytes() for p in store.LABELS.iterdir()}
    with pytest.raises(SystemExit, match=message):
        commands.finish(argparse.Namespace(dry_run=preview))
    assert {p: p.read_bytes() for p in store.LABELS.iterdir()} == before


def test_preview_lists_removals_even_if_the_records_have_no_approvals_or_disputes(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    (store.DRAFTS / "second.final.json").write_text(json.dumps({"parties": DRAFT["parties"]}))
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    assert "second.json: records to remove (1): n1" in capsys.readouterr().out
    assert len(store.labels("second")["norms"]) == 1


@pytest.mark.parametrize("command", ["review", "quick", "impact"])
def test_invalid_labels_never_crash_a_review_or_impact_check(
    contracts: dict[str, dict], command: str, capsys: pytest.CaptureFixture
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    old = store.labels("first")
    old["norms"][0]["bearers"] = None
    store.save(old)
    if command == "impact":
        args = argparse.Namespace(files=[store.DRAFTS / "first.final.json"], impact=True)
        assert commands.check_draft(args) == 1
        assert "bearers" in capsys.readouterr().out
        return
    out = store.LABELS.parent / "review.html"
    out.write_text("previous page")
    args = argparse.Namespace(
        id="first", ids=["first"], split="dev", out=out, first=None, disputed=False, random=1, doubtful=1, context=False
    )
    with pytest.raises(SystemExit, match="bearers"):
        (commands.review_page if command == "review" else commands.quick_page)(args)
    assert out.read_text() == "previous page"


def test_review_pages_keep_utf8_questions_and_names_across_machines(contracts: dict[str, dict]) -> None:
    title = "Prêt № 7 · 東京"
    texts.sources()["first"]["title"] = title
    assert commands.finish(argparse.Namespace()) == 0
    out = store.LABELS.parent / "check.html"
    assert commands.review_page(argparse.Namespace(id="first", out=out)) == 0
    assert title in out.read_text(encoding="utf-8")
    questions = out.with_suffix(".txt")
    questions.write_text("first n1 £450 or €500?", encoding="utf-8-sig")
    args = argparse.Namespace(
        ids=["first"], split="dev", out=out, first=questions, disputed=False, random=0, doubtful=1, context=False
    )
    assert commands.quick_page(args) == 0
    page = out.read_text(encoding="utf-8")
    assert title in page and "£450 or €500?" in page
    assert "/*DATA*/null" not in page and "/*RESUME*/" not in page


def test_a_failed_export_keeps_the_original_review_page(
    contracts: dict[str, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    out = store.LABELS.parent / "check.html"
    out.write_text("original page")
    before = set(out.parent.iterdir())

    def interrupted(_path: Path, _target: Path) -> None:
        raise OSError("offline")

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="offline"):
        commands.review_page(argparse.Namespace(id="first", out=out))
    assert out.read_text() == "original page"
    assert set(out.parent.iterdir()) == before


def test_a_review_page_cannot_overwrite_its_own_inputs(
    contracts: dict[str, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert commands.finish(argparse.Namespace()) == 0
    template = store.LABELS.parent / "review.html"
    template.write_bytes(review.TEMPLATE.read_bytes())
    monkeypatch.setattr(review, "TEMPLATE", template)
    answers = store.REVIEWS / "first.person.json"
    answers.write_text(json.dumps(contracts["first"]))
    inputs = [template, answers, store.LABELS / "first.json", store.TEXTS / "first.txt", store.DRAFTS / "first.a.json"]
    for out in inputs:
        before = out.read_bytes()
        with pytest.raises(ValueError, match="different output"):
            commands.review_page(argparse.Namespace(id="first", out=out))
        assert out.read_bytes() == before
    questions = template.with_suffix(".txt")
    questions.write_text("first n1 What does the buyer owe?")
    with pytest.raises(ValueError, match="different output"):
        store.write_page(questions, "new page", questions=questions)
    assert questions.read_text() == "first n1 What does the buyer owe?"


@pytest.fixture
def prepared_export(contracts: dict[str, dict]) -> Path:
    for source in texts.sources().values():
        source.update(group="demo", jurisdiction="uk", type="licence", page="source", licence="Prêt № 7")
    texts.sources()["second"]["split"] = "test"
    assert commands.finish(argparse.Namespace()) == 0
    return store.LABELS.parent / "set.jsonl"


@pytest.mark.parametrize("flaw", ["stale text", "exponent", "missing licence", "missing mentions", "wrong split"])
def test_a_failed_flat_export_keeps_the_previous_file(
    prepared_export: Path, flaw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = prepared_export
    monkeypatch.setattr(sys, "argv", ["dataset", "scoreboard", str(out)])
    assert commands.main() == 0
    previous = out.read_bytes()
    assert len(previous.splitlines()) == 2 and "Prêt № 7" in previous.decode("utf-8")
    last = store.labels("second")
    if flaw == "stale text":
        last["sha256"] = "another edition"
    elif flaw == "exponent":
        last["amounts"].append(
            dict(id="a1", kind="fixed", at=last["norms"][0]["action"], currency="GBP", value="1e20000")
        )
    elif flaw == "missing licence":
        del last["licence"]
    elif flaw == "missing mentions":
        del last["parties"][0]["mentions"]
    else:
        last["split"] = "dev"
    store.save(last)
    before = set(out.parent.iterdir())
    with pytest.raises(SystemExit, match="second"):
        commands.main()
    assert out.read_bytes() == previous
    assert set(out.parent.iterdir()) == before


def test_a_flat_export_checks_only_its_split_and_preserves_the_inputs(
    prepared_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (store.LABELS / "second.json").write_bytes(b"{")
    out = prepared_export
    monkeypatch.setattr(sys, "argv", ["dataset", "scoreboard", str(out), "--split", "dev"])
    assert commands.main() == 0
    assert json.loads(out.read_bytes()) == export.flat(store.labels("first"), TEXT)
    source = store.TEXTS / "first.txt"
    with pytest.raises(ValueError, match="different output"):
        commands.scoreboard(argparse.Namespace(out=source, split="dev"))
    assert source.read_text() == TEXT
    del texts.sources()["first"]
    with pytest.raises(SystemExit, match="No contracts"):
        commands.main()
    assert json.loads(out.read_bytes())["id"] == "first"


@pytest.mark.parametrize("quick", [False, True])
def test_skipped_answers_are_reported_by_file_without_overruling_current_reviews(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture, quick: bool
) -> None:
    current = contracts["first"]
    (store.REVIEWS / "first.person.json").write_text(json.dumps(current))
    old = dict(
        current,
        by="Older Reader",
        answers=[
            {"record": "p1", "print": "old version", "right": False},
            {"record": "gone", "print": "deleted", "right": True},
        ],
    )
    name = "quick.old.json" if quick else "first.old.json"
    (store.REVIEWS / name).write_text(json.dumps(_quick_for(old) if quick else old))
    for preview in (True, False):
        assert commands.finish(argparse.Namespace(dry_run=preview)) == 0
        report = capsys.readouterr().out
        assert f"{name}: skipped outdated answers for p1, gone" in report
        assert (f"{name}: skipped the read-through confirmation" in report) is not quick
    assert store.labels("first")["labelled_by"] == "ai+human"
    assert store.labels("first")["review"]["by"] == ["A Person"]


def test_a_matching_edition_can_still_have_a_bad_missed_quote(contracts: dict[str, dict]) -> None:
    submission = dict(contracts["second"], read_through=False, missed=[{"start": 4, "end": 9, "quote": "Wrong"}])
    path = store.REVIEWS / "second.person.json"
    path.write_text(json.dumps(submission))
    with pytest.raises(SystemExit, match=r"second\.person\.json.*missed.*quote"):
        commands.finish(argparse.Namespace())
    assert (store.LABELS / "first.json").read_text() == "previous file for first"
    submission["missed"][0]["quote"] = "Buyer"
    path.write_text(json.dumps(submission))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["labelled_by"] == "ai"


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("damage", ["empty", "mixed"])
def test_finish_refuses_empty_or_mixed_downloads(
    contracts: dict[str, dict], quick: bool, damage: str
) -> None:
    full = contracts["second"]
    if damage == "mixed":
        given = {**full, **_quick_for(full)}
    elif quick:
        given = dict(_quick_for(full), quick=[])
    else:
        given = dict(full, answers=[], read_through=False)
    name = "quick.person.json" if quick else "second.person.json"
    (store.REVIEWS / name).write_text(json.dumps(given))
    with pytest.raises(SystemExit, match=name):
        commands.finish(argparse.Namespace())
    assert (store.LABELS / "first.json").read_text() == "previous file for first"


def test_reviews_are_not_silently_lost_to_extension_case_or_unreadable_directories(
    contracts: dict[str, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    (store.REVIEWS / "first.person.JSON").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("first")["labelled_by"] == "ai+human"
    assert store.reviews("first") == [contracts["first"]]
    before = {p: p.read_bytes() for p in store.LABELS.iterdir()}
    monkeypatch.setattr(store, "REVIEWS", store.REVIEWS / "first.person.JSON")
    with pytest.raises(SystemExit, match="cannot list review downloads"):
        commands.finish(argparse.Namespace())
    assert {p: p.read_bytes() for p in store.LABELS.iterdir()} == before


def test_a_missing_reviews_folder_only_blocks_rebuilds_that_would_lose_history(contracts: dict[str, dict]) -> None:
    store.REVIEWS.rmdir()
    assert commands.finish(argparse.Namespace()) == 0
    store.REVIEWS.mkdir()
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace()) == 0
    store.REVIEWS.rename(store.REVIEWS.with_name("archived"))
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    for allowed in ([], ["first"]):
        with pytest.raises(SystemExit, match="missing review directory"):
            commands.finish(argparse.Namespace(allow_missing_reviews=allowed))
    assert store.labels("first")["labelled_by"] == "ai+human"


def _challenge(contracts: dict[str, dict], *, other_batch: bool = False) -> Path:
    """One reader approves everything and another objects to the duty."""
    full = contracts["second"]
    (store.REVIEWS / "second.person.json").write_text(json.dumps(full))
    extra = dict(full, by="Other reader", read_through=False)
    if other_batch:
        partial = dict(extra, answers=full["answers"][:1])
        (store.REVIEWS / "quick.party.json").write_text(json.dumps(_quick_for(partial)))
    objection = dict(extra, answers=[dict(full["answers"][1], right=False)])
    path = store.REVIEWS / "quick.duty.json"
    path.write_text(json.dumps(_quick_for(objection)))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["labelled_by"] == "ai"
    return path


@pytest.mark.parametrize("other_batch", [True, False])
def test_removing_one_file_cannot_silently_turn_an_objection_into_full_approval(
    contracts: dict[str, dict], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, other_batch: bool
) -> None:
    lost = _challenge(contracts, other_batch=other_batch)
    old = store.labels("second")
    assert old["review"]["checked"] == 1
    assert old["review"]["contested"]["n1"]["reviewers"] == 2
    assert commands.check(argparse.Namespace()) == 0
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    assert "Files to update: 0" in capsys.readouterr().out
    before = {p: p.read_bytes() for p in store.LABELS.iterdir()}
    lost.unlink()
    (store.REVIEWS / "first.person.json").write_text(json.dumps(contracts["first"]))
    assert commands.finish(argparse.Namespace(dry_run=True)) == 0
    report = capsys.readouterr().out
    if not other_batch:
        assert "Other reader" in report
    assert "n1" in report and "ai to ai+human" in report
    assert "--allow-missing-reviews second" in report
    assert "Would write second.json" in report
    for allowed in ([], ["first"]):
        with pytest.raises(SystemExit, match="--allow-missing-reviews second"):
            commands.finish(argparse.Namespace(allow_missing_reviews=allowed))
        assert {p: p.read_bytes() for p in store.LABELS.iterdir()} == before
    monkeypatch.setattr(sys, "argv", ["dataset", "finish", "--allow-missing-reviews", "second"])
    assert commands.main() == 0
    updated = store.labels("second")
    assert updated["labelled_by"] == "ai+human"
    assert updated["review"]["checked"] == 2
    assert "contested" not in updated["review"]


def test_replacing_an_objection_or_correcting_the_claim_needs_no_override(contracts: dict[str, dict]) -> None:
    path = _challenge(contracts, other_batch=True)
    old = path.read_bytes()
    new = json.loads(old)
    new["quick"][0]["right"] = True
    path.write_text(json.dumps(new))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["labelled_by"] == "ai+human"
    path.write_bytes(old)
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["review"]["checked"] == 1
    # A changed party changes the linked duty too. Both old submissions
    # are still present but none of their answers is current.
    candidate = store.DRAFTS / "second.final.json"
    draft = store.read_json(candidate)
    draft["parties"][0]["kind"] = "person"
    candidate.write_text(json.dumps(draft))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["review"] is None


def test_a_legacy_summary_can_still_identify_a_missing_reviewer(contracts: dict[str, dict]) -> None:
    path = _challenge(contracts)
    data = store.labels("second")
    data["review"].pop("contested", None)
    store.save(data)
    assert commands.check(argparse.Namespace()) == 0
    path.unlink()
    with pytest.raises(SystemExit, match="Other reader"):
        commands.finish(argparse.Namespace())
    assert store.labels("second") == data


def test_acknowledgements_are_limited_to_the_selected_contracts(contracts: dict[str, dict]) -> None:
    texts.sources()["second"]["split"] = "test"
    for name in ("second", "unknown"):
        with pytest.raises(SystemExit, match="outside the selected"):
            commands.finish(argparse.Namespace(split="dev", allow_missing_reviews=[name]))
    assert (store.LABELS / "first.json").read_text() == "previous file for first"


def test_readers_can_explicitly_resolve_a_missing_label_but_a_lost_report_cannot(
    contracts: dict[str, dict],
) -> None:
    full = contracts["second"]
    (store.REVIEWS / "second.person.json").write_text(json.dumps(full))
    reader = dict(full, by="Another person")
    (store.REVIEWS / "quick.part.json").write_text(json.dumps(_quick_for(reader)))
    report = store.REVIEWS / "second.missed.json"
    report.write_text(json.dumps(dict(reader, answers=[], read_through=False, missed=[{"quote": "today"}])))
    assert commands.finish(argparse.Namespace()) == 0
    old = store.labels("second")
    assert old["review"]["incomplete"]["reviewers"] == 2
    assert old["labelled_by"] == "ai"
    report.unlink()
    with pytest.raises(SystemExit, match="missing labels"):
        commands.finish(argparse.Namespace())
    assert store.labels("second") == old
    report.write_text(json.dumps(reader))
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second")["labelled_by"] == "ai+human"
    assert "incomplete" not in store.labels("second")["review"]


def test_overlapping_downloads_are_counted_once_and_do_not_change_the_claims(contracts: dict[str, dict]) -> None:
    path = _challenge(contracts)
    copy = path.with_name("quick.new-name.json")
    copy.write_bytes(path.read_bytes())
    before = store.labels("second")
    assert commands.finish(argparse.Namespace()) == 0
    path.unlink()
    assert commands.finish(argparse.Namespace()) == 0
    assert store.labels("second") == before
    assert store.labels("first")["review"] is None
    full = review.page(before, TEXT)
    payload, _ = json.JSONDecoder().raw_decode(full.split("const data = ", 1)[1])
    assert payload["labels"]["review"] == before["review"]
    assert payload["prints"] == {a["record"]: a["print"] for a in contracts["second"]["answers"]}
    page = quick.page({"second": (before, TEXT)})
    cards, _ = json.JSONDecoder().raw_decode(page.split("const cards = ", 1)[1])
    assert [card["record"] for card in cards] == ["n1"]
    data = dict(before, group="demo", jurisdiction="uk", type="licence", page="source", licence="demo")
    assert export.flat(data, TEXT) == export.flat(dict(data, review=None), TEXT)


@pytest.mark.parametrize("bad", [True, None, {"print": 1}, {"print": "x", "reviewers": -1}])
def test_malformed_review_counts_cannot_be_approved_by_an_override(contracts: dict[str, dict], bad: object) -> None:
    _challenge(contracts)
    old = store.labels("second")
    old["review"]["contested"]["n1"] = bad
    store.save(old)
    assert commands.check(argparse.Namespace()) == 1
    with pytest.raises(SystemExit, match="reader count or fingerprint"):
        commands.finish(argparse.Namespace(allow_missing_reviews=["second"]))
    assert store.labels("second") == old
