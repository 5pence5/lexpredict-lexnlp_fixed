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
    with pytest.raises(SystemExit, match="missing review directory"):
        commands.finish(argparse.Namespace())
    assert store.labels("first")["labelled_by"] == "ai+human"
