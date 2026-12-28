"""Flags any change in what the extractors find when they all run together."""

from __future__ import annotations

import difflib
import json
import warnings

import pytest

from lexnext import default_engine
from tests.clock import without_collection
from tests.together.snapshot import (
    CONTRACTS,
    DATASET,
    EXPECTED,
    dataset_summary,
    has_new_version,
    kept_its_version,
    read,
    snapshots,
)

ACCEPT = "If the change is right, run `uv run python -m tests.together` and commit the files."


@pytest.fixture(scope="module")
def current():
    return snapshots(default_engine())


def _with_new_version(current: dict[str, str]) -> set[str]:
    """Return the extractors that the expected results are too old for.

    Their results may differ. This is not a failure, so that pull requests for
    several extractors can be open at once without changing the same files.
    """
    return {
        path.stem
        for path in EXPECTED.glob("*.txt")
        if has_new_version(path.read_text(encoding="utf-8"), current.get(path.stem, ""))
    }


def test_results_have_not_changed(current):
    renewed = _with_new_version(current)
    changes = []
    for path in sorted(EXPECTED.glob("*.txt")):
        before = path.read_text(encoding="utf-8")
        after = current.get(path.stem, "")
        if before != after and path.stem not in renewed:
            diff = [*difflib.unified_diff(before.split("\n"), after.split("\n"), lineterm="", n=0)]
            changes.append(f"{path.stem}: {len(diff)} lines differ\n" + "\n".join(diff[2:42]))
    assert not changes, "\n\n".join([*changes, ACCEPT])


@pytest.mark.parametrize("path", sorted(CONTRACTS.glob("*.txt")), ids=lambda path: path.stem)
def test_a_kind_asked_for_alone_gives_the_same_results(path):
    """Extractors leave out work for kinds nobody wants. That must not change the others."""
    engine, text = default_engine(), read(path)
    everything = engine.extract(text, locale="en").to_dict()["extractions"]
    kinds = sorted({x["kind"] for x in everything})
    assert len(kinds) > 10
    different = []
    for kind in kinds:
        alone = engine.extract(text, kinds=[kind], locale="en").to_dict()["extractions"]
        if [x for x in alone if x["kind"] == kind] != [x for x in everything if x["kind"] == kind]:
            different.append(kind)
    assert different == []


def test_changed_results_need_a_new_version():
    assert kept_its_version("version 1.0.0\na", "version 1.0.0\nb")
    assert not kept_its_version("version 1.0.0\na", "version 1.1.0\nb")
    assert not kept_its_version("version 1.0.0\na", "version 1.0.0\na")
    assert not kept_its_version("## contract\na", "## contract\nb")  # the shared structure


def test_only_a_new_version_may_change_results():
    assert has_new_version("version 1.0.0\na", "version 1.1.0\nb")
    assert not has_new_version("version 1.0.0\na", "version 1.0.0\nb")
    assert not has_new_version("version 1.0.0\na", "")  # the extractor is gone
    assert not has_new_version("## contract\na", "## contract\nb")


def test_every_extractor_has_expected_results(current):
    missing = sorted(
        {plugin for plugin in current if not (EXPECTED / f"{plugin}.txt").exists()}
        | _with_new_version(current)
    )
    if missing:
        # Not a failure, so that extractors can be merged in any order.
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.warn(f"no current expected results yet for {', '.join(missing)}", stacklevel=1)
        pytest.skip(f"no current expected results yet for {', '.join(missing)}. {ACCEPT}")


type Summary = dict[str, dict[str, str]]


def _dataset_changes(before: Summary, after: Summary, renewed: set[str]) -> list[str]:
    """Say what differs for the recorded contracts and extractors. Others are not compared."""
    recorded = {plugin for found in before.values() for plugin in found}
    changes = []
    for contract, old in before.items():
        new = after.get(contract)
        if new is None:
            changes.append(f"{contract}: no results any more")
            continue
        changes += [
            f"{contract}: {plugin} found {old.get(plugin, 'nothing')} before "
            f"and {new.get(plugin, 'nothing')} now"
            for plugin in sorted(recorded - renewed)
            if old.get(plugin) != new.get(plugin)
        ]
    return changes


def test_results_on_the_dataset_have_not_changed(current):
    record = EXPECTED / "dataset.json"
    if not DATASET.is_dir() or not record.exists():
        pytest.skip("no dataset, or no record of it")
    before = json.loads(record.read_text(encoding="utf-8"))
    assert before
    with without_collection():
        after = dataset_summary(default_engine())
    changes = _dataset_changes(before, after, _with_new_version(current))
    message = f"{len(changes)} results changed (a count and a fingerprint of each):"
    assert not changes, "\n".join([message, *changes[:40], ACCEPT])


def test_which_changes_on_the_dataset_count():
    before = {"one": {"a": "3 xyz", "b": "1 abc"}, "two": {"a": "2 klm"}}
    assert _dataset_changes(before, before, set()) == []
    # A new contract, a new extractor, and an extractor with a new version
    after = {"one": {"a": "3 xyz", "b": "9 new", "c": "1 n"}, "two": before["two"], "three": {}}
    assert _dataset_changes(before, after, {"b"}) == []
    assert _dataset_changes(before, after, set()) == ["one: b found 1 abc before and 9 new now"]
    after = {"one": {"a": "3 other"}}
    assert _dataset_changes(before, after, set()) == [
        "one: a found 3 xyz before and 3 other now",
        "one: b found 1 abc before and nothing now",
        "two: no results any more",
    ]
    after = {**before, "two": {"a": "2 klm", "b": "1 abc"}}
    assert _dataset_changes(before, after, set()) == ["two: b found nothing before and 1 abc now"]
