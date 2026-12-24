"""Flags any change in what the extractors find when they all run together."""

from __future__ import annotations

import difflib
import json
import warnings

import pytest

from lexnext import default_engine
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


def test_dataset_results_have_not_changed(current):
    path = EXPECTED / "dataset.json"
    if not DATASET.is_dir() or not path.exists():
        pytest.skip("the dataset or its expected results are not here")
    before = json.loads(path.read_text(encoding="utf-8"))
    after = dataset_summary(default_engine())
    renewed = _with_new_version(current)
    changes = [
        f"{contract} {plugin}: {old or 'nothing'} -> {new or 'nothing'}"
        for contract in sorted(before)  # new contracts may come in without this file
        for plugin in sorted(before.get(contract, {}).keys() | after.get(contract, {}).keys())
        if (old := before.get(contract, {}).get(plugin))
        != (new := after.get(contract, {}).get(plugin))
        and plugin not in renewed
        and any(plugin in found for found in before.values())
    ]
    assert not changes, "\n".join([*changes[:60], ACCEPT])
