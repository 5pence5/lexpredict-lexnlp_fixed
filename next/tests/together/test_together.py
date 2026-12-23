"""Flags any change in what the extractors find when they all run together."""

from __future__ import annotations

import difflib
import json
import warnings

import pytest

from lexnext import default_engine
from tests.together.snapshot import DATASET, EXPECTED, dataset_summary, kept_its_version, snapshots

ACCEPT = "If the change is right, run `uv run python -m tests.together` and commit the files."


@pytest.fixture(scope="module")
def current():
    return snapshots(default_engine())


def test_results_have_not_changed(current):
    changes = []
    for path in sorted(EXPECTED.glob("*.txt")):
        before = path.read_text(encoding="utf-8")
        after = current.get(path.stem, "")
        if before != after:
            diff = [*difflib.unified_diff(before.split("\n"), after.split("\n"), lineterm="", n=0)]
            changes.append(f"{path.stem}: {len(diff)} lines differ\n" + "\n".join(diff[2:42]))
    assert not changes, "\n\n".join([*changes, ACCEPT])


def test_changed_results_need_a_new_version():
    assert kept_its_version("version 1.0.0\na", "version 1.0.0\nb")
    assert not kept_its_version("version 1.0.0\na", "version 1.1.0\nb")
    assert not kept_its_version("version 1.0.0\na", "version 1.0.0\na")
    assert not kept_its_version("## contract\na", "## contract\nb")  # the shared structure


def test_every_extractor_has_expected_results(current):
    missing = sorted(plugin for plugin in current if not (EXPECTED / f"{plugin}.txt").exists())
    if missing:
        # Not a failure, so that extractors can be merged in any order.
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.warn(f"no expected results yet for {', '.join(missing)}", stacklevel=1)
        pytest.skip(f"no expected results yet for {', '.join(missing)}. {ACCEPT}")


def test_dataset_results_have_not_changed():
    path = EXPECTED / "dataset.json"
    if not DATASET.is_dir() or not path.exists():
        pytest.skip("the dataset or its expected results are not here")
    before = json.loads(path.read_text(encoding="utf-8"))
    after = dataset_summary(default_engine())
    changes = [
        f"{contract} {plugin}: {old or 'nothing'} -> {new or 'nothing'}"
        for contract in sorted(before.keys() | after.keys())
        for plugin in sorted(before.get(contract, {}).keys() | after.get(contract, {}).keys())
        if (old := before.get(contract, {}).get(plugin))
        != (new := after.get(contract, {}).get(plugin))
        and any(plugin in found for found in before.values())
    ]
    assert not changes, "\n".join([*changes[:60], ACCEPT])
