"""Accept the current results: ``uv run python -m tests.together``.

It stops when an extractor's results changed and its version did not. ``--same-version``
accepts that too, for an extractor that no release has yet.
"""

from __future__ import annotations

import argparse
import json
import sys

from lexnext import default_engine
from tests.together.snapshot import DATASET, EXPECTED, dataset_summary, kept_its_version, snapshots


def main() -> None:
    """Rewrite the expected results, and remove those of extractors that are gone."""
    parser = argparse.ArgumentParser(prog="python -m tests.together", description=__doc__)
    parser.add_argument("--same-version", action="store_true")
    same_version = parser.parse_args().same_version
    engine = default_engine()
    EXPECTED.mkdir(exist_ok=True)
    found = {f"{plugin}.txt": text for plugin, text in snapshots(engine).items()}
    if DATASET.is_dir():
        found["dataset.json"] = json.dumps(dataset_summary(engine), indent=1) + "\n"
    stale = [
        path.stem
        for path in sorted(EXPECTED.glob("*.txt"))
        if path.name in found and kept_its_version(path.read_text("utf-8"), found[path.name])
    ]
    if stale and not same_version:
        sys.exit(f"raise the version of {', '.join(stale)} first: the results changed")
    for path in EXPECTED.iterdir():
        if path.name not in found and (path.suffix == ".txt" or DATASET.is_dir()):
            path.unlink()
            print("removed", path.name)
    for name, text in found.items():
        path = EXPECTED / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print("wrote", name)


if __name__ == "__main__":
    main()
