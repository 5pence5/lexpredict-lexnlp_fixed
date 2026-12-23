"""Accept the current results: ``uv run python -m tests.together``."""

from __future__ import annotations

import json

from lexnext import default_engine
from tests.together.snapshot import DATASET, EXPECTED, dataset_summary, snapshots


def main() -> None:
    """Rewrite the expected results, and remove those of extractors that are gone."""
    engine = default_engine()
    EXPECTED.mkdir(exist_ok=True)
    found = {f"{plugin}.txt": text for plugin, text in snapshots(engine).items()}
    if DATASET.is_dir():
        found["dataset.json"] = json.dumps(dataset_summary(engine), indent=1) + "\n"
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
