"""Run the real 3.0 extractors on the sample contracts and keep what they return.

    python record_live.py --core ../ --source "branch and commit" --covers money

The explorer shows the recorded output next to the samples. Nothing is
corrected or removed: a mistake an extractor makes is a mistake on screen.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from build_samples import SAMPLES, one_per_line
from dates import core_timeline, with_timeline
from explorer import core_comparer, edited, read_text
from reading import CORE
from worth import core_review, with_review


def main() -> int:
    """Record the output for every sample."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--core", type=Path, required=True, help=f"the folder that holds {CORE}/")
    parser.add_argument("--source", required=True, help="the code that ran, such as a commit")
    parser.add_argument("--covers", required=True, help="what it finds, in plain words")
    args = parser.parse_args()
    sys.path.insert(0, str(args.core.resolve()))
    core = importlib.import_module(CORE)

    def extract(contract: Any) -> Any:
        return core.extract(contract, locale="en")

    timeline = core_timeline()
    review = core_review()
    engine = with_review(extract, review) if review else extract
    engine = with_timeline(engine, timeline) if timeline else engine
    for path in sorted(SAMPLES.glob("*/contract.txt")):
        found_here = engine(read_text(path))
        result = found_here if isinstance(found_here, dict) else found_here.to_dict()
        found = {e["provenance"]["extractor_id"]: e["provenance"] for e in result["extractions"]}
        supported = core.default_engine().supported()
        result["document"]["source_id"] = path.parent.name
        result["run"] = {
            "covers": args.covers,
            "kinds": sorted(k.kind for k in supported),
            "extractors": [f"{p['extractor_id']} {p['extractor_version']}" for p in found.values()],
            "source": args.source,
            "date": datetime.date.today().isoformat(),
        }
        live = path.with_name("live.json")
        live.write_text(one_per_line(result), encoding="utf-8", newline="")
        print(f"{path.parent.name}: {len(result['extractions'])} facts")
    comparer = core_comparer()
    if comparer is None:
        return 0
    for path in sorted(SAMPLES.glob("*/edits.json")):
        folder = path.parent
        result = comparer(read_text(folder / "contract.txt"), edited(folder)).to_dict()
        result["run"] = {"source": args.source, "date": datetime.date.today().isoformat()}
        text = json.dumps(result, ensure_ascii=False, indent=1) + "\n"
        (folder / "compare.json").write_text(text, encoding="utf-8", newline="")
        print(f"{folder.name}: {len(result['changes'])} changes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
