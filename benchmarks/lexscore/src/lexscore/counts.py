"""Show counts made by someone else's scorer, for answers a flat span can't hold.

Links between facts, or the parts of an obligation, need a scorer of their
own. It writes one JSON object per line, and gets the same ranges and
before-and-after check as every other task.
"""

from __future__ import annotations

import json
from pathlib import Path

from .scoring import COUNTS

#: part -> document -> (group, counts)
Parts = dict[str, dict[str, tuple[str, dict[str, int]]]]


def read(path: Path) -> tuple[Parts, bool]:
    """Read a counts file. Also say whether any of its labels came from AI."""
    parts: Parts = {}
    ai_labels = False
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        labelled, predicted, correct = (row[name] for name in ("labelled", "predicted", "correct"))
        if not 0 <= correct <= min(labelled, predicted):
            raise ValueError(f"{path}, line {number}: more correct answers than were labelled or predicted")
        documents = parts.setdefault(row["part"], {})
        if row["document"] in documents:
            raise ValueError(f"{path}, line {number}: {row['document']} is counted twice for {row['part']}")
        counts = dict.fromkeys(COUNTS, 0) | {"gold": labelled, "predicted": predicted, "exact": correct}
        documents[row["document"]] = (row.get("group", row["document"]), counts)
        ai_labels |= row["labelled_by"] == "ai"
    return parts, ai_labels
