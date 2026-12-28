"""The handoff between the process reading a document and its caller."""

from __future__ import annotations

import json
import queue
import sys
from typing import Any

import pytest

from lexnext.core.document import Annotation, Block, Document, Label, Origin
from lexnext.core.model import Issue
from lexnext.readers._apart import CRASHED, _wait, as_json, document_from, read_apart


def test_all_positions_labels_and_notes_survive_the_handoff() -> None:
    text = "2. Price\n£42.00\n"
    doc = Document(
        text,
        "bill",
        blocks=(
            Block("p", "clause", 0, len(text), label=Label("2.", "2", (2,))),
            Block("child", "paragraph", 9, 15, "p", attributes=(("bold", True),)),
        ),
        origins=(
            Origin(0, 2, "pdf:page=1"),
            Origin(9, 15, "pdf:page=2", (("page", 2), ("x0", 2.345), ("ocr", "exact"))),
        ),
        annotations=(
            Annotation("emphasis.bold", 9, 15),
            Annotation("revision.delete", 9, 9, "£32", (("author", "A"), ("date", None))),
        ),
        issues=(Issue("test", "Page doubtful", "test.reader"),),
        metadata=(("pages", 2),),
    )
    answer = json.loads(json.dumps(as_json(doc)))
    assert document_from(answer, "bill") == doc
    assert document_from(answer, None).source_id is None


@pytest.mark.parametrize("line", [b"unexpected", b"[]\n", b"null\n", b'{"cut":', b'{"cut":1}'])
def test_unfinished_or_malformed_reply_counts_as_a_crash(line: bytes) -> None:
    lines: queue.Queue[bytes] = queue.Queue()
    lines.put(b"\n")
    lines.put(line)
    lines.put(b"")
    assert _wait(lines, 1, 1) == {"error": CRASHED}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seconds", 0),
        ("seconds", float("nan")),
        ("pause", float("inf")),
        ("memory", -1),
        ("memory", 2.5),
        ("memory", sys.maxsize + 1),
    ],
)
def test_invalid_limits_are_reported_before_launch(
    field: str, value: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the reader should not start")

    monkeypatch.setattr("lexnext.readers._apart.subprocess.Popen", unexpected)
    limits: dict[str, Any] = {"seconds": 1, "pause": 1, "memory": 100_000_000}
    limits[field] = value
    with pytest.raises(ValueError, match=field):
        read_apart("unused", b"", {}, **limits)
