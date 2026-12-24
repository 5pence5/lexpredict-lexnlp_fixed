# ruff: noqa: PT018
"""Tests for the benchmark scorer."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("rapidfuzz")

from lexnext.readers.pdf.tools import score as S  # noqa: N812

TRUTH: dict[str, Any] = {
    "body": [
        "SUPPLY AGREEMENT",
        "ARTICLE I SUPPLY",
        "1.1 The Seller shall deliver the goods to the Buyer without delay.",
        "(a) by road; or",
        "(b) by rail on working days.",
        "2. PAYMENT",
        "The Buyer shall pay every invoice within thirty days of its date.",
    ],
    "clauses": [
        {
            "label": "ARTICLE I",
            "full": "ARTICLE I",
            "parent": None,
            "title": "SUPPLY",
            "starts": "SUPPLY",
        },
        {
            "label": "1.1",
            "full": "1.1",
            "parent": "ARTICLE I",
            "title": None,
            "starts": "The Seller shall deliver the goods to the",
        },
        {"label": "(a)", "full": "1.1(a)", "parent": "1.1", "title": None, "starts": "by road; or"},
        {
            "label": "(b)",
            "full": "1.1(b)",
            "parent": "1.1",
            "title": None,
            "starts": "by rail on working days.",
        },
        {"label": "2.", "full": "2", "parent": None, "title": "PAYMENT", "starts": "PAYMENT"},
    ],
    "headings": [{"text": "SUPPLY AGREEMENT"}],
    "furniture": [{"page": 1, "kind": "footer", "text": "Page 1 of 9 REF-77"}],
    "footnotes": [{"mark": "1", "text": "Subject to board approval."}],
    "tables": [{"rows": [["Part", "Price"], ["Bolt", "$4.00"], ["Nut", "$1.00"]]}],
    "contents": [{"text": "CONTENTS"}, {"text": "ARTICLE I SUPPLY 2"}],
    "soft_breaks": [[1, 2]],
}


def changed(**kw: Any) -> dict[str, Any]:
    return {**copy.deepcopy(TRUTH), **kw}


def test_perfect_and_empty() -> None:
    s = S.score(TRUTH, TRUTH)
    assert all(v == (0 if m in ("cer", "leak", "loss") else 1) for m, v in s.items())
    e = S.score(TRUTH, {})
    assert e["order_f1"] == e["cl_f1"] == e["cell_f1"] == e["parent"] == e["title"] == 0
    assert e["loss"] == e["cer"] == 1 and e["leak"] == 0


def test_order_error_is_not_loss() -> None:
    b = TRUTH["body"]
    s = S.score(TRUTH, changed(body=b[4:] + b[:4]))
    assert s["words_f1"] == 1 and s["loss"] == 0
    assert s["order_f1"] is not None and s["order_f1"] < 0.75


def test_leak_and_loss() -> None:
    s = S.score(TRUTH, changed(body=[*TRUTH["body"], "Page 1 of 9 REF-77"]))
    assert s["leak"] == 1 and s["loss"] == 0
    short = S.score(TRUTH, changed(body=TRUTH["body"][:-1]))
    assert short["leak"] == 0
    assert short["loss"] is not None and 0.2 < short["loss"] < 0.35
    misread = S.score(TRUTH, changed(body=[t.replace("goods", "g0ods") for t in TRUTH["body"]]))
    assert misread["loss"] == 0 and misread["cer"] is not None and 0 < misread["cer"] < 0.01


def test_paragraph_boundaries() -> None:
    b = TRUTH["body"]
    assert S.score(TRUTH, changed(body=[*b[:3], b[3] + " " + b[4], *b[5:]]))[
        "para_f1"
    ] == pytest.approx(10 / 11)
    # the line break after "ARTICLE I" is optional
    assert S.score(TRUTH, changed(body=[b[0], "ARTICLE I", "SUPPLY", *b[2:]]))["para_f1"] == 1


def test_contents_lines_are_neutral() -> None:
    s = S.score(
        TRUTH,
        changed(
            body=["CONTENTS", "ARTICLE I SUPPLY ........ 2", *TRUTH["body"]],
            headings=[{"text": "Contents"}, *TRUTH["headings"]],
        ),
    )
    assert s["order_f1"] == 1 and s["head_f1"] == 1 and s["para_f1"] == 1


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Section 4.2", "4.2.", True),
        ("ARTICLE IV", "Article IV", True),
        ("2.1a)", "2.1(a)", True),
        ("(l)", "(1)", False),
        ("(A)", "(a)", False),
        ("§ 3.", "3", True),
    ],
)
def test_label_key(a: str, b: str, same: bool) -> None:
    assert (S.label_key(a) == S.label_key(b)) is same


def test_clause_errors() -> None:
    cl = copy.deepcopy(TRUTH["clauses"])
    cl[3].update(full="2(b)", parent="2")
    cl[1]["starts"] = "The Sel1er shall de1iver the goods"  # OCR noise is tolerated
    cl[4]["title"] = None
    s = S.score(TRUTH, changed(clauses=cl))
    assert s["cl_f1"] == pytest.approx(0.8) and s["label_f1"] == 1
    assert s["parent"] == pytest.approx(0.8) and s["title"] == pytest.approx(0.5)
    extra = S.score(
        TRUTH,
        changed(clauses=[*TRUTH["clauses"], {"label": "3", "full": "3", "starts": "days after"}]),
    )
    assert extra["cl_r"] == 1 and extra["cl_p"] == pytest.approx(5 / 6)


def test_cells_need_their_position() -> None:
    swapped = [{"rows": [r[::-1] for r in TRUTH["tables"][0]["rows"]]}]
    assert S.score(TRUTH, changed(tables=swapped))["cell_f1"] == 0
    missing_row = [{"rows": TRUTH["tables"][0]["rows"][1:]}]
    assert S.score(TRUTH, changed(tables=missing_row))["cell_f1"] == pytest.approx(0.8)
    assert S.score(changed(tables=[]), TRUTH)["cell_f1"] == 0
    assert S.score(changed(tables=[]), changed(tables=[]))["cell_f1"] is None


def test_folder_and_report(tmp_path: Path) -> None:
    t, p = tmp_path / "t", tmp_path / "p"
    t.mkdir()
    p.mkdir()
    for name in ("a", "b"):
        (t / f"{name}.json").write_text(json.dumps(TRUTH))
    (p / "a.json").write_text(json.dumps(TRUTH))
    r = S.score_folder(t, p)
    assert S.average(x["scores"] for x in r.values())["cl_f1"] == 0.5
    assert "1 document(s) scored as empty" in S.table_lines(r)[-1]
