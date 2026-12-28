# SPDX-License-Identifier: MIT
"""An empty split or a missing class must be visible in a development report."""

import json

import pytest

from lexnext.graph import Facts

from . import score_amendments, score_links, score_questions


def test_empty_split_needs_no_question_or_contract_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(score_questions, "GOLD", tmp_path)
    (tmp_path / "split.json").write_text('{"dev":[]}', encoding="utf-8")
    score_questions.report("dev")
    assert capsys.readouterr().out == "dev: no contracts in this split\n"
    assert score_amendments.table({}) == "No documents to score."


@pytest.mark.parametrize("answerable", [False, True])
def test_a_metric_without_a_denominator_is_unavailable(tmp_path, monkeypatch, capsys, answerable):
    monkeypatch.setattr(score_questions, "GOLD", tmp_path)
    (tmp_path / "split.json").write_text('{"dev":["example"]}', encoding="utf-8")
    (tmp_path / "example.facts.json").write_text(
        Facts(doc="example", text="Recitals.").to_json(), encoding="utf-8"
    )
    question = {
        "contract": "example",
        "question": "Who must pay?",
        "answerable": answerable,
        "duties": ["missing"] if answerable else [],
        "implied": [],
        "consequences": [],
    }
    (tmp_path / "questions.json").write_text(json.dumps([question]), encoding="utf-8")
    score_questions.report("dev")
    report = capsys.readouterr().out
    assert "duty precision     n/a" in report
    assert "consequence recall n/a" in report
    assert f"exactly right {'0.000' if answerable else 'n/a'}" in report
    assert f"rightly refused    {'n/a' if answerable else '1/1'}" in report


def test_all_link_types_use_the_same_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(score_links, "GOLD", tmp_path)
    links = {kind.split(":")[0]: {} for kind in score_links.KINDS}
    links["amount"] = {"a": ["payment"]}
    links["due"] = {"b": ["date"]}
    names = ("alpha", "beta")
    (tmp_path / "links.json").write_text(json.dumps(dict.fromkeys(names, links)), encoding="utf-8")
    for name in names:
        (tmp_path / f"{name}.facts.json").write_text(
            Facts(doc=name, text="Recitals.").to_json(), encoding="utf-8"
        )
    rows = score_links.score(iter(names))
    assert rows["amount"][3] == rows["due"][3] == 2
    assert rows["due"][4] == [(name, "missed", "b", "date") for name in names]
