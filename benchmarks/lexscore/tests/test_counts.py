import json

import pytest
from lexscore.cli import main


def write(path, correct, **changes):
    rows = [
        {"document": str(i), "part": "links", "labelled": 10, "predicted": 10, "correct": correct, "labelled_by": "ai"}
        | changes
        for i in range(20)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_counts_are_shown_and_a_clear_drop_fails(tmp_path, capsys):
    good, bad = write(tmp_path / "good.jsonl", 9), write(tmp_path / "bad.jsonl", 5)
    assert main(["counts", good, "--before", bad]) == 0
    shown = capsys.readouterr().out
    assert "Agreement with AI labels" in shown
    assert "| links | 200 | 90.0 | 90.0 | 90.0 | 90.0 to 90.0 | +40.0 (+40.0 to +40.0) better |" in shown
    assert main(["counts", bad, "--before", good]) == 1


def test_a_change_in_what_was_labelled_is_pointed_out(tmp_path, capsys):
    main(["counts", write(tmp_path / "b.jsonl", 5), "--before", write(tmp_path / "c.jsonl", 5, labelled=9)])
    assert "180 labelled before" in capsys.readouterr().out


def test_impossible_or_mismatched_counts_are_refused(tmp_path):
    with pytest.raises(ValueError, match="more correct"):
        main(["counts", write(tmp_path / "a.jsonl", 11)])
    with pytest.raises(SystemExit, match="different documents"):
        main(["counts", write(tmp_path / "b.jsonl", 5), "--before", write(tmp_path / "c.jsonl", 5, group="other")])
    with pytest.raises(ValueError, match="twice"):
        main(["counts", write(tmp_path / "d.jsonl", 5, document="same")])
