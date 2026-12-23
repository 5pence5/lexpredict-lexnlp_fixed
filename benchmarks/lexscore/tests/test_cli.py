"""End to end, with a small made-up label file and small made-up tools."""

import json

import pytest
from lexscore.cli import main

ADAPTER = """
import re, sys, time
from protocol import serve

def build(capability, language):
    if capability != "money":
        raise NotImplementedError
    def extract(text):
        print("chatter that must not reach the scoreboard")
        BODY
        return [(m.start(), m.end(), "USD " + m[1]) for m in re.finditer(PATTERN, text)]
    return extract

serve(build)
"""


@pytest.fixture
def bench(tmp_path):
    rows = []
    for number in range(40):
        text = f"Clause {number}: pay $5 and then $7 now."
        spans = [
            {"start": text.index(p), "end": text.index(p) + 2, "type": "money", "value": f"USD {p[1]}.00"}
            for p in ("$5", "$7")
        ]
        split = "test" if number % 2 else "dev"
        rows.append(
            {
                "id": str(number),
                "language": "en",
                "split": split,
                "text": text,
                "types": ["money", "date"],
                "labelled_by": "ai",
            }
            | {"spans": spans}
        )
    (tmp_path / "toy.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    def tool(name, pattern=r"\$(\d)", body=""):
        path = tmp_path / f"{name}.py"
        path.write_text(ADAPTER.replace("PATTERN", repr(pattern)).replace("BODY", body), encoding="utf-8")
        return str(path)

    def call(*arguments):
        shared = ["--labels", str(tmp_path / "toy.jsonl"), "--results", str(tmp_path / "out")]
        return main([arguments[0], *shared, *arguments[1:]])

    return tool, call


def report(call, capsys, *more):
    capsys.readouterr()
    call("report", "--tasks", "toy", "--json", *more)
    return {row["tool"]: row for row in json.loads(capsys.readouterr().out)}


def test_run_report_and_compare(bench, capsys):
    tool, call = bench
    call("run", tool("good"), "--label", "good", "--tasks", "toy")
    call("run", tool("half", r"\$(5)"), "--label", "half", "--tasks", "toy")
    rows = report(call, capsys)
    assert rows["good"]["score"] == 1 and rows["good"]["metrics"]["value_accuracy"] == 1
    assert rows["half"]["metrics"]["exact_recall"] == 0.5 and rows["half"]["metrics"]["exact_precision"] == 1
    assert rows["good"]["documents"] == 20
    assert call("compare", "half", "good", "--tasks", "toy") == 0
    assert "better" in capsys.readouterr().out
    assert call("compare", "good", "half", "--tasks", "toy") == 1


def test_ai_labels_are_never_called_accuracy(bench, capsys):
    tool, call = bench
    call("run", tool("good"), "--label", "good", "--tasks", "toy")
    capsys.readouterr()
    call("report", "--tasks", "toy")
    assert "agreement with AI labels" in capsys.readouterr().out


def test_task_the_tool_does_not_do_is_skipped(bench, capsys):
    tool, call = bench
    call("run", tool("good"), "--label", "good", "--tasks", "toy-date-en")
    assert "does not do date" in capsys.readouterr().err
    assert report(call, capsys) == {}


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("if 'Clause 4:' in text: raise ValueError('boom')", "boom"),
        ("if 'Clause 4:' in text: sys.exit(3)", "stopped"),
        ("if 'Clause 4:' in text: time.sleep(60)", "no answer"),
    ],
)
def test_one_bad_document_costs_one_document(bench, capsys, body, reason):
    tool, call = bench
    call("run", tool("shaky", body=body), "--label", "shaky", "--tasks", "toy-money", "--timeout", "2")
    assert reason in capsys.readouterr().err
    row = report(call, capsys)["shaky"]
    assert row["failures"] == 1
    assert row["metrics"]["exact_recall"] == pytest.approx(19 / 20)


def test_misses_are_shown_for_the_tuning_half_only(bench, capsys):
    tool, call = bench
    call("run", tool("half", r"\$(5)"), "--label", "half", "--tasks", "toy-money", "--split", "test")
    with pytest.raises(SystemExit, match="no dev results"):
        call("misses", "toy-money-en", "half")
    call("run", tool("half", r"\$(5)"), "--label", "half", "--tasks", "toy-money")
    capsys.readouterr()
    call("misses", "toy-money-en", "half")
    assert "missed '$7'" in capsys.readouterr().out


def test_results_for_other_questions_are_not_reported(bench, capsys, tmp_path):
    tool, call = bench
    call("run", tool("good"), "--label", "good", "--tasks", "toy-money")
    path = tmp_path / "toy.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("Clause", "Section"), encoding="utf-8")
    assert report(call, capsys) == {}


def test_country_and_confidence_reach_the_scores(bench, capsys, tmp_path):
    _, call = bench
    adapter = tmp_path / "sure.py"
    adapter.write_text(
        "import re\n"
        "from protocol import serve\n"
        "def build(capability, language):\n"
        "    def read(text, region=None):\n"
        "        assert region == 'MX'\n"
        r"        return [(*m.span(), f'USD {m[1]}', 0.75) for m in re.finditer(r'\$(\d)', text)]"
        "\n"
        "    return read\n"
        "serve(build)\n",
        encoding="utf-8",
    )
    labels = tmp_path / "toy.jsonl"
    rows = [json.loads(line) | {"jurisdiction": "MX"} for line in labels.read_text(encoding="utf-8").splitlines()]
    labels.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    call("run", str(adapter), "--label", "sure", "--tasks", "toy-money")
    row = report(call, capsys)["sure"]
    assert row["failures"] == 0 and row["score"] == 1
    assert row["confidence_gap"] == pytest.approx(0.25)
    call("report", "--tasks", "toy")
    assert "25.0 points away" in capsys.readouterr().out
