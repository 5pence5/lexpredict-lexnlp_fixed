"""Tests for ``python -m lexnext.ai``."""

import json
from pathlib import Path

import pytest

from lexnext.ai import __main__ as command
from tests.ai.fakes import NOTHING, Fake, points

FEE = "The Buyer shall pay Acme a fee of $5,000 within 30 days."


@pytest.fixture
def contract(tmp_path: Path) -> str:
    path = tmp_path / "contract.txt"
    path.write_text(FEE, "utf-8")
    return str(path)


def use(monkeypatch: pytest.MonkeyPatch, model: Fake) -> None:
    monkeypatch.setattr(command, "Ollama", lambda *_, **__: model)


def test_answer_with_its_quote(
    contract: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, Fake(points(("The fee is $5,000.", FEE))))
    assert command.main([contract, "What is the fee?", "--ollama", "m"]) == 0
    out = capsys.readouterr().out
    assert "A: The fee is $5,000." in out
    assert f'"{FEE}" (0-{len(FEE)})' in out


def test_an_answer_in_doubt_is_marked(
    contract: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, Fake(points(("The fee is $5,000.", FEE)), blind="unclear"))
    assert command.main([contract, "What is the fee?", "--ollama", "m"]) == 1
    assert "A (check the text): The fee is $5,000." in capsys.readouterr().out


def test_nothing_found_as_json(
    contract: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, Fake(NOTHING))
    assert command.main([contract, "One?", "Two?", "--ollama", "m", "--json"]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["status"] for row in rows] == ["not_found", "not_found"]


def test_dry_run_sends_nothing_and_hides_names(
    contract: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Fake(NOTHING)
    use(monkeypatch, model)
    arguments = [contract, "What does Acme get?", "--ollama", "m", "--hide", "Acme", "--dry-run"]
    assert command.main(arguments) == 0
    out, err = capsys.readouterr()
    assert "a fee of $5,000" in out
    assert "first requests only" in err
    assert "Acme" not in out + err
    assert model.requests == []


def test_a_hosted_model_needs_permission(contract: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert command.main([contract, "What is the fee?", "--claude", "claude-opus-5-6"]) == 2
    assert "allow_send_to='api.anthropic.com'" in capsys.readouterr().err


def test_a_file_that_is_not_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "scan.txt"
    path.write_bytes(b"\xff\xfe secret")
    assert command.main([str(path), "What?", "--ollama", "m"]) == 2
    shown = capsys.readouterr().err
    assert "scan.txt is not UTF-8 text" in shown
    assert "secret" not in shown
