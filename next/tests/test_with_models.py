from __future__ import annotations

import json

import pytest

from lexnext import with_models
from lexnext.cli import main
from lexnext.models import ModelFileError, ModelUnavailableError
from lexnext.with_models import engine_with_models, models_in

from .core.fakes import finder


@pytest.fixture
def folder(tmp_path):
    def add(place, name):
        (tmp_path / place).mkdir()
        about = {
            "format": 1,
            "id": name,
            "version": "1.0.0",
            "licence": "MIT",
            "base": "none",
            "max_tokens": 512,
            "labels": {},
            "files": {
                "tokenizer": {"path": "tokenizer.json", "bytes": 1, "sha256": "0" * 64},
                "encoder": {"path": "encoder.onnx", "bytes": 1, "sha256": "0" * 64},
            },
        }
        (tmp_path / place / "model.json").write_text(json.dumps(about))

    add("my-terms-model", "terms")
    add("other", "something-else")
    return add


@pytest.fixture
def fake_terms(monkeypatch):
    def add(registry, path):
        registry.add(finder("terms.model", path.name, kind="term.use", locale="en"))

    monkeypatch.setitem(with_models._USES, "terms", (frozenset({"extractors.terms"}), add))


def test_a_model_takes_the_place_of_the_rules(folder, tmp_path, fake_terms):
    assert list(models_in(tmp_path)) == ["terms"]
    engine = engine_with_models(tmp_path)
    makers = {i for item in engine.supported() for i in item.extractor_ids}
    assert "terms.model" in makers
    assert "terms.contract" not in makers
    assert "obligations.rules" in makers


def test_the_environment_names_the_folder(folder, tmp_path, monkeypatch):
    monkeypatch.setenv("LEXNEXT_MODELS", str(tmp_path))
    assert list(models_in()) == ["terms"]
    monkeypatch.delenv("LEXNEXT_MODELS")
    with pytest.raises(ModelUnavailableError, match="LEXNEXT_MODELS"):
        models_in()


def test_no_silent_use_of_rules_alone(tmp_path):
    with pytest.raises(ModelUnavailableError, match="known models"):
        engine_with_models(tmp_path)
    with pytest.raises(ModelUnavailableError, match="no folder"):
        engine_with_models(tmp_path / "missing")


def test_two_of_one_kind(folder, tmp_path):
    folder("second", "terms")
    with pytest.raises(ModelUnavailableError, match="keep one"):
        models_in(tmp_path)


@pytest.mark.parametrize(
    ("name", "extractor"),
    [
        ("clause-types", "clauses.model"),
        ("contract-end", "keyfacts.model"),
        ("contract-facts", "facts.model"),
        ("contract-passages", "passages.model"),
        ("obligations", "obligations.model"),
        ("terms", "terms.model"),
    ],
)
def test_replacing_a_model_after_registration_is_detected(folder, tmp_path, name, extractor):
    if name != "terms":
        folder(name, name)
    engine = engine_with_models(tmp_path)
    path = tmp_path / ("my-terms-model" if name == "terms" else name) / "model.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "version": "2.0.0"}))
    with pytest.raises(ModelFileError, match="changed"):
        engine.load(engine.plan("en", extractors=[extractor]))


def test_command_line(folder, tmp_path, fake_terms, capsys):
    text = tmp_path / "a.txt"
    text.write_text("This is the text of my-terms-model.")
    assert main([str(text), "--models", str(tmp_path), "-k", "term"]) == 0
    shown = capsys.readouterr()
    assert "term.use" in shown.out
    assert "with the models terms" in shown.err
    assert main([str(text), "--models", str(tmp_path / "missing")]) == 2
