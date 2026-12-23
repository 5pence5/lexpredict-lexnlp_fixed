"""Tests for loading models, and the packages behind them, on first use."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import copy
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from lexnlp.ml.model_io import LazyModel, lazy_bundled_model


def test_model_loads_once_when_threads_race() -> None:
    loads = []
    started = threading.Barrier(4)

    def load() -> SimpleNamespace:
        loads.append(1)
        return SimpleNamespace(answer=42)

    model = LazyModel(load)
    assert loads == []

    def read(_: int) -> int:
        started.wait()
        return model.answer

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(read, range(4))) == [42] * 4
    assert loads == [1]


def test_failed_load_is_raised_and_retried() -> None:
    outcomes = iter([OSError("disk"), SimpleNamespace(answer=1)])

    def load() -> SimpleNamespace:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    model = LazyModel(load)
    with pytest.raises(OSError, match="disk"):
        _ = model.answer
    assert model.answer == 1


def test_assignment_reaches_the_model() -> None:
    real = SimpleNamespace(answer=1)
    model = LazyModel(lambda: real)
    model.answer = 2
    assert real.answer == 2


def test_inspecting_the_stand_in_does_not_load_the_model() -> None:
    def load() -> None:
        raise AssertionError("loaded")

    model = LazyModel(load)
    assert "not loaded" in repr(model)
    assert not hasattr(model, "__array__")
    with pytest.raises(TypeError, match="pickle"):
        copy.deepcopy(model)  # holds a lock, and must fail plainly rather than recurse


def test_prepare_runs_before_the_model_is_used(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("lexnlp.ml.model_io.load_bundled_model", lambda path: SimpleNamespace(path=path, words={"a"}))
    model = lazy_bundled_model(tmp_path / "model.pickle", prepare=lambda m: m.words.add("b"))
    assert model.words == {"a", "b"}


@pytest.mark.parametrize(
    ("module", "unwanted"),
    [
        ("lexnlp.extract.en.dates", {"sklearn", "skops", "pandas", "nltk"}),
        ("lexnlp.extract.de.dates", {"sklearn", "skops", "pandas", "nltk"}),
        ("lexnlp.extract.batch", {"sklearn", "skops", "pandas", "nltk"}),
        ("lexnlp.nlp.en.segments.sections", {"sklearn", "skops"}),
        ("lexnlp.nlp.en.segments.sentences", {"skops"}),
        ("lexnlp.extract.en.definitions", {"skops"}),
    ],
)
def test_importing_an_extractor_leaves_heavy_packages_alone(module: str, unwanted: set[str]) -> None:
    code = f"import sys, {module}; print(*(set(sys.modules) & {unwanted!r}))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert loaded.stdout.split() == []
