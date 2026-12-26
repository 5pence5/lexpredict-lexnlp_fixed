# SPDX-License-Identifier: MIT
"""A tiny local network sees 'pay', 'shall' and 'tenant' but cannot see 'not'."""

from pathlib import Path

import numpy as np
import onnx
import pytest

from lexnext.extractors.obligations.neural import OnnxModel, _read, extract
from lexnext.models import ModelFileError
from lexnext.models.tools.pack import write_manifest
from tests.models.tiny import VOCABULARY, tokenizer


def _save(path: Path, inputs: list, outputs: list, nodes: list, table: np.ndarray) -> None:
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(
        nodes,
        "duties",
        [info(*x) for x in inputs],
        [info(*x) for x in outputs],
        [onnx.numpy_helper.from_array(table, "table")],
    )
    sets = [onnx.helper.make_opsetid("", 18)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=sets, ir_version=10), path)


def reader(path: Path, fault: str = "") -> OnnxModel:
    """Use the token ids as hidden states, then look up the parts for each verb."""
    kind, node = onnx.TensorProto, onnx.helper.make_node
    verbs = np.zeros((len(VOCABULARY), 4 if fault == "kinds" else 5), dtype="float32")
    verbs[:, 0] = 1
    verbs[VOCABULARY.index("pay"), :2] = [0.05, 0.95]
    if fault == "verbs":
        verbs[VOCABULARY.index("pay"), 0] = np.nan
    hidden = ("hidden", kind.INT64, [1, "tokens"])
    _save(
        path / "encoder.onnx",
        [("ids", kind.INT64, [1, "tokens"])],
        [hidden, ("verbs", kind.FLOAT, [1, "tokens", verbs.shape[1]])],
        [node("Identity", ["ids"], ["hidden"]), node("Gather", ["table", "ids"], ["verbs"])],
        verbs,
    )
    parts = np.zeros((len(VOCABULARY), 6 if fault == "count" else 7, 3), dtype="float32")
    parts[:, :, 0] = 1
    for slot, word in enumerate(("shall", "tenant", "pay")):
        parts[VOCABULARY.index(word), slot] = [0, 1, 0]
    if fault == "scores":
        parts[VOCABULARY.index("pay"), 1, 0] = 1.5
    _save(
        path / "parts.onnx",
        [hidden, ("row", kind.INT64, ["verbs"]), ("at", kind.INT64, ["verbs"])],
        [("marks", kind.FLOAT, ["verbs", "tokens", parts.shape[1], 3])],
        [node("Gather", ["hidden", "row"], ["rows"]), node("Gather", ["table", "rows"], ["marks"])],
        parts,
    )
    (path / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    write_manifest(
        path, name="duties", version="1.0.0", max_tokens=256, licence="MIT", base="", labels={}
    )
    return OnnxModel(path, threads=1)


def test_rules_keep_the_trigger_and_limit_the_network_cut_short(tmp_path):
    text = "The Tenant shall not pay until Closing."
    model = reader(tmp_path)
    (guess,) = model.guess(text)
    assert text[slice(*guess.trigger)] == "shall"
    assert guess.timing == []
    (rule,) = extract(text, model).norms
    assert (rule.kind, rule.trigger.text) == ("prohibition", "shall not")
    assert [s.text for s in rule.timing] == ["until Closing"]


def test_every_batch_indexes_the_original_verb_positions(tmp_path):
    text = "pay " * 311
    guesses = reader(tmp_path).guess(text)
    assert [g.verb for g in guesses] == [(i, i + 3) for i in range(0, len(text), 4)]
    assert all(g.action == g.verb for g in guesses)


def test_only_an_inside_mark_extends_a_phrase():
    text = "give notice deliver goods"
    places = [(0, 4), (5, 11), (12, 19), (20, 25)]
    kind = np.array([0.1, 0.9, 0, 0, 0])
    marks = np.zeros((len(places), 7, 3))
    marks[:, :, 0] = 1
    marks[:, 2] = np.eye(3)[[1, 2, 1, 2]]
    phrases = [_read(kind, marks, at, places).action for at in (0, 2)]
    assert [text[slice(*p)] for p in phrases] == ["give notice", "deliver goods"]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("kinds", "four kinds"),
        ("count", "seven parts"),
        ("verbs", "verb scores"),
        ("scores", "part scores"),
    ],
)
def test_an_incompatible_network_never_returns_a_partial_answer(tmp_path, fault, message):
    model = reader(tmp_path, fault)
    with pytest.raises(ModelFileError, match=message):
        model.guess("The Tenant shall pay.")
