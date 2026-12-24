# SPDX-License-Identifier: MIT
"""Checks on model files. None of these needs an extra package."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from lexnext.models import (
    MANIFEST,
    ModelFileError,
    ModelUnavailableError,
    find_model,
    open_model,
    read_manifest,
)
from lexnext.models.onnxfile import check_onnx

from .tiny import field, folder, network, node

OUTSIDE = field(5, field(8, "w") + field(13, field(1, "location") + field(2, "../../etc/passwd")))
MARKED = field(5, field(8, "w") + field(14, 1))


def change(at: Path, **values: object) -> None:
    data = json.loads((at / MANIFEST).read_text())
    (at / MANIFEST).write_text(json.dumps(data | values))


def test_a_plain_network_passes():
    check_onnx(network(node("Identity")), "a")


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (network(node("Identity"), OUTSIDE), "another file"),
        (network(node("Identity"), MARKED), "another file"),
        (network(node("Constant", extra=field(5, field(5, OUTSIDE[2:])))), "another file"),
        (network(node("If", extra=field(5, field(6, OUTSIDE)))), "another file"),
        (network(node("Evil", "my.company")), "operators from"),
        (network(node("If", extra=field(5, field(6, field(1, node("Evil", "x")))))), "operators"),
        (network(node("EPContext", "com.microsoft")), "compiled"),
        (network(node("Identity"))[2:] + field(20, field(1, OUTSIDE)), "another file"),
        (network(node("Identity")) + field(25, field(11, field(5, OUTSIDE[2:]))), "another file"),
        # A field number too large to be real. onnxruntime drops the top bits and reads field 13.
        (network(node("Identity"), field(5, field(13 | 1 << 29, "x"))), "not an ONNX model"),
        (network(node("Identity"), field(5, field(14 | 1 << 29, 1))), "not an ONNX model"),
        (b"", "not an ONNX model"),
        (b"\x80" * 20, "not an ONNX model"),
        (b"not a model at all", "ONNX model|cut short"),
        (network(node("Identity"))[:-9], "cut short"),
    ],
)
def test_networks_that_are_refused(data: bytes, why: str):
    with pytest.raises(ModelFileError, match=why):
        check_onnx(data, "a")


def test_the_description_is_read(tmp_path: Path):
    m = read_manifest(folder(tmp_path / "m"))
    assert (m.id, m.version, m.labels) == ("tiny", "1.0.0", {"out": ("a", "b")})
    assert set(m.files) == {"same", "tokenizer"}


@pytest.mark.parametrize(
    "values",
    [
        {"format": 2},
        {"id": "../x"},
        {"id": None},
        {"max_tokens": "8"},
        {"max_tokens": 0},
        {"files": {}},
        {"files": []},
        {"labels": {"out": "ab"}},
        {"files": {"tokenizer": {"path": "../t.json", "sha256": "0" * 64, "bytes": 1}}},
        {"files": {"tokenizer": {"path": "/t.json", "sha256": "0" * 64, "bytes": 1}}},
        {"files": {"tokenizer": {"path": "t.pkl", "sha256": "0" * 64, "bytes": 1}}},
        {"files": {"tokenizer": {"path": "t.json", "sha256": "0", "bytes": 1}}},
        {"files": {"tokenizer": {"path": "t.json", "sha256": "0" * 64, "bytes": True}}},
    ],
)
def test_descriptions_that_are_refused(tmp_path: Path, values: dict[str, object]):
    change(folder(tmp_path), **values)
    with pytest.raises(ModelFileError):
        read_manifest(tmp_path)


@pytest.mark.parametrize("text", ["", "[]", "{", "[" * 100_000])
def test_descriptions_that_are_not_objects(tmp_path: Path, text: str):
    (tmp_path / MANIFEST).write_text(text)
    with pytest.raises(ModelFileError):
        read_manifest(tmp_path)


def test_a_missing_model_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LEXNEXT_MODELS", raising=False)
    for call in (
        lambda: find_model("tiny"),
        lambda: find_model("tiny", tmp_path / "none"),
        lambda: read_manifest(tmp_path / "none"),
        lambda: open_model(tmp_path),
    ):
        with pytest.raises(ModelUnavailableError) as caught:
            call()
        assert str(pickle.loads(pickle.dumps(caught.value))) == str(caught.value)


def test_names_are_looked_up_in_one_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LEXNEXT_MODELS", str(tmp_path))
    folder(tmp_path / "tiny")
    assert find_model("tiny") == tmp_path / "tiny"
    for bad in ("../tiny", "/tiny", "", ".", ".."):
        with pytest.raises(ValueError, match="model name"):
            find_model(bad)


def test_missing_packages_are_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ModelUnavailableError, match="pip install"):
        open_model(folder(tmp_path))


def test_importing_loads_no_extra_package():
    code = (
        "import sys, lexnext.models; "
        "print({'numpy', 'onnxruntime', 'tokenizers', 'onnx'} & set(sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "set()"
