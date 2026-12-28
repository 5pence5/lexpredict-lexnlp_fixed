# SPDX-License-Identifier: MIT
"""Loading and running. Skipped where the optional packages are missing."""

import pickle
import threading
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from lexnext.models import LocalModel, ModelFileError, open_model

from .tiny import folder


@pytest.fixture
def model(tmp_path: Path) -> LocalModel:
    return open_model(folder(tmp_path), threads=3)


def test_tokens_know_where_they_are(model: LocalModel):
    text = "  The tenant\nshall pay"
    (piece,) = model.tokenize([text])
    assert piece.ids == (1, 3, 4, 5, 6, 2)
    assert [text[a:b] for a, b in piece.spans] == ["", "The", "tenant", "shall", "pay", ""]


def test_first_ids_match_the_first_piece_even_when_there_are_more(model: LocalModel):
    texts = ["pay", "the tenant shall pay " * 40, "", "café"]
    pieces = model.tokenize(texts)
    assert len(pieces) > len(texts)
    assert model.first_ids(texts) == [
        next(p.ids for p in pieces if p.text == index) for index in range(len(texts))
    ]
    assert model.first_ids([]) == []


def test_nothing_is_lost_from_a_long_text(model: LocalModel):
    text = "the tenant shall pay " * 5
    pieces = model.tokenize(["pay", text])
    assert [p.text for p in pieces] == [0, 1, 1, 1, 1]
    assert all(len(p.ids) <= 8 for p in pieces)
    assert " ".join(text[a:b] for p in pieces[1:] for a, b in p.spans if a < b) == text.strip()


def test_results_keep_their_order(model: LocalModel):
    def same(n: int) -> list[int]:
        return model.run("same", ids=[[n, n + 1]])[0][0].tolist()

    assert model.map(same, range(50)) == [[n, n + 1] for n in range(50)]


def test_threads_can_share_a_model(model: LocalModel):
    seen: list[list[int]] = []

    def work() -> None:
        seen.append(model.map(lambda n: int(model.run("same", ids=[[n]])[0][0, 0]), range(20)))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == [list(range(20))] * 4


def test_a_copy_for_another_process_works(model: LocalModel):
    model.map(len, ["a", "b"])  # starts the threads, which cannot be pickled
    copy = pickle.loads(pickle.dumps(model))
    assert copy.manifest.fingerprint == model.manifest.fingerprint
    assert copy.threads == 3
    assert copy.run("same", ids=[[7]])[0].tolist() == [[7]]


def test_a_worker_cannot_reopen_a_replacement_model(model: LocalModel):
    saved = pickle.dumps(model)
    folder(model.folder, most=16)
    with pytest.raises(ModelFileError, match="changed"):
        pickle.loads(saved)


@pytest.mark.parametrize("name", ["same.onnx", "tokenizer.json"])
def test_a_changed_file_is_refused(tmp_path: Path, name: str):
    path = folder(tmp_path) / name
    data = bytearray(path.read_bytes())
    for change in (data[:-1], data + b" ", data[:9] + bytes([data[9] ^ 1]) + data[10:]):
        path.write_bytes(change)
        with pytest.raises(ModelFileError, match="not the file"):
            open_model(tmp_path)
    path.unlink()
    with pytest.raises(ModelFileError, match="cannot be read"):
        open_model(tmp_path)


def test_a_network_that_makes_no_sense_is_refused(tmp_path: Path):
    from .tiny import network, node

    folder(tmp_path, network(node("NoSuchOperator")))
    with pytest.raises(ModelFileError, match="cannot load"):
        open_model(tmp_path)


def test_the_number_of_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    at = folder(tmp_path)
    monkeypatch.setenv("LEXNEXT_MODEL_THREADS", "2")
    assert open_model(at).threads == 2
    assert open_model(at, threads=1).threads == 1
    monkeypatch.setenv("LEXNEXT_MODEL_THREADS", "many")
    with pytest.raises(ValueError, match="whole number"):
        open_model(at)
