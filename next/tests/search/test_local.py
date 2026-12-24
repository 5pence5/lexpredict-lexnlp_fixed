import json
import subprocess
import sys

import pytest

from lexnext.models import ModelUnavailableError
from lexnext.search import ClauseSearch
from lexnext.search.local import LONGEST, LocalRanker
from tests.models.tiny import VOCABULARY, tokenizer


def test_a_missing_folder_is_an_error(tmp_path):
    with pytest.raises(ModelUnavailableError):
        LocalRanker(tmp_path / "none")


def test_the_model_in_the_package_answers(monkeypatch, tmp_path):
    for package in ("numpy", "onnxruntime", "tokenizers"):
        pytest.importorskip(package)
    monkeypatch.setenv("LEXNEXT_MODELS", str(tmp_path))  # holds no model of this name
    right = "Either party may terminate this Agreement on thirty days' written notice."
    wrong = "The Supplier shall deliver the Goods in blue boxes."
    good, bad = LocalRanker().scores("Can we get out of this early?", [right, wrong])
    assert good > bad + 1


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny re-ranker with random weights, in the layout of Sentence Transformers."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    save = pytest.importorskip("safetensors.numpy").save_file
    from tests.models.test_shrink import CONFIG, weights

    make = np.random.default_rng(1).normal
    at = tmp_path_factory.mktemp("trained")
    encoder = {k.removeprefix("enc."): v for k, v in weights().items() if k.startswith("enc.")}
    save(encoder, at / "model.safetensors")
    ropes = {"full_attention": 160000.0, "sliding_attention": 10000.0}
    config = {k: v for k, v in CONFIG.items() if "rope" not in k}
    config["rope_parameters"] = {k: {"rope_theta": v} for k, v in ropes.items()}
    (at / "config.json").write_text(json.dumps(config))
    (at / "tokenizer.json").write_text(tokenizer())
    heads = {
        "2_Dense": {"linear.weight": make(0, 1, (32, 32))},
        "3_LayerNorm": {"norm.weight": np.ones(32), "norm.bias": np.zeros(32)},
        "4_Dense": {"linear.weight": make(0, 1, (1, 32)), "linear.bias": np.ones(1)},
    }
    modules = [{"type": "x.Transformer", "path": ""}, {"type": "x.Pooling", "path": "1_Pooling"}]
    for path, values in heads.items():
        (at / path).mkdir()
        save({k: v.astype("float32") for k, v in values.items()}, at / path / "model.safetensors")
        modules.append({"type": f"x.{path[2:]}", "path": path})
    (at / "modules.json").write_text(json.dumps(modules))
    out = at / "out"
    command = [sys.executable, "-m", "lexnext.search.tools.pack_ranker", str(at), str(out)]
    command += ["--version", "1.0.0", "--licence", "MIT", "--base", "none", "--full"]
    subprocess.run(command, check=True, capture_output=True)
    return out


def test_a_packed_model_ranks(trained):
    ranker = LocalRanker(trained, threads=1)
    passages = ["the tenant shall pay", "pay", "the the the", "tenant " * (2 * LONGEST), ""]
    together = ranker.scores("the tenant", passages)
    assert len(set(together)) == len(passages)
    assert together == [ranker.scores("the tenant", [p])[0] for p in passages]
    assert ranker.scores("pay", ["the tenant"]) != ranker.scores("shall", ["the tenant"])
    assert ranker.scores(" ".join(VOCABULARY[3:7] * LONGEST), ["pay"])
    assert ranker.fingerprint
    assert "clause-search" in repr(ranker)


def test_search_with_a_packed_model(trained):
    text = "1. Rent. The tenant shall pay.\n\n2. Pets. The tenant shall not keep dogs here."
    hits = ClauseSearch(LocalRanker(trained)).search(text, "tenant pay")
    assert {text[h.span.start] for h in hits} == {"1", "2"}
