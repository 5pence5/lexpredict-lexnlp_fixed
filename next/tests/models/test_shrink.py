# SPDX-License-Identifier: MIT
"""The shrinking tool, on a tiny encoder with random weights."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
runtime = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
save_file = pytest.importorskip("safetensors.numpy").save_file

CONFIG = {
    "model_type": "modernbert",
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 3,
    "global_attn_every_n_layers": 3,
    "local_attention": 8,
    "global_rope_theta": 160000.0,
    "local_rope_theta": 10000.0,
}


def weights() -> dict[str, object]:
    make = np.random.default_rng(0).normal
    shapes = {"embeddings.tok_embeddings": (50, 32), "embeddings.norm": (32,), "final_norm": (32,)}
    for i in range(3):
        at = f"layers.{i}."
        shapes |= {f"{at}attn.Wqkv": (96, 32), f"{at}attn.Wo": (32, 32), f"{at}mlp_norm": (32,)}
        shapes |= {f"{at}mlp.Wi": (96, 32), f"{at}mlp.Wo": (32, 48)}
        shapes |= {f"{at}attn_norm": (32,)} if i else {}
    out = {f"enc.{k}.weight": make(0, 0.2, v).astype("float32") for k, v in shapes.items()}
    out |= {"head.weight": make(0, 0.2, (4, 32)).astype("float32"), "head.bias": np.ones(4, "f")}
    return out | {"style.weight": make(0, 0.2, (2, 32)).astype("float32")}


def norm(x, w):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * w


def turn(x, theta):
    n, size = x.shape[1:]
    angle = np.outer(np.arange(n), 1 / theta ** (np.arange(0, size, 2) / size))
    cos, sin = (np.concatenate([f(angle)] * 2, -1) for f in (np.cos, np.sin))
    a, b = np.split(x, 2, -1)
    return x * cos + np.concatenate([-b, a], -1) * sin


def plain(w, ids):
    """The same network, written the slow and obvious way."""
    from math import erf

    gelu = np.vectorize(lambda v: v * 0.5 * (1 + erf(v / 2**0.5)))
    get = lambda name: w[f"enc.{name}.weight"].astype("float64")  # noqa: E731
    x, n = norm(get("embeddings.tok_embeddings")[ids], get("embeddings.norm")), len(ids)
    far = np.abs(np.arange(n)[:, None] - np.arange(n)) > 4
    for i in range(3):
        at = f"layers.{i}."
        y = norm(x, get(f"{at}attn_norm")) if i else x
        joined = (y @ get(f"{at}attn.Wqkv").T).reshape(n, 3, 2, 16).transpose(1, 2, 0, 3)
        q, k = (turn(z, 10000.0 if i else 160000.0) for z in joined[:2])
        score = q @ k.transpose(0, 2, 1) / 4 - (1e9 * far if i else 0)
        score = np.exp(score - score.max(-1, keepdims=True))
        y = score / score.sum(-1, keepdims=True) @ joined[2]
        x = x + y.transpose(1, 0, 2).reshape(n, 32) @ get(f"{at}attn.Wo").T
        gate, value = np.split(norm(x, get(f"{at}mlp_norm")) @ get(f"{at}mlp.Wi").T, 2, -1)
        x = x + (gelu(gate) * value) @ get(f"{at}mlp.Wo").T
    return norm(x, get("final_norm")) + w["style.weight"][1]


@pytest.mark.parametrize("full", [True, False])
def test_the_file_gives_the_same_numbers(tmp_path: Path, full: bool):
    w = weights()
    save_file(w, tmp_path / "w.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    command = [sys.executable, "-m", "lexnext.models.tools.shrink"]
    command += [str(tmp_path / name) for name in ("w.safetensors", "config.json", "out.onnx")]
    command += ["--prefix", "enc.", "--head", "kinds=head:softmax", "--add", "style.weight:1"]
    subprocess.run([*command, *(["--full"] if full else [])], check=True, capture_output=True)
    session = runtime.InferenceSession(str(tmp_path / "out.onnx"))
    for n in (1, 5, 63, 64, 65, 130, 300):
        ids = np.random.default_rng(n).integers(0, 50, n)
        hidden, kinds = session.run(["hidden", "kinds"], {"ids": ids[None]})
        want = plain(w, ids)
        assert np.abs(hidden[0] - want).max() < (1e-3 if full else 0.5)
        out = np.exp(want @ w["head.weight"].T + 1)
        assert np.abs(kinds[0] - out / out.sum(-1, keepdims=True)).max() < (1e-4 if full else 0.1)
