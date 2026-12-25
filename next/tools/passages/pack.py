"""Write the model folder for ``lexnext.extractors.passages`` from what ``train.py`` saves.

    python pack.py weights.safetensors OUT --version 1.0.0 --sample contract.txt

Needs ``torch``, ``transformers``, ``safetensors``, ``onnx`` and ``onnxruntime``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file
from transformers.utils import cached_file

from lexnext.extractors.passages import NAMES
from lexnext.models.tools.pack import write_manifest

LONGEST = 2050
"""A window of 2,048 tokens and two marks."""


def marks(weights: dict[str, Any]) -> Any:
    """Return the small network that gives each token a score for each question."""
    tensors = {
        "norm.weight": weights["norm.weight"],
        "norm.bias": weights["norm.bias"],
        "last.weight": weights["last.weight"].T,
        "last.bias": weights["last.bias"],
    }
    made = [
        numpy_helper.from_array(tensor.astype("float32").copy(order="C"), name)
        for name, tensor in tensors.items()
    ]
    nodes = [
        helper.make_node(
            "LayerNormalization",
            ["hidden", "norm.weight", "norm.bias"],
            ["a"],
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node("MatMul", ["a", "last.weight"], ["b"]),
        helper.make_node("Add", ["b", "last.bias"], ["c"]),
        helper.make_node("Sigmoid", ["c"], ["marks"]),
    ]
    width, count = tensors["last.weight"].shape
    info, kind = helper.make_tensor_value_info, TensorProto.FLOAT
    graph = helper.make_graph(
        nodes,
        "marks",
        [info("hidden", kind, ["tokens", width])],
        [info("marks", kind, ["tokens", count])],
        made,
    )
    versions = [helper.make_opsetid("", 18)]
    return helper.make_model(graph, opset_imports=versions, ir_version=10)


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Make the model folder for passages.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--encoder", default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--version", required=True)
    parser.add_argument("--sample", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached_file(args.encoder, "tokenizer.json"), args.out / "tokenizer.json")
    onnx.save(marks(load_file(args.weights)), args.out / "marks.onnx")
    command: list[object] = [sys.executable, "-m", "lexnext.models.tools.shrink", args.weights]
    command += [cached_file(args.encoder, "config.json"), args.out / "encoder.onnx"]
    command += ["--prefix", "encoder.", "--max-tokens", LONGEST]
    command += ["--tokenizer", args.out / "tokenizer.json", "--sample", *args.sample]
    subprocess.run([str(word) for word in command], check=True)
    manifest = write_manifest(
        args.out,
        name="contract-passages",
        version=args.version,
        max_tokens=LONGEST,
        licence="MIT",
        base=args.encoder,
        labels={"marks": list(NAMES)},
    )
    print(json.dumps({role: file.size for role, file in manifest.files.items()}))


if __name__ == "__main__":
    main()
