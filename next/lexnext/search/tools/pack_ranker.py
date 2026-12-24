# SPDX-License-Identifier: MIT
"""Turn a trained Ettin re-ranker from Sentence Transformers into a model folder.

    python -m lexnext.search.tools.pack_ranker TRAINED OUT --version 1.0.0 \
        --licence Apache-2.0 --base cross-encoder/ettin-reranker-32m-v1 --sample contract.txt

Needs ``numpy``, ``onnx``, ``onnxruntime``, ``safetensors`` and ``tokenizers``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from lexnext.models.tools.pack import write_manifest
from lexnext.search.local import LONGEST, NAME


def parts(trained: Path) -> list[tuple[str, dict[str, Any]]]:
    """Return the kind and the weights of each module after the encoder and the pooling."""
    load = import_module("safetensors.numpy").load_file
    modules = json.loads((trained / "modules.json").read_text(encoding="utf-8"))
    kinds = [module["type"].rsplit(".", 1)[-1] for module in modules]
    if kinds != ["Transformer", "Pooling", "Dense", "LayerNorm", "Dense"]:
        raise ValueError(f"This is not an Ettin re-ranker: {kinds}")
    return [
        (kind, load(trained / module["path"] / "model.safetensors"))
        for kind, module in zip(kinds[2:], modules[2:], strict=True)
    ]


def head(trained: Path) -> Any:
    """Return the small network that turns the first token into a score."""
    onnx = import_module("onnx")
    (_, first), (_, norm), (_, last) = parts(trained)
    constants = {
        "first.weight": first["linear.weight"].T,
        "norm.weight": norm["norm.weight"],
        "norm.bias": norm["norm.bias"],
        "last.weight": last["linear.weight"].T,
        "last.bias": last["linear.bias"],
    }
    node = onnx.helper.make_node
    nodes = [
        node("MatMul", ["first", "first.weight"], ["a"]),
        node("Gelu", ["a"], ["b"]),
        node("LayerNormalization", ["b", "norm.weight", "norm.bias"], ["c"], axis=-1, epsilon=1e-5),
        node("MatMul", ["c", "last.weight"], ["d"]),
        node("Add", ["d", "last.bias"], ["score"]),
    ]
    info, kind = onnx.helper.make_tensor_value_info, onnx.TensorProto.FLOAT
    width = first["linear.weight"].shape[1]
    graph = onnx.helper.make_graph(
        nodes,
        "head",
        [info("first", kind, [1, width])],
        [info("score", kind, [1, 1])],
        [
            onnx.numpy_helper.from_array(value.astype("float32").copy(order="C"), name)
            for name, value in constants.items()
        ],
    )
    versions = [onnx.helper.make_opsetid("", 20)]
    return onnx.helper.make_model(graph, opset_imports=versions, ir_version=10)


def config(trained: Path) -> dict[str, Any]:
    """Return the settings of the encoder, with the names that ``shrink`` knows."""
    out: dict[str, Any] = json.loads((trained / "config.json").read_text(encoding="utf-8"))
    ropes = out.get("rope_parameters")
    if ropes:  # Transformers 5 keeps them in one place
        out["global_rope_theta"] = ropes["full_attention"]["rope_theta"]
        out["local_rope_theta"] = ropes["sliding_attention"]["rope_theta"]
    return out


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Make the model folder for clause search.")
    parser.add_argument("trained", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--licence", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--sample", type=Path, nargs="*", default=[])
    parser.add_argument("--full", action="store_true", help="do not round anything")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.trained / "tokenizer.json", args.out / "tokenizer.json")
    import_module("onnx").save(head(args.trained), args.out / "head.onnx")
    settings = args.out / "config.json"
    settings.write_text(json.dumps(config(args.trained)), encoding="utf-8")
    command: list[str | Path] = [sys.executable, "-m", "lexnext.models.tools.shrink"]
    command += [args.trained / "model.safetensors", settings]
    command += [args.out / "encoder.onnx", "--max-tokens", str(LONGEST)]
    command += ["--tokenizer", args.trained / "tokenizer.json"]
    command += ["--sample", *args.sample] if args.sample else []
    command += ["--full"] if args.full else []
    subprocess.run([str(word) for word in command], check=True)
    settings.unlink()
    manifest = write_manifest(
        args.out,
        name=NAME,
        version=args.version,
        max_tokens=LONGEST,
        licence=args.licence,
        base=args.base,
        labels={"score": ["needed"]},
    )
    size = sum(file.size for file in manifest.files.values())
    print(f"{args.out}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
