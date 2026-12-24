"""Train the optional neural network, and write its model folder.

    python network.py --clauses clauses.jsonl --readers readers.jsonl --experts experts.jsonl
        --encoder jhu-clsp/ettin-encoder-68m --out FOLDER

It learns from the headings of drafters first. Then it learns from the clauses
labelled by reading, and from the passages that lawyers marked in CUAD. For a
passage, only the marked types count, because nobody judged the others.

Three networks are trained: ``all`` is the model, and ``0`` and ``1`` each leave
out half of the contracts. Those two are for choosing thresholds and measuring
confidence. This takes about four hours on four cores.

``--pack all.safetensors`` skips the training and writes the model folder:
``encoder.onnx``, ``types.onnx``, ``tokenizer.json`` and ``model.json``.
Needs torch, transformers, safetensors and onnx.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import onnx
import teach
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.utils import cached_file

LONGEST = 1024


def head(weights: dict[str, Any], out: Path) -> None:
    """Write the part after the average as its own small network."""
    tensors = {
        "dense": weights["dense.weight"].T,
        "dense_plus": weights["dense.bias"],
        "norm": weights["norm.weight"],
        "norm_plus": weights["norm.bias"],
        "weight": weights["weight"].T,
        "plus": weights["bias"],
    }
    nodes = [
        helper.make_node("MatMul", ["means", "dense"], ["a"]),
        helper.make_node("Add", ["a", "dense_plus"], ["b"]),
        helper.make_node("Gelu", ["b"], ["c"], domain="com.microsoft"),
        helper.make_node("LayerNormalization", ["c", "norm", "norm_plus"], ["d"], axis=-1),
        helper.make_node("MatMul", ["d", "weight"], ["e"]),
        helper.make_node("Add", ["e", "plus"], ["types"]),
    ]
    graph = helper.make_graph(
        nodes,
        "types",
        [helper.make_tensor_value_info("means", TensorProto.FLOAT, ["texts", None])],
        [helper.make_tensor_value_info("types", TensorProto.FLOAT, ["texts", len(teach.KINDS)])],
        [
            numpy_helper.from_array(t.float().contiguous().numpy().copy(), name)
            for name, t in tensors.items()
        ],
    )
    sets = [helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)]
    onnx.save(helper.make_model(graph, opset_imports=sets, ir_version=10), out)


def pack(weights: Path, encoder: str, samples: list[Path], folder: Path, version: str) -> None:
    """Write the model folder."""
    folder.mkdir(parents=True, exist_ok=True)
    head(load_file(weights), folder / "types.onnx")
    config, tokenizer = (cached_file(encoder, n) for n in ("config.json", "tokenizer.json"))
    shutil.copyfile(tokenizer, folder / "tokenizer.json")
    tools = [sys.executable, "-m", "lexnext.models.tools"]
    shrink = [weights, config, folder / "encoder.onnx", "--prefix", "encoder.", "--tokenizer"]
    shrink += [tokenizer, "--max-tokens", LONGEST, "--sample", *samples]
    about = [folder, "--id", "clause-types", "--version", version, "--max-tokens", LONGEST]
    about += ["--licence", "MIT", "--base", encoder, "--labels", f"types={','.join(teach.KINDS)}"]
    for name, words in (("shrink", shrink), ("pack", about)):
        command = [*tools[:-1], f"{tools[-1]}.{name}", *map(str, words)]
        subprocess.run(command, check=True)


def train(options: argparse.Namespace) -> None:
    """Train the three networks."""
    random.seed(1)
    torch.manual_seed(1)
    tokenizer = AutoTokenizer.from_pretrained(options.encoder)
    filler = tokenizer.pad_token_id

    def pieces(rows: list[teach.Row]) -> list[list[int]]:
        texts = [" ".join(row["text"].split()) for row in rows]
        cut = tokenizer(texts, truncation=True, max_length=teach.LONGEST)
        return list(cut["input_ids"])

    def load(path: Path) -> list[teach.Row]:
        with path.open(encoding="utf-8") as lines:
            return [json.loads(line) for line in lines]

    first = teach.sample([row for row in load(options.clauses) if row["part"] == "train"])
    start = teach.Network(options.encoder)
    kinds = [row["types"] for row in first]
    teach.fit(start, pieces(first), kinds, filler=filler, rounds=1, size=32, rate=1.5e-4)
    readers = load(options.readers)
    read = {" ".join(row["text"].split()) for row in readers}
    experts = [
        row
        for row in load(options.experts)
        if row["yes"] and " ".join(row["text"].split()) not in read
    ]
    rows = [*((row, None) for row in readers), *((row, row["yes"] + row["no"]) for row in experts)]
    for name in ("0", "1", "all"):
        some = [r for r in rows if str(zlib.crc32(r[0]["group"].encode()) % 2) != name]
        network = copy.deepcopy(start)
        teach.fit(
            network,
            pieces([row for row, _ in some]),
            [row["yes"] for row, _ in some],
            filler=filler,
            rounds=3,
            size=16,
            rate=5e-5,
            known=[known for _, known in some],
        )
        save_file(network.state_dict(), options.out / f"{name}.safetensors")


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clauses", "readers", "experts", "pack"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="jhu-clsp/ettin-encoder-68m")
    parser.add_argument("--sample", type=Path, nargs="*", default=[], help="contracts as text")
    parser.add_argument("--version", default="1.0.0")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    if options.pack:
        pack(options.pack, options.encoder, options.sample, options.out, options.version)
    else:
        train(options)


if __name__ == "__main__":
    main()
