# SPDX-License-Identifier: MIT
"""Train the model that points at the end of a contract, and write its folder.

    python tools/keyfacts/train_pointer.py contracts.jsonl --out FOLDER

Each line of the file is a contract: ``text``, and ``end``, a list of the places
(``[start, end]``) that state the end. With ``"none": true``, somebody checked that
the contract states no end. An empty list without it means that nobody knows, and
then the contract is only used to pick likely sentences.

First a table of phrases learns to score every sentence. Then an encoder learns
to choose among the likeliest ones, or to say that none is right. The likely
sentences of a contract come from a table that did not learn from it.
Takes about 40 minutes for 500 contracts on four cores. Needs torch,
transformers, scikit-learn, safetensors, onnx and onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file, save_file
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from torch import nn
from transformers import AutoModel, AutoTokenizer
from transformers.utils import cached_file

from lexnext import Document, extract
from lexnext.extractors.keyfacts.pointer import BUCKETS, LIKELY, phrases, single_spaced, windows
from lexnext.structure import sentences

LONGEST = 1024
SHIFT = 2.0
"""Added to every score. Chosen on contracts outside the training, so that zero is a fair limit."""
STEP = 4
"""How many contracts the encoder reads before it changes."""


@dataclass
class Contract:
    """A contract with its sentences, and which of them state the end."""

    text: str
    spans: list[Any]
    right: np.ndarray
    ruled: np.ndarray
    none: bool
    likely: list[int]


def read(path: Path) -> list[Contract]:
    """Read the contracts and cut them into sentences."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = row["text"]
        spans = list(sentences(Document(text)))
        found = extract(text, locale="en", kinds={"contract.end"})
        ruled = [any(e.start < s.end and s.start < e.end for e in found) for s in spans]
        right = [any(_same(s, a, b) for a, b in row["end"]) for s in spans]
        none = bool(row.get("none"))
        out.append(Contract(text, spans, np.array(right), np.array(ruled), none, []))
    return out


def _same(sentence: Any, start: int, end: int) -> bool:
    shared = min(sentence.end, end) - max(sentence.start, start)
    return shared >= min(25, (end - start) / 2) and shared > 0


def table(contracts: list[Contract]) -> tuple[np.ndarray, float]:
    """Train the table of phrases, and set the likely sentences of each contract."""
    ids: list[int] = []
    ends, weights, right, owner = [0], [], [], []
    for number, contract in enumerate(contracts):
        before = ""
        for s, good in zip(contract.spans, contract.right, strict=True):
            words = single_spaced(contract.text[s.start : s.end])
            row = phrases(words, before, s.start / len(contract.text))
            before = words
            ids += row
            weights += [max(1, len(row)) ** -0.5] * len(row)
            ends.append(len(ids))
            right.append(good)
            owner.append(number)
    x = csr_matrix((weights, ids, ends), shape=(len(right), BUCKETS))
    y, of = np.array(right), np.array(owner)
    known = np.array([contracts[i].none or contracts[i].right.any() for i in owner])

    def fit(rows: np.ndarray) -> LogisticRegression:
        model = LogisticRegression(C=30, class_weight={0: 1, 1: 4}, max_iter=400)
        return model.fit(x[rows], y[rows])

    scores = np.zeros(len(y))
    for half in (0, 1):
        scores[of % 2 == half] = fit(known & (of % 2 != half)).decision_function(x[of % 2 == half])
    for number, contract in enumerate(contracts):
        order = np.argsort(-scores[of == number], kind="stable")[:LIKELY]
        contract.likely = sorted({*order.tolist(), *np.flatnonzero(contract.ruled).tolist()})
    final = fit(known)
    return np.asarray(final.coef_[0], dtype="float32"), float(final.intercept_[0])


class Chooser(nn.Module):
    """The encoder, a score for each sentence, and one for "none of them"."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32)
        width = 2 * self.encoder.config.hidden_size
        self.norm, self.drop = nn.LayerNorm(width), nn.Dropout(0.1)
        self.score, self.none = nn.Linear(width, 1), nn.Parameter(torch.zeros(1))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Return a score for each row. Above zero, it beats "none of them"."""
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        mean = (hidden * own[..., None]).sum(1) / own.sum(1, keepdim=True).clamp(min=1)
        both = torch.cat([hidden[:, 0], mean], 1)
        return self.score(self.drop(self.norm(both)))[:, 0] - self.none


def fit(model: Chooser, rows: list[tuple[Any, ...]], rounds: int) -> None:
    """Train the encoder and the scores."""
    groups = [
        {"params": list(model.encoder.parameters()), "lr": 3e-5},
        {"params": [*model.norm.parameters(), *model.score.parameters(), model.none], "lr": 5e-4},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = rounds * len(rows) // STEP
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: min(1, (n + 1) / (0.1 * steps)) * max(0.0, 1 - n / steps)
    )
    model.train()
    for _ in range(rounds):
        random.shuffle(rows)
        for number, (ids, mask, own, right) in enumerate(rows, 1):
            with torch.autocast("cpu", torch.bfloat16):
                scores = model(ids, mask, own)
            chances = torch.log_softmax(torch.cat([scores.float(), torch.zeros(1)]), 0)
            loss = -(torch.logsumexp(chances[:-1][right], 0) if right.any() else chances[-1])
            loss = loss + 0.3 * nn.functional.binary_cross_entropy_with_logits(
                scores.float(), right.float(), pos_weight=torch.tensor(3.0)
            )
            (loss / STEP).backward()
            if number % STEP == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                plan.step()
                optimizer.zero_grad(set_to_none=True)
    model.eval()


def rows_of(contracts: list[Contract], tokenizer: Any) -> list[tuple[Any, ...]]:
    """Return the likely sentences of each contract as the encoder reads them."""

    def tokens(text: str) -> list[int]:
        return list(tokenizer(single_spaced(text), add_special_tokens=False).input_ids)

    marks = (tokenizer.cls_token_id, tokenizer.sep_token_id)
    out = []
    for contract in contracts:
        right = torch.tensor(contract.right[contract.likely])
        if not (right.any() or contract.none):
            continue
        spans = [contract.spans[i] for i in contract.likely]
        found = list(windows(contract.text, spans, tokens, marks))
        shape = (len(found), max(len(ids) for ids, _, _ in found))
        ids = torch.full(shape, tokenizer.pad_token_id)
        mask, own = torch.zeros(shape, dtype=torch.long), torch.zeros(shape)
        for i, (row, start, end) in enumerate(found):
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
            own[i, start:end] = 1
        out.append((ids, mask, own, right))
    return out


def network(
    path: Path, nodes: Sequence[Any], given: Any, found: Any, **tensors: np.ndarray
) -> None:
    """Write a small network."""
    made = [numpy_helper.from_array(np.ascontiguousarray(t), n) for n, t in tensors.items()]
    info = helper.make_tensor_value_info
    graph = helper.make_graph(list(nodes), path.stem, [info(*given)], [info(*found)], made)
    sets = [helper.make_opsetid("", 18)]
    onnx.save(helper.make_model(graph, opset_imports=sets, ir_version=10), path)


def pack(
    first: tuple[np.ndarray, float],
    model: Chooser,
    name: str,
    samples: list[str],
    out: Path,
    version: str,
) -> None:
    """Write the model folder."""
    node, kind = helper.make_node, TensorProto
    phrase_table, constant = first
    scale = np.float32(np.abs(phrase_table).max() / 127)
    network(
        out / "words.onnx",
        [
            node("Gather", ["table", "ids"], ["whole"]),
            node("Cast", ["whole"], ["rows"], to=kind.FLOAT),
            node("Mul", ["rows", "scale"], ["scaled"]),
            node("ReduceSum", ["scaled"], ["score"], keepdims=0),
        ],
        ("ids", kind.INT64, ["phrases"]),
        ("score", kind.FLOAT, []),
        table=np.round(phrase_table / scale).astype("int8"),
        scale=np.asarray(scale),
    )
    part = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    network(
        out / "points.onnx",
        [
            node("LayerNormalization", ["means", "norm", "norm_plus"], ["a"], axis=-1),
            node("MatMul", ["a", "weight"], ["b"]),
            node("Add", ["b", "plus"], ["scores"]),
        ],
        ("means", kind.FLOAT, ["texts", part["norm.weight"].size]),
        ("scores", kind.FLOAT, ["texts", 1]),
        norm=part["norm.weight"],
        norm_plus=part["norm.bias"],
        weight=part["score.weight"].T,
        plus=part["score.bias"] - part["none"] + np.float32(constant + SHIFT),
    )
    config, tokenizer = (cached_file(name, n) for n in ("config.json", "tokenizer.json"))
    shutil.copyfile(tokenizer, out / "tokenizer.json")
    with tempfile.TemporaryDirectory() as folder:
        weights = Path(folder) / "encoder.safetensors"
        save_file({k: v.contiguous() for k, v in model.encoder.state_dict().items()}, weights)
        places = [Path(folder) / f"{i}.txt" for i in range(len(samples))]
        for place, text in zip(places, samples, strict=True):
            place.write_text(text[:1500], encoding="utf-8")
        shrink = [weights, config, out / "encoder.onnx", "--tokenizer", tokenizer]
        shrink += ["--max-tokens", LONGEST, "--sample", *places]
        about = [out, "--id", "contract-end", "--version", version, "--max-tokens", LONGEST]
        about += ["--licence", "MIT", "--base", name]
        for tool, words in (("shrink", shrink), ("pack", about)):
            command = [sys.executable, "-m", f"lexnext.models.tools.{tool}", *map(str, words)]
            subprocess.run(command, check=True)


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contracts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--start", type=Path, help="encoder weights (safetensors) to start from")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--version", default="1.0.0")
    options = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    options.out.mkdir(parents=True, exist_ok=True)
    contracts = read(options.contracts)
    first = table(contracts)
    model = Chooser(options.encoder)
    if options.start:
        model.encoder.load_state_dict(load_file(options.start))
    fit(model, rows_of(contracts, AutoTokenizer.from_pretrained(options.encoder)), options.rounds)
    samples = [contract.text for contract in contracts[:12]]
    pack(first, model, options.encoder, samples, options.out, options.version)


if __name__ == "__main__":
    main()
