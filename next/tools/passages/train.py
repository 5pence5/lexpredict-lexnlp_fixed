"""Train the network of ``lexnext.extractors.passages`` on CUAD.

    python train.py --data train_separate_questions.json --out weights.safetensors

The data is CUAD's official training file, from ``data.zip`` in
https://github.com/TheAtticusProject/cuad. The encoder reads the contract in
windows, and one linear layer says for each token which of the 41 questions it
answers. 45 of the 408 contracts are held out, to choose settings on. Never
choose anything on the official test file.

Six rounds take about four hours on a processor with AMX, and minutes on a
graphics card. Needs ``numpy``, ``torch``, ``transformers`` and ``safetensors``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import AutoModel, AutoTokenizer

from lexnext.extractors.passages import NAMES

WINDOW, STEP = 2048, 1536
HELD_OUT = 45
TOGETHER = 8
"""Windows for one update."""
MARKED = 3.0
"""How much more a marked token counts than one that answers nothing."""


class Marker(nn.Module):
    """An encoder and one linear layer."""

    def __init__(self, encoder: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder, dtype=torch.float32)
        width = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(0.1)
        self.last = nn.Linear(width, len(NAMES))
        nn.init.zeros_(self.last.weight)
        nn.init.constant_(self.last.bias, -5.0)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Return a score for each token and question. The start mark has none."""
        hidden = self.encoder(input_ids=ids[None]).last_hidden_state[0, 1:].float()
        return self.last(self.drop(self.norm(hidden)))


def contracts(path: Path) -> list[dict[str, Any]]:
    """Return the text of each contract, and the places that answer each question."""
    out = []
    for item in json.loads(path.read_text(encoding="utf-8"))["data"]:
        (paragraph,) = item["paragraphs"]
        places = set()
        for question in paragraph["qas"]:
            name = question["id"].split("__")[1]
            start, _, number = name.rpartition("_")  # one question for each answer
            name = start if number.isdigit() else name
            for answer in question["answers"]:
                begin = answer["answer_start"]
                places.add((NAMES.index(name), begin, begin + len(answer["text"])))
        out.append({"id": item["title"], "text": paragraph["context"], "places": sorted(places)})
    return out


def split(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the contracts to train on, and the ones to choose settings on."""
    names = sorted(item["id"] for item in items)
    random.Random(11).shuffle(names)
    held = set(names[:HELD_OUT])
    return [i for i in items if i["id"] not in held], [i for i in items if i["id"] in held]


def windows(items: list[dict[str, Any]], tokenizer: Any) -> list[tuple[list[int], np.ndarray]]:
    """Cut the contracts into windows, each with a table of tokens and questions."""
    out = []
    for item in items:
        read = tokenizer(item["text"], add_special_tokens=False, return_offsets_mapping=True)
        begins, ends = np.array(read.offset_mapping).T
        table = np.zeros((len(begins), len(NAMES)), dtype=np.float32)
        for column, start, end in item["places"]:
            table[(ends > start) & (begins < end), column] = 1
        for at in range(0, max(1, len(begins) - (WINDOW - STEP)), STEP):
            out.append((read.input_ids[at : at + WINDOW], table[at : at + WINDOW]))
    return out


def train(model: Marker, data: list[Any], start: int, args: argparse.Namespace) -> None:
    """Train with a rate that climbs for a tenth of the steps and then falls to zero."""
    plain = [p for n, p in model.named_parameters() if "bias" in n or "norm" in n]
    known = {id(p) for p in [*plain, model.last.weight]}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in known], "lr": args.rate},
        {"params": [p for p in plain if p is not model.last.bias], "lr": args.rate},
        {"params": [model.last.weight, model.last.bias], "lr": args.rate * 10},
    ]
    for group, decay in zip(groups, (0.01, 0.0, 0.0), strict=True):
        group["weight_decay"] = decay
        group["most"] = group["lr"]
    optimizer = torch.optim.AdamW(groups)
    device = next(model.parameters()).device
    weight = torch.full((len(NAMES),), MARKED, device=device)
    total, step, lost = args.rounds * len(data), 0, 0.0
    for number in range(args.rounds):
        order = list(range(len(data)))
        random.Random(args.seed * 77 + number).shuffle(order)
        for index in order:
            ids, table = data[index]
            with torch.autocast(device.type, torch.bfloat16):
                scores = model(torch.tensor([start, *ids], device=device))
            wanted = torch.from_numpy(table).to(device)
            loss = binary_cross_entropy_with_logits(
                scores.float(), wanted, pos_weight=weight, reduction="sum"
            )
            (loss / 300 / TOGETHER).backward()
            step, lost = step + 1, lost + loss.item() / 300
            if step % TOGETHER == 0 or step == total:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                share = min(1.0, (step + 1) / (0.1 * total)) * (total - step) / total
                for group in optimizer.param_groups:
                    group["lr"] = group["most"] * share
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                print(f"round {number + 1}, step {step} of {total}, loss {lost / 200:.2f}")
                lost = 0.0


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Train the network for passages on CUAD.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--first", type=int, help="use only this many windows, to try the script")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    data = windows(split(contracts(args.data))[0], tokenizer)[: args.first]
    model = Marker(args.encoder).to("cuda" if torch.cuda.is_available() else "cpu").train()
    train(model, data, tokenizer.cls_token_id, args)
    weights = {name: value.cpu().contiguous() for name, value in model.state_dict().items()}
    save_file(weights, args.out)


if __name__ == "__main__":
    main()
