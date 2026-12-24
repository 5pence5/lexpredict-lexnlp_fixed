"""Label many clauses with a small neural network, to teach the word model.

    python teach.py --clauses clauses.jsonl --readers readers.jsonl
        --encoder jhu-clsp/ettin-encoder-17m --out taught.jsonl

The network first learns from the headings of drafters, then from the clauses
labelled by reading. It then labels a quarter of the drafters' clauses, except
those from contracts that the readers saw. Nothing of the network is shipped.

Three networks are trained: ``all``, and ``0`` and ``1``, which each leave out
half of the contracts that readers labelled. ``train.py`` uses each for the word
model that leaves out the same half, so that calibration stays honest.

Needs torch, transformers and safetensors. Takes about 90 minutes on four cores.
The output holds real contract text: do not commit it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from lexnext.extractors.clauses.taxonomy import TYPES

KINDS = list(TYPES)
LONGEST = 256  # word pieces
PER_TYPE = 400  # clauses of each type that the first stage reads
YES, UNSURE = 0.5, (0.25, 0.6)
Row = dict[str, Any]


class Network(torch.nn.Module):
    """An encoder, the average of its output, and one yes or no for each type."""

    def __init__(self, encoder: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder)
        size = self.encoder.config.hidden_size
        self.dense = torch.nn.Linear(size, size)
        self.norm = torch.nn.LayerNorm(size)
        self.weight = torch.nn.Parameter(torch.randn(len(KINDS), size) * 0.02)
        self.bias = torch.nn.Parameter(torch.full((len(KINDS),), -4.0))

    def forward(self, pieces: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return one score for each text and type."""
        hidden = self.encoder(input_ids=pieces, attention_mask=mask).last_hidden_state
        wide = mask[:, :, None].to(hidden.dtype)
        mean = (hidden * wide).sum(1) / wide.sum(1)
        return self.norm(torch.nn.functional.gelu(self.dense(mean))) @ self.weight.T + self.bias


def pad(rows: list[list[int]], filler: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the rows as one table, and a table with 1 where it is not filler."""
    width = max(map(len, rows))
    pieces = torch.full((len(rows), width), filler)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        pieces[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return pieces, mask


def batches(texts: list[list[int]], size: int) -> list[list[int]]:
    """Shuffle the texts into batches of similar length."""
    order = random.sample(range(len(texts)), len(texts))
    found = []
    for i in range(0, len(order), size * 50):
        part = sorted(order[i : i + size * 50], key=lambda j: len(texts[j]))
        found += [part[k : k + size] for k in range(0, len(part), size)]
    random.shuffle(found)
    return found


def fit(
    network: Network,
    texts: list[list[int]],
    kinds: list[list[str]],
    *,
    filler: int,
    rounds: int,
    size: int,
    rate: float,
    known: list[list[str] | None] | None = None,
) -> None:
    """Train the network in place.

    ``known`` gives the types that were judged for each text, or None for all of
    them. The network learns nothing from the others.
    """
    wanted = torch.zeros(len(texts), len(KINDS))
    for i, names in enumerate(kinds):
        for name in names:
            wanted[i, KINDS.index(name)] = 1
    counts = torch.ones_like(wanted)
    for i, names in enumerate(known or []):
        if names is not None:
            counts[i] = 0
            for name in names:
                counts[i, KINDS.index(name)] = 1
    wide = [p for p in network.parameters() if p.ndim > 1]
    thin = [p for p in network.parameters() if p.ndim < 2]
    groups = [{"params": wide, "weight_decay": 0.01}, {"params": thin, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=rate)
    steps = rounds * math.ceil(len(texts) / size)
    warm = max(1, int(0.06 * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm)))
    )
    network.train()
    for _ in range(rounds):
        for batch in batches(texts, size):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                scores = network(*pad([texts[i] for i in batch], filler))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                scores.float(), wanted[batch], reduction="none"
            )
            (loss * counts[batch]).sum(1).mean().backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()


def chances(network: Network, texts: list[list[int]], filler: int) -> torch.Tensor:
    """Return the chance of each type for each text."""
    network.eval()
    found = torch.zeros(len(texts), len(KINDS))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(order), 64):
            batch = order[i : i + 64]
            scores = network(*pad([texts[j] for j in batch], filler))
            found[batch] = scores.float().sigmoid()
    return found


def sample(rows: list[Row]) -> list[Row]:
    """Choose clauses for the first stage, with rare types as often as common ones."""
    pools: dict[str, list[int]] = defaultdict(list)
    seen: Counter[str] = Counter()
    for i, row in enumerate(rows):
        for name in row["types"] or ["none"]:
            seen[name] += 1
            most = PER_TYPE * (6 if name == "none" else 1)
            if len(pools[name]) < most:
                pools[name].append(i)
            elif random.random() < most / seen[name]:
                pools[name][random.randrange(most)] = i
    return [rows[i] for i in sorted({i for pool in pools.values() for i in pool})]


def main() -> None:
    """Train the three networks and write the labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clauses", "readers", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--encoder", default="jhu-clsp/ettin-encoder-17m")
    options = parser.parse_args()
    random.seed(1)
    torch.manual_seed(1)

    tokenizer = AutoTokenizer.from_pretrained(options.encoder)
    filler = tokenizer.pad_token_id

    def pieces(rows: list[Row]) -> list[list[int]]:
        texts = [" ".join(row["text"].split()) for row in rows]
        found: list[list[int]] = tokenizer(texts, truncation=True, max_length=LONGEST)["input_ids"]
        return found

    rows = [json.loads(line) for line in options.clauses.open(encoding="utf-8")]
    readers = [json.loads(line) for line in options.readers.open(encoding="utf-8")]
    read = {row["group"] for row in readers}
    quarter = [r for r in rows[::4] if r["part"] == "train" and r["group"] not in read]
    first = sample(rows)
    del rows

    start = Network(options.encoder)
    kinds = [row["types"] for row in first]
    fit(start, pieces(first), kinds, filler=filler, rounds=1, size=32, rate=3e-4)
    texts = pieces(quarter)
    yes: list[dict[str, list[str]]] = [{} for _ in quarter]
    unsure: list[dict[str, list[str]]] = [{} for _ in quarter]
    for name in ("all", "0", "1"):
        some = [r for r in readers if str(zlib.crc32(r["group"].encode()) % 2) != name]
        network = copy.deepcopy(start)
        kinds = [row["yes"] for row in some]
        fit(network, pieces(some), kinds, filler=filler, rounds=4, size=16, rate=1e-4)
        chance = chances(network, texts, filler)
        for table, chosen in (
            (yes, chance > YES),
            (unsure, (chance >= UNSURE[0]) & (chance <= UNSURE[1])),
        ):
            for row, line in zip(table, chosen, strict=True):
                row[name] = [KINDS[k] for k in line.nonzero().flatten().tolist()]
    with options.out.open("w", encoding="utf-8") as out:
        for clause, y, u in zip(quarter, yes, unsure, strict=True):
            out.write(json.dumps({"text": clause["text"], "yes": y, "unsure": u}) + "\n")


if __name__ == "__main__":
    main()
