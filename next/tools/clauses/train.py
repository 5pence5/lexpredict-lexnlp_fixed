"""Train the clause model and write it in the package's own format.

    python train.py --clauses clauses.jsonl --experts experts.jsonl
        --readers readers.jsonl --taught taught.jsonl --out clauses.model.xz

``clauses.jsonl`` comes from collect.py and ``experts.jsonl`` from cuad.py.
``readers.jsonl`` holds clauses labelled by reading them, in the format of
``experts.jsonl``, with every type in either ``yes`` or ``no``.
``taught.jsonl`` comes from teach.py.
Two more models are written next to it, ``clauses.0.xz`` and ``clauses.1.xz``.
Each leaves out half of the contracts in the last two files, to get scores for calibration
from a model that has not seen them.

One squared-hinge classifier per type, trained together with Adam. The steps:
choose phrases, train, drop headings that the model shows to be misleading,
train on with the labels of people, readers and the neural teacher, keep the
strongest weights, and train those a little more.
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import zlib
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from lexnext.extractors.clauses.features import features_of
from lexnext.extractors.clauses.taxonomy import TYPES

KINDS = sorted(TYPES)
UNSEEN = 2.0  # how much a word outside the vocabulary counts, in squares of the top rarity
EXPERT_WEIGHT = 4
READER_WEIGHT = 10
BATCH = 1024
L2 = 3e-6


def count_documents(texts: Sequence[str]) -> Counter[str]:
    """Count in how many texts each feature occurs, without those seen once."""
    found: Counter[str] = Counter()
    for text in texts:
        found.update(features_of(text).keys())
    return Counter({k: n for k, n in found.items() if n > 1})


class Vocabulary:
    """The features in use, their rarity weights, and texts as rows of numbers."""

    def __init__(self, phrases: list[str], rarity: np.ndarray, top: float) -> None:
        self.phrases = phrases
        self.rarity = rarity
        self.top = top
        self.index = {phrase: i for i, phrase in enumerate(phrases)}
        self.single = np.array([" " not in p and p[0] != "^" for p in phrases])

    def rows(self, texts: Sequence[str]) -> sp.csr_matrix:
        """Return one row of unit length per text, as the package computes it."""
        starts, columns, values = [0], [], []
        for text in texts:
            row, square = [], 0.0
            for phrase, count in features_of(text).items():
                i = self.index.get(phrase)
                if i is not None:
                    value = (1 + math.log(count)) * float(self.rarity[i])
                    row.append((i, value))
                    square += value * value
                elif " " not in phrase and phrase[0] != "^":
                    square += UNSEEN * self.top**2
            length = math.sqrt(square) or 1.0
            columns.extend(i for i, _ in row)
            values.extend(value / length for _, value in row)
            starts.append(len(columns))
        shape = (len(texts), len(self.phrases))
        return sp.csr_matrix((np.array(values, "f4"), columns, starts), shape=shape)

    def keep(self, chosen: np.ndarray) -> Vocabulary:
        """Return a smaller vocabulary."""
        return Vocabulary([self.phrases[i] for i in chosen], self.rarity[chosen], self.top)


def rows_in_parallel(vocabulary: Vocabulary, texts: Sequence[str]) -> sp.csr_matrix:
    """Do ``vocabulary.rows`` on every core."""
    pieces = [texts[i : i + 5000] for i in range(0, len(texts), 5000)]
    values, columns, sizes = [], [], [np.zeros(1, "i8")]
    with Pool() as pool:
        for part in pool.imap(vocabulary.rows, pieces):
            values.append(part.data)
            columns.append(part.indices.astype("i4"))
            sizes.append(np.diff(part.indptr))
    # One array at a time, because each is more than a gigabyte.
    data = np.concatenate(values)
    values.clear()
    indices = np.concatenate(columns)
    columns.clear()
    shape = (len(texts), len(vocabulary.phrases))
    return sp.csr_matrix((data, indices, np.cumsum(np.concatenate(sizes))), shape=shape)


def train(
    x: sp.csr_matrix,
    y: np.ndarray,
    known: np.ndarray,
    *,
    rounds: int,
    rate: float,
    start: tuple[np.ndarray, np.ndarray] | None = None,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return weights and biases. ``known`` is 0 where a label is not known.

    The types do not depend on each other, so each core trains some of them.
    """

    def some(part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _train(
            x,
            y[:, part],
            known[:, part],
            rounds=rounds,
            rate=rate,
            start=None if start is None else (start[0][:, part], start[1][part]),
            allowed=None if allowed is None else allowed[:, part],
        )

    parts = np.array_split(np.arange(y.shape[1]), cpu_count())
    with ThreadPoolExecutor() as pool:
        done = list(pool.map(some, parts))
    return np.hstack([w for w, _ in done]), np.concatenate([b for _, b in done])


def _train(
    x: sp.csr_matrix,
    y: np.ndarray,
    known: np.ndarray,
    *,
    rounds: int,
    rate: float,
    start: tuple[np.ndarray, np.ndarray] | None,
    allowed: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n, width = x.shape
    if start is None:
        w, b = np.zeros((width, y.shape[1]), "f4"), np.full(y.shape[1], -1.0, "f4")
    else:
        w, b = start[0].copy(), start[1].copy()
    m, v, mb, vb = np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)
    order = np.random.default_rng(0)
    steps, step = rounds * (n // BATCH), 0
    for _ in range(rounds):
        shuffled = order.permutation(n)
        for i in range(n // BATCH):
            j = shuffled[i * BATCH : (i + 1) * BATCH]
            sign = 2 * y[j].astype("f4") - 1
            pull = -2 * sign * np.maximum(0, 1 - sign * (x[j] @ w + b)) * known[j] / BATCH
            g, gb = x[j].T @ pull.astype("f4") + L2 * w, pull.sum(0)
            if allowed is not None:
                g *= allowed
            step += 1
            speed = rate * min(1, step / 50) * (1 - (step - 1) / steps) / (1 - 0.9**step)
            m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
            mb, vb = 0.9 * mb + 0.1 * gb, 0.99 * vb + 0.01 * gb * gb
            w -= speed * m / (np.sqrt(v / (1 - 0.99**step)) + 1e-6)
            b -= (speed * mb / (np.sqrt(vb / (1 - 0.99**step)) + 1e-6)).astype("f4")
    return w, b


def choose(x: sp.csr_matrix, y: np.ndarray, limit: int) -> np.ndarray:
    """Return the features that depend most on some type (highest chi-squared)."""
    present = x.copy()
    present.data[:] = 1
    seen = (present.T @ y.astype("f4")).T
    expected = np.outer(y.sum(0, dtype="f8"), np.asarray(present.sum(0)).ravel()) / len(y)
    score = (np.clip(np.abs(seen - expected) - 0.5, 0, None) ** 2 / (expected + 1)).max(0)
    return np.argsort(-score)[:limit]


def write(path: Path, words: Vocabulary, w: np.ndarray, b: np.ndarray, name: str) -> None:
    """Write a model file. ``model.py`` in the package describes the format."""
    scale = np.abs(w).max(0) / 127
    scale[scale == 0] = 1
    whole = np.rint(w / scale).astype(int)
    kept = np.flatnonzero((whole != 0).any(1) | words.single)
    unit = words.top / 65535
    whole = whole[kept]
    rows, columns = np.nonzero(whole)
    header = {
        "format": "clause-linear/1",
        "name": name,
        "unseen": round(UNSEEN * 65535**2),
        "types": KINDS,
        "scales": [float(f"{s:.6g}") for s in scale],
        "bias": [float(f"{s:.6g}") for s in b],
    }
    raw = b"".join(
        (
            json.dumps(header).encode() + b"\n",
            "\n".join(words.phrases[i] for i in kept).encode() + b"\n\n",
            np.rint(words.rarity[kept] / unit).astype("<u2").tobytes(),
            np.bincount(rows, minlength=len(kept)).astype("u1").tobytes(),
            columns.astype("u1").tobytes(),
            whole[rows, columns].astype("i1").tobytes(),
        )
    )
    path.write_bytes(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))
    print(f"{len(kept)} phrases, {len(rows)} weights, {path.stat().st_size} bytes")


def labels(rows: list[list[str]]) -> np.ndarray:
    """Return a table with 1 where a row has a type."""
    table = np.zeros((len(rows), len(KINDS)), "u1")
    for i, kinds in enumerate(rows):
        for kind in kinds:
            table[i, KINDS.index(kind)] = 1
    return table


def learn_vocabulary(texts: list[str], least: int) -> Vocabulary:
    """Collect the features that occur in enough texts."""
    totals: Counter[str] = Counter()
    with Pool() as pool:
        pieces = [texts[i : i + 10_000] for i in range(0, len(texts), 10_000)]
        for part in pool.imap_unordered(count_documents, pieces):
            totals.update(part)
    phrases = sorted(k for k, n in totals.items() if n >= least)
    rarity = np.array([math.log((1 + len(texts)) / (1 + totals[k])) + 1 for k in phrases], "f4")
    return Vocabulary(phrases, rarity, float(rarity.max()))


def main() -> None:
    """Train and write a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clauses", "experts", "readers", "taught", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--name", default="clauses")
    parser.add_argument("--least", type=int, default=14, help="texts a phrase must occur in")
    parser.add_argument("--phrases", type=int, default=130_000)
    parser.add_argument("--weights", type=int, default=450_000)
    options = parser.parse_args()

    data = [json.loads(line) for line in options.clauses.open(encoding="utf-8")]
    data = [row for row in data if row["part"] == "train"]
    texts, y = [row["text"] for row in data], labels([row["types"] for row in data])
    shaped = np.array([row["by_shape"] for row in data])

    # Every third text is enough to choose the phrases, and needs far less memory.
    readers = [json.loads(line) for line in options.readers.open(encoding="utf-8")]
    some_texts = [*texts[::3], *(r["text"] for r in readers)]
    some_y = np.vstack([y[::3], labels([r["yes"] for r in readers])])
    words = learn_vocabulary(some_texts, options.least)
    chosen = choose(rows_in_parallel(words, some_texts), some_y, options.phrases)
    words = words.keep(np.union1d(chosen, np.flatnonzero(words.single)))
    x = rows_in_parallel(words, texts)

    everything = np.ones_like(y)
    model = train(x, y, everything, rounds=2, rate=0.01)
    score = x @ model[0] + model[1]
    top, own = score.max(1), np.where(y > 0, score, -9).max(1)
    typed = y.sum(1) > 0
    misleading = np.where(typed, (own < -0.85) & (top > 0.3), (top > -0.35) & ~shaped)
    good = np.flatnonzero(~misleading)
    print(f"{len(texts)} clauses, {misleading.sum()} with misleading headings")
    x, y, everything = x[good], y[good], everything[good]
    model = train(x, y, everything, rounds=4, rate=0.01, start=model)
    del x, y, data, score

    experts = [json.loads(line) for line in options.experts.open(encoding="utf-8")]
    del texts
    taught = [json.loads(line) for line in options.taught.open(encoding="utf-8")]
    taught_texts = [row["text"] for row in taught]
    for left_out in (None, 0, 1):
        some = [
            row
            for rows, weight in ((experts, EXPERT_WEIGHT), (readers, READER_WEIGHT))
            for row in rows
            if zlib.crc32(row["group"].encode()) % 2 != left_out
            for _ in range(weight)
        ]
        out = options.out if left_out is None else options.out.with_suffix(f".{left_out}.xz")
        teacher = "all" if left_out is None else str(left_out)
        taught_y = labels([row["yes"][teacher] for row in taught])
        sure = 1 - labels([row["unsure"][teacher] for row in taught])
        found = finish(words, model, (taught_texts, taught_y, sure), some, options.weights)
        write(out, *found, options.name)


def finish(
    words: Vocabulary,
    model: tuple[np.ndarray, np.ndarray],
    taught: tuple[list[str], np.ndarray, np.ndarray],
    experts: list[dict[str, list[str]]],
    weights: int,
) -> tuple[Vocabulary, np.ndarray, np.ndarray]:
    """Train on with the labels of people, readers and the teacher.

    Then keep only the strongest weights. ``taught`` holds texts, their labels, and
    0 where the teacher was not sure.
    """
    texts, y, sure = taught
    expert_y = labels([r["yes"] for r in experts])
    expert_known = np.maximum(expert_y, labels([r["no"] for r in experts]))
    known = np.vstack([sure, expert_known])
    y = np.vstack([y, expert_y])
    expert_texts = [str(r["text"]) for r in experts]

    def both(words: Vocabulary) -> sp.csr_matrix:
        return rows_in_parallel(words, [*texts, *expert_texts])

    w, b = train(both(words), y, known, rounds=3, rate=0.006, start=model)
    cut = np.sort(np.abs(w), axis=None)[-min(weights, w.size)]
    strong = (np.abs(w) >= cut) & (w != 0)
    kept = np.flatnonzero(strong.any(1) | words.single)
    words, strong = words.keep(kept), strong[kept]
    start = (np.where(strong, w[kept], 0).astype("f4"), b)
    w, b = train(both(words), y, known, rounds=1, rate=0.003, start=start, allowed=strong)
    return words, w, b


if __name__ == "__main__":
    main()
