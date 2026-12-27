# SPDX-License-Identifier: MIT
"""A few minutes of checking, on a phone, across the whole set.

``page`` shows one label at a time in plain words, beside the contract's own
text. It starts with the labels most likely to be wrong, then takes some at
random. The random ones matter: only they say how good the rest of the set is.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .records import LAYERS, main_span
from .review import embed, fingerprints, validate

TEMPLATE = Path(__file__).with_name("quick.html")
AROUND = 420  # characters of contract shown on each side
WORDS = {
    "obligation": "A duty on",
    "prohibition": "A ban on",
    "right": "A right of",
    "exemption": "A release for",
}
WEAK = {"amounts": 3, "consequences": 3, "norms": 2, "deadlines": 1, "conditions": 1}

type File = Mapping[str, Any]


def doubt(layer: str, record: Mapping[str, Any]) -> int:
    """Higher means more likely to be wrong."""
    return (
        100 * ("disputed" in record)
        + 10 * (record.get("found_by") != "ab")
        + 3 * ("note" in record)
        + WEAK.get(layer, 0)
    )


def _short(words: str, most: int = 260) -> str:
    words = " ".join(words.split())
    return words if len(words) <= most else f"{words[: most - 90]} … {words[-80:]}"


def _and(items: Iterable[str]) -> str:
    *most, last = list(items) or ["nobody named"]
    return f"{', '.join(most)} and {last}" if most else last


class Plain:
    """Says what each label claims, in words a lawyer needs no guide for."""

    def __init__(self, data: File) -> None:
        self.data = data
        self.by_id = {r["id"]: (layer, r) for layer in LAYERS for r in data[layer]}

    def name(self, target: str) -> str:
        layer, record = self.by_id[target]
        if layer == "parties":
            return record.get("role") or record["name"]
        if layer == "clauses":
            return f"{record['label']} {record.get('heading', '')}".strip()
        if layer == "norms":
            return f"{self.kind(record)}: {self.quote(target)}"
        return self.quote(target)

    def kind(self, norm: Mapping[str, Any]) -> str:
        return f"{WORDS[norm['type']]} {_and(map(self.name, norm.get('bearers', [])))}"

    def quote(self, target: str) -> str:
        layer, record = self.by_id[target]
        return f"“{_short(main_span(layer, record)['quote'])}”"

    def users(self, layer: str, target: str) -> list[str]:
        return [self.name(n["id"]) for n in self.data["norms"] if target in n.get(layer, [])]

    def claim(self, layer: str, record: Mapping[str, Any]) -> tuple[str, list[tuple[str, str]]]:
        """A headline, then details as (label, words)."""
        said = self.quote(record["id"])
        many = lambda field: "; ".join(map(self.name, record.get(field, [])))  # noqa: E731
        if layer == "norms":
            return f"{self.kind(record)}: {said}", [
                ("Owed to" if record["type"] != "right" else "Against", many("counterparties") or "nobody named"),
                ("If or unless", many("conditions") or "no condition"),
                ("When", many("deadlines") or "no time limit"),
                ("How much", many("amounts") or "no amount"),
            ]
        if layer == "parties":
            return f"{record['name']} is a party", [
                ("Called", record.get("role", "no label")),
                ("Also called", ", ".join(record.get("aliases", [])) or "nothing else"),
                ("Kind", record["kind"].replace("_", " ")),
            ]
        if layer == "definitions":
            return f"{said} means “{_short(record['meaning']['quote'])}”", []
        if layer == "conditions":
            kind = "an exception to" if record["kind"] == "exception" else "a condition of"
            return f"{said} is {kind} this", [("Applies to", "; ".join(self.users("conditions", record["id"])))]
        if layer == "times":
            unit = record.get("unit", "").replace("_", " ")
            value = record.get("value")
            if unit:
                unit = f" {unit}" if value in (1, "1") else f" {unit}s"
            reading = f"{value}{unit}" if value is not None else f"a {record['kind']} with no exact value"
            return f"{said} is {reading}", [("Used as", record.get("role", "other"))]
        if layer == "deadlines":
            start = record.get("anchor")
            return f"{said} is a time limit", [
                ("Applies to", "; ".join(self.users("deadlines", record["id"])) or "nothing labelled"),
                ("Kind", record["relation"].replace("_", " ")),
                ("Counted from", f"“{_short(start['quote'])}”" if start else "nothing stated"),
            ]
        if layer == "amounts":
            value = " ".join(str(record[f]) for f in ("currency", "value") if f in record) or "no number given"
            per = f" per {record['per']}" if "per" in record else ""
            return f"{said} is an amount", [
                ("Value", f"{value}{per}"),
                ("Kind", record["kind"]),
                ("Used as", record.get("role", "not said")),
                ("Applies to", "; ".join(self.users("amounts", record["id"])) or "nothing labelled"),
            ]
        if layer == "references":
            missing = "another document" if record.get("external") else "a clause that can't be found"
            return f"{said} points to {many('targets') or missing}", []
        failed = record.get("duty") or record.get("clause")
        return f"If this happens: {said}", [
            ("Then", self.name(record["norm"]) if record.get("norm") else "nothing labelled"),
            ("Duty broken", self.name(failed) if failed else "any part of the agreement"),
        ]


def _around(text: str, span: Mapping[str, Any]) -> list[str]:
    """The words before, the words marked, the words after."""
    start, end = span["start"], span["end"]
    before, after = text[max(0, start - AROUND) : start], text[end : end + AROUND]
    return [
        ("… " if start > AROUND else "") + before,
        text[start:end],
        after + (" …" if end + AROUND < len(text) else ""),
    ]


def choose(
    files: Iterable[File], doubtful: int, at_random: int, seed: int = 1, first: Iterable[tuple[str, str]] = ()
) -> list[tuple[File, str, File, str]]:
    """The most doubtful labels, worst first, then a random draw from all the others.

    ``first`` names labels, as (contract, label), to use in place of the most doubtful.
    """
    if doubtful < 0 or at_random < 0:
        raise ValueError("Question counts cannot be negative.")
    every = [(data, layer, r) for data in files for layer in LAYERS if layer != "clauses" for r in data[layer]]
    every = [item for item in every if not item[2].get("checked")]
    every.sort(key=lambda item: -doubt(item[1], item[2]))
    if place := {name: n for n, name in enumerate(dict.fromkeys(first))}:
        where = lambda item: place.get((item[0]["id"], item[2]["id"]), len(place))  # noqa: E731
        every.sort(key=where)
        doubtful = sum(where(item) < len(place) for item in every)
    rest = every[doubtful:]
    drawn = random.Random(seed).sample(rest, min(at_random, len(rest)))
    return [(*item, "doubtful") for item in every[:doubtful]] + [(*item, "random") for item in drawn]


def page(
    files: Mapping[str, tuple[File, str]],
    doubtful: int = 20,
    at_random: int = 20,
    first: Mapping[tuple[str, str], str] | None = None,
    *,
    context: bool = False,
) -> str:
    """``first`` gives the prompts. ``context`` includes the selected contracts in full."""
    first = first or {}
    cards = []
    included: set[str] = set()
    said = {name: (Plain(data), fingerprints(data)) for name, (data, _) in files.items()}
    for data, layer, record, picked in choose([d for d, _ in files.values()], doubtful, at_random, first=first):
        plain, prints = said[data["id"]]
        claim, details = plain.claim(layer, record)
        span = main_span(layer, record)
        text = files[data["id"]][1]
        cards.append(
            {
                "file": data["id"],
                "sha256": data["sha256"],
                "title": data["title"],
                "record": record["id"],
                "print": prints[record["id"]],
                "picked": picked,
                "ask": first.get((data["id"], record["id"]), ""),
                "claim": claim,
                "details": details,
                "text": _around(text, span),
                "dispute": record.get("disputed"),
                "note": record.get("note"),
            }
        )
        if context:
            cards[-1]["start"] = span["start"]
            if data["id"] not in included:
                included.add(data["id"])
                cards[-1]["source"] = text
    if not cards:
        raise ValueError("No unchecked labels selected for a quick check.")
    return embed(TEMPLATE, cards)


def split(answers: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn the answers from one quick page into one review for each contract."""
    if not isinstance(answers, Mapping) or not isinstance(answers.get("quick"), list) or not answers["quick"]:
        raise ValueError("a quick review needs a nonempty list of answers")
    if any(field in answers for field in ("answers", "missed", "read_through")):
        raise ValueError("keep quick checks and whole-contract reviews in separate files")
    out: dict[str, dict[str, Any]] = {}
    for answer in answers["quick"]:
        if not isinstance(answer, dict) or not all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in ("file", "sha256")
        ):
            raise ValueError("each quick answer needs a file id and its text hash")
        if answer.get("picked") not in ("doubtful", "random"):
            raise ValueError("a quick answer must be picked as doubtful or random")
        review = out.setdefault(
            answer["file"],
            {
                "id": answer["file"],
                "sha256": answer["sha256"],
                "by": answers.get("by"),
                "on": answers.get("on"),
                "answers": [],
            },
        )
        if review["sha256"] != answer["sha256"]:
            raise ValueError(f"quick answers mix different texts of {answer['file']}")
        review["answers"].append({k: v for k, v in answer.items() if k not in {"file", "sha256"}})
    for review in out.values():
        validate(review)
    return list(out.values())


def tally(answers: Iterable[Mapping[str, Any]], *, current: Mapping[str, Mapping[str, str]] | None = None) -> str:
    """Count each person's verdict once, excluding superseded labels when rebuilding."""
    seen: dict[tuple[str, str, str, str, str], tuple[str, bool | None]] = {}
    for given in answers:
        for submission in split(given):
            name = submission["id"]
            for a in submission["answers"]:
                if current is not None and current.get(name, {}).get(a["record"]) != a["print"]:
                    continue
                key = (submission["by"].strip(), name, submission["sha256"], a["record"], a["print"])
                picked, verdict = a["picked"], a["right"]
                if key in seen:
                    # Overlapping downloads are common when resuming. A targeted
                    # question is no longer a blind sample for the same person.
                    kind, previous = seen[key]
                    if kind == "doubtful":
                        picked = kind
                    if previous != verdict:
                        verdict = None
                seen[key] = picked, verdict
    count = Counter(seen.values())
    lines = []
    for picked, name in (("random", "Picked at random"), ("doubtful", "Most doubtful")):
        right, wrong, unsure = (count[picked, verdict] for verdict in (True, False, None))
        lines.append(f"{name}: {right} right, {wrong} wrong, {unsure} not sure")
    return "\n".join(lines)
