"""Compare what the extractors find with labelled contracts, and fit confidence tables.

    python -m tools.calibration.contracts match TEXTS LABELS OUT.jsonl
    python -m tools.calibration.contracts fit OUT.jsonl TABLES.json --dataset NAME --date DATE
    python -m tools.calibration.contracts match TEXTS LABELS NEW.jsonl --tables TABLES.json
    python -m tools.calibration.contracts report NEW.jsonl

The last two put the tables to work on contracts that had no part in them.

The labels follow `next/dataset/GUIDE.md`. When an AI made them, the scores say how often
the extractor agrees with that AI, not how often it is right: say so in the dataset name.
Kinds that the labels do not cover are left out, so they keep no confidence.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import fmean
from typing import Any

from lexnext import Engine, Extraction, RangeValue, Registry
from lexnext.calibration import Observation, Source, fit
from lexnext.calibration.metrics import Scored, quality
from lexnext.core.api import load_plugins

type Find = Extraction[Any]
type Label = dict[str, Any]
type Judge = Callable[[Find, dict[str, Any]], bool]

_NORMS = {
    "obligation": "obligation",
    "permission": "right",
    "prohibition": "prohibition",
    "exemption": "exemption",
}
_SURE = 0.9
_SAME = 0.5
"""Share of two spans' joint length that must be common before they are the same find."""


def _share(start: int, end: int, at: Label | None) -> float:
    if at is None:
        return 0.0
    common = min(end, at["end"]) - max(start, at["start"])
    joint = max(end, at["end"]) - min(start, at["start"])
    return max(0, common) / joint if joint else 0.0


def _touches(start: int, end: int, at: Label | None) -> bool:
    return at is not None and start < at["end"] and at["start"] < end


def _plain(text: str) -> str:
    words = re.sub(r"[^\w\s]", "", text.casefold()).split()
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def _number(text: object) -> Decimal | None:
    try:
        return Decimal(str(text).replace(",", ""))
    except InvalidOperation:
        return None


def _same_place(found: Find, labels: Iterable[Label]) -> list[Label]:
    return [x for x in labels if _share(found.start, found.end, x["at"]) >= _SAME]


def _norm(found: Find, contract: dict[str, Any]) -> bool:
    """Ask for the same type of duty on the same words, and the right party if one is named."""
    parties = {party["id"]: party for party in contract["parties"]}
    triggers, actions = found.parts_of("trigger"), found.parts_of("action")
    actors = found.parts_of("actor")
    for label in contract["norms"]:
        if label["type"] != _NORMS[found.kind]:
            continue
        if not any(_touches(p.start, p.end, label.get("trigger")) for p in triggers) and not any(
            _share(p.start, p.end, label["action"]) >= _SAME for p in actions
        ):
            continue
        bearers = [parties[name] for name in label.get("bearers", ()) if name in parties]
        if not actors or not bearers:
            return True
        names = {
            _plain(name)
            for party in bearers
            for name in (party["name"], party.get("role") or "", *party.get("aliases", ()))
        }
        for actor in actors:
            said = _plain(contract["text"][actor.start : actor.end])
            if said in names or any(
                _touches(actor.start, actor.end, at)
                for party in bearers
                for at in party["mentions"]
            ):
                return True
            if len(bearers) > 1 and re.search(r"\b(party|parties)$", said):
                return True  # "neither party" and "each of the parties"
            if said in {"it", "he", "she", "they", "we", "you", "i"}:
                return True  # the labels do not say whom a pronoun stands for
    return False


def _date(found: Find, contract: dict[str, Any]) -> bool:
    value: Any = found.value
    parts = [value.year, value.month, value.day]
    for label in _same_place(found, contract["times"]):
        if label["kind"] != "date":
            continue
        said = [int(x) for x in str(label.get("value", "")).split("-") if x.isdigit()]
        if not said or all(a is None or a == b for a, b in zip(parts, said, strict=False)):
            return True
    return False


def _duration(found: Find, contract: dict[str, Any]) -> bool:
    value: Any = found.value
    unit = "business_day" if value.business else value.unit
    return any(
        label["kind"] == "duration"
        and ("value" not in label or _number(label["value"]) == value.count)
        and label.get("unit", unit) == unit
        for label in _same_place(found, contract["times"])
    )


def _money(found: Find, contract: dict[str, Any]) -> bool:
    """Ask for the same sum. A label may cover more words, such as `$5 per month`."""
    value: Any = found.value
    for label in contract["amounts"]:
        if not _touches(found.start, found.end, label["at"]):
            continue
        said = _number(label["value"]) if "value" in label else None
        if (said is None or said == value.amount or label["kind"] not in {"fixed", "rate"}) and (
            label.get("currency", value.currency) == value.currency or value.currency is None
        ):
            return True
    return False


def _percent(found: Find, contract: dict[str, Any]) -> bool:
    value: Any = found.value
    return any(
        _touches(found.start, found.end, label["at"])
        and (label["kind"] != "percent" or _number(label.get("value")) in {None, value.percent})
        for label in contract["amounts"]
    )


def _party(found: Find, contract: dict[str, Any]) -> bool:
    """By name. A party in a template may have only a role."""
    value: Any = found.value
    said = _plain(value.name or value.role or "")
    return any(
        said
        in {_plain(x) for x in (party["name"], party.get("role"), *party.get("aliases", ())) if x}
        for party in contract["parties"]
    )


def _mention(found: Find, contract: dict[str, Any]) -> bool:
    return any(
        _same_place(found, [{"at": at} for p in contract["parties"] for at in p["mentions"]])
    )


def _definition(found: Find, contract: dict[str, Any]) -> bool:
    return any(_share(found.start, found.end, d["term"]) >= _SAME for d in contract["definitions"])


def _reference(found: Find, contract: dict[str, Any]) -> bool:
    spans = [(found.start, found.end), *((p.start, p.end) for p in found.parts_of("mention"))]
    return any(
        _touches(found.start, found.end, x["at"])
        and max(_share(start, end, x["at"]) for start, end in spans) > 0
        for x in contract["references"]
    )


def _clause(found: Find, contract: dict[str, Any]) -> bool:
    value: Any = found.value
    want = re.sub(r"\W", "", value.label).casefold()
    return any(
        abs(clause["at"]["start"] - found.start) <= 3
        and re.sub(r"\W", "", clause["label"]).casefold().endswith(want)
        for clause in contract["clauses"]
    )


def _deadline(found: Find, contract: dict[str, Any]) -> bool:
    return bool(_same_place(found, contract["deadlines"]))


JUDGES: dict[str, Judge] = {
    **dict.fromkeys(_NORMS, _norm),
    "date": _date,
    "duration": _duration,
    "deadline": _deadline,
    "money": _money,
    "percent": _percent,
    "party": _party,
    "mention.party": _mention,
    "term.definition": _definition,
    "reference.clause": _reference,
    "clause.numbered": _clause,
}


_LAW = re.compile(r"\b(?:Act|Order|Law|Regulations?|Directive)(?:\s+No\.?)?\s*[\d/]*\s+of\s+$")


_YOU = frozenset({"i", "me", "my", "our", "ours", "us", "we", "you", "your", "yours"})


def _out_of_scope(found: Find, text: str) -> bool:
    """Spot what the label guide leaves out on purpose: dates of laws, and "you" and "we"."""
    if found.kind == "date":
        return bool(_LAW.search(text[max(0, found.start - 40) : found.start]))
    return found.kind == "mention.party" and text[found.start : found.end].casefold() in _YOU


_LAYERS = {"date": "times", "duration": "times", "money": "amounts", "percent": "amounts"}


def _agrees(found: Find, contract: dict[str, Any]) -> bool:
    """Compare one find. A blank to fill in has no value, only a place."""
    if found.value is None and found.kind in _LAYERS:
        return any(
            _touches(found.start, found.end, label["at"]) for label in contract[_LAYERS[found.kind]]
        )
    if isinstance(found.value, RangeValue):  # labels give one end, or each end its own label
        ends = [end for end in (found.value.low, found.value.high) if end is not None]
        return any(JUDGES[found.kind](replace(found, value=end), contract) for end in ends)
    return JUDGES[found.kind](found, contract)


def judge(contract: dict[str, Any], found: Iterable[Find]) -> list[dict[str, Any]]:
    """Say for every find of a labelled kind whether the labels agree with it."""
    out = []
    for item in found:
        if item.kind not in JUDGES or _out_of_scope(item, contract["text"]):
            continue
        origin = item.provenance
        out.append(
            {
                "doc": contract["id"],
                "unit": contract["group"],
                "type": contract["type"],
                "kind": item.kind,
                "extractor": origin.extractor_id,
                "version": origin.extractor_version,
                "locale": origin.locale,
                "rule": origin.rule_id,
                "score": item.raw_score,
                "confidence": item.confidence,
                "start": item.start,
                "end": item.end,
                "correct": _agrees(item, contract),
            }
        )
    return out


def observations(rows: Iterable[dict[str, Any]]) -> list[Observation]:
    """Turn judged finds into observations. Contracts of one group count as one unit."""
    return [
        Observation(
            unit=row["unit"],
            source=Source(row["extractor"], row["version"], row["kind"], row["locale"]),
            rule_id=row["rule"],
            raw_score=row["score"],
            support=0,
            contract_type=row["type"],
            correct=row["correct"],
            place=(row["doc"], row["start"], row["end"]),
        )
        for row in rows
    ]


def held_out(items: Sequence[Observation], folds: int = 5) -> dict[str, list[Scored]]:
    """Score every find with a model that never saw its contract. Return them by kind."""
    units = sorted({item.unit for item in items})
    out: defaultdict[str, list[Scored]] = defaultdict(list)
    for fold in range(folds):
        away = set(units[fold::folds])
        model = fit(
            [o for o in items if o.unit not in away], dataset="", date="", use_support=False
        )
        for item in items:
            known = model.sources.get(item.source)
            if item.unit in away and known is not None:
                guess = known.estimate(item.rule_id, item.raw_score)
                out[item.source.kind].append(
                    Scored(guess.confidence, bool(item.correct), item.unit)
                )
    return dict(out)


def chance_gap(scored: Sequence[Scored], runs: int = 200) -> float:
    """Return the gap that perfectly honest scores would show on this many finds."""
    rng = random.Random(0)
    return fmean(
        quality([s._replace(correct=rng.random() < s.confidence) for s in scored]).calibration_error
        for _ in range(runs)
    )


def _line(name: str, scored: Sequence[Scored]) -> str:
    result = quality(scored)
    sure = [s for s in scored if s.confidence >= _SURE]
    right = f"{fmean(s.correct for s in sure):.3f}" if sure else "    -"
    return (
        f"{name:17}{len(scored):6}{fmean(s.confidence for s in scored):8.3f}"
        f"{fmean(s.correct for s in scored):8.3f}{result.calibration_error:7.3f}"
        f"{chance_gap(scored):8.3f}{result.brier:7.3f}{len(sure):7}{right:>7}"
    )


def report(by_kind: dict[str, list[Scored]]) -> str:
    """Set stated confidence beside agreement with the labels, for each kind."""
    head = "kind              finds  stated  agreed    gap  chance  brier  >=.90 agreed"
    lines = [_line(kind, scored) for kind, scored in sorted(by_kind.items())]
    return "\n".join([head, *lines, _line("all", [s for x in by_kind.values() for s in x])])


def _match(given: argparse.Namespace) -> None:
    registry = Registry()
    load_plugins(registry)
    if given.tables:
        for table in json.loads(given.tables.read_text(encoding="utf-8")):
            registry.add_calibration(table)
    engine = Engine(registry)
    with given.out.open("w", encoding="utf-8") as out:
        for path in sorted(given.labels.glob("*.json")):
            contract = json.loads(path.read_text(encoding="utf-8"))
            with (given.texts / f"{path.stem}.txt").open(encoding="utf-8", newline="") as file:
                contract["text"] = file.read()
            found = engine.extract(contract["text"], locale="en", overlaps="all")
            for row in judge(contract, found):
                out.write(json.dumps(row) + "\n")


def main() -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    match = steps.add_parser("match")
    for name in ("texts", "labels", "out"):
        match.add_argument(name, type=Path)
    match.add_argument("--tables", type=Path)
    fitting = steps.add_parser("fit")
    fitting.add_argument("rows", type=Path)
    fitting.add_argument("out", type=Path)
    fitting.add_argument("--dataset", required=True)
    fitting.add_argument("--date", required=True)
    steps.add_parser("report").add_argument("rows", type=Path)
    given = parser.parse_args()
    if given.step == "match":
        _match(given)
        return
    rows = [json.loads(line) for line in given.rows.read_text(encoding="utf-8").splitlines()]
    if given.step == "report":
        by_kind: defaultdict[str, list[Scored]] = defaultdict(list)
        for row in rows:
            if row["confidence"] is not None:
                by_kind[row["kind"]].append(Scored(row["confidence"], row["correct"], row["unit"]))
        print(report(by_kind))
        return
    items = observations(rows)
    print(report(held_out(items)))
    model = fit(items, dataset=given.dataset, date=given.date, use_support=False)
    given.out.write_text(json.dumps(model.tables(), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
