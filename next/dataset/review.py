# SPDX-License-Identifier: MIT
"""A page for a person to check labels on, and what happens to their answers.

``page`` makes one self-contained HTML file for a contract. The reviewer marks
each record right or wrong, points out anything missed, and downloads a small
JSON file into ``reviews/``. ``apply`` adds those answers to a label file.

An answer is tied to the exact content of the record it was given for. If the
record changes later, the answer no longer counts and it needs checking again.
Only this module may write ``checked`` or change ``labelled_by``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from .records import LAYERS, digest, links, review_problem

TEMPLATE = Path(__file__).with_name("review.html")
OURS = {"found_by", "checked", "disputed"}


def _stamp(value: Any) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False))[:16]


def fingerprint(layer: str, record: dict[str, Any], names: dict[str, str]) -> str:
    """Changes when anything a reviewer judged changes. Linked records count by content."""
    plain = {k: v for k, v in record.items() if k not in OURS | {"id", "note"}}
    for field in LAYERS[layer][4]:
        if field in plain:
            value = plain[field]
            plain[field] = sorted(names[v] for v in value) if isinstance(value, list) else names[value]
    return _stamp(plain)


def fingerprints(data: dict[str, Any]) -> dict[str, str]:
    """Include linked claims even when a correction leaves their offsets unchanged."""
    names: dict[str, str] = {}
    # Links lead to earlier layers, except parent clauses and amount caps.
    # Identify these by their own content first, independent of record order.
    for layer, spec in LAYERS.items():
        targets = spec[4]
        if layer in targets.values():
            for record in data[layer]:
                local = {k: v for k, v in record.items() if k not in targets}
                names[record["id"]] = fingerprint(layer, local, {})
        names.update({r["id"]: fingerprint(layer, r, names) for r in data[layer]})

    # Quick checks also show which duties a condition, deadline or amount
    # applies to. Include the displayed duty without following links in circles.
    users: dict[str, list[str]] = defaultdict(list)
    for norm in data["norms"]:
        shown = {k: norm[k] for k in ("type", "action", "bearers") if k in norm}
        claim = fingerprint("norms", shown, names)
        for field, target in links("norms", norm):
            if field in {"conditions", "deadlines", "amounts"}:
                users[target].append(claim)
    for target, claims in users.items():
        names[target] = _stamp([names[target], sorted(claims)])
    return names


def impact(current: dict[str, Any], proposed: dict[str, Any]) -> dict[str, Any]:
    """Compare two validated record sets by id using the same checks as review imports."""

    def rows(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {r["id"]: {"layer": layer, **r} for layer in LAYERS for r in data[layer]}

    old, new = rows(current), rows(proposed)
    before, after = fingerprints(current), fingerprints(proposed)
    missing = object()
    edits = {}
    linked = []
    for key in sorted(old.keys() & new.keys()):
        fields = (old[key].keys() | new[key].keys()) - OURS
        changes = sorted(f for f in fields if old[key].get(f, missing) != new[key].get(f, missing))
        if changes:
            edits[key] = changes
        if before[key] != after[key] and not set(changes) - {"note"}:
            linked.append(key)
    removed = old.keys() - new.keys()
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(removed),
        "edits": edits,
        "linked": linked,
        "lost_checks": sorted(k for k in old if old[k].get("checked") and before[k] != after.get(k)),
        "lost_disputes": sorted(k for k in removed if "disputed" in old[k]),
    }


def embed(template: Path, content: Any) -> str:
    """Put data in a page. "<" is escaped so contract text can never close the script element."""
    safe = (
        json.dumps(content, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    # Bind saved browser progress to the whole page, including every question
    # and its source text. Insert the data last in case it contains a marker.
    template_text = template.read_text(encoding="utf-8").replace("/*REVISION*/null", json.dumps(digest(safe)))
    resume = Path(__file__).with_name("resume.js").read_text(encoding="utf-8")
    template_text = template_text.replace("/*RESUME*/", resume)
    return template_text.replace("/*DATA*/null", safe)


def page(data: dict[str, Any], text: str) -> str:
    prints = fingerprints(data)
    content = {
        "labels": data,
        "text": text,
        "layers": {k: sorted(v[4]) for k, v in LAYERS.items()},
        "prints": prints,
        "record_set": _stamp(prints),
    }
    return embed(TEMPLATE, content)


def validate(review: Mapping[str, Any]) -> None:
    """Reject malformed submissions before interpreting a verdict or changing a label."""
    if not isinstance(review, Mapping):
        raise ValueError("a review must be a JSON object")
    if "quick" in review:
        raise ValueError("keep quick checks and whole-contract reviews in separate files")
    by, on = review.get("by"), review.get("on")
    try:
        valid_date = isinstance(on, str) and date.fromisoformat(on).isoformat() == on
    except ValueError:
        valid_date = False
    if not isinstance(by, str) or not by.strip() or not valid_date:
        raise ValueError("a review needs the reviewer's name and the date")
    if not isinstance(review.get("read_through", False), bool):
        raise ValueError("read_through must be true or false")
    if "record_set" in review and (not isinstance(review["record_set"], str) or not review["record_set"].strip()):
        raise ValueError("record_set must be a fingerprint")
    answers, missed = review.get("answers", []), review.get("missed", [])
    if not isinstance(answers, list) or not isinstance(missed, list):
        raise ValueError("answers and missed must be lists")
    if not answers and not missed and not review.get("read_through"):
        raise ValueError("this review has no answers, missing labels or read-through confirmation")
    seen = set()
    for answer in answers:
        if not isinstance(answer, dict) or not all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in ("record", "print")
        ):
            raise ValueError("each answer needs a record id and its fingerprint")
        if answer["record"] in seen:
            raise ValueError(f"duplicate answer for {answer['record']}")
        seen.add(answer["record"])
        if "right" not in answer or (answer["right"] is not None and not isinstance(answer["right"], bool)):
            raise ValueError(f"{answer['record']}: right must be true, false or null")
        if not isinstance(answer.get("note", ""), str):
            raise ValueError(f"{answer['record']}: note must be text")
    for item in missed:
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str) or not item["quote"].strip():
            raise ValueError("each missed item needs a quote")
        if not isinstance(item.get("fixed", False), bool):
            raise ValueError("fixed must be true or false")
        if not isinstance(item.get("note", ""), str):
            raise ValueError("a missed item's note must be text")
        if "start" in item or "end" in item:
            start, end = item.get("start"), item.get("end")
            if type(start) is not int or type(end) is not int or start < 0 or end - start != len(item["quote"]):
                raise ValueError("a missed item's offsets must span its quote")


def _current(submission: dict[str, Any], prints: dict[str, str], record_set: str) -> bool:
    # Older downloads lack a record-set stamp. Only an exhaustive set of
    # matching answers can establish which edition was read.
    answers = submission.get("answers", [])
    if "record_set" in submission:
        matches = submission["record_set"] == record_set
    else:
        matches = len(answers) == len(prints)
    return matches and all(prints.get(a["record"]) == a["print"] for a in answers)


def _participation(keys: set[str], prints: dict[str, str], reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Count distinct readers of each contested claim, regardless of their verdict."""
    readers: dict[str, set[str]] = {key: set() for key in keys if key in prints}
    for submission in reviews:
        for answer in submission.get("answers", []):
            key = answer["record"]
            if key in readers and answer["print"] == prints[key]:
                readers[key].add(submission["by"].strip())
    return {key: {"print": prints[key], "reviewers": len(readers[key])} for key in sorted(readers)}


def _completeness(prints: dict[str, str], reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """A quick answer cannot stand in for a reader's report of a missing label."""
    record_set = _stamp(prints)
    readers = {
        item["by"].strip()
        for item in reviews
        if item.get("missed") or (item.get("read_through") and _current(item, prints, record_set))
    }
    return {"print": record_set, "reviewers": len(readers)}


def _fewer(old: dict[str, Any], current: dict[str, Any]) -> bool:
    return current["print"] == old["print"] and current["reviewers"] < old["reviewers"]


def missing_inputs(summary: dict[str, Any], data: dict[str, Any], reviews: list[dict[str, Any]]) -> list[str]:
    """Flag missing readers and missing responses to an unchanged contested claim."""
    problems = []
    # A correction may invalidate all of a reader's answers. The download
    # itself establishes whether their evidence is still available.
    if problem := review_problem(summary):
        raise ValueError(f"previous review: {problem}")
    absent = {name.strip() for name in summary["by"]} - {item["by"].strip() for item in reviews}
    if absent:
        problems.append(f"Missing review downloads from {', '.join(sorted(absent))}")
    # Older files name the readers but do not identify contested records.
    previous = summary.get("contested", {})
    if not previous and "incomplete" not in summary:
        return problems
    prints = fingerprints(data)
    current = _participation(set(previous), prints, reviews)
    lost = [key for key, count in current.items() if _fewer(previous[key], count)]
    if lost:
        problems.append(f"Fewer reviewers for unchanged contested records: {', '.join(lost)}")
    if "incomplete" in summary and _fewer(summary["incomplete"], _completeness(prints, reviews)):
        problems.append("Fewer readers reporting on the same edition with missing labels")
    return problems


def apply(
    data: dict[str, Any],
    reviews: list[dict[str, Any]],
    *,
    text: str | None = None,
    warnings: list[str] | None = None,
) -> list[str]:
    """Rebuild checks from the full review history and return outstanding concerns."""
    if data.get("labelled_by") == "human":
        raise ValueError("cannot rebuild human labels from reviews of AI labels")
    prints = fingerprints(data)
    record_set = _stamp(prints)
    known = {r["id"]: r for layer in LAYERS for r in data[layer]}
    left: list[str] = []
    people: set[str] = set()
    agreed: dict[str, dict[str, str]] = {}
    disputed: set[str] = set()
    read_through = False
    for review in reviews:
        validate(review)
        by, on = review["by"].strip(), review["on"]
        source = review.get("_download", f"{by} ({on})")
        if review.get("id") != data["id"] or review.get("sha256") != data["sha256"]:
            raise ValueError(f"{source}: this review is not for the current text of {data['id']}")
        answers = review.get("answers", [])
        current = _current(review, prints, record_set)
        outdated = []
        for answer in answers:
            key = answer["record"]
            if prints.get(key) != answer["print"]:
                outdated.append(key)
                continue
            people.add(by)
            if answer["right"] is True:
                agreed[key] = {"by": by, "on": on}
            else:
                disputed.add(key)
                reason = "not sure" if answer["right"] is None else "marked wrong"
                left.append(f"{key} {reason}: {answer.get('note', '')}".strip())
        # A newer review can settle these claims. Keep diagnostics separate
        # from the outstanding objections that prevent full approval.
        if warnings is not None:
            if outdated:
                warnings.append(f"{source}: skipped outdated answers for {', '.join(outdated)}")
            if not current and review.get("read_through"):
                warnings.append(f"{source}: skipped the read-through confirmation for an earlier or unknown edition")
        missed = review.get("missed", [])
        if text is not None:
            for item in missed:
                if "start" in item and text[item["start"] : item["end"]] != item["quote"]:
                    raise ValueError(f"{source}: missed item's quote does not match the contract at its offsets")
        if missed or (current and review.get("read_through")):
            people.add(by)
        left += [
            f"missed: {item['quote'][:80]!r} {item.get('note', '')}".strip() for item in missed if not item.get("fixed")
        ]
        read_through |= current and review.get("read_through", False) and not missed

    # Keep disagreements visible to the next reviewer, regardless of file order.
    checked = agreed.keys() - disputed
    unchecked = len(known) - len(checked)
    if unchecked:
        left.append(f"{unchecked} of {len(known)} records not checked yet")
    if reviews and not read_through:
        left.append("nobody has confirmed reading the whole contract with nothing missed")
    for key, record in known.items():
        if key in checked:
            record["checked"] = agreed[key]
        else:
            record.pop("checked", None)
    data["review"] = {"by": sorted(people), "checked": len(checked), "of": len(known)} if people else None
    if disputed:
        data["review"]["contested"] = _participation(disputed, prints, reviews)
    if any(not item.get("fixed") for submission in reviews for item in submission.get("missed", [])):
        data["review"]["incomplete"] = _completeness(prints, reviews)
    data["labelled_by"] = "ai+human" if people and not left else "ai"
    return left
