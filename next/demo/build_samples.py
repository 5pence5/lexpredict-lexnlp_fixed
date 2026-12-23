"""Turn facts.json files into results in the extraction/1 format.

Every fact is located by an exact quote. The build stops on a quote that is
missing or ambiguous, so a sample can never point at the wrong words.

    python build_samples.py            # rebuild every sample
    python build_samples.py --check    # fail if a result.json is out of date
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

SAMPLES = Path(__file__).parent / "samples"
HAND = "sample.hand"
AUTO = "sample.links"
VERSION = "0"
KINDS = {
    "party",
    "term.definition",
    "obligation",
    "prohibition",
    "permission",
    "deadline",
    "date",
    "duration",
    "money",
    "percent",
    "formula",
    "reference.clause",
    "governing_law",
    "finding.undefined_term",
    "finding.wrong_reference",
    "finding.numbering",
    "finding.inconsistent",
}
RELATIONS = {
    "obligation.bearer",
    "obligation.counterparty",
    "has_deadline",
    "has_amount",
    "anchored_to",
    "depends_on",
    "reference.points_to",
    "finding.about",
}
VALUE_FIELDS = {
    "money": {"amount", "currency"},
    "percent": {"percent"},
    "date": {"year", "month", "day"},
    "duration": {"count", "unit", "business"},
    "text": {"normalized"},
    "number": {"amount"},
}


class SampleError(ValueError):
    """A sample that cannot be built as written."""


def once(haystack: str, needle: str, what: str) -> int:
    """Return the only position of needle, or raise."""
    if not needle:
        raise SampleError(f"{what}: empty quote")
    first = haystack.find(needle)
    if first < 0:
        raise SampleError(f"{what}: not in the text: {needle[:90]!r}")
    if haystack.find(needle, first + 1) >= 0:
        raise SampleError(f"{what}: occurs more than once, add 'within': {needle[:90]!r}")
    return first


def locate(text: str, item: dict[str, Any], what: str) -> tuple[int, int]:
    """Return the span of an item's quote."""
    quote = item["quote"]
    base = 0
    scope = text
    if "within" in item:
        base = once(text, item["within"], f"{what} (within)")
        scope = item["within"]
    start = base + once(scope, quote, what)
    if quote != quote.strip():
        raise SampleError(f"{what}: quote starts or ends with a space")
    return start, start + len(quote)


def digest(*parts: Any) -> str:
    """Return the short id the core uses: 16 hex digits over canonical JSON."""
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def check_value(value: dict[str, Any] | None, what: str) -> None:
    """Reject a value that does not have the core's shape."""
    if value is None:
        return
    fields = VALUE_FIELDS.get(value.get("type", ""))
    if fields is None or set(value) - {"type"} != fields:
        raise SampleError(f"{what}: bad value {value}")
    for name in {"amount", "percent", "count"} & fields:
        if not isinstance(value[name], str) or not re.fullmatch(r"-?\d+(\.\d+)?", value[name]):
            raise SampleError(f"{what}: {name} must be a decimal string")


def make_fact(
    text: str,
    kind: str,
    span: tuple[int, int],
    *,
    value: dict[str, Any] | None = None,
    confidence: float | None = None,
    attributes: dict[str, Any] | None = None,
    rule: str | None = None,
) -> dict[str, Any]:
    """Return one extraction/1 extraction."""
    start, end = span
    extractor = HAND if rule is None else AUTO
    return {
        "id": digest(kind, start, end, value, extractor, VERSION, rule),
        "kind": kind,
        "start": start,
        "end": end,
        "text": text[start:end],
        "value": value,
        "alternatives": [],
        "locale": "en-US",
        "confidence": confidence,
        "raw_score": None,
        "evidence": [],
        "parts": [],
        "attributes": dict(sorted((attributes or {}).items())),
        "provenance": {
            "extractor_id": extractor,
            "extractor_version": VERSION,
            "rule_id": rule,
            "locale": "en",
            "view": "source",
        },
    }


def make_relation(kind: str, source: str, target: str, rule: str | None = None) -> dict[str, Any]:
    """Return one extraction/1 relation."""
    extractor = HAND if rule is None else AUTO
    return {
        "id": digest(kind, source, target, extractor, VERSION, rule),
        "kind": kind,
        "source_id": source,
        "target_id": target,
        "target_type": "extraction",
        "confidence": None,
        "raw_score": None,
        "evidence": [],
        "provenance": {
            "extractor_id": extractor,
            "extractor_version": VERSION,
            "rule_id": rule,
            "locale": "en",
            "view": "source",
        },
    }


def find_uses(
    text: str, names: dict[str, tuple[str, str]], taken: list[tuple[int, int]]
) -> list[tuple[int, int, str]]:
    """Find later uses of terms and party names, longest name first."""
    if not names:
        return []
    ordered = sorted(names, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w-])(?:"
        + "|".join(re.escape(n) + ("" if n.endswith("s") else "s?") for n in ordered)
        + r")(?![\w-])"
    )
    found = []
    for match in pattern.finditer(text):
        name = match[0] if match[0] in names else match[0][:-1]
        if not any(match.start() < end and start < match.end() for start, end in taken):
            found.append((match.start(), match.end(), name))
    return found


def add_uses(
    text: str,
    facts: dict[str, dict[str, Any]],
    relations: list[dict[str, Any]],
    not_uses: list[str],
) -> list[dict[str, Any]]:
    """Return every fact plus later uses of names, and add a link for each use."""
    names: dict[str, tuple[str, str]] = {}
    taken = []
    for fact in facts.values():
        if fact["kind"] == "party":
            names[fact["attributes"]["short"]] = ("party.mention", fact["id"])
            taken.append((fact["start"], fact["end"]))
    for fact in facts.values():
        if fact["kind"] == "term.definition":
            names.setdefault(fact["attributes"]["term"], ("term.use", fact["id"]))
            # Only the quoted term itself is skipped: a definition may use other terms.
            at = fact["text"].find(fact["attributes"]["term"])
            if at < 0:
                raise SampleError(
                    f"definition does not contain its term: {fact['attributes']['term']}"
                )
            taken.append((fact["start"] + at, fact["start"] + at + len(fact["attributes"]["term"])))
    # A name in quotation marks is being defined, not used.
    for name in names:
        for match in re.finditer(r'["“]' + re.escape(name) + r'["”]', text):
            taken.append(match.span())
    # Words marked as undefined, and phrases such as "Content License Agreement", are not uses.
    taken += [
        (f["start"], f["end"]) for f in facts.values() if f["kind"] == "finding.undefined_term"
    ]
    for phrase in not_uses:
        spans = [match.span() for match in re.finditer(re.escape(phrase), text)]
        if not spans:
            raise SampleError(f"not_uses: not in the text: {phrase!r}")
        taken += spans
    everything = list(facts.values())
    for start, end, name in find_uses(text, names, taken):
        kind, target = names[name]
        fact = make_fact(
            text, kind, (start, end), value={"type": "text", "normalized": name}, rule="exact_name"
        )
        everything.append(fact)
        relations.append(
            make_relation(
                "party.refers_to" if kind == "party.mention" else "term.refers_to",
                fact["id"],
                target,
                "exact_name",
            )
        )
    return everything


def build(folder: Path) -> dict[str, Any]:
    """Build one sample's result."""
    # newline="" keeps every character, so positions match the file exactly.
    with (folder / "contract.txt").open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    source = json.loads((folder / "facts.json").read_text(encoding="utf-8"))
    facts: dict[str, dict[str, Any]] = {}

    position = -1
    for clause in source["clauses"]:
        number = clause["number"]
        key = f"clause:{number}"
        span = locate(text, clause, key)
        if span[0] <= position:
            raise SampleError(f"{key}: clauses must be in document order")
        if key in facts:
            raise SampleError(f"{key}: repeated clause number, add a suffix such as '6 (second)'")
        position = span[0]
        depth = clause.get("depth", 1 + number.count("(") if "(second)" not in number else 1)
        facts[key] = make_fact(
            text,
            "clause",
            span,
            value={"type": "text", "normalized": clause["title"]},
            confidence=0.99,
            attributes={"number": number, "title": clause["title"], "depth": depth},
        )

    for item in source["facts"]:
        key = item["key"]
        if key in facts:
            raise SampleError(f"{key}: repeated key")
        if item["kind"] not in KINDS:
            raise SampleError(f"{key}: unknown kind {item['kind']}")
        confidence = item.get("confidence")
        if confidence is None or not 0.5 <= confidence <= 0.99:
            raise SampleError(f"{key}: confidence must be between 0.5 and 0.99")
        check_value(item.get("value"), key)
        facts[key] = make_fact(
            text,
            item["kind"],
            locate(text, item, key),
            value=item.get("value"),
            confidence=confidence,
            attributes=item.get("attributes"),
        )

    relations = []
    for from_key, kind, to_key in source["relations"]:
        if kind not in RELATIONS:
            raise SampleError(f"unknown relation {kind}")
        for key in (from_key, to_key):
            if key not in facts:
                raise SampleError(f"relation {kind}: no fact called {key!r}")
        relations.append(make_relation(kind, facts[from_key]["id"], facts[to_key]["id"]))

    everything = add_uses(text, facts, relations, source.get("not_uses", []))

    by_kind: dict[str, list[dict[str, Any]]] = {}
    for fact in everything:
        by_kind.setdefault(fact["kind"], []).append(fact)
    for kind, group in by_kind.items():
        group.sort(key=lambda f: f["start"])
        for left, right in pairwise(group):
            if right["start"] < left["end"]:
                raise SampleError(
                    f"two {kind} facts overlap: {left['text'][:50]!r} / {right['text'][:50]!r}"
                )

    everything.sort(key=lambda f: (f["start"], -f["end"], f["kind"], f["id"]))
    return {
        "schema": "extraction/1",
        "offset_unit": "codepoint",
        "document": {
            "source_id": folder.name,
            "sha256": hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest(),
            "length": len(text),
        },
        "sample": {
            "note": (
                "Sample written by Claude, an AI model. No extractor produced these facts "
                "and the confidence numbers are illustrative."
            ),
            "title": source["title"],
            "summary": source["summary"],
            "source": source["source"],
        },
        "extractions": everything,
        "relations": relations,
        "issues": [],
    }


def one_per_line(result: dict[str, Any]) -> str:
    """Return JSON with one fact or link on each line, so that changes are easy to review."""
    lines = []
    for key, value in result.items():
        if key in ("extractions", "relations"):
            items = ",\n".join(json.dumps(item, ensure_ascii=False) for item in value)
            lines.append(f"{json.dumps(key)}: [\n{items}\n]")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def main() -> int:
    """Build or check every sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="sample folders; all of them by default")
    parser.add_argument("--check", action="store_true", help="fail if a result is out of date")
    args = parser.parse_args()
    failed = False
    for folder in sorted(SAMPLES.iterdir()):
        if not (folder / "contract.txt").is_file() or (
            args.names and folder.name not in args.names
        ):
            continue
        try:
            result = build(folder)
        except SampleError as error:
            print(f"{folder.name}: {error}", file=sys.stderr)
            failed = True
            continue
        output = one_per_line(result)
        path = folder / "result.json"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != output:
                print(
                    f"{folder.name}: result.json is out of date",
                    file=sys.stderr,
                )
                failed = True
        else:
            path.write_text(output, encoding="utf-8", newline="")
        print(
            f"{folder.name}: {len(result['extractions'])} facts, {len(result['relations'])} links"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
