"""Writes results as text that a person can compare line by line.

Each extractor has its own file, so two pull requests that change different
extractors do not touch the same one.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from lexnext import Document, Engine, ExtractionResult
from lexnext.core.document import line_and_column, line_starts
from lexnext.structure import outline, segments, sentences

HERE = Path(__file__).parent
CONTRACTS = HERE / "contracts"
EXPECTED = HERE / "expected"
DATASET = HERE.parents[1] / "dataset" / "texts"
LONG = 90


def read(path: Path) -> str:
    """Read a contract without changing its line ends."""
    with path.open(encoding="utf-8", newline="") as file:
        return file.read()


def short(text: str) -> str:
    """Put text on one line, with the middle of long text left out."""
    line = " ".join(text.split())
    return line if len(line) <= LONG else f"{line[:55]} ... {line[-30:]}"


def snapshots(engine: Engine) -> dict[str, str]:
    """Return what each extractor and linker finds in the fixed contracts, by plug-in id."""
    lines: defaultdict[str, list[str]] = defaultdict(list)
    versions: dict[str, str] = {}
    for path in sorted(CONTRACTS.glob("*.txt")):
        text = read(path)
        result = engine.extract(text, locale="en")
        for item in (*result, *result.relations):
            versions[item.provenance.extractor_id] = item.provenance.extractor_version
        for plugin, found in _describe(result, text).items():
            lines[plugin] += [f"## {path.stem}", *found, ""]
        lines["structure"] += [f"## {path.stem}", *_structure(Document(text)), ""]
    for plugin, version in versions.items():
        lines[plugin].insert(0, f"version {version}")
    return {plugin: "\n".join(found) for plugin, found in lines.items()}


def has_new_version(before: str, after: str) -> bool:
    """Tell whether two result files come from different versions of an extractor."""
    old, new = before.split("\n", 1)[0], after.split("\n", 1)[0]
    return old.startswith("version ") and new.startswith("version ") and old != new


def kept_its_version(before: str, after: str) -> bool:
    """Tell whether an extractor's results changed while its version stayed the same.

    Confidence tables are looked up by version, so an old one would be used on new behaviour.
    """
    old, _, old_results = before.partition("\n")
    new, _, new_results = after.partition("\n")
    return old == new and old.startswith("version ") and old_results != new_results


def _describe(result: ExtractionResult, text: str) -> dict[str, list[str]]:
    starts = line_starts(text)
    found: defaultdict[str, list[str]] = defaultdict(list)
    places: dict[str, str] = {}
    data = result.to_dict()
    for extraction, raw in zip(result, data["extractions"], strict=True):
        line, column = line_and_column(starts, extraction.start)
        places[extraction.id] = f"{line}:{column} {extraction.kind}"
        parts = [f"{p.role}={short(text[p.start : p.end])!r}" for p in extraction.parts]
        extra = [f"{key}={value}" for key, value in extraction.attributes]
        value = json.dumps(raw["value"], ensure_ascii=False, sort_keys=True)
        found[extraction.provenance.extractor_id].append(
            f"{line}:{column} {extraction.kind} {short(extraction.text)!r} {value}"
            + "".join(f"\n    {item}" for item in (*parts, *extra))
        )
    for relation in result.relations:
        target = places.get(relation.target_id, relation.target_id)
        found[relation.provenance.extractor_id].append(
            f"{places[relation.source_id]} --{relation.kind}--> {target}"
        )
    for issue in result.issues:
        found[issue.extractor_id or "engine"].append(f"issue {issue.code}")
    return found


def _structure(document: Document) -> list[str]:
    text = document.text
    starts = line_starts(text)
    found = []
    for block in outline(document).blocks:
        if block.label:
            line, column = line_and_column(starts, block.start)
            found.append(f"{line}:{column} {block.kind} {block.label.full}")
    for name, spans in (("sentence", sentences(document)), ("segment", segments(document))):
        for span in spans:
            line, column = line_and_column(starts, span.start)
            found.append(f"{line}:{column} {name} {short(text[span.start : span.end])!r}")
    return found


def dataset_summary(engine: Engine) -> dict[str, dict[str, str]]:
    """Return a count and a fingerprint of the results for each dataset contract and extractor.

    The full results would be too long to review, so this only says where to look. It
    takes one contract in four, by its name, to keep the tests short as the dataset grows.
    """
    summary: dict[str, dict[str, str]] = {}
    for path in sorted(DATASET.glob("*.txt")):
        if hashlib.sha256(path.stem.encode()).digest()[0] % 4:
            continue
        text = read(path)
        result = engine.extract(text, locale="en")
        counts = Counter(e.provenance.extractor_id for e in result)
        summary[path.stem] = {
            plugin: f"{counts[plugin]} {hashlib.sha256(repr(lines).encode()).hexdigest()[:12]}"
            for plugin, lines in sorted(_describe(result, text).items())
        }
    return summary
