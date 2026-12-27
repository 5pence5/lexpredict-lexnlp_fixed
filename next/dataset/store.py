# SPDX-License-Identifier: MIT
"""Where the files of the set live."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Never

from . import quick, records, review, texts

HERE = Path(__file__).parent
TEXTS, LABELS, DRAFTS, REVIEWS = (
    HERE / "texts",
    HERE / "labels",
    HERE / "passes",
    HERE / "reviews",
)


def names() -> list[str]:
    return list(texts.sources())


def text(name: str) -> str:
    # newline="" because offsets count every character, and CUAD has some \r
    with (TEXTS / f"{name}.txt").open(encoding="utf-8", newline="") as file:
        return file.read()


def _object(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in fields:
        if name in result:
            raise ValueError(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def _invalid_number(value: str) -> Never:
    raise ValueError(f"{value} is not a JSON number")


def _number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or (not number and re.search("[1-9]", value.lower().split("e")[0])):
        raise ValueError(f"{value!r} falls outside the range of JSON numbers this reader can store")
    return number


def _unicode(value: Any, where: str = "$") -> None:
    """Report broken escape pairs before printing a verdict or fingerprinting a record."""
    if isinstance(value, str):
        if re.search(r"[\ud800-\udfff]", value):
            raise ValueError(f"{where}: unpaired Unicode surrogate in JSON")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _unicode(item, f"{where}[{i}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            _unicode(key, f"{where} key {key!r}")
            _unicode(item, f"{where}[{key!r}]")


def read_json(path: Path) -> dict[str, Any]:
    """Identify an incomplete or ambiguous import before a second key silently replaces the first."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
        data = json.loads(raw, object_pairs_hook=_object, parse_constant=_invalid_number, parse_float=_number)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        if re.search(r"\\u[dD][89a-fA-F]", raw):
            _unicode(data)
        return data
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: not valid JSON: {error}") from error
    except RecursionError as error:
        raise ValueError(f"{path.name}: JSON nesting is too deep") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def draft(name: str, side: str) -> dict[str, Any] | None:
    path = DRAFTS / f"{name}.{side}.json"
    return read_json(path) if path.exists() else None


def labels(name: str) -> dict[str, Any]:
    return read_json(LABELS / f"{name}.json")


LABELLERS = {
    "a": "Claude Opus 5.6",
    "b": "Claude Sonnet 5.6",
    "settling": "Claude Opus 5.6",
    "third check": "Claude Sonnet 5.6",
}
KEPT = (
    "title",
    "jurisdiction",
    "kind",
    "type",
    "split",
    "group",
    "publisher",
    "page",
    "url",
    "licence",
    "retrieved",
)


GUIDE = "1.7"


def prepare(
    name: str,
    source: dict[str, Any],
    layers: dict[str, Any],
    *,
    source_text: str | None = None,
    guide: str | None = None,
) -> dict[str, Any]:
    """Build an unreviewed label file in memory so failed imports cannot erase checks."""
    return {
        "format": records.FORMAT,
        "id": name,
        "language": "en",
        **{field: source[field] for field in KEPT if field in source},
        "sha256": records.digest(source_text if source_text is not None else text(name)),
        "guide": guide if guide is not None else disputes(name).get("guide", GUIDE),
        "labelled_by": "ai",
        "labellers": LABELLERS,
        "review": None,
        **layers,
    }


def write(name: str, source: dict[str, Any], layers: dict[str, Any]) -> None:
    """Write a label file for records that only AI has seen."""
    save(prepare(name, source, layers))


def pending(data: dict[str, Any]) -> tuple[Path, bytes] | None:
    """Compute the exact bytes for both a preview and a save."""
    path = LABELS / f"{data['id']}.json"
    content = (json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() == content:
        return None
    return path, content


def save(data: dict[str, Any]) -> None:
    change = pending(data)
    if change is None:
        return
    replace_label(*change)


def replace_label(path: Path, content: bytes) -> None:
    """Replace a single checked label file without exposing a partial write."""
    LABELS.mkdir(exist_ok=True)
    _replace(path, (content,))


def write_page(path: Path, html: str, *, questions: Path | None = None) -> None:
    """Keep the previous review page available until the new one is complete."""
    write_export(path, (html,), questions=questions)


def write_export(path: Path, chunks: Iterable[str], *, questions: Path | None = None) -> None:
    """Stream generated text to a temporary file without overwriting dataset inputs."""
    target = path.resolve()
    inputs = (review.TEMPLATE, quick.TEMPLATE, HERE / "resume.js", HERE / "sources.toml", HERE / "quick.txt")
    if (
        target in inputs
        or (questions and target == questions.resolve())
        or (target.parent in (TEXTS, LABELS, DRAFTS, REVIEWS) and target.suffix.lower() in {".txt", ".json"})
    ):
        raise ValueError(f"{path} is a dataset input. Choose a different output file.")
    _replace(path, (chunk.encode("utf-8") for chunk in chunks))


def _replace(path: Path, chunks: Iterable[bytes]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as draft:
        draft.writelines(chunks)
        draft.close()
        Path(draft.name).replace(path)


def disputes(name: str) -> dict[str, Any]:
    """What the third AI check questioned in one contract, and what it never saw."""
    path = DRAFTS / f"{name}.check.json"
    if not path.exists():
        return {"not_shown": [], "disputed": {}}
    data = read_json(path)
    guide = data.get("guide", GUIDE)
    if not isinstance(guide, str) or not guide.strip():
        raise ValueError(f"{path.name}: guide must name a guide version")
    skipped = data.get("not_shown", [])
    if not isinstance(skipped, list) or not all(isinstance(key, str) and key.strip() for key in skipped):
        raise ValueError(f"{path.name}: not_shown must be a list of record ids")
    questions = data.get("disputed")
    if not isinstance(questions, dict):
        raise ValueError(f"{path.name}: disputed must be an object keyed by record id")
    for key, question in questions.items():
        if (
            not isinstance(question, dict)
            or not all(isinstance(v, str) for v in question.values())
            or not question.get("why", "").strip()
        ):
            raise ValueError(f"{path.name}: disputed {key} needs the reviewer's explanation")
    return data


def submissions(
    *, include_download: bool = False
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Read each submission once and identify a bad file before any labels are saved."""
    groups: dict[str, list[dict[str, Any]]] = {}
    pages = []
    # glob() can silently treat an inaccessible folder as an empty inbox.
    try:
        paths = sorted(path for path in REVIEWS.iterdir() if path.suffix.lower() == ".json")
    except FileNotFoundError:
        paths = []
    except OSError as error:
        raise ValueError(f"cannot list review downloads in {REVIEWS}: {error}") from error
    for path in paths:
        given = read_json(path)
        try:
            if path.name.startswith("quick."):
                pages.append(given)
                parts = quick.split(given)
            else:
                review.validate(given)
                if given.get("id") != path.name.split(".")[0]:
                    raise ValueError("the contract id does not match the file name")
                parts = [given]
            for part in parts:
                if include_download:
                    part["_download"] = path.name
                groups.setdefault(part["id"], []).append(part)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
    for group in groups.values():
        group.sort(key=lambda submission: submission["on"])
    return groups, pages


def quick_reviews() -> list[dict[str, Any]]:
    return submissions()[1]


def reviews(name: str) -> list[dict[str, Any]]:
    """People's answers for one contract, oldest first."""
    return submissions()[0].get(name, [])
