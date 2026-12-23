# SPDX-License-Identifier: MIT
"""Shared helpers: loading CUAD, contract types, segmentation, dates and JSONL files."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Row = dict[str, Any]

SHORT_KINDS = frozenset({"parties", "agreement_date", "effective_date", "document_name"})
"""Kinds whose gold is (mostly) a short value. The clause model skips these."""

# Folder spellings differ between Part_I, Part_II and Part_III. Keys are lower-case
# letters only, after dropping a trailing "agreement(s)" or "filing".
_TYPE_NAMES = {
    "ip": "Intellectual Property",
    "cobranding": "Co-Branding",
    "noncompetenonsolicit": "Non-Compete/Non-Solicit",
    "jointventure": "Joint Venture",
    "strategicalliance": "Strategic Alliance",
}


@dataclass(frozen=True)
class Doc:
    """One contract with its split, company group and contract type."""

    title: str
    text: str
    split: str
    company: str
    group: str
    answers: dict[str, list[tuple[int, str]]]


def slug(name: str) -> str:
    """Turn a CUAD category name into a kind, e.g. 'Cap On Liability' -> 'cap_on_liability'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def write_jsonl(path: Path, rows: Iterable[Row]) -> int:
    """Write rows to a JSONL file and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[Row]:
    """Read a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _key(name: str) -> str:
    """Letters and digits only, for comparing file names with titles."""
    plain = unicodedata.normalize("NFKD", name.lower())  # é -> e + accent; accent is dropped
    return "".join(ch for ch in plain if ch.isascii() and ch.isalnum())


def contract_type(folder: str) -> str:
    """Normalise a type folder name, e.g. 'License_Agreements' -> 'License'."""
    base = re.sub(r"[\s_]+(agreements?|filing)$", "", folder.strip(), flags=re.I)
    base = re.sub(r"[\s_]+", " ", base).strip()
    return _TYPE_NAMES.get(re.sub(r"[^a-z]", "", base.lower()), base)


def map_types(cuad_dir: Path, titles: list[str]) -> tuple[dict[str, str], list[str]]:
    """Map JSON titles to contract types; also return a log of inexact or missing matches."""
    by_key: dict[str, str] = {}
    for pdf in sorted((cuad_dir / "full_contract_pdf").glob("Part_*/*/*")):
        if pdf.suffix.lower() == ".pdf":
            by_key[_key(pdf.stem)] = contract_type(pdf.parent.name)
    result: dict[str, str] = {}
    log: list[str] = []
    for title in titles:
        key = _key(title)
        if key in by_key:
            result[title] = by_key[key]
            continue
        # A title may be cut short: accept a unique file name that starts with it.
        close = [name for name in by_key if name.startswith(key)]
        if len(close) == 1:
            result[title] = by_key[close[0]]
            log.append(f"prefix match: {title}")
        else:
            log.append(f"UNMAPPED: {title}")
    return result, log


def load_docs(cuad_dir: Path, split_csv: Path, splits: Iterable[str]) -> list[Doc]:
    """Load the contracts of the requested splits only."""
    wanted = set(splits)
    with split_csv.open(encoding="utf-8", newline="") as handle:
        meta = {row["title"]: row for row in csv.DictReader(handle)}
    data = json.loads((cuad_dir / "CUAD_v1.json").read_text(encoding="utf-8"))["data"]
    types, _ = map_types(cuad_dir, [entry["title"] for entry in data])
    docs = []
    for entry in data:
        info = meta[entry["title"]]
        if info["split"] not in wanted:
            continue
        para = entry["paragraphs"][0]
        answers = {
            slug(qa["id"].rsplit("__", 1)[-1]): [
                (ans["answer_start"], ans["text"]) for ans in qa["answers"]
            ]
            for qa in para["qas"]
        }
        docs.append(
            Doc(
                title=entry["title"],
                text=para["context"],
                split=info["split"],
                company=info["group"],
                group=types.get(entry["title"], "UNKNOWN"),
                answers=answers,
            )
        )
    return docs


_BREAK = re.compile(r"\n[^\S\n]*\n\s*|(?<=[.;:?!])[\"')\]”’]*\s+(?=[\"'(\[“‘]*[A-Z0-9])")  # noqa: RUF001
_ABBREV = re.compile(
    r"(?:\b(?:Inc|Corp|Ltd|Co|Cos|LLC|L\.L\.C|L\.P|N\.A|No|Nos|Sec|Secs|Art|St|Ave|Mr|Mrs|Ms|Dr|"
    r"vs?|Jr|Sr|Bros|U\.S|U\.K|i\.e|e\.g|etc|Exh|para|P\.O|B\.C)|\b[A-Z]|(?:^|\s)[\d.]{1,8})\.$"
)
_MIN_SEGMENT, _MAX_SEGMENT = 80, 1200


def _cut_long(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Cut an over-long segment at the last semicolon, newline or space before the limit."""
    while end - start > _MAX_SEGMENT:
        window = text[start : start + _MAX_SEGMENT]
        cut = max(window.rfind("; "), window.rfind("\n"))
        if cut < _MAX_SEGMENT // 2:
            cut = window.rfind(" ")
        if cut < _MAX_SEGMENT // 2:
            cut = _MAX_SEGMENT - 1
        yield start, start + cut + 1
        start += cut + 1
    yield start, end


def segments(text: str) -> list[tuple[int, int]]:
    """Split text into sentence-like segments, as (start, end) offsets without outer spaces."""
    bounds: list[tuple[int, int]] = []
    start = 0
    for match in _BREAK.finditer(text):
        before = text[max(start, match.start() - 12) : match.start()].rstrip()
        if "\n" in match.group() and text[match.end() : match.end() + 1].islower():
            continue  # a page break or blank line in the middle of a sentence
        if _ABBREV.search(before):
            continue
        if match.start() - start < _MIN_SEGMENT:
            continue  # keep a heading with the text that follows it
        bounds.append((start, match.end()))
        start = match.end()
    bounds.append((start, len(text)))
    result = []
    for lo, hi in bounds:
        for a, b in _cut_long(text, lo, hi):
            piece = text[a:b]
            first = a + len(piece) - len(piece.lstrip())
            last = first + len(piece.strip())
            if last > first:
                result.append((first, last))
    return result


class InkCounter:
    """Counts non-space characters in a range, so layout padding does not affect overlaps."""

    def __init__(self, text: str) -> None:
        """Index the non-space characters of `text`."""
        self._ink = [i for i, ch in enumerate(text) if not ch.isspace()]

    def count(self, start: int, end: int) -> int:
        """Count the non-space characters in text[start:end]."""
        if end <= start:
            return 0
        return bisect_right(self._ink, end - 1) - bisect_right(self._ink, start - 1)


_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
DATE = (
    rf"(?:{MONTH}\s+\d{{1,2}}(?:\s?(?:st|nd|rd|th))?\s*,?\s+\d{{4}}"
    rf"|\d{{1,2}}(?:\s?(?:st|nd|rd|th))?\s+(?:day\s+of\s+)?{MONTH}\s*,?\s+\d{{4}}"
    r"|\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})\b"
    rf"|{MONTH}\s+\d{{4}})"
)
DATE_RE = re.compile(DATE, re.I)


def parse_date(text: str) -> tuple[int, int, int] | None:
    """Parse one date as (year, month, day), day 0 if absent. Numeric dates are read as US."""
    numeric = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})", text)
    if numeric:
        month, day, year = (int(part) for part in numeric.groups())
        if year < 100:
            year += 2000 if year < 50 else 1900
        return year, month, day
    month_match = re.search(MONTH, text, re.I)
    year_match = re.search(r"\b(\d{4})\b", text)
    if not month_match or not year_match:
        return None
    prefix = month_match.group()[:3].lower()
    month = next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(prefix))
    day_match = re.search(r"\b(\d{1,2})(?:\s?(?:st|nd|rd|th))?\b", text)
    return int(year_match.group(1)), month, int(day_match.group(1)) if day_match else 0
