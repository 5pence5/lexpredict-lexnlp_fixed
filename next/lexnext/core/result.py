"""The result of one call, and its JSON form."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Final, cast, overload

from lexnext.core.document import Document
from lexnext.core.model import (
    Extraction,
    Issue,
    Part,
    Provenance,
    Relation,
    Span,
    freeze_attributes,
    kind_matches,
)
from lexnext.core.values import Json, ValueCodec

SCHEMA: Final = "extraction/1"
_DEFAULT_CODEC: Final = ValueCodec()

_encoder: Final = json.JSONEncoder(
    ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
)


def canonical_json(data: Any) -> bytes:
    """Return JSON with sorted keys, no spaces and no ASCII escaping, as UTF-8."""
    return _encoder.encode(data).encode("utf-8", "surrogatepass")


@dataclass(frozen=True, slots=True)
class RunSettings:
    """How a result was made, for code that must know what may be missing from it."""

    extractors: tuple[str, ...]
    """Ids of the extractors that were chosen to run, sorted. ``issues`` names any that failed."""
    overlaps: str = "longest"
    min_confidence: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ExtractionResult(Sequence[Extraction[object]]):
    """Everything found in one document. Behaves as a sequence of its extractions."""

    document: Document
    extractions: tuple[Extraction[object], ...]
    relations: tuple[Relation, ...] = ()
    issues: tuple[Issue, ...] = ()
    locale: str | None = None
    """The locale that was asked for, or worked out from the text."""
    codec: ValueCodec = _DEFAULT_CODEC
    settings: RunSettings | None = None
    """How it was made. ``None`` when nothing ran, or when read from JSON that does not say."""
    _index: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtractionResult):
            return NotImplemented
        return (
            self.document.sha256 == other.document.sha256
            and self.document.source_id == other.document.source_id
            and self.extractions == other.extractions
            and self.relations == other.relations
            and self.issues == other.issues
        )

    def __hash__(self) -> int:
        return hash((self.document.sha256, self.extractions, self.relations, self.issues))

    def __repr__(self) -> str:
        return (
            f"ExtractionResult(extractions={len(self.extractions)}, "
            f"relations={len(self.relations)}, issues={len(self.issues)})"
        )

    def __len__(self) -> int:
        return len(self.extractions)

    def __iter__(self) -> Iterator[Extraction[object]]:
        return iter(self.extractions)

    @overload
    def __getitem__(self, index: int) -> Extraction[object]: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Extraction[object], ...]: ...
    def __getitem__(
        self, index: int | slice
    ) -> Extraction[object] | tuple[Extraction[object], ...]:
        return self.extractions[index]

    def of_kind(self, kind: str) -> tuple[Extraction[object], ...]:
        """Return the extractions of a kind, sub-kinds included."""
        return tuple(e for e in self.extractions if kind_matches(kind, e.kind))

    def get(self, extraction_id: str) -> Extraction[object] | None:
        """Return the extraction with this id."""
        found = self._index.get("by_id")
        if found is None:
            found = self._index["by_id"] = {e.id: e for e in self.extractions}
        return cast("Extraction[object] | None", found.get(extraction_id))

    def within(self, start: int, end: int) -> tuple[Extraction[object], ...]:
        """Return the extractions that lie completely inside a range."""
        first = bisect_left(self.extractions, start, key=lambda e: e.start)
        last = bisect_left(self.extractions, end, key=lambda e: e.start)
        return tuple(e for e in self.extractions[first:last] if e.end <= end)

    def relations_from(self, extraction_id: str, kind: str | None = None) -> tuple[Relation, ...]:
        """Return the relations that start at an extraction."""
        found = self._index.get("from")
        if found is None:
            found = {}
            for relation in self.relations:
                found.setdefault(relation.source_id, []).append(relation)
            self._index["from"] = found
        return tuple(
            r for r in found.get(extraction_id, ()) if kind is None or kind_matches(kind, r.kind)
        )

    def to_dict(self) -> dict[str, Json]:
        """Return the ``extraction/1`` form. Matched text is included, the document is not."""
        encode = self.codec.encode
        extractions: list[Json] = [
            {
                "id": e.id,
                "kind": e.kind,
                "start": e.start,
                "end": e.end,
                "text": e.text,
                "value": encode(e.value),
                "alternatives": [encode(value) for value in e.alternatives],
                "locale": e.locale,
                "confidence": e.confidence,
                "raw_score": e.raw_score,
                "evidence": _spans(e.evidence),
                "parts": [
                    {"role": p.role, "start": p.start, "end": p.end, "value": encode(p.value)}
                    for p in e.parts
                ],
                "attributes": cast("dict[str, Json]", dict(e.attributes)),
                "provenance": _provenance(e.provenance),
            }
            for e in self.extractions
        ]
        relations: list[Json] = [
            {
                "id": r.id,
                "kind": r.kind,
                "source_id": r.source_id,
                "target_id": r.target_id,
                "target_type": r.target_type,
                "confidence": r.confidence,
                "raw_score": r.raw_score,
                "evidence": _spans(r.evidence),
                "provenance": _provenance(r.provenance),
            }
            for r in self.relations
        ]
        return {
            "schema": SCHEMA,
            "offset_unit": "codepoint",
            "locale": self.locale,
            "settings": None
            if self.settings is None
            else {
                "extractors": list(self.settings.extractors),
                "overlaps": self.settings.overlaps,
                "min_confidence": self.settings.min_confidence,
            },
            "document": {
                "source_id": self.document.source_id,
                "sha256": self.document.sha256,
                "length": len(self.document.text),
            },
            "extractions": extractions,
            "relations": relations,
            "issues": [
                {"code": i.code, "message": i.message, "extractor_id": i.extractor_id}
                for i in self.issues
            ],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Return the ``extraction/1`` form as a JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], text: str | Document, *, codec: ValueCodec | None = None
    ) -> ExtractionResult:
        """Rebuild a result. Raises ``ValueError`` when ``text`` is not the same text.

        Pass ``engine.codec`` when the result has plug-in value types.
        """
        if data.get("schema") != SCHEMA:
            raise ValueError(f"the JSON is not in the {SCHEMA!r} format")
        used = codec or _DEFAULT_CODEC
        document = (
            text if isinstance(text, Document) else Document(text, data["document"]["source_id"])
        )
        if document.sha256 != data["document"]["sha256"]:
            raise ValueError("the text is not the one these results came from")
        size = len(document.text)
        extractions: list[Extraction[object]] = []
        for item in data["extractions"]:
            start, end = item["start"], item["end"]
            if not 0 <= start < end <= size or document.text[start:end] != item["text"]:
                raise ValueError("an extraction does not match the text at its position")
            extractions.append(
                Extraction(
                    id=item["id"],
                    kind=item["kind"],
                    start=start,
                    end=end,
                    text=item["text"],
                    value=used.decode(item["value"]),
                    alternatives=tuple(used.decode(value) for value in item["alternatives"]),
                    locale=item["locale"],
                    confidence=item["confidence"],
                    raw_score=item["raw_score"],
                    evidence=_read_spans(item["evidence"]),
                    parts=tuple(
                        Part(p["role"], p["start"], p["end"], used.decode(p["value"]))
                        for p in item["parts"]
                    ),
                    attributes=freeze_attributes(item["attributes"]),
                    provenance=_known(Provenance, item["provenance"]),
                )
            )
        relations = tuple(
            _known(
                Relation,
                {
                    **item,
                    "evidence": _read_spans(item["evidence"]),
                    "provenance": _known(Provenance, item["provenance"]),
                },
            )
            for item in data["relations"]
        )
        issues = tuple(_known(Issue, item) for item in data["issues"])
        settings = None
        if saved := data.get("settings"):
            settings = _known(RunSettings, {**saved, "extractors": tuple(saved["extractors"])})
        return cls(
            document, tuple(extractions), relations, issues, data.get("locale"), used, settings
        )


def _known[T](cls: type[T], data: Mapping[str, Any]) -> T:
    """Build a dataclass, ignoring fields that a later release may have added."""
    names = {f.name for f in fields(cast("Any", cls))}
    return cls(**{name: value for name, value in data.items() if name in names})


def _spans(spans: tuple[Span, ...]) -> list[Json]:
    return [{"start": span.start, "end": span.end} for span in spans]


def _read_spans(items: list[dict[str, int]]) -> tuple[Span, ...]:
    return tuple(Span(item["start"], item["end"]) for item in items)


def _provenance(p: Provenance) -> dict[str, Json]:
    return {
        "extractor_id": p.extractor_id,
        "extractor_version": p.extractor_version,
        "rule_id": p.rule_id,
        "locale": p.locale,
        "view": p.view,
    }
