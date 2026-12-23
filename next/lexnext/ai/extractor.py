"""Fields as an extractor, so that their values join all other results.

Bundled plug-ins never use a model or the network. This one exists only when a
caller builds it and adds it to a registry.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Final

from lexnext.ai.asking import Asker
from lexnext.ai.errors import ModelError
from lexnext.ai.fields import Field, FieldValue, check_fields
from lexnext.ai.models import Model
from lexnext.ai.prompts import PROMPT_VERSION
from lexnext.ai.results import Found
from lexnext.core.plugins import Candidate, Context, ExtractorSpec
from lexnext.core.values import TextValue
from lexnext.core.views import TextView


class FieldExtractor:
    """Runs :func:`~lexnext.ai.fill` inside ``extract()``.

    Every candidate's span is a checked quote, or the value itself for ``text``
    fields. The other quotes are its evidence. If the model fails on any part of
    the document, the extractor fails too, instead of quietly finding less.

    Values that failed the checks or are doubtful, and different values for a field that is not
    ``many``, give no candidate. Use :func:`~lexnext.ai.fill` to see those.

    A model may answer differently on another day, so results are only as
    repeatable as the model. Use :class:`~lexnext.ai.Replay` to pin them.
    """

    def __init__(
        self,
        fields: Iterable[Field],
        *,
        model: Model,
        extractor_id: str = "ai.fields",
        locales: Iterable[str] = ("und",),
        **options: Any,
    ) -> None:
        self._fields: Final = check_fields(tuple(fields))
        self._asker: Final = Asker(model, **options)
        self.spec: Final = ExtractorSpec(
            id=extractor_id,
            version=f"1.0.0+prompt.{PROMPT_VERSION}",
            kinds=frozenset(field.result_kind for field in self._fields),
            locales=frozenset(locales),
            nested=True,
        )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Return one candidate for each value."""
        filled = self._asker.fill(view.document, self._fields)
        if any(issue.code == "part_not_read" for r in filled.results for issue in r.issues):
            raise ModelError("not_read", "the model did not read the whole document")
        for field in self._fields:
            for found in filled[field.name].found:
                if found.support != "doubtful":
                    yield self._candidate(field, found)

    def _candidate(self, field: Field, found: Found) -> Candidate:
        first, *others = found.quotes
        span = found.position or first.span
        evidence = [q.span for q in (found.quotes if found.position else others)]
        return Candidate(
            kind=field.result_kind,
            start=span.start,
            end=span.end,
            value=_core_value(found.value),
            alternatives=tuple(_core_value(v) for v in found.other_readings),
            rule_id=found.support,
            evidence=tuple(evidence),
            attributes={"field": field.name, "model": self._asker.model.name},
        )


def _core_value(value: FieldValue) -> object:
    if isinstance(value, bool):
        return TextValue("yes" if value else "no")
    if isinstance(value, str):
        return TextValue(" ".join(value.split()))
    return value
