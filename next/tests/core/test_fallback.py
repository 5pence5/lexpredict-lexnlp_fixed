"""Extractors whose results only fill the gaps that others leave."""

from __future__ import annotations

from lexnext import Candidate, ReferenceValue, extract

from .fakes import Fake, engine, finder, spec


def _law(plugin_id: str, start: int, end: int, status: str, **more: object) -> Fake:
    value = ReferenceValue("us", "full", status, title=plugin_id)  # type: ignore[arg-type]
    return Fake(
        spec(plugin_id, **more),
        lambda view, context: [Candidate(kind="ref", start=start, end=end, value=value)],
    )


def _winners(*extractors: Fake) -> list[str]:
    for order in (extractors, extractors[::-1]):
        result = extract("a long title of an act", locale="en", engine=engine(*order))
        names = [e.provenance.extractor_id for e in result]
    return names


def test_a_shorter_result_of_another_extractor_wins() -> None:
    spare = finder("t.spare", "long title", fallback=True)
    assert _winners(spare, finder("t.other", "title")) == ["t.other"]
    assert _winners(spare, finder("t.other", "act")) == ["t.spare", "t.other"]


def test_a_reference_without_a_law_does_not_stand_in_the_way() -> None:
    spare = finder("t.spare", "long title", fallback=True)
    assert _winners(spare, _law("t.other", 7, 12, "unresolved")) == ["t.spare"]
    assert _winners(spare, _law("t.other", 7, 12, "resolved")) == ["t.other"]
    assert _winners(spare, _law("t.other", 7, 12, "ambiguous")) == ["t.other"]


def test_two_fallbacks_compete_by_length() -> None:
    short = finder("t.a", "title", fallback=True)
    assert _winners(short, finder("t.b", "long title", fallback=True)) == ["t.b"]
