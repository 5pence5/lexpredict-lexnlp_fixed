# SPDX-License-Identifier: MIT
"""The facts model's plumbing, tested with made-up scores. No model is needed."""

import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from lexnext import Engine, ExtractionResult, Registry
from lexnext.extractors.deadlines.finds import TimeFind
from lexnext.extractors.facts import (
    DateFind,
    FactExtractor,
    Facts,
    PartyFind,
    register_with,
    time_limits,
)
from lexnext.extractors.facts.decode import Form, best_path, softmax, stretches
from lexnext.extractors.facts.extractor import add_values
from lexnext.extractors.facts.reader import RELATIONS, Marks, gather, windows
from lexnext.models import ModelUnavailableError
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling

OUT, START, IN = (0.9, 0.05, 0.05), (0.05, 0.9, 0.05), (0.05, 0.05, 0.9)


def places(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]


def test_inside_needs_a_start() -> None:
    assert best_path([]) == []
    assert best_path([OUT, START, IN, OUT]) == [0, 1, 2, 0]
    path = best_path([IN, IN, OUT, IN])
    assert all(b != 2 or a in (1, 2) for a, b in zip([0, *path], path, strict=False))


def test_softmax_survives_large_scores() -> None:
    assert softmax([1000.0, 0.0]) == [1.0, 0.0]
    assert sum(softmax([-3.0, 2.0, 2.0])) == pytest.approx(1)


def test_finds_are_whole_words_without_loose_punctuation() -> None:
    text = "By the Contractor, today"
    tokens = [(0, 2), (3, 6), (7, 12), (12, 18), (19, 24)]
    [one] = stretches(text, tokens, [OUT, OUT, OUT, START, OUT])
    assert text[one.start : one.end] == "Contractor"
    [one] = stretches(text, [(0, 2), (3, 6), (7, 18), (17, 18)], [OUT, OUT, START, IN])
    assert text[one.start : one.end] == "Contractor"


@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 12, 13, 50, 101])
@pytest.mark.parametrize("size", [2, 3, 8, 11])
def test_windows_take_every_token_once(count: int, size: int) -> None:
    taken: list[int] = []
    for start, end, first, last in windows(count, size):
        assert start <= first < last <= end <= start + size
        taken += range(first, last)
    assert taken == list(range(count))


TEXT = "Hire form. The hirer pays the Council. The hirer leaves by ten. Acme Ltd is the caretaker."


def marks(text: str, tags: dict[str, tuple[int, list[float]]]) -> Marks:
    """Mark each of the given words as a mention: 1 enters the contract, 3 does not."""
    where = places(text)
    mention, vectors = [], []
    for a, b in where:
        tag, vector = tags.get(text[a:b], (0, [0.0, 0.0]))
        mention.append([0.96 if i == tag else 0.01 for i in range(5)])
        vectors.append(vector)
    nothing = [OUT] * len(where)
    layers: dict[str, Sequence[Sequence[float]]] = {
        "mention": mention,
        "deadline": nothing,
        "anchor": nothing,
        "date": [[0.92, *[0.008] * 10]] * len(where),
        "relation": [[1.0, *[0.0] * 7]] * len(where),
    }
    return Marks(where, layers, vectors, [[0.0, 0.0]] * len(where))


def test_uses_of_one_party_are_joined() -> None:
    tags = {"hirer": (1, [1.0, 0.0]), "Council": (1, [0.0, 1.0]), "Acme": (3, [1.0, 1.0])}
    found = gather(TEXT, marks(TEXT, tags), 8, -4)
    assert [p.name for p in found.parties] == ["hirer", "Council"]
    same = tags | {"Council": (1, [1.0, 0.0])}
    [one] = gather(TEXT, marks(TEXT, same), 8, -4).parties
    assert {one.name, *(f.text for f in one.others)} == {"hirer", "Council"}


def test_time_limits_carry_their_event() -> None:
    text = "Pay within ten days of delivery."
    where = places(text)
    quiet = [[0.96, 0.01, 0.01, 0.01, 0.01]] * len(where)
    relation = [[0.0] * len(RELATIONS) for _ in where]
    relation[1][RELATIONS.index("within")] = 1.0
    layers: dict[str, Sequence[Sequence[float]]] = {
        "mention": quiet,
        "deadline": [OUT, START, IN, IN, IN, IN, OUT],
        "anchor": [OUT, OUT, OUT, OUT, OUT, START, OUT],
        "date": [[0.92, *[0.008] * 10]] * len(where),
        "relation": relation,
    }
    zero = [[0.0, 0.0]] * len(where)
    [one] = gather(text, Marks(where, layers, zero, zero), 8, -4).times
    assert text[one.start : one.end] == "within ten days of delivery"
    assert one.relation == "within"
    assert one.event is not None
    assert text[slice(*one.event)] == "delivery"


class Fixed:
    def __init__(self, facts: Facts) -> None:
        self._facts = facts

    def facts(self, text: str) -> Facts:
        return self._facts


def run(text: str, facts: Facts) -> ExtractionResult:
    registry = Registry()
    register_with(registry, Fixed(facts))
    return Engine(registry).extract(text, locale="en")


CONTRACT = (
    'This Agreement is made between Acme Ltd (the "Supplier") and Beta Inc (the "Buyer").\n\n'
    "The Buyer shall pay within 30 days of delivery. The hirer must book well in advance of use."
)


def find(name: str, *others: Form) -> PartyFind:
    at = CONTRACT.index(name)
    return PartyFind(name, at, at + len(name), others, 0.9)


def test_the_model_adds_only_what_is_new() -> None:
    alone = run(CONTRACT, Facts())
    at = CONTRACT.index("in advance")
    limit = TimeFind(at, len(CONTRACT) - 1, "before", (at + 14, len(CONTRACT) - 1), 0.8)
    seen = CONTRACT.index("within 30")
    again = TimeFind(seen, seen + 26, "within", (seen + 18, seen + 26), 0.8)
    both = run(CONTRACT, Facts((find("Acme Ltd"),), (limit, again)))
    [new] = [i for i in both if str(i.provenance.rule_id).startswith("model-")]
    assert new.kind == "deadline"
    assert len(both) == len(alone) + 1


def test_parties_are_added_only_where_the_rules_find_too_few() -> None:
    enough = run(CONTRACT, Facts((find("hirer"),)))
    assert [i.text for i in enough.of_kind("party")] == ["Acme Ltd", "Beta Inc"]
    text = "The hirer and the Library Service use the hall on the terms below."
    facts = Facts(
        tuple(
            PartyFind(name, text.index(name), text.index(name) + len(name), (), 0.9)
            for name in ("hirer", "Library Service")
        )
    )
    assert len(run(text, Facts()).of_kind("party")) < 2
    assert [i.text for i in run(text, facts).of_kind("party")] == ["hirer", "Library Service"]


def test_doubtful_parties_and_blanks_are_left_out() -> None:
    text = "The Hirers and the Usher sign for [NAME OF COMPANY]."
    for name, score in (("Usher", 0.6), ("[NAME OF COMPANY", 0.95)):
        at = text.index(name)
        facts = Facts((PartyFind(name, at, at + len(name), (), score),))
        assert len(run(text, facts)) == len(run(text, Facts()))


def test_a_word_in_a_name_does_not_block_a_limit() -> None:
    text = "The Council shall report in advance of the annual funding agreement."
    at, end = text.index("in advance"), len(text) - 1
    result = run(text, Facts(times=(TimeFind(at, end, "before", (at + 14, end), 0.8),)))
    assert [i.kind for i in result if str(i.provenance.rule_id).startswith("model-")] == [
        "deadline"
    ]
    assert result.of_kind("recurrence")


def test_other_times_can_be_time_limits() -> None:
    text = (
        "The Tenant shall insure the hall during the Term. The Tenant shall report monthly. "
        "The Tenant shall pay within 30 days of 6 June 2020. The survey was done on 5 May 2020."
    )
    plain = run(text, Facts())
    assert [i.text for i in time_limits(plain)] == [i.text for i in plain.of_kind("deadline")]
    during, monthly = text.index("during"), text.index("monthly")
    within, end = text.index("within"), text.index(". The survey")
    result = run(
        text,
        Facts(
            times=(
                TimeFind(during, during + 15, "during", (during + 7, during + 15), 0.8),
                TimeFind(monthly, monthly + 7, "within", None, 0.8),
                TimeFind(within, end, "within", (within + 18, end), 0.8),
            )
        ),
    )
    assert len(result) == len(plain)
    assert [i.kind for i in time_limits(result)] == ["period.event", "recurrence", "deadline"]


def test_equal_overlaps_keep_the_first_rule_even_when_its_date_is_later() -> None:
    text = "Report each month on 5 May 2026. Report each month on 8 May 2026."
    # Each mark covers a recurrence and a date of ten characters each. Dates are read first.
    marks = [TimeFind(*m.span(), "by") for m in re.finditer(r"each month on \d May 2026", text)]
    dates = tuple(DateFind(*m.span(), "expiry", 0.9) for m in re.finditer(r"\d May 2026", text))
    result = run(text, Facts(times=tuple(reversed(marks)), dates=dates))
    assert [(e.kind, e.text) for e in time_limits(result)] == [
        ("date.expiry", "5 May 2026"),
        ("date.expiry", "8 May 2026"),
    ]


def test_a_date_gets_its_purpose() -> None:
    text = "This Agreement ends on 5 May 2030. The survey was done on 6 June 2020."
    at = text.index("5 May")
    result = run(text, Facts(dates=(DateFind(at, at + 10, "expiry", 0.9),)))
    before = {i.start: i for i in run(text, Facts())}
    assert [(i.kind, i.text) for i in result.of_kind("date.expiry")] == [
        ("date.expiry", "5 May 2030")
    ]
    assert [i.text for i in result.of_kind("date")] == ["5 May 2030", "6 June 2020"]
    assert all(i.value == before[i.start].value for i in result)


def test_the_last_signature_date_is_also_the_date_of_the_contract() -> None:
    text = "They agree to share the hall.\n\nSigned: J. Smith\nName: Jo Smith\nDate: 5 May 2030\n"
    at = text.index("5 May")
    assert [i.text for i in run(text, Facts()).of_kind("date.agreement")] == ["5 May 2030"]
    result = run(text, Facts(dates=(DateFind(at, at + 10, "signature", 0.9),)))
    assert [i.kind for i in result] == ["date.agreement", "date.signature"]


def test_a_date_away_from_any_signature_is_no_signature() -> None:
    text = "Staff handbook\nLast modified: 5 May 2030\nThey agree to share the hall.\n"
    at = text.index("5 May")
    result = run(text, Facts(dates=(DateFind(at, at + 10, "signature", 0.9),)))
    assert not result.of_kind("date.signature")


def test_the_last_signature_still_anchors_a_deadline_as_the_agreement_date() -> None:
    text = (
        "They agree to deliver within 7 days of the date of this Agreement.\n\n"
        "Signed: J. Smith\nName: Jo Smith\nDate: 3 May 2030\n\n"
        "Signed: A. Bond\nName: Alex Bond\nDate: 5 May 2030\n"
    )
    dates = tuple(DateFind(*m.span(), "signature", 0.9) for m in re.finditer(r"\d May 2030", text))
    result = run(text, Facts(dates=dates))
    assert [i.text for i in result.of_kind("date.signature")] == ["3 May 2030", "5 May 2030"]
    (agreement,) = result.of_kind("date.agreement")
    assert agreement.text == "5 May 2030"
    (anchor,) = [r for r in result.relations if r.kind == "anchored_to"]
    assert anchor.target_id == agreement.id


def test_dates_without_a_purpose_are_left_alone() -> None:
    text = "Ends 5 May"
    where = places(text)
    row = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.1, 0.0]  # start of an end date
    more = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.1]
    plain = [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0]
    empty = marks(text, {})
    layers = {**empty.layers, "date": [[1.0, *[0.0] * 10], row, more]}
    [one] = gather(text, Marks(where, layers, empty.begins, empty.ends), 8, -4).dates
    assert (text[one.start : one.end], one.role) == ("5 May", "expiry")
    layers["date"] = [[1.0, *[0.0] * 10], plain, [1.0, *[0.0] * 10]]
    assert not gather(text, Marks(where, layers, empty.begins, empty.ends), 8, -4).dates


def test_results_survive_json() -> None:
    result = run(CONTRACT, Facts((find("hirer"),)))
    assert result.to_json()


def test_a_missing_model_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        register_with(Registry(), tmp_path)


class Pattern:
    """Marks by pattern, so that it can stand in for a model on any text."""

    def facts(self, text: str) -> Facts:
        people = [m.span() for m in re.finditer(r"\bhirer\b", text)][:1]
        limits = re.finditer(r"in advance of (\w+)", text)
        return Facts(
            tuple(PartyFind(text[a:b], a, b, (), 0.9) for a, b in people),
            tuple(TimeFind(*m.span(), "before", m.span(1), 0.9) for m in limits),
        )


def test_plugin_rules() -> None:
    extractor = FactExtractor(Pattern())
    check_extractor(extractor, [CONTRACT, TEXT, ""], "en", setup=add_values)
    check_fragments(extractor, [CONTRACT], locale="en", setup=add_values, cuts=40)


def test_cost_grows_with_length() -> None:
    check_scaling(FactExtractor(Pattern()), CONTRACT, locale="en", setup=add_values)


def test_repetitive_text_is_not_slow() -> None:
    check_hostile(
        FactExtractor(Pattern()),
        locale="en",
        setup=add_values,
        extra=["hirer ", "in advance of use "],
    )
