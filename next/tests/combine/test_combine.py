import json
import random
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from lexnext import (
    Candidate,
    ConfigurationError,
    Engine,
    ExtractorSpec,
    Link,
    Part,
    Registry,
    Span,
    TextValue,
)
from lexnext.combine import (
    Chooser,
    Combined,
    Family,
    Labelled,
    Weights,
    choose,
    fit,
    pool,
    second_look,
)
from lexnext.combine.fit import cut_offs, logistic
from lexnext.combine.signals import signals
from lexnext.testing import check_extractor, check_hostile, check_scaling

NOTE = Family(name="note", kinds=frozenset({"note", "memo"}))
DUTY = Family(name="duty", kinds=frozenset({"duty"}), main="action", cue="trigger")
BOTH = frozenset({"t.rules", "t.model"})
ORDER = ("t.rules", "t.model")


class Finds:
    """Finds every match of a pattern."""

    def __init__(self, name, pattern, kinds=("note",), *, score=None, version="1", **given):
        self.spec = ExtractorSpec(
            id=name,
            version=version,
            kinds=frozenset(kinds),
            locales=frozenset({"en"}),
            nested=True,
            **given,
        )
        self._pattern = re.compile(pattern)
        self._score = score

    def extract(self, view, context):
        for m in self._pattern.finditer(view.text):
            yield Candidate(
                kind=min(self.spec.kinds),
                start=m.start(),
                end=m.end(),
                value=TextValue(m[0].lower()),
                raw_score=self._score,
                rule_id="plain",
            )


def chooser(fitted=None, family=NOTE, versions=None, order=ORDER):
    return Chooser(
        family=family,
        order=order,
        versions=versions or dict.fromkeys(order, "1"),
        fitted=fitted or {},
    )


def note(start, end, kind="note", **given):
    return Candidate(kind=kind, start=start, end=end, **given)


def run(extractor, text):
    registry = Registry()
    registry.add(extractor)
    return list(Engine(registry).extract(text, locale="en", overlaps="all"))


def test_pool_joins_the_same_fact_and_keeps_one_find_per_source():
    finds = [
        ("t.rules", note(0, 10)),
        ("t.model", note(1, 10)),
        ("t.model", note(0, 9, "memo")),
        ("t.model", note(50, 60)),
        ("t.rules", note(12, 20, "other")),
    ]
    groups = pool(finds, ORDER, NOTE)
    assert [g.sources for g in groups] == [("t.rules", "t.model"), ("t.model",), ("t.model",)]
    assert sum(len(g.finds) for g in groups) == 4


def test_pool_does_not_join_neighbours_or_small_overlaps():
    groups = pool([("t.rules", note(0, 10)), ("t.model", note(9, 30))], ORDER, NOTE)
    assert len(groups) == 2


def test_a_shared_cue_joins_finds_of_different_length():
    def duty(end):
        return note(0, end, "duty", parts=(Part("trigger", 0, 5), Part("action", 6, end)))

    groups = pool([("t.rules", duty(100)), ("t.model", duty(20))], ORDER, DUTY)
    assert len(groups) == 1


def test_pool_does_not_depend_on_the_order_of_finds():
    rng = random.Random(1)
    finds = []
    for source in ORDER:
        for _ in range(60):
            start = rng.randrange(400)
            finds.append((source, note(start, start + rng.randrange(1, 40))))
    want = pool(finds, ORDER, NOTE)
    rng.shuffle(finds)
    assert pool(finds, ORDER, NOTE) == want


def test_without_a_measurement_only_the_most_trusted_source_counts():
    extractor = Combined(
        "t.both", "1", [Finds("t.rules", "alpha"), Finds("t.model", "alpha|beta")], [chooser()]
    )
    found = run(extractor, "alpha beta")
    assert [x.text for x in found] == ["alpha"]
    assert found[0].raw_score is None
    assert found[0].attribute("sources") == "t.rules"
    assert found[0].attribute("doubtful") is None
    assert found[0].provenance.rule_id == "plain"


def test_each_set_of_sources_has_its_own_weights():
    fitted = {
        BOTH: Weights(0.0, {"sources=t.model": -3.0, "sources=t.model+t.rules": 3.0}, 0.2, 0.6),
        frozenset({"t.rules"}): Weights(0.0, {}, 0.2, 0.6),
    }
    rules, model = Finds("t.rules", "alpha|gamma"), Finds("t.model", "alpha|beta", score=0.9)
    both = run(Combined("t.x", "1", [rules, model], [chooser(fitted)]), "alpha beta gamma")
    assert [(x.text, x.attribute("doubtful")) for x in both] == [("alpha", False), ("gamma", True)]
    assert both[0].provenance.rule_id == "t.model+t.rules"
    assert both[0].attribute("sources") == "t.rules t.model"
    alone = run(Combined("t.x", "1", [rules], [chooser(fitted)]), "alpha beta gamma")
    assert [(x.text, x.raw_score) for x in alone] == [("alpha", 0.5), ("gamma", 0.5)]


def test_other_values_and_parts_are_kept():
    family = replace(NOTE, parts_from=(("when", "t.model"),))
    ch = chooser({BOTH: Weights(9.0, {}, 0.5, 0.5)}, family)
    ours = note(0, 5, value=TextValue("a"), parts=(Part("who", 0, 1), Part("when", 1, 2)))
    theirs = note(0, 5, value=TextValue("b"), parts=(Part("when", 3, 5),))
    (out,) = choose(ch, [("t.rules", ours), ("t.model", theirs)], "abcde", ORDER)
    assert out.value == TextValue("a")
    assert out.alternatives == (TextValue("b"),)
    assert out.parts == (Part("who", 0, 1), Part("when", 3, 5))


def test_kinds_without_a_chooser_come_from_the_first_source_that_has_them():
    sources = [
        Finds("t.rules", "alpha"),
        Finds("t.model", "beta", ("extra",)),
        Finds("t.more", "gamma", ("extra",)),
    ]
    found = run(Combined("t.x", "1", sources, [chooser()]), "alpha beta gamma")
    assert [x.text for x in found] == ["alpha", "beta"]


def test_a_chooser_for_another_version_is_refused():
    rules = Finds("t.rules", "alpha", version="2")
    with pytest.raises(ConfigurationError, match="fit it again"):
        Combined("t.x", "1", [rules], [chooser()])


def test_sources_must_fit_together():
    one = Finds("t.rules", "a")
    with pytest.raises(ConfigurationError, match="same id"):
        Combined("t.x", "1", [one, one])
    with pytest.raises(ConfigurationError, match="same kind"):
        Combined("t.x", "1", [one], [chooser(), chooser()])
    with pytest.raises(ConfigurationError, match="at least one"):
        Combined("t.x", "1", [])


def test_links_follow_their_own_source_and_vanish_with_their_target():
    class Linked(Finds):
        def extract(self, view, context):
            for i, c in enumerate(super().extract(view, context)):
                links = (Link(kind="note.next", key=str(i - 1)),) if i else ()
                yield replace(c, key=str(i), links=links)

    given = {"relations": frozenset({"note.next"})}
    sources = [Linked("t.rules", r"alpha|beta", **given), Linked("t.model", r"beta|gamma", **given)]
    registry = Registry()
    registry.add(Combined("t.x", "1", sources, [chooser({BOTH: Weights(9.0, {}, 0.5, 0.5)})]))
    result = Engine(registry).extract("alpha beta gamma", locale="en", overlaps="all")
    by_id = {x.id: x.text for x in result}
    # gamma's link pointed at the model's beta, and the rules' beta was kept instead
    links = [(by_id[r.source_id], by_id[r.target_id]) for r in result.relations]
    assert links == [("beta", "alpha")]


def test_the_version_names_every_source():
    sources = [Finds("t.rules", "a", version="1.2"), Finds("t.model", "a", version="3")]
    assert Combined("t.x", "0.1", sources).spec.version == "0.1+1.2+3"


def labelled(count=40, seed=3):
    """Contracts where the model is right above 0.5 and lone rules are mostly wrong."""
    rng = random.Random(seed)
    out = []
    for n in range(count):
        finds, right = [], set()
        for i in range(12):
            start = i * 20
            score = rng.random()
            seen = rng.random() < 0.8
            if seen:
                finds.append(("t.model", note(start, start + 10, raw_score=score)))
            if rng.random() < 0.8 or not seen:
                finds.append(("t.rules", note(start, start + 10, rule_id="plain")))
            if rng.random() < (0.95 if seen and score > 0.5 else 0.1):
                right.add(start)

        def judge(groups, right=frozenset(right)):
            return [g.first.main.start in right for g in groups]

        out.append(
            Labelled(unit=f"u{n}", text="x" * 260, finds=finds, judge=judge, facts=len(right))
        )
    return out


def test_fit_learns_whom_to_trust():
    versions = dict.fromkeys(ORDER, "1")
    learned = fit(labelled(), family=NOTE, order=ORDER, versions=versions, dataset="made up")
    assert set(learned.fitted) == {BOTH, frozenset({"t.rules"}), frozenset({"t.model"})}
    unseen = labelled(seed=4)

    def f1(ran, keep):
        right = kept = 0
        for contract in unseen:
            groups = pool([f for f in contract.finds if f[0] in ran], ran, NOTE)
            some = keep(contract, groups)
            right += sum(contract.judge(some))
            kept += len(some)
        return 2 * right / (kept + sum(c.facts for c in unseen))

    def chosen(contract, groups):
        decisions = learned.decide(groups, signals(groups, contract.text), ORDER)
        return [d.group for d in decisions if d.keep]

    alone = max(f1((source,), lambda _, groups: groups) for source in ORDER)
    assert f1(ORDER, chosen) > alone + 0.1
    data = json.loads(json.dumps(learned.to_dict()))
    assert Chooser.from_dict(data) == learned
    again = fit(labelled(), family=NOTE, order=ORDER, versions=versions, dataset="made up")
    assert again == learned


def test_fit_needs_enough_units():
    with pytest.raises(ValueError, match="units"):
        fit(labelled(3), family=NOTE, order=ORDER, versions={}, dataset="")


def test_unknown_format_is_refused():
    with pytest.raises(ValueError, match="format"):
        Chooser.from_dict({"format": 99})


def test_logistic_finds_the_known_answer():
    rows = [({"a": 1.0}, i < 80) for i in range(100)] + [({}, i < 20) for i in range(100)]
    base, weights = logistic(rows, ridge=1e-6)
    assert base == pytest.approx(-1.3863, abs=1e-3)
    assert weights["a"] == pytest.approx(2.7726, abs=1e-3)


def test_cut_offs():
    scored = [(0.9, True), (0.8, True), (0.7, False), (0.6, True), (0.2, False)]
    assert cut_offs(scored, 3, 1.0) == (0.6, 0.8)
    assert cut_offs(scored, 3, 0.75) == (0.6, 0.6)
    assert cut_offs([(0.5, True), (0.5, False)], 1, 1.0) == (0.5, 1.0)


def test_a_second_models_verdict_counts_when_it_is_there():
    groups = pool([("t.rules", note(0, 5))], ORDER, NOTE)
    assert "check" not in signals(groups, "abcde")[0]
    assert signals(groups, "abcde", {(0, 5, "note"): 0.9})[0]["check"] > 0
    assert groups[0].first.main == Span(0, 5)


def second_model(answers, asked):
    """Stands in for ``Checker.check_finds``. Finds without an answer are left out."""

    def check(finds, text):
        for find in finds:
            asked.append(find.text)
            if find.text in answers:
                yield SimpleNamespace(
                    find=find, verdict=SimpleNamespace(support=answers[find.text])
                )

    return check


def test_a_second_look_replaces_the_mark_in_both_directions():
    text = "alpha beta gamma delta"
    finds = run(Finds("t.rules", r"\w+"), text)
    marks = {"alpha": False, "beta": True, "gamma": True}
    finds = [
        replace(f, attributes=(("doubtful", marks[f.text]),)) if f.text in marks else f
        for f in finds
    ]
    answers = {"alpha": "open", "beta": "supported"}
    looked = second_look(finds, text, second_model(answers, []))
    assert [x.find for x in looked] == finds
    assert [x.doubtful for x in looked] == [True, False, True, None]
    assert [x.support for x in looked] == ["open", "supported", None, None]


def test_a_second_look_can_be_kept_short():
    text = "alpha beta gamma"
    scores = {"alpha": 0.9, "beta": 0.2, "gamma": None}
    finds = [replace(f, raw_score=scores[f.text]) for f in run(Finds("t.rules", r"\w+"), text)]
    for most, expected in ((0, []), (1, ["gamma"]), (2, ["gamma", "beta"])):
        asked = []
        looked = second_look(finds, text, second_model({}, asked), most=most)
        assert asked == expected
        assert len(looked) == 3
    with pytest.raises(ValueError, match="negative"):
        second_look(finds, text, second_model({}, []), most=-1)


def test_plug_in_rules():
    fitted = {BOTH: Weights(0.0, {"score:t.model": 1.0}, 0.3, 0.6)}
    extractor = Combined(
        "t.x",
        "1",
        [Finds("t.rules", r"\b[a-m]\w+"), Finds("t.model", r"\b[g-z]\w+", score=0.7)],
        [chooser(fitted)],
    )
    samples = ["The tenant shall keep the garden tidy.", "alpha gamma zeta " * 5]
    check_extractor(extractor, samples, "en")
    check_scaling(extractor, samples[0])
    check_hostile(extractor)
