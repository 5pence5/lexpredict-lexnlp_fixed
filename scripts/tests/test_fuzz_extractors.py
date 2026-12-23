from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from lexnlp.extract.common.annotations.amount_annotation import AmountAnnotation
from lexnlp.extract.common.annotations.url_annotation import UrlAnnotation
from scripts import fuzz_extractors as fuzz

CHEAP = "lexnlp.extract.en.urls.get_url_list"


def _target(function, name: str = "example", **options) -> fuzz.Target:
    return fuzz.Target(name, function, **options)


def test_every_kind_of_target_is_discovered() -> None:
    names = {target.name for target in fuzz.discover_targets()}
    assert {
        "lexnlp.extract.en.amounts.get_amounts",
        "lexnlp.extract.en.constraints.get_constraints",
        "lexnlp.extract.de.amounts.get_amount_annotation_list",
        "lexnlp.extract.all_locales.dates.get_date_annotations[pt]",
        "lexnlp.nlp.en.segments.sentences.get_sentence_list",
        "lexnlp.nlp.en.segments.hierarchy.segment_document",
        "lexnlp.extract.common.text_beautifier.TextBeautifier.unify_quotes_braces",
    } <= names
    assert len(names) > 300
    assert not any("._" in name for name in names)


def test_functions_with_other_arguments_are_left_out() -> None:
    def optional_text(text="", other=1): ...

    def sentence_only(sentence): ...

    def two_arguments(text, other): ...

    def by_locale(locale, text): ...

    assert [t.name for t in fuzz._targets_for("f", optional_text)] == ["f"]
    assert [t.takes_fragment for t in fuzz._targets_for("f", sentence_only)] == [True]
    assert list(fuzz._targets_for("f", two_arguments)) == []
    assert [t.locale for t in fuzz._targets_for("f", by_locale)] == ["en", "de", "es", "pt"]


def test_target_is_called_with_its_locale_and_generators_are_consumed() -> None:
    assert _target(lambda locale, text: (locale, text), locale="de")("a") == ("de", "a")
    assert _target(iter)("ab") == ["a", "b"]


def test_inputs_depend_only_on_the_seed() -> None:
    first, again, other = (list(fuzz.crash_inputs(seed, 40)) for seed in ("1", "1", "2"))
    assert first == again
    assert first != other
    assert len(first) == len(fuzz.EDGE_CASES) + len(fuzz.CONTROL_CHARACTERS) + len(fuzz.PASSAGES) + 40


def test_every_kind_of_damage() -> None:
    rng = random.Random(0)
    assert len({fuzz.damage("Die Prüfung am 5. Mai", rng) for _ in range(200)}) > 50


def test_time_limit_interrupts_and_is_removed() -> None:
    with pytest.raises(fuzz.TimeLimitReached), fuzz.time_limit(0.01):
        time.sleep(5)
    with fuzz.time_limit(0.01):
        pass
    time.sleep(0.03)


def test_crash_is_reported_once_with_its_shortest_text() -> None:
    def fail(text: str) -> str:
        if "\x00" in text:
            raise KeyError("no such\ud800")
        return text

    (finding,) = fuzz.check_crash(_target(fail), 0, 60)
    assert finding.problem == "KeyError at outside lexnlp"
    assert finding.text == "\x00"
    assert finding.detail.isascii()


def test_crash_names_the_line_of_the_library() -> None:
    from lexnlp.extract.en.amounts import text2num

    findings = fuzz.check_crash(_target(text2num), 0, 0)
    assert all(re.search(r" at lexnlp/extract/en/amounts\.py:\d+$", finding.problem) for finding in findings)
    assert findings
    assert fuzz.check_crash(_target(text2num, "lexnlp.extract.en.amounts.text2num"), 0, 0) == []


def test_hang_ends_the_check() -> None:
    calls = []

    def hang(text: str) -> None:
        calls.append(text)
        time.sleep(5)

    (finding,) = fuzz.check_crash(_target(hang), 0, 10, limit=0.01)
    assert finding.problem == "hang"
    assert len(calls) == 1


def test_changing_answers_are_reported() -> None:
    answers = iter(range(10_000))
    (finding,) = fuzz.check_crash(_target(lambda text: next(answers)), 0, 0)
    assert finding.problem == "different answers for the same text"


def test_bad_offsets_are_reported() -> None:
    (finding,) = fuzz.check_crash(_target(lambda text: [UrlAnnotation(coords=(0, 9000), url=text)]), 0, 0)
    assert finding.problem == "offsets outside the text"
    assert fuzz.bad_offsets([UrlAnnotation(coords=(0, 1), url="a"), "a", None], "a") == ""
    assert fuzz.bad_offsets([UrlAnnotation(coords=(3, 1), url="a")], "abc")
    assert fuzz.bad_offsets("abc", "abc") == ""


def test_equal_answers_have_equal_fingerprints() -> None:
    class Slotted:
        __slots__ = ("coords",)

        def __init__(self) -> None:
            self.coords = (0, 1)

    morning, evening = datetime(2020, 1, 1, 8), datetime(2020, 1, 1, 20)
    for one, other in [
        (morning, evening),
        ({"b", "a"}, {"a", "b"}),
        ({"when": morning}, {"when": evening}),
        ([AmountAnnotation((0, 1), value=1)], [AmountAnnotation((0, 1), value=1)]),
        (Slotted(), Slotted()),
        (object(), object()),
    ]:
        assert fuzz._fingerprint(one) == fuzz._fingerprint(other)
    assert fuzz._fingerprint([1]) != fuzz._fingerprint([2])


@pytest.fixture
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fuzz, "SCALING_NOTICEABLE", 0.01)
    monkeypatch.setattr(fuzz, "DOCUMENT_NOTICEABLE", 0.01)


def _quadratic(text: str) -> None:
    time.sleep((len(text) / 8000) ** 2 * 0.05)


def _linear(text: str) -> None:
    time.sleep(len(text) / 8000 * 0.02)


@pytest.mark.usefixtures("_short_waits")
def test_only_growth_beyond_the_text_is_a_slowdown() -> None:
    assert [f.text for f in fuzz.check_scaling(_target(_quadratic), ["a ", "b "])] == ["a ", "b "]
    assert fuzz.check_scaling(_target(_linear), ["a "]) == []
    assert fuzz.check_scaling(_target(len), ["a "]) == []
    many = fuzz.check_scaling(_target(_quadratic), list("abcdef"))
    assert len(many) == fuzz.MAX_SLOWDOWNS


@pytest.mark.usefixtures("_short_waits")
def test_a_call_over_the_limit_is_a_slowdown_even_if_both_are_slow() -> None:
    (finding,) = fuzz.check_scaling(_target(lambda text: time.sleep(1)), ["a "], limit=0.02)
    assert finding.problem == "slowdown"


@pytest.mark.usefixtures("_short_waits")
def test_document_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fuzz, "DOCUMENT_SMALL", 2000)
    lengths = []
    assert fuzz.check_document(_target(lambda text: lengths.append(len(text)))) == []
    assert lengths == [len(fuzz.PASSAGES[0]), 8000]
    assert [f.problem for f in fuzz.check_document(_target(_quadratic))] == ["slowdown"]
    assert fuzz.check_document(_target(_quadratic, takes_fragment=True)) == []


@pytest.mark.usefixtures("_short_waits")
def test_a_keyword_late_in_the_document_is_not_a_slowdown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fuzz, "DOCUMENT_SMALL", 2000)
    monkeypatch.setattr(fuzz, "_contracts", lambda: "a" * 7000 + "©" + "a" * 999)
    assert fuzz.check_document(_target(lambda text: _linear(text) if "©" in text else None)) == []
    (finding,) = fuzz.check_document(_target(lambda text: _quadratic(text) if "©" in text else None))
    assert finding.problem == "slowdown"


def test_run_one_runs_each_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fuzz, "check_scaling", lambda target: ["scaling"])
    monkeypatch.setattr(fuzz, "check_document", lambda target: ["document"])
    assert fuzz._run_one(("crash", CHEAP), seed=0, iterations=1)[3] == []
    assert fuzz._run_one(("scaling", CHEAP), seed=0, iterations=1)[3] == ["scaling"]
    assert fuzz._run_one(("document", CHEAP), seed=0, iterations=1)[3] == ["document"]


def test_worker_is_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    disabled = []
    monkeypatch.setattr(fuzz.logging, "disable", disabled.append)
    with pytest.warns(UserWarning):
        import warnings

        warnings.warn("still heard", UserWarning, stacklevel=1)
    fuzz._quiet_worker()
    assert disabled == [fuzz.logging.CRITICAL]


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert fuzz.main(["--list", "--match", CHEAP]) == 0
    assert capsys.readouterr().out.strip() == CHEAP
    assert fuzz.main(["--match", "no such function"]) == 2
    report = tmp_path / "new" / "report.json"
    assert (
        fuzz.main(["--mode", "crash", "--match", CHEAP, "--iterations", "2", "--jobs", "1", "--report", str(report)])
        == 0
    )
    assert json.loads(report.read_text()) == []
    assert "1 targets, seed 0, 0 findings" in capsys.readouterr().out


def test_findings_fail_the_run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class InlinePool:
        def __init__(self, *args, **kwargs) -> None: ...

        def __enter__(self) -> InlinePool:
            return self

        def __exit__(self, *args) -> None: ...

        def imap_unordered(self, run, jobs) -> Iterator:
            return map(run, jobs)

    class Context:
        Pool = InlinePool

    finding = fuzz.Finding(CHEAP, "hang", "over 1 seconds", "\ud800")
    monkeypatch.setattr(fuzz.multiprocessing, "get_context", lambda method: Context)
    monkeypatch.setattr(fuzz, "_run_one", lambda job, **options: (*job, 0.1, [finding]))
    assert fuzz.main(["--match", CHEAP]) == 1
    output = capsys.readouterr().out
    assert output.count(f"FAIL {CHEAP}: hang") == 3
    assert output.isascii()
