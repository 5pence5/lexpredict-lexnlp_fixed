from __future__ import annotations

import ast
import itertools
import math
import re
import subprocess
import sys
import threading
import time
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path

import pytest

import lexnext
from lexnext import LazyResource, PluginLoadError, Registry, default_engine, extract, testing
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling
from tests.clock import least_seconds

from .fakes import Fake, finder, spec

ROOT = Path(lexnext.__file__).parents[1]


def imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module


def test_nothing_imports_the_agpl_package():
    files = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts]
    assert files
    for path in files:
        for module in imported_modules(path):
            assert module.split(".")[0] != "lexnlp", f"{path} imports {module}"


def test_the_core_uses_only_itself_and_the_standard_library():
    package = lexnext.__name__
    for path in (ROOT / package / "core").rglob("*.py"):
        for module in imported_modules(path):
            assert module.split(".")[0] in {*sys.stdlib_module_names, package}
            assert module.split(".")[0] != package or module.startswith(f"{package}.core")


def test_import_loads_only_the_standard_library_and_is_light():
    code = (
        "import sys; before = set(sys.modules); import lexnext\n"
        "new = {m.split('.')[0] for m in set(sys.modules) - before}\n"
        "print(sorted(new - set(sys.stdlib_module_names) - {'lexnext'}))\n"
        "print('multiprocessing' in sys.modules)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, cwd=ROOT
    )
    assert done.stdout.split() == ["[]", "False"]


# Finding plug-ins


@pytest.fixture
def entry_points(monkeypatch):
    points = []
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: EntryPoints(points))
    monkeypatch.setattr("lexnext.core.api.bundled_plugins", tuple)
    monkeypatch.setattr("lexnext.core.api._default", None)
    return points


def register_good(registry):
    registry.add(finder("t.installed", "x"))


def register_bad(registry):
    raise RuntimeError("no")


def test_installed_plugins_are_found(entry_points):
    entry_points.append(EntryPoint("good", f"{__name__}:register_good", "lexnext.plugins"))
    if __name__ not in sys.modules:
        pytest.skip("this module is not importable by name")
    assert len(extract("x", locale="en")) == 1
    assert default_engine() is default_engine()
    entry_points.append(EntryPoint("bad", f"{__name__}:register_bad", "lexnext.plugins"))
    with pytest.raises(PluginLoadError, match="bad"):
        default_engine(skip=["other"])
    assert default_engine(skip=["bad"]).supported()


def test_bundled_plugins_load():
    """Every plug-in in this repository registers without clashing with another."""
    assert default_engine() is not None


# The test kit must catch what it promises to catch


def test_kit_accepts_a_good_extractor():
    good = finder("t.good", r"REF-\d+", triggers={"REF-"})
    check_extractor(good, ["REF-1 REF-22", "none"], "en")
    check_scaling(good, "REF-1 and some words")
    check_hostile(good, extra=["REF-"])
    check_fragments(good, ["REF-1 REF-22"])


def test_kit_rejects_extractors_that_need_whole_sentences():
    def run(view, context):
        if view.text.endswith("the"):
            raise IndexError
        return []

    with pytest.raises(AssertionError, match="before position 7"):
        check_fragments(Fake(spec("t.x"), run), ["Pay the fee."])


def stateful():
    calls = itertools.count()
    return Fake(spec("t.x"), lambda v, c: finder("t.x", "x" if next(calls) else "xx").run(v, c))


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (stateful(), "two runs differ"),
        (finder("t.x", "xx", triggers={"y"}), "found nothing"),
        (finder("t.x", "xx|z", triggers={"z"}), "triggers hide"),
    ],
)
def test_kit_rejects(bad, message):
    with pytest.raises(AssertionError, match=message):
        check_extractor(bad, ["xx", "z"], "en")


@pytest.fixture
def clock(monkeypatch):
    """Replace the clock of the speed checks with one that a test moves on by hand."""
    now = [0.0]
    monkeypatch.setattr(testing, "_now", lambda: now[0])
    return now


def test_a_slow_machine_is_not_a_slow_extractor(clock):
    def steady(view, context):
        clock[0] += len(view.text) / 25_000
        return []

    def squared(view, context):
        clock[0] += (len(view.text) / 4500) ** 2
        return []

    check_hostile(Fake(spec("t.steady"), steady), characters=2000, seconds=0.07)
    with pytest.raises(AssertionError, match="2000 characters"):
        check_hostile(Fake(spec("t.squared"), squared), characters=2000, seconds=0.07)


def test_loading_at_first_use_is_not_measured(clock):
    waits = [0.3]

    def loads_late(view, context):
        if waits:
            clock[0] += waits.pop()
        return []

    check_hostile(Fake(spec("t.late"), loads_late), characters=1000, seconds=0.2)


def test_lazy_resource_loads_once_and_retries():
    loads = []

    def load():
        loads.append(1)
        time.sleep(0.02)
        if len(loads) == 1:
            raise OSError("try again")
        return "ready"

    resource = LazyResource(load)
    with pytest.raises(OSError, match="again"):
        resource.get()
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(resource.get())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == ["ready"] * 8
    assert len(loads) == 2


def test_registry_rejects_wrong_objects():
    with pytest.raises(TypeError):
        Registry().add(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="set of strings"):
        spec("t.a", kinds="date")
    for bad in ({"kinds": {"Bad"}}, {"locales": set()}, {"triggers": set()}, {"version": ""}):
        with pytest.raises(ValueError, match=r"."):
            spec("t.a", **bad)
    with pytest.raises(ValueError, match="dotted"):
        spec("plain")


# The speed checks. Most run on the clock that a test moves on, with the limits that authors get.


def costs(clock, seconds):
    """An extractor that takes as long as ``seconds`` says for its number of characters."""

    def run(view, context):
        clock[0] += seconds(len(view.text))
        return []

    return Fake(spec("t.costs"), run)


@pytest.mark.parametrize(
    "seconds",
    [lambda n: n / 10_000, lambda n: n * math.log(n) / 100_000, lambda n: n**1.3 / 200_000],
    ids=["in step", "n log n", "a little more"],
)
def test_kit_accepts_a_slow_extractor_in_step_with_length(clock, seconds):
    check_scaling(costs(clock, seconds), "some words")
    check_hostile(costs(clock, seconds), samples=["some words."])


def test_kit_rejects_cost_that_grows_too_fast(clock):
    squared = costs(clock, lambda n: n**2 / 10**8)
    with pytest.raises(AssertionError, match=r"took 6\d times as long"):
        check_scaling(squared, "some words")
    with pytest.raises(AssertionError, match=r"20000 characters of letters took 4\.0 s"):
        check_hostile(squared)
    with pytest.raises(AssertionError, match=r"3\d characters of letters took"):
        check_hostile(costs(clock, lambda n: 2.0 ** (n - 35)))


def test_a_clock_with_wide_steps_is_no_fault(clock, monkeypatch):
    """Windows moves processor time on in steps of 1/64 s."""
    monkeypatch.setattr(testing, "_now", lambda: math.floor(clock[0] * 64) / 64)
    monkeypatch.setattr(testing, "_LONG_ENOUGH", 0.15)
    # The short text takes 0.030 s. One run of it can come out as 0.0156.
    check_scaling(costs(clock, lambda n: 0.030 * (n / 11) ** 1.2), "some words")
    with pytest.raises(AssertionError, match="times as long"):
        check_scaling(costs(clock, lambda n: n**2 / 10**5), "some words")


def test_kit_finds_a_slow_pattern_that_needs_a_real_start(clock):
    def run(view, context):
        for match in re.finditer(r"within \d+ days( *)", view.text):
            clock[0] += len(match[1]) ** 2 / 10**8
        return []

    late = Fake(spec("t.late"), run)
    check_hostile(late)
    with pytest.raises(AssertionError, match=r"spaces after 'within 30 days' took 4\.0 s"):
        check_hostile(late, samples=["within 30 days."])


def test_kit_rejects_slow_patterns_on_the_real_clock():
    endless = finder("t.endless", r"(?:a+)+$")

    def guarded(view, context):
        assert "a" * 50 not in view.text, "this would never end"
        return endless.run(view, context)

    with pytest.raises(AssertionError, match=r"\d\d characters of letters took"):
        check_hostile(Fake(spec("t.guarded"), guarded), seconds=0.1)

    # How long this takes depends on the machine, and so does the limit.
    pattern = r"within \d+ days *,? *of"
    text = "within 30 days" + " " * 6000 + " x"
    limit = least_seconds(lambda: re.search(pattern, text), enough=0.03) / 4
    late = finder("t.late", pattern)
    with pytest.raises(AssertionError, match="after 'within 30 days' took"):
        check_hostile(late, characters=6000, seconds=limit, samples=["within 30 days."])
