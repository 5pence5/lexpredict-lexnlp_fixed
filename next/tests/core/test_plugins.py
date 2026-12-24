from __future__ import annotations

import ast
import itertools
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


def test_kit_rejects_slow_extractors():
    def quadratic(view, context):
        for start in range(0, len(view.text), 20):
            view.text.count("q", start)
            sum(1 for _ in range(start // 20))
        return []

    slow = Fake(spec("t.slow"), quadratic)
    with pytest.raises(AssertionError, match="times as long"):
        check_scaling(slow, "some words " * 500)
    backtracking = finder("t.slow", r"(?:a+)+$")
    with pytest.raises(AssertionError, match="took"):
        check_hostile(backtracking, characters=2600, seconds=0.2)
    after_a_match = finder("t.slow", r"within \d+ days *,? *of")
    check_hostile(after_a_match, characters=40_000, seconds=0.2)
    with pytest.raises(AssertionError, match=r"after 'within 30 days' took"):
        check_hostile(after_a_match, samples=["within 30 days."], characters=40_000, seconds=0.2)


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
