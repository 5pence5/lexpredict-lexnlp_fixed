"""Tests for running a batch in separate processes."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import os

import pytest

from lexnlp.extract.batch import extract_batch, extract_batch_with_progress
from lexnlp.extract.batch.async_extract import create_executor, default_max_workers


def _words_and_pid(text: str) -> list[tuple[str, int]]:
    if text == "bad":
        raise ValueError("bad document")
    return [(word, os.getpid()) for word in text.split()]


class _NeedsTwoArguments(Exception):
    """Pickles, but cannot be unpickled, like many library exceptions."""

    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"{first} {second}")


def _raise_unpicklable(text: str) -> list[str]:
    raise _NeedsTwoArguments("cannot", text)


@pytest.mark.parametrize("run", [extract_batch, extract_batch_with_progress])
def test_processes_keep_order_and_isolate_failures(run) -> None:
    results = run(_words_and_pid, ["a b", "bad", "c"], executor="process", max_workers=2)

    assert [[word for word, _ in r.annotations] for r in results] == [["a", "b"], [], ["c"]]
    assert [type(r.error) for r in results] == [type(None), ValueError, type(None)]
    assert all(pid != os.getpid() for r in results for _, pid in r.annotations)


def test_an_exception_that_cannot_be_pickled_does_not_break_the_batch() -> None:
    results = extract_batch(_raise_unpicklable, ["one", "two"], executor="process", max_workers=1)

    assert [str(r.error) for r in results] == ["_NeedsTwoArguments: cannot one", "_NeedsTwoArguments: cannot two"]


def test_threads_return_the_original_exception() -> None:
    results = extract_batch(_raise_unpicklable, ["one"])

    assert isinstance(results[0].error, _NeedsTwoArguments)


def test_annotations_survive_the_trip_between_processes() -> None:
    from lexnlp.extract.en.percents import get_percent_annotations

    texts = ["The rate is 5.5 percent.", "Nothing here."]
    serial, parallel = (extract_batch(get_percent_annotations, texts, executor=kind) for kind in ("thread", "process"))

    assert [r.error for r in parallel] == [None, None]
    assert len(parallel[0].annotations) == 1
    assert [[(a.coords, a.to_dictionary()) for a in r.annotations] for r in parallel] == [
        [(a.coords, a.to_dictionary()) for a in r.annotations] for r in serial
    ]


def test_threads_do_not_compete_by_default() -> None:
    assert default_max_workers("thread") == 1
    assert default_max_workers("process") >= 1


def test_unknown_executor_is_rejected() -> None:
    with pytest.raises(ValueError, match="executor"):
        create_executor("fiber", 1)
