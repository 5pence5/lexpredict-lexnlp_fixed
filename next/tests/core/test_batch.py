from __future__ import annotations

import multiprocessing
import threading
import time

import pytest

from lexnext import (
    Document,
    DocumentTimeoutError,
    ExtractionResult,
    ExtractorError,
    UnknownKindError,
    WorkerCrashError,
    extract,
    extract_many,
)
from lexnext.core import batch

from .fakes import batch_engine, broken_factory, custom_value_engine

OPTIONS = {"locale": "en", "engine_factory": batch_engine}


def test_matches_serial_output_in_order():
    texts = [f"doc {i} " + f"REF-{i} " * (i % 7) for i in range(60)]
    engine = batch_engine()
    expected = [extract(t, locale="en", engine=engine) for t in texts]
    assert list(extract_many(texts, workers=1, **OPTIONS)) == expected
    assert list(extract_many(texts, workers=3, **OPTIONS)) == expected
    assert list(extract_many(texts, workers=2, max_pending=40, **OPTIONS)) == expected


def test_never_reads_too_far_ahead():
    read = 0

    def source():
        nonlocal read
        for i in range(30):
            read += 1
            yield f"REF-{i}"

    for done, _ in enumerate(extract_many(source(), workers=2, max_pending=5, **OPTIONS)):
        assert read <= done + 5


def test_closing_stops_the_workers():
    results = extract_many((f"REF-{i}" for i in range(1000)), workers=2, **OPTIONS)
    next(results)
    results.close()
    assert not multiprocessing.active_children()


def test_the_last_idle_worker_can_die_just_before_a_send(monkeypatch):
    start = batch._Pool._start
    wait = batch.wait
    attempts = 0

    def lose_first_worker(pool):
        nonlocal attempts
        slot = start(pool)
        attempts += 1

        def broken_pipe(work):
            slot.process.kill()
            raise BrokenPipeError

        if attempts == 1:
            monkeypatch.setattr(slot.connection, "send", broken_pipe)
        return slot

    def checked_wait(connections, timeout):
        # Waiting forever with no workers would hang this test as well as the batch.
        assert connections or timeout == 0
        return wait(connections, timeout)

    monkeypatch.setattr(batch._Pool, "_start", lose_first_worker)
    monkeypatch.setattr(batch, "wait", checked_wait)
    texts = ["REF-1", "REF-2"]
    results = list(extract_many(texts, workers=2, max_pending=1, **OPTIONS))
    assert [result.document.text for result in results] == texts
    assert attempts == 2
    assert not multiprocessing.active_children()


def test_a_crash_or_timeout_costs_one_document():
    texts = ["REF-0", "CRASH", "REF-2", "HANG", "REF-4", "FAIL", "REF-6"]
    results = list(
        extract_many(texts, workers=2, max_pending=8, timeout=2, on_error="collect", **OPTIONS)
    )
    assert [len(r) for r in results] == [1, 0, 1, 0, 1, 0, 1]
    assert [r.issues[0].code for r in results if r.issues] == [
        "worker_crashed",
        "timeout",
        "extractor_failed",
    ]
    assert [r.document.text for r in results] == texts


@pytest.mark.parametrize(
    ("text", "error"),
    [("CRASH", WorkerCrashError), ("HANG", DocumentTimeoutError), ("FAIL", ExtractorError)],
)
def test_errors_raise_by_default(text, error):
    results = extract_many(["REF-0", text, "REF-2"], workers=2, timeout=1, **OPTIONS)
    assert len(next(results)) == 1
    with pytest.raises(error) as caught:
        next(results)
    assert "SECRET" not in str(caught.value)
    assert not multiprocessing.active_children()


def test_a_slow_reader_is_not_a_timeout():
    results = extract_many([f"REF-{i}" for i in range(6)], workers=2, timeout=0.5, **OPTIONS)
    for result in results:
        time.sleep(0.6)
        assert len(result) == 1


def test_argument_errors():
    with pytest.raises(UnknownKindError):
        list(extract_many(["x"], workers=2, kinds=["nope"], on_error="collect", **OPTIONS))
    with pytest.raises(ValueError, match="on_error"):
        extract_many(["x"], on_error="ignore", **OPTIONS)
    with pytest.raises(TypeError, match="engine_factory"):
        extract_many(["x"], locale="en", engine=batch_engine())
    with pytest.raises(RuntimeError, match="no engine"):
        list(extract_many(["x"], locale="en", workers=2, engine_factory=broken_factory))
    assert list(extract_many([], workers=2, **OPTIONS)) == []


@pytest.mark.parametrize("seconds", [-1, 0, float("nan"), float("inf")])
def test_a_timeout_must_be_positive_and_finite(seconds):
    with pytest.raises(ValueError, match="timeout"):
        extract_many(["REF-1"], timeout=seconds, **OPTIONS)


def test_custom_values_can_be_written_by_the_caller():
    (result,) = extract_many(["x"], locale="en", workers=2, engine_factory=custom_value_engine)
    engine = custom_value_engine()
    assert result.to_dict()["extractions"][0]["value"] == {"type": "fake.custom", "name": "x"}
    assert ExtractionResult.from_dict(result.to_dict(), Document("x"), codec=engine.codec) == result
    assert result.settings == engine.extract("x", locale="en").settings


def run_or_fail(documents, **options):
    """Run in a thread that can be left behind, so that a hang is a failure after a minute."""
    results, errors = [], []

    def run():
        try:
            results.extend(extract_many(documents, **options, **OPTIONS))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(60)
    if thread.is_alive():
        for process in multiprocessing.active_children():
            process.kill()
        pytest.fail("not done after a minute: the parent or a worker waits for ever")
    assert not errors
    return results


def test_large_documents_and_results_do_not_block_each_other():
    """A pipe holds some 200 KB. Each document is 500 KB long, and so are its results.

    A parent that sends a document to a busy worker waits until the worker has read it, and the
    worker waits until the parent has read its results. Nothing would end that.
    """
    counts = [8000 + i for i in range(6)]
    texts = [f"{i} " + "REF-1 " * n + "word " * 90_000 for i, n in enumerate(counts)]
    results = run_or_fail(texts, workers=2, max_pending=16)
    assert [r.document.text[:2] for r in results] == [text[:2] for text in texts]
    for result, text, count in zip(results, texts, counts, strict=True):
        assert result.document.text == text
        assert len(result) == count
        assert result[-1].start == text.rindex("REF-1")


def test_a_source_that_ends_after_all_work_is_done():
    """The last results are in before the source says that it has no more documents."""

    def source():
        yield from (f"REF-{i}" for i in range(4))
        time.sleep(0.3)  # the workers finish meanwhile

    results = run_or_fail(source(), workers=2, max_pending=8)
    assert [r.document.text for r in results] == [f"REF-{i}" for i in range(4)]
