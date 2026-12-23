"""Async batch extraction built on ``asyncio.TaskGroup``.

The extractors in :mod:`lexnlp.extract` are synchronous Python code, so
threads take turns on one CPU core. Pass ``executor="process"`` to use every
core. Starting the processes takes a few seconds, so this pays off once the
batch itself takes longer than that. ``asyncio.TaskGroup`` provides structured
concurrency and exception aggregation (``ExceptionGroup``) on top.

The public surface is intentionally small:

* :func:`extract_batch_async` — the coroutine.
* :func:`extract_batch` — a thin synchronous wrapper that drives the event
  loop for callers that do not want to ``await`` themselves.
* :class:`BatchExtractionResult` — a typed container for the per-document
  outcome so callers can distinguish success from failure without having to
  catch ``ExceptionGroup`` manually.

Concurrency is bounded by an :class:`asyncio.Semaphore` so we never exceed
``max_workers`` concurrent extractors; this matches the shape of
``concurrent.futures.ThreadPoolExecutor`` but keeps everything within the
asyncio event loop for easier composition.
"""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import asyncio
import logging
import multiprocessing
import pickle
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

LOGGER = logging.getLogger(__name__)

#: Where extractors run. Extraction is pure Python and holds the interpreter
#: lock, so only ``"process"`` uses more than one CPU core. It needs an extractor
#: that can be pickled, such as a module-level function, and a script that starts
#: work under ``if __name__ == "__main__":``.
type ExecutorKind = Literal["thread", "process"]


def default_max_workers(kind: ExecutorKind) -> int:
    """Return the worker count to use when the caller does not choose one.

    One for threads: they cannot run LexNLP's own extractors at the same time,
    and the switching between them makes a batch several times slower. More
    threads only help an extractor that waits, for example on a network service.
    """
    return adaptive_max_workers() if kind == "process" else 1


def create_executor(kind: ExecutorKind, max_workers: int) -> Executor:
    """Return a pool with exactly ``max_workers`` workers of the given ``kind``."""
    if kind == "thread":
        return ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="lexnlp-batch")
    if kind == "process":
        # ``fork`` can deadlock in a program that already has threads.
        return ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn"))
    raise ValueError(f"executor must be 'thread' or 'process', got {kind!r}")


def run_extractor[T](
    extractor: Callable[[str], Iterable[T]], text: str, portable: bool = False
) -> tuple[list[T], Exception | None]:
    """Run ``extractor`` on ``text`` and return its results or its exception.

    Runs inside the worker. With ``portable``, an exception that could not travel
    between processes, and would break the whole pool, is replaced by one that can.
    """
    try:
        return list(extractor(text)), None
    except Exception as exc:
        if not portable:
            return [], exc
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:
            return [], RuntimeError(f"{type(exc).__name__}: {exc}")
        return [], exc


def adaptive_max_workers() -> int:
    """Return a sensible default ``max_workers`` for the current machine.

    Uses :mod:`psutil` (already a hard dependency) to pick a worker count
    that fits the available RAM and physical CPU cores. The legacy
    default of ``8`` was fine in 2015 but is now either too many for a
    laptop or too few for a modern server. We cap at ``physical_cores``
    because the extractors are CPU-light but not free, and we allow at
    least ``1`` worker so single-core containers don't trip over
    ``ValueError``.
    """
    try:
        import psutil
    except ImportError:  # pragma: no cover — psutil is pinned
        return 8

    physical = psutil.cpu_count(logical=False) or 4
    mem_gb = psutil.virtual_memory().available / (1024**3)
    # 1 worker per 0.5 GiB of free RAM, capped at physical cores.
    by_memory = max(1, int(mem_gb / 0.5))
    return max(1, min(physical, by_memory))


# PEP 695 type parameter syntax (Python 3.12+) replaces the older
# ``TypeVar``/``Generic`` pattern. Every public generic entry point below uses
# the new form; internal helpers reuse the class-scoped ``T``.


@dataclass(slots=True, frozen=True)
class BatchExtractionResult[T]:
    """Outcome of a single document inside a batch.

    Attributes:
        index: Position in the original input sequence (0-based). Callers
            rely on this to join extraction results back to whatever metadata
            they keep alongside the raw text.
        annotations: The extractor's output, materialised as a list so
            consumers can iterate more than once without re-running it.
            Empty when ``error`` is set.
        error: The exception raised by the extractor (if any). ``None`` for
            successful extractions. We keep the exception object rather than
            just a string so callers can inspect the type.
    """

    index: int
    annotations: list[T] = field(default_factory=list)
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        """
        Whether the extraction completed without error.

        Returns:
            True if extraction completed without error, False otherwise.
        """
        return self.error is None


async def _run_one[T](
    index: int,
    text: str,
    extractor: Callable[[str], Iterable[T]],
    semaphore: asyncio.Semaphore,
    raise_on_error: bool,
    pool: Executor | None = None,
) -> BatchExtractionResult[T]:
    """
    Run the provided extractor for a single text while respecting the concurrency semaphore.

    Parameters:
        index (int): Original input position of the text.
        text (str): Text to process.
        extractor (Callable[[str], Iterable[T]]): Synchronous callable that yields extracted items from `text`; executed in a worker thread.
        semaphore (asyncio.Semaphore): Concurrency limiter that must be acquired before running the extractor.
        raise_on_error (bool): If True, propagate exceptions raised by the extractor; if False, capture the exception in the result.
        pool (Executor | None): Where the extractor runs. None uses the event loop's own threads.

    Returns:
        BatchExtractionResult[T]: A result for `index` containing the extracted `annotations` on success (with `error` set to `None`), or an empty `annotations` list and the caught exception in `error` on failure.
    """
    async with semaphore:
        loop = asyncio.get_running_loop()
        try:
            portable = isinstance(pool, ProcessPoolExecutor)
            annotations, error = await loop.run_in_executor(pool, run_extractor, extractor, text, portable)
            if error is not None:
                raise error
        except asyncio.CancelledError:
            # Propagate cancellation so asyncio.TaskGroup can orchestrate
            # structured concurrency properly; otherwise sibling tasks would
            # silently keep running after cancellation.
            raise
        except Exception as exc:
            LOGGER.exception("Batch extractor failed at index %d", index)
            if raise_on_error:
                raise
            return BatchExtractionResult(index=index, annotations=[], error=exc)
        return BatchExtractionResult(index=index, annotations=annotations)


async def extract_batch_async[T](
    extractor: Callable[[str], Iterable[T]],
    texts: Sequence[str],
    *,
    max_workers: int | None = None,
    raise_on_error: bool = False,
    executor: ExecutorKind = "thread",
) -> list[BatchExtractionResult[T]]:
    """Run ``extractor`` concurrently over ``texts``.

    Uses :class:`asyncio.TaskGroup` so every task is structured: when
    ``raise_on_error=True`` failures propagate as an ``ExceptionGroup`` after
    all other tasks have been cancelled. When ``raise_on_error=False``
    (the default), failures are captured in the returned
    :class:`BatchExtractionResult` objects so partial batches still return.

    Args:
        extractor: A callable that turns a text string into an iterable of
            annotations. Typical callers pass in
            ``lexnlp.extract.en.amounts.get_amount_annotations`` or any
            other ``get_*_annotations`` function from the package.
        texts: Input documents. Accepts any :class:`Sequence` so callers can
            pass lists, tuples, or their own lightweight wrappers.
        max_workers: Maximum number of extractors to run concurrently.
            See :func:`default_max_workers` for the default.
        raise_on_error: If True, re-raise the first exception once the
            task group closes. If False (default), surface exceptions via
            the ``error`` attribute of each result.
        executor: ``"thread"`` (default) or ``"process"``. Use processes to
            spread extraction over CPU cores; see :data:`ExecutorKind`.

    Returns:
        A list of :class:`BatchExtractionResult`, aligned by index with
        the input ``texts`` sequence.
    """
    if max_workers is None:
        max_workers = default_max_workers(executor)
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if not texts:
        return []

    semaphore = asyncio.Semaphore(max_workers)
    results: list[BatchExtractionResult[T] | None] = [None] * len(texts)

    pool = create_executor(executor, min(max_workers, len(texts)))
    try:
        async with asyncio.TaskGroup() as tg:
            for idx, text in enumerate(texts):
                tg.create_task(
                    _collect(
                        idx,
                        text,
                        extractor,
                        semaphore,
                        pool,
                        raise_on_error,
                        results,
                    ),
                    name=f"lexnlp-batch-extract-{idx}",
                )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    # results are guaranteed to all be set because TaskGroup only exits
    # after every child task completes (success or cancel).
    return [r for r in results if r is not None]


async def _collect[T](
    index: int,
    text: str,
    extractor: Callable[[str], Iterable[T]],
    semaphore: asyncio.Semaphore,
    pool: Executor,
    raise_on_error: bool,
    sink: list[BatchExtractionResult[T] | None],
) -> None:
    """
    Execute extraction for a single text while respecting the concurrency semaphore and store the resulting BatchExtractionResult into the provided sink at the given index.

    Parameters:
        index (int): Position in the original input list where the result will be placed.
        text (str): The input text to process.
        extractor (Callable[[str], Iterable[T]]): Synchronous callable that yields annotations for the text.
        semaphore (asyncio.Semaphore): Semaphore used to bound concurrent executor workers.
        pool (Executor): Where the extractor runs.
        raise_on_error (bool): If True, propagate exceptions from extraction; otherwise capture them in the result.
        sink (list[BatchExtractionResult[T] | None]): Pre-sized list serving as an indexed sink; this function assigns the result to sink[index].
    """
    sink[index] = await _run_one(index, text, extractor, semaphore, raise_on_error, pool)


def extract_batch[T](
    extractor: Callable[[str], Iterable[T]],
    texts: Sequence[str],
    *,
    max_workers: int | None = None,
    raise_on_error: bool = False,
    executor: ExecutorKind = "thread",
) -> list[BatchExtractionResult[T]]:
    """
    Run the extractor over the provided texts using a fresh event loop and return per-text BatchExtractionResult objects.

    This helper drives the async implementation using asyncio.run so it is suitable for use from scripts and synchronous test code. It returns results in the same order as the input texts; each result contains either the extracted annotations or the exception that occurred for that text. Pass ``executor="process"`` to spread the work over CPU cores; see :data:`ExecutorKind` for what that requires.

    Returns:
        list[BatchExtractionResult[T]]: Results aligned to the input order; each entry contains `annotations` on success or `error` on failure.

    Raises:
        RuntimeError: If called from within an already-running event loop (asyncio.run cannot be nested).
    """

    async def _run() -> list[BatchExtractionResult[T]]:
        """
        Invoke the batch extractor and collect per-text extraction results.

        Returns:
            list[BatchExtractionResult[T]]: A list of per-input extraction results aligned to the original texts.
        """
        return await extract_batch_async(
            extractor,
            texts,
            max_workers=max_workers,
            raise_on_error=raise_on_error,
            executor=executor,
        )

    return asyncio.run(_run())


def group_successful[T](
    results: Sequence[BatchExtractionResult[T]],
) -> tuple[list[BatchExtractionResult[T]], list[BatchExtractionResult[T]]]:
    """
    Partition a sequence of BatchExtractionResult objects into successful and failed groups.

    Returns:
        tuple[list[BatchExtractionResult[T]], list[BatchExtractionResult[T]]]:
            A pair `(ok, failed)` where `ok` contains results whose `ok` property is true
            and `failed` contains the remaining results.
    """
    ok: list[BatchExtractionResult[T]] = []
    failed: list[BatchExtractionResult[T]] = []
    for r in results:
        (ok if r.ok else failed).append(r)
    return ok, failed


def flatten[T](results: Iterable[BatchExtractionResult[T]]) -> list[T]:
    """
    Flatten annotations from successful BatchExtractionResult items into a single list.

    Parameters:
        results (Iterable[BatchExtractionResult[T]]): Per-document results to collect annotations from.

    Returns:
        list[T]: Concatenated annotations from results that succeeded (i.e., have no error).
    """
    out: list[T] = []
    for r in results:
        if r.ok:
            out.extend(r.annotations)
    return out


__all__ = [
    "BatchExtractionResult",
    "ExecutorKind",
    "adaptive_max_workers",
    "extract_batch",
    "extract_batch_async",
    "flatten",
    "group_successful",
]
