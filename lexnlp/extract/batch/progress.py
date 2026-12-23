"""Synchronous batch extraction with live progress reporting.

``async_extract.extract_batch`` is the right entry point for structured
concurrency, but scripts often want the one-liner ergonomics of
``tqdm.contrib.concurrent.thread_map``: give it an iterable of texts, a
function, and get back results in the same order with a progress bar.

This module provides that shape on top of the LexNLP extractor contract.
It uses ``tqdm`` (already a runtime dependency) and falls back to a
no-op iterator when ``tqdm`` is unavailable so CI runs without a TTY
don't explode.
"""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Callable, Iterable, Sequence
from itertools import repeat

from lexnlp.extract.batch.async_extract import (
    BatchExtractionResult,
    ExecutorKind,
    create_executor,
    default_max_workers,
    run_extractor,
)


def extract_batch_with_progress[T](
    extractor: Callable[[str], Iterable[T]],
    texts: Sequence[str],
    *,
    max_workers: int | None = None,
    desc: str = "lexnlp-extract",
    show_progress: bool = True,
    executor: ExecutorKind = "thread",
) -> list[BatchExtractionResult[T]]:
    """Run ``extractor`` on every text with a live progress bar.

    Args:
        extractor: Any ``get_*_annotations`` callable from LexNLP.
        texts: The documents to process.
        max_workers: Override worker count. Defaults to
            :func:`~lexnlp.extract.batch.async_extract.default_max_workers`.
        desc: Progress bar label.
        show_progress: Set to ``False`` to suppress the bar (e.g. in CI).
        executor: ``"thread"`` (default) or ``"process"``. Only processes use
            more than one CPU core; see :data:`~lexnlp.extract.batch.async_extract.ExecutorKind`.

    Returns:
        A list of :class:`BatchExtractionResult`, one per input text.
    """
    if not texts:
        return []
    workers = max_workers if max_workers and max_workers > 0 else default_max_workers(executor)
    with create_executor(executor, min(workers, len(texts))) as pool:
        # ``map`` yields in submission order.
        outcomes: Iterable[tuple[list[T], Exception | None]] = pool.map(
            run_extractor, repeat(extractor), texts, repeat(executor == "process")
        )
        if show_progress:
            try:
                from tqdm.auto import tqdm

                outcomes = tqdm(outcomes, total=len(texts), desc=desc)
            except ImportError:  # pragma: no cover
                pass
        return [
            BatchExtractionResult(index=index, annotations=annotations, error=error)
            for index, (annotations, error) in enumerate(outcomes)
        ]


__all__ = ["extract_batch_with_progress"]
