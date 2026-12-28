# SPDX-License-Identifier: MIT
"""Write a report without damaging its inputs or leaving half a file behind."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


def check_output(output: Path, inputs: Iterable[Path]) -> None:
    """Refuse to replace an input, including through a second name for the same file."""
    for source in inputs:
        try:
            same = source == output or source.samefile(output)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if same:
            raise ValueError(f"{output} is also an input file. Choose another output name.")


@contextmanager
def replacing(path: Path) -> Iterator[BinaryIO]:
    """Publish a private file beside its destination only after a successful close."""
    target = path.resolve() if path.is_symlink() else path
    if target.exists() and not target.is_file():
        # A named pipe or the null device is a stream and must never be replaced.
        with target.open("wb") as stream:
            yield stream
        return
    descriptor, name = tempfile.mkstemp(prefix=".lexnext-", suffix=".part", dir=target.parent)
    draft = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as out:
            yield out
        draft.replace(target)
    finally:
        draft.unlink(missing_ok=True)


def write_whole(path: Path, data: bytes) -> None:
    """Write a file so that a crash leaves either the old one or the new one."""
    with replacing(path) as out:
        out.write(data)
