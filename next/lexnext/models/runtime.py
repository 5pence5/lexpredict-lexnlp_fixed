# SPDX-License-Identifier: MIT
"""Opens a model folder and runs its networks."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Final, final

from .errors import ModelFileError, ModelUnavailableError
from .manifest import Manifest, ModelFile, is_name, read_manifest
from .onnxfile import check_onnx

FOLDER_VARIABLE: Final = "LEXNEXT_MODELS"
THREADS_VARIABLE: Final = "LEXNEXT_MODEL_THREADS"
_INSTALL: Final = "pip install onnxruntime numpy 'tokenizers<1'"


@dataclass(frozen=True, slots=True)
class Tokens:
    """A text, or a piece of one, as the model reads it."""

    text: int
    """Which of the given texts this is from."""
    ids: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    """Where each token is in its text, without white space. Empty for the model's own marks."""


def find_model(name: str, folder: str | Path | None = None) -> Path:
    """Return the folder of a model: ``folder`` if given, else a folder of that name.

    Names are looked up in the folder that the environment variable
    ``LEXNEXT_MODELS`` gives. Nothing is ever downloaded.
    """
    if not is_name(name):
        raise ValueError("A model name is letters, digits, dots, hyphens and underscores")
    if folder is not None:
        found = Path(folder)
    elif root := os.environ.get(FOLDER_VARIABLE):
        found = Path(root) / name
    else:
        raise ModelUnavailableError(f"No folder given for model {name}, and no {FOLDER_VARIABLE}")
    if not found.is_dir():
        raise ModelUnavailableError(f"There is no model folder {found}")
    return found


def open_model(
    folder: str | Path, *, threads: int | None = None, expected_fingerprint: str | None = None
) -> LocalModel:
    """Check every file against the manifest and load the model.

    Pass the full fingerprint when the extractor has already used it to register a version.
    """
    return LocalModel(folder, threads=threads, expected_fingerprint=expected_fingerprint)


@final
class LocalModel:
    """A loaded model. Threads may share it, and a pickled copy loads the files again."""

    def __init__(
        self,
        folder: str | Path,
        *,
        threads: int | None = None,
        expected_fingerprint: str | None = None,
    ) -> None:
        self.folder: Final = Path(folder)
        self.manifest: Final[Manifest] = read_manifest(folder)
        if expected_fingerprint is not None and self.manifest.fingerprint != expected_fingerprint:
            raise ModelFileError(f"The model in {folder} changed since its manifest was read")
        self._asked: Final = threads
        self.threads: Final = _threads(threads)
        runtime, tokenizers = _package("onnxruntime"), _package("tokenizers")
        self._numpy: Final[Any] = _package("numpy")
        # Its official Windows builds report usage to Microsoft unless told not to.
        getattr(runtime, "disable_telemetry_events", lambda: None)()
        options = runtime.SessionOptions()
        options.intra_op_num_threads = 1  # `map` uses the processors better
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._networks: Final[dict[str, Any]] = {}
        self._tokenizer: Any = None
        for role, file in self.manifest.files.items():
            data = self._read(file)
            if role == "tokenizer":
                self._tokenizer = _tokenizer(tokenizers, data, file.path)
                self._tokenizer.no_padding()
                self._tokenizer.enable_truncation(self.manifest.max_tokens)
                continue
            check_onnx(data, file.path)
            try:
                session = runtime.InferenceSession(
                    data, options, providers=["CPUExecutionProvider"]
                )
            except Exception as error:  # its errors have no common public class
                raise ModelFileError(f"onnxruntime cannot load {file.path}") from error
            self._networks[role] = session
        self._pool: ThreadPoolExecutor | None = None
        self._lock: Final = threading.Lock()

    def __reduce__(self) -> tuple[Callable[..., LocalModel], tuple[str, int | None, str]]:
        return _reopen, (str(self.folder), self._asked, self.manifest.fingerprint)

    def _read(self, file: ModelFile) -> bytes:
        """Read a file once, so that what was checked is what gets loaded."""
        try:
            with (self.folder / file.path).open("rb") as source:
                data = source.read(file.size + 1)
        except OSError as error:
            raise ModelFileError(f"{file.path} cannot be read") from error
        if len(data) != file.size or hashlib.sha256(data).hexdigest() != file.sha256:
            raise ModelFileError(f"{file.path} is not the file that the description names")
        return data

    def first_ids(self, texts: Sequence[str]) -> list[tuple[int, ...]]:
        """Return token IDs for the first piece of each text, without building spans."""
        return [tuple(first.ids) for first in self._tokenizer.encode_batch(list(texts))]

    def tokenize(self, texts: Sequence[str]) -> list[Tokens]:
        """Cut texts into tokens. A text over the model's limit gives several pieces."""
        out = []
        for number, (text, first) in enumerate(
            zip(texts, self._tokenizer.encode_batch(list(texts)), strict=True)
        ):
            for piece in (first, *first.overflowing):
                spans = tuple(_trim(text, a, b) for a, b in piece.offsets)
                out.append(Tokens(number, tuple(piece.ids), spans))
        return out

    def run(self, network: str, **inputs: object) -> list[Any]:
        """Run one network. Lists of whole numbers become arrays; the results are numpy arrays."""
        np = self._numpy
        given = {
            name: value if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.int64)
            for name, value in inputs.items()
        }
        result: list[Any] = self._networks[network].run(None, given)
        return result

    def map[A, B](self, function: Callable[[A], B], items: Iterable[A]) -> list[B]:
        """Call a function that runs the model on each item, several at once, and keep the order.

        This is faster than batches: nothing is padded, and each processor has
        its own item. Do not call it from inside ``function``.
        """
        todo = list(items)
        if self.threads == 1 or len(todo) < 2:
            return [function(item) for item in todo]
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self.threads, thread_name_prefix="model")
            pool = self._pool
        return list(pool.map(function, todo))


def _reopen(folder: str, threads: int | None, fingerprint: str | None = None) -> LocalModel:
    return LocalModel(folder, threads=threads, expected_fingerprint=fingerprint)


def _package(name: str) -> Any:
    try:
        return import_module(name)
    except ImportError as error:
        raise ModelUnavailableError(f"Models need {name}: {_INSTALL}") from error


def _tokenizer(package: Any, data: bytes, name: str) -> Any:
    try:
        return package.Tokenizer.from_str(data.decode("utf-8"))
    except Exception as error:  # the package raises plain Exception
        raise ModelFileError(f"{name} is not a tokenizer") from error


def _threads(asked: int | None) -> int:
    """One per processor up to eight, or one in a worker process that shares them."""
    if asked is None and (value := os.environ.get(THREADS_VARIABLE)):
        if not value.isdecimal():
            raise ValueError(f"{THREADS_VARIABLE} must be a whole number")
        asked = int(value)
    if asked is None:
        in_worker = multiprocessing.parent_process() is not None
        return 1 if in_worker else min(os.process_cpu_count() or 1, 8)
    if asked < 1:
        raise ValueError("A model needs at least one thread")
    return asked


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end
