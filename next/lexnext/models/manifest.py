# SPDX-License-Identifier: MIT
"""Reads ``model.json``, the description that every model folder holds."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .errors import ModelFileError, ModelUnavailableError

MANIFEST: Final = "model.json"
FORMAT: Final = 1
_LIMIT: Final = 1_000_000
_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_HASH: Final = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One file of a model, always in the model's own folder."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class Manifest:
    """What a model is, and what its files must be."""

    id: str
    version: str
    files: Mapping[str, ModelFile]
    """By role: ``tokenizer``, and one name of the author's choice for each network."""
    labels: Mapping[str, tuple[str, ...]]
    """What the numbers of each output mean, in order."""
    max_tokens: int
    licence: str
    base: str
    """The model it was trained from."""
    fingerprint: str
    """Changes when any file or the description changes. Put it where results are stored."""


def is_name(value: object) -> bool:
    """Tell whether a value is a plain name: no folders, no leading dot."""
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def read_manifest(folder: str | Path) -> Manifest:
    """Read and check the description in ``folder``. The files are checked when they load."""
    path = Path(folder) / MANIFEST
    try:
        with path.open("rb") as file:
            raw = file.read(_LIMIT + 1)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ModelUnavailableError(f"No {MANIFEST} in {Path(folder)}") from error
    if len(raw) > _LIMIT:
        raise ModelFileError(f"{MANIFEST} is too large")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise ModelFileError(f"{MANIFEST} is not valid JSON") from error
    if not isinstance(data, dict):
        raise ModelFileError(f"{MANIFEST} is not a JSON object")
    if data.get("format") != FORMAT:
        raise ModelFileError(f"{MANIFEST} has format {data.get('format')!r}, not {FORMAT}")
    return _manifest(data, hashlib.sha256(raw).hexdigest())


def _manifest(data: dict[str, Any], fingerprint: str) -> Manifest:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ModelFileError(f"{MANIFEST}: {what}")

    need(is_name(data.get("id")), "id must be a plain name")
    need(is_name(data.get("version")), "version must be a plain name")
    files, labels, most = data.get("files"), data.get("labels", {}), data.get("max_tokens")
    need(isinstance(files, dict) and "tokenizer" in files, "files must include a tokenizer")
    need(isinstance(most, int) and 8 <= most <= 1_000_000, "max_tokens must be a sensible number")
    need(isinstance(labels, dict), "labels must be an object")
    assert isinstance(files, dict)  # noqa: S101 - for the type checker
    out: dict[str, ModelFile] = {}
    for role, item in files.items():
        need(is_name(role) and isinstance(item, dict), "each file needs a role and an object")
        name, digest, size = item.get("path"), item.get("sha256"), item.get("bytes")
        need(is_name(name), f"the path of {role} must be a file name in the same folder")
        good = isinstance(digest, str) and _HASH.fullmatch(digest) is not None
        need(good, f"the sha256 of {role} must be 64 hexadecimal digits")
        need(type(size) is int and size > 0, f"the size of {role} must be a number")
        suffix = ".json" if role == "tokenizer" else ".onnx"
        need(name.endswith(suffix), f"{role} must be a {suffix} file")
        out[role] = ModelFile(name, digest, size)
    for name, values in labels.items():
        good = isinstance(values, list) and all(isinstance(v, str) for v in values)
        need(good, f"the labels of {name} must be a list of names")
    return Manifest(
        id=data["id"],
        version=data["version"],
        files=out,
        labels={name: tuple(values) for name, values in labels.items()},
        max_tokens=data["max_tokens"],
        licence=str(data.get("licence", "")),
        base=str(data.get("base", "")),
        fingerprint=fingerprint,
    )
