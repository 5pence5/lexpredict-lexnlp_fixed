# SPDX-License-Identifier: MIT
"""Looks through an ONNX file before it is loaded.

An ONNX file is data, but it can name other files to read its weights from,
and operators that need extra program libraries. Neither is allowed here. The
file format is Protocol Buffers; field numbers are from ``onnx.proto``
(https://github.com/onnx/onnx/blob/main/onnx/onnx.proto).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

from .errors import ModelFileError

DOMAINS: Final = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft"})
"""Operators that onnxruntime has built in."""

# Where parts are inside each kind of message: field number -> kind of message.
_INSIDE: Final[dict[str, dict[int, str]]] = {
    "model": {7: "graph", 20: "training", 25: "function"},
    "training": {1: "graph", 2: "graph"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "function": {7: "node", 11: "attribute"},
    "node": {5: "attribute"},
    "attribute": {
        5: "tensor",
        6: "graph",
        10: "tensor",
        11: "graph",
        22: "sparse",
        23: "sparse",
    },
    "sparse": {1: "tensor", 2: "tensor"},
    "tensor": {},
}
_FIELDS: Final = 1 << 29
"""Field numbers are below this in Protocol Buffers."""


def check_onnx(data: bytes, name: str) -> None:
    """Raise ``ModelFileError`` if the file reaches outside itself or is cut short."""
    todo: list[tuple[str, memoryview]] = [("model", memoryview(data))]
    graphs = 0
    while todo:
        kind, message = todo.pop()
        graphs += kind == "graph"
        inside = _INSIDE[kind]
        for field, value in _fields(message, name):
            if isinstance(value, int):
                if kind == "tensor" and field == 14 and value:
                    raise ModelFileError(f"{name} keeps weights in another file")
            elif kind == "tensor" and field == 13:
                raise ModelFileError(f"{name} keeps weights in another file")
            elif kind == "node" and field == 7:
                domain = bytes(value).decode("utf-8", "replace")
                if domain not in DOMAINS:
                    raise ModelFileError(f"{name} needs operators from {domain[:80]!r}")
            elif kind == "node" and field == 4 and bytes(value) == b"EPContext":
                raise ModelFileError(f"{name} refers to a compiled model")
            elif field in inside:
                todo.append((inside[field], value))
    if not graphs:
        raise ModelFileError(f"{name} is not an ONNX model")


def _fields(message: memoryview, name: str) -> Iterator[tuple[int, int | memoryview]]:
    """Yield the number and the value of each field. Fixed-size numbers are skipped."""
    at, size = 0, len(message)
    while at < size:
        key, at = _number(message, at, name)
        field, wire = key >> 3, key & 7
        if not 0 < field < _FIELDS:  # others read such a number as another, smaller field
            raise ModelFileError(f"{name} is not an ONNX model")
        if wire == 0:
            value, at = _number(message, at, name)
            yield field, value
            continue
        if wire == 2:
            length, at = _number(message, at, name)
        elif wire in {1, 5}:
            length = 8 if wire == 1 else 4
        else:
            raise ModelFileError(f"{name} is not an ONNX model")
        if length > size - at:
            raise ModelFileError(f"{name} is cut short")
        if wire == 2:
            yield field, message[at : at + length]
        at += length


def _number(message: memoryview, at: int, name: str) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if at >= len(message):
            raise ModelFileError(f"{name} is cut short")
        byte = message[at]
        at += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, at
    raise ModelFileError(f"{name} is not an ONNX model")
