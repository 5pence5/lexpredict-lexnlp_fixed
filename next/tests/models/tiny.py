# SPDX-License-Identifier: MIT
"""Makes tiny model folders by hand, so that the tests need no model and no ``onnx`` package."""

import json
from pathlib import Path

from lexnext.models.tools.pack import write_manifest


def number(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


def field(key: int, value: int | bytes | str) -> bytes:
    if isinstance(value, int):
        return number(key << 3) + number(value)
    data = value.encode() if isinstance(value, str) else value
    return number(key << 3 | 2) + number(len(data)) + data


def node(op: str, domain: str = "", extra: bytes = b"") -> bytes:
    return field(1, "ids") + field(2, "out") + field(4, op) + field(7, domain) + extra


def value_info(name: str) -> bytes:
    shape = field(1, field(1, 1)) + field(1, field(2, "tokens"))
    return field(1, name) + field(2, field(1, field(1, 7) + field(2, shape)))


def network(one: bytes, tensors: bytes = b"") -> bytes:
    """A network with one node, from ``ids`` to ``out``, both whole numbers."""
    graph = field(1, one) + field(2, "g") + tensors
    graph += field(11, value_info("ids")) + field(12, value_info("out"))
    versions = field(8, field(1, "") + field(2, 18))
    return field(1, 10) + field(7, graph) + versions


VOCABULARY = ["[PAD]", "[CLS]", "[SEP]", "the", "tenant", "shall", "pay", "[UNK]"]


def tokenizer() -> str:
    marks = [
        {"id": i, "content": VOCABULARY[i], "special": True}
        | dict.fromkeys(("single_word", "lstrip", "rstrip", "normalized"), False)
        for i in (0, 1, 2)
    ]
    text = {"Sequence": {"id": "A", "type_id": 0}}
    cls, sep = ({"SpecialToken": {"id": name, "type_id": 0}} for name in ("[CLS]", "[SEP]"))
    ends = {n: {"id": n, "ids": [i], "tokens": [n]} for n, i in (("[CLS]", 1), ("[SEP]", 2))}
    post = {
        "type": "TemplateProcessing",
        "single": [cls, text, sep],
        "pair": [cls, text, sep, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": ends,
    }
    return json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": marks,
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": post,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {word: i for i, word in enumerate(VOCABULARY)},
                "unk_token": "[UNK]",
            },
        }
    )


def folder(at: Path, data: bytes | None = None, most: int = 8) -> Path:
    at.mkdir(parents=True, exist_ok=True)
    (at / "same.onnx").write_bytes(network(node("Identity")) if data is None else data)
    (at / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    write_manifest(
        at,
        name="tiny",
        version="1.0.0",
        max_tokens=most,
        licence="MIT",
        base="",
        labels={"out": ["a", "b"]},
    )
    return at
