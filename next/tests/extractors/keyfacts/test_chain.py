# SPDX-License-Identifier: MIT
"""Words that follow one another at a distance."""

import re

import pytest

from lexnext.extractors.keyfacts.chain import Step, find_chain

STEPS = (Step(re.compile("shall not")), Step(re.compile("sell"), 20), Step(re.compile("goods"), 10))


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Birch shall not sell any goods.", "shall not sell any goods"),
        ("It shall not wait. It shall not sell goods or other goods.", "shall not sell goods"),
        ("It shall not see example.com or sell goods.", "shall not see example.com or sell goods"),
    ],
)
def test_first_run(text: str, words: str) -> None:
    run = find_chain(text, 0, len(text), STEPS)
    assert run is not None
    assert text[slice(*run)] == words


@pytest.mark.parametrize(
    "text",
    [
        "Birch shall not wait; it may sell goods.",
        "Birch shall not wait. It may sell goods.",
        "Birch shall sell goods.",
        "Birch shall not, without asking Alder first, sell goods.",
        "The goods that Birch may sell shall not be new.",
        "",
    ],
)
def test_no_run(text: str) -> None:
    assert find_chain(text, 0, len(text), STEPS) is None
