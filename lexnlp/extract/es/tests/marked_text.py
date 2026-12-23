"""Test sentences with their expected spans written into them: "paga [[1.500 €]] al mes"."""

import re


def read_marked(marked: str) -> tuple[str, list[tuple[int, int]]]:
    """Return the sentence without the marks and the coordinates of the marked spans."""
    text, spans = "", []
    for index, piece in enumerate(re.split(r"\[\[(.*?)\]\]", marked, flags=re.DOTALL)):
        if index % 2:
            spans.append((len(text), len(text) + len(piece)))
        text += piece
    return text, spans
