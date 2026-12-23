"""A helper for word lists."""

from __future__ import annotations

__all__ = ["word_set"]


def word_set(text: str) -> frozenset[str]:
    """Return the words of a text, so that long lists stay readable in the source."""
    return frozenset(text.split())
