"""Limits which keep search patterns fast on very long or damaged text."""

__all__ = ["MAX_NUMBER_WORDS"]

#: No real number needs more words than this: 999,999,999,999,999 takes thirty. Without a limit,
#: a search for "number + unit" reads a long run of number words again from each of its words.
MAX_NUMBER_WORDS = 40
