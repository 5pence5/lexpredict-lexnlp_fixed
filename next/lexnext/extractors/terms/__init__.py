# SPDX-License-Identifier: MIT
r"""Defined terms, cross-references and the drafting faults they reveal.

>>> result = analyze(
...     '1. Fees. The buyer (the "Buyer") shall pay as set out in Section 2.\n'
...     "2. Rate. The Buyer pays 5."
... )
>>> [(r.label, result.get(r.targets[0]).full) for r in result.references]
[('2', '2')]

The engine gives the same through ``extract``. There the value of a
``term.definition`` is the term, and what it means is the part ``meaning``:

>>> from lexnext import extract
>>> text = '1. Terms. "Goods" means jams and pickles.'
>>> found = extract(text, locale="en-GB", kinds=["term.definition"])[0]
>>> meaning = found.parts_of("meaning")[0]
>>> found.value.normalized, text[meaning.start : meaning.end]
('Goods', '"Goods" means jams and pickles.')
"""

from .analysis import analyze
from .model import Analysis, Clause, Definition, Finding, Import, Reference, Use
from .references import resolve_label

__all__ = [
    "Analysis",
    "Clause",
    "Definition",
    "Finding",
    "Import",
    "Reference",
    "Use",
    "analyze",
    "resolve_label",
]
