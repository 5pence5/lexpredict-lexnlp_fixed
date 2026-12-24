# SPDX-License-Identifier: MIT
r"""Clause search: a plain English question in, every clause that bears on it out.

>>> from lexnext.search import ClauseSearch
>>> text = "1. Fees. The Client pays monthly.\\n2. Ending. Either party may terminate on notice."
>>> hit = ClauseSearch().search(text, "How can we get out early?", limit=1)[0]
>>> text[hit.span.start : hit.span.end]
'2. Ending. Either party may terminate on notice.'
"""

from .searching import ClauseSearch, Hit, Ranker

__all__ = ["ClauseSearch", "Hit", "Ranker"]
