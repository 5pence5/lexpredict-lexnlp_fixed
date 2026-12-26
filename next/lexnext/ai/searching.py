"""Find the passages worth reading for a question.

A caller can bring a better search, see :class:`ClauseSearch`. The one here goes by
words. It knows that a contract seldom uses the words of the question: who asks how
long it lasts is looking for "term", "period" and "expire".
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Final, Protocol

from lexnext.ai.reading import Passage, PassageIndex, Window
from lexnext.core.model import Span


class ClauseSearch(Protocol):
    """Scores pieces of a text for a question. Must run on this machine and send nothing."""

    def scores(self, text: str, spans: Sequence[Span], query: str) -> Sequence[float]:
        """Return one score for each span. Higher is better, and 0 is "nothing to do with it".

        ``text`` may have stand-ins in place of names. Scores are compared only with
        others of the same call.
        """
        ...


_CONTRACT_WORDS: Final = tuple(
    (re.compile(pattern, re.IGNORECASE), words)
    for pattern, words in (
        (
            r"\bpart(?:y|ies)\b.*\b(?:called|named|to\s+(?:the|this))\b|\bwho\s+are\s+the\s+part",
            "between by among and hereinafter party parties agreement entered into made",
        ),
        (
            r"\b(?:date[ds]?|when)\b.*\b(?:agreement|contract|lease|signed|start\w*|begin\w*)\b",
            "dated date day agreement made entered effective commencement commence",
        ),
        (
            r"\blaws?\b.*\bgovern|\bgovern\w*\b.*\blaw|\bwhich\s+laws?\b|\bcourts?\b|\bdisputes?\b",
            "governed laws jurisdiction courts arbitration disputes construed",
        ),
        (
            r"\bhow\s+long\b|\bwhen\s+does\s+.*\b(?:end|expire|finish|run\s+out)\b|\bduration\b",
            "term period commence continue expire expiry terminate initial duration years",
        ),
        (
            r"\b(?:end|cancel|terminate|leave|exit)\b.*\b(?:it|agreement|contract|lease|early|notice)"
            r"\b|\bhow\s+much\s+notice\b",
            "terminate termination notice days months convenience written either party",
        ),
        (
            r"\bpa(?:y|id|yments?)\b|\brent\b|\bsalary\b|\binvoices?\b",
            "pay payment invoice days due payable monthly",
        ),
        (
            r"\binterest\b|\bla?te\s+pay\w*|\bpay\w*\s+late\b|\boverdue\b",
            "interest overdue late rate per annum percent unpaid",
        ),
        (
            r"\bliab\w+|\bcap(?:ped)?\b",
            "liability liable exceed aggregate maximum cap limited limitation total",
        ),
        (r"\bwhat\s+does\b.*\bmean\b|\bdefin\w+|\bmeaning\b", "means defined definition meaning"),
        (
            r"\bwhat\s+happens\b|\bfails?\b|\bbreach\w*|\bconsequences?\b",
            "default breach fail failure terminate damages remedy entitled",
        ),
        (
            r"\b(?:must|may|can|shall)\b.*\bnot\b|\b(?:prohibit|forbid|restrict)\w*|\ballowed\b",
            "not shall no prohibited without consent restrict",
        ),
        (r"\binsur\w+", "insurance insure policy cover"),
        (r"\bindemn\w+", "indemnify indemnity indemnification harmless losses"),
        (r"\bsecre\w+|\bconfiden\w+", "confidential confidentiality disclose information"),
        (r"\b(?:assign|transfer|sell)\w*\b", "assign assignment transfer consent successors"),
        (r"\bforce\s+majeure\b", "force majeure beyond reasonable control event delay"),
        (r"\bnotices?\b", "notice notices writing delivered address deemed received"),
        (r"\bdata\s+protection\b|\bpersonal\s+data\b", "personal data protection processing GDPR"),
        (
            r"\bintellectual\b|\bcopyright\b|\bpatents?\b",
            "intellectual property rights copyright patents ownership licence license",
        ),
    )
)
_AT_THE_START: Final = re.compile(
    r"\bwho\s+are\s+the\s+part|\bpart(?:y|ies)\b.*\bcalled\b|\bwhat\s+kind\s+of\b"
    r"|\bdate\s+of\s+(?:the|this)\b|\bwhen\s+was\b.*\b(?:signed|made|dated)\b",
    re.IGNORECASE,
)
_START: Final = 2500
_START_WEIGHT: Final = 0.7


class WordSearch:
    """Goes by shared words, with the words contracts use for what is asked."""

    def scores(self, text: str, spans: Sequence[Span], query: str) -> tuple[float, ...]:
        """Score each span. See :class:`ClauseSearch`."""
        passages = [Passage(number, span) for number, span in enumerate(spans, 1)]
        return self.rank(PassageIndex(text, passages), query)

    def rank(self, index: PassageIndex, query: str) -> tuple[float, ...]:
        """Score passages already prepared for a batch of questions."""
        found = index.relevance(contract_words(query))
        if not _AT_THE_START.search(query):
            return found
        bonus = _START_WEIGHT * (max(found, default=0.0) or 1.0)
        return tuple(
            s + bonus * (p.span.start < _START) for s, p in zip(found, index.passages, strict=True)
        )


def contract_words(question: str) -> str:
    """Return the question with the words added that a contract would use."""
    added = [words for pattern, words in _CONTRACT_WORDS if pattern.search(question)]
    return " ".join([question, *added])


_LONGEST_LIST: Final = 6


def _with_its_list(text: str, passages: Sequence[Passage], index: int) -> range:
    """Return a passage and those after it that finish the list or sentence it begins."""
    end = index + 1
    while end < len(passages) and end - index <= _LONGEST_LIST:
        span = passages[end - 1].span
        if not _GOES_ON.search(text, max(span.start, span.end - 40), span.end):
            break
        end += 1
    return range(index, end)


_GOES_ON: Final = re.compile(r":[\s\u2013\u2014-]*\Z")


class _Waiting:
    """Find the highest-ranked remaining passage that fits, in logarithmic time.

    The leaves are token counts in rank order. Each parent holds the lesser count of
    its two children. A request with room for a short passage can then skip a whole
    run of long ones, even when reading a contract to the end in small windows.
    """

    def __init__(self, scores: Sequence[float], costs: Sequence[int]) -> None:
        self._order = sorted(range(len(scores)), key=lambda i: -scores[i])
        self._base = 1 << (len(scores) - 1).bit_length()
        self._leaf = {i: self._base + n for n, i in enumerate(self._order)}
        self._least = [math.inf] * (2 * self._base)
        for index, leaf in self._leaf.items():
            self._least[leaf] = costs[index]
        for node in reversed(range(1, self._base)):
            self._least[node] = min(self._least[2 * node], self._least[2 * node + 1])

    def first(self, room: int) -> int | None:
        """Return the index of the first passage that fits."""
        if self._least[1] > room:
            return None
        node = 1
        while node < self._base:
            node *= 2
            if self._least[node] > room:
                node += 1
        return self._order[node - self._base]

    def __contains__(self, index: int) -> bool:
        return index in self._leaf

    def remove(self, index: int) -> None:
        """Retire one passage and bring its ancestors up to date."""
        node = self._leaf.pop(index)
        self._least[node] = math.inf
        while node > 1:
            node //= 2
            least = min(self._least[2 * node], self._least[2 * node + 1])
            if self._least[node] == least:
                break
            self._least[node] = least


def in_rounds(
    text: str, passages: Sequence[Passage], scores: Sequence[float], sizes: Sequence[int]
) -> tuple[Window, ...]:
    """Share the passages out into windows, the most promising first.

    ``sizes`` are the token budgets of the windows. Inside each one the passages
    keep the order of the document.
    """
    return plan_rounds(PassageIndex(text, passages), scores, sizes)


def plan_rounds(
    prepared: PassageIndex, scores: Sequence[float], sizes: Sequence[int]
) -> tuple[Window, ...]:
    """Plan one question using the passage costs shared by the batch."""
    text, passages = prepared.text, prepared.passages
    if len(scores) != len(passages):
        raise ValueError("the search must return one score for each span")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("the search must return finite scores")
    if not passages or not sizes:
        return ()
    costs = prepared.costs
    waiting = _Waiting(scores, costs)
    largest = max(costs)
    windows = []
    for size in sizes:
        chosen: set[int] = set()
        room = size
        # Let a passage that exceeds the budget have a window of its own.
        while (index := waiting.first(min(largest, room) if chosen else largest)) is not None:
            for member in _with_its_list(text, passages, index):
                if member in chosen:
                    continue
                if member not in waiting or (chosen and costs[member] > room):
                    break
                chosen.add(member)
                waiting.remove(member)
                room -= costs[member]
        if not chosen:
            break
        windows.append(Window(tuple(passages[i] for i in sorted(chosen))))
    return tuple(windows)
