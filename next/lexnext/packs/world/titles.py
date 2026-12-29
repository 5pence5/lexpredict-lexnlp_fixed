# ruff: noqa: SIM102
"""Reads the title of a law from its last word back to its first: "the Property Law Act"."""

from __future__ import annotations

import re
from typing import Final

__all__ = ["CLASS", "GENERIC", "title_after", "title_start", "title_words"]

CLASS: Final = (
    r"(?:Acts?|ACTS?|Ordinances?|ORDINANCE|Codes?|CODE|Laws?|LAW|Regulations?|REGULATIONS?|Rules|RULES|"
    r"Decree(?:-Law)?|DECREE|Proclamation|Edict|Statute)"
)
_CLASS_WORD: Final = re.compile(
    r"(?:Acts?|Ordinances?|Codes?|Regulations|Rules|Decrees?|ACTS?|ORDINANCES?|CODES?|REGULATIONS|RULES|DECREES?)\Z"
)
_WINDOW: Final = 240
_TOKEN: Final = re.compile(r"[^\s()\u201c\u201d\"|\[\]]+|[()\u201c\u201d\"|\[\]]|\t")
_CONNECTORS: Final = frozenset(
    [
        "and",
        "of",
        "for",
        "to",
        "in",
        "on",
        "etc",
        "by",
        "with",
        "from",
        "or",
        "at",
        "as",
        "&",
        "relating",
        "against",
        "between",
        "into",
    ]
)
_ARTICLES: Final = frozenset({"the", "a", "an"})
_KEEPS_THE: Final = frozenset(
    [
        "freedom",
        "protection",
        "law",
        "rights",
        "regulation",
        "prevention",
        "control",
        "promotion",
        "conservation",
        "welfare",
        "abolition",
        "prohibition",
        "suppression",
        "use",
        "carriage",
        "administration",
        "department",
    ]
)
"""Words after which "of the" goes on: "Freedom of the Press Act"."""
_LEAD: Final = frozenset(
    [
        "the",
        "this",
        "that",
        "these",
        "those",
        "under",
        "in",
        "by",
        "see",
        "and",
        "or",
        "any",
        "each",
        "such",
        "per",
        "pursuant",
        "section",
        "sections",
        "schedule",
        "part",
        "chapter",
        "regulation",
        "article",
        "articles",
        "rule",
        "paragraph",
        "of",
        "to",
        "for",
        "where",
        "if",
        "when",
        "as",
        "an",
        "a",
        "on",
        "no",
        "said",
        "its",
        "relevant",
        "whereas",
        "although",
        "unless",
        "both",
        "upon",
        "with",
        "from",
        "at",
        "subject",
        "notwithstanding",
        "accordance",
        "according",
        "compliance",
        "comply",
        "complies",
        "recalling",
        "following",
        "follows",
        "terms",
        "definitions",
        "means",
        "mean",
        "date",
        "item",
        "law",
        "act",
        "title",
        "clause",
        "annex",
        "appendix",
        "however",
        "also",
        "all",
        "other",
        "further",
        "provided",
        "government's",
        "within",
        "violation",
        "breach",
        "consultation",
        "requests",
    ]
)
_ABBREVIATIONS: Final = frozenset(
    [
        "cal.",
        "st.",
        "mass.",
        "pa.",
        "tex.",
        "ill.",
        "fla.",
        "wash.",
        "mich.",
        "conn.",
        "minn.",
        "colo.",
        "del.",
        "n.y.",
        "n.j.",
        "u.s.",
        "u.k.",
        "ont.",
        "etc.",
    ]
)
GENERIC: Final = frozenset(
    [
        "this",
        "that",
        "such",
        "said",
        "same",
        "principal",
        "relevant",
        "applicable",
        "governing",
        "criminal",
        "wrongful",
        "unlawful",
        "negligent",
        "any",
        "new",
        "old",
        "current",
        "final",
        "second",
        "first",
        "third",
        "fourth",
        "last",
        "supporting",
        "opening",
        "closing",
        "main",
        "every",
        "each",
        "other",
        "above",
        "corrupt",
        "prohibited",
        "legislative",
        "enabling",
        "state",
        "federal",
        "local",
        "national",
        "foreign",
        "domestic",
        "international",
        "european",
        "community",
        "governmental",
        "public",
        "private",
        "general",
        "special",
        "mandatory",
        "statutory",
        "above-mentioned",
        "aforementioned",
        "aforesaid",
        "existing",
        "former",
        "original",
        "amended",
        "amending",
        "amendment",
        "consent",
        "court",
        "human",
        "natural",
        "common",
        "civil",
        "case",
        "house",
        "club",
        "company",
        "school",
        "building",
        "post",
        "zip",
        "area",
        "bar",
        "dress",
        "originator",
        "branch",
        "sort",
        "source",
        "object",
        "country",
        "ethical",
        "ethics",
        "administrative",
        "substantive",
        "constitutional",
        "environmental",
        "environment",
        "privacy",
        "security",
        "data",
        "tax",
        "labour",
        "labor",
        "employment",
        "competition",
        "antitrust",
        "insurance",
        "securities",
        "banking",
        "anti-corruption",
        "anti-bribery",
        "sanctions",
        "change",
        "contract",
        "choice",
        "framework",
        "no",
        "one",
        "two",
        "act",
        "law",
        "of",
        "and",
        "the",
        "or",
        "in",
        "to",
        "for",
        "on",
        "by",
        "its",
        "by-law",
        "bye",
        "fraudulent",
        "illegal",
        "voluntary",
        "overt",
        "deliberate",
        "terrorist",
        "official",
        "approved",
        "compliance",
    ]
)
"""Words that make no title by themselves. With a year or a number, more of them do."""


def title_words(title: str) -> list[str]:
    """Return the words of a title in lower case, without marks."""
    return re.findall(r"[^\W_][\w'\u2019-]*", title.lower())


def _group(tokens: list[re.Match[str]], last: int) -> int | None:
    """Return the index of the bracket that opens the group closed at ``last``."""
    for index in range(last - 1, max(-1, last - 24), -1):
        if tokens[index][0] == ")":
            return None
        if tokens[index][0] == "(":
            inner = tokens[index + 1][0]
            return index if inner[0].isupper() and index + 1 < last else None
    return None


_RUNNING: Final = re.compile(
    r"\b(?!(?:and|of|for|the|to|in|on|or|with)\b)[a-z]{2,}|\b(?:and|of|for|the|to|in|on|or|with)$"
)
"""Words of a sentence that goes on in the next line, unlike a heading."""


def _breaks(text: str, start: int, end: int) -> bool:
    """Say whether a new line between two words is that of a new heading or row."""
    gap = text[start:end]
    if "\n" not in gap:
        return len(gap) > 3
    line = text[text.rfind("\n", 0, start) + 1 : start]
    running = _RUNNING.search(line) is not None
    if gap.count("\n") > 1:  # double-spaced lines of a scan, or a new paragraph
        return gap.count("\n") > 2 or not running
    return len(line) < 40 and not running


def title_start(text: str, end: int) -> int | None:
    """Return where the title that ends right before ``end`` begins.

    ``end`` is where the class word starts: "Act" in "the Property Law Act 2007".
    ``None`` means that no title stands there.
    """
    tokens = list(_TOKEN.finditer(text, max(0, end - _WINDOW), end))
    if tokens and tokens[0].start() and not text[tokens[0].start() - 1].isspace():
        del tokens[0]
    best: int | None = None
    after = end  # where the word to the right begins
    right = ""  # that word, if it was a capitalised one or a class word
    index = len(tokens) - 1
    while index >= 0:
        token = tokens[index]
        word = token[0]
        if word.isspace() or _breaks(text, token.end(), after):
            break
        if word == ")":
            opened = _group(tokens, index)
            if opened is None:
                break
            index, after, right = opened - 1, tokens[opened].start(), "("
            continue
        bare = word.rstrip(",")
        low = bare.lower()
        listed = bare != word
        if low in _CONNECTORS and not listed:
            if best is None and not right:
                break  # "Compliance with Act"
            after, index = token.start(), index - 1
            right = low
            continue
        if low in _ARTICLES:
            before = tokens[index - 2][0].lower() if index >= 2 else ""
            if tokens[index - 1][0].lower() in {"of", "for"} and before in _KEEPS_THE:
                after, index, right = token.start(), index - 1, low
                continue
            break
        if not bare or not bare[0].isupper():
            break
        if word[-1] in ".:;" and low not in _ABBREVIATIONS:
            if not (low == "government:" and index and tokens[index - 1][0] == "Local"):
                break
        if listed and not re.search(r"\b(?:and|AND|&)\s", text[token.end() : end]):
            break
        if (listed or right in _CONNECTORS) and _CLASS_WORD.match(bare):
            break  # "the Water Act and Land Act" are two
        best, after, right = token.start(), token.start(), low
        index -= 1
    return None if best is None else _trimmed(text, best, end)


def _trimmed(text: str, start: int, end: int) -> int | None:
    """Drop words before a title that begin a sentence or belong to a provision."""
    words = list(re.finditer(r"\S+", text[start:end]))
    for number, word in enumerate(words):
        low = word[0].lower().rstrip(",.:")
        if low in _LEAD or low in _CONNECTORS or re.fullmatch(r"[IVXLC]+|[A-Z]", word[0]):
            if low == "law" and number + 1 < len(words):
                return start + word.start()  # "Law Reform Act"
            continue
        return start + word.start()
    return None


_NAMES_ON: Final = re.compile(
    r"\s{1,2}(?:on|relating\s{1,2}to|concerning|of|for)\s{1,2}(?:the\s{1,2})?(?=[A-Z])"
)
_NEXT: Final = re.compile(
    r"(?P<gap>,?\s{1,2}(?:(?:and|of|the|for|to|in|on|or|by|with|from|at|relating|their|certain|against|its|between|etc\.),?\s{1,2}){0,4})"
    r"(?P<word>\([A-Z][^()\n]{1,50}\)|[A-Z][\w'\u2019&-]*)"
)
_LISTED: Final = re.compile(r",\s{1,2}(?:and|or|of|for|relating|their|its|against|certain)\b")
"""A comma goes on with the title: "on Ports, and of Harbours". "on Ports, in Brno" ends it."""
_MOST_WORDS: Final = 24


def title_after(text: str, end: int) -> int:
    """Return where a title that follows its class word ends: "Act on Contract Registry".

    ``end`` itself is returned when none follows.
    """
    first = _NAMES_ON.match(text, end)
    if first is None:
        return end
    at = re.compile(r"[\w'\u2019&-]+").match(text, first.end())
    here = at.end() if at else end
    for _ in range(_MOST_WORDS):
        more = _NEXT.match(text, here)
        if more is None or ("," in more["gap"] and not _LISTED.match(more["gap"])):
            break
        here = more.end()
    return here
