# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Tokens, noise, sentences and list labels, all with offsets into the source."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from lexnext.scanning import Scanner

from . import lexicon as lx

_TOKEN = re.compile(
    r"\d+(?:[.,]\d+)*"  # 5.2, 1,000.00
    r"|[A-Za-z](?:\.[A-Za-z])+\b\.?"  # U.S., e.g.
    r"|[^\W\d_][^\W_]*(?:\.[a-z]{2,})+(?:['’]s)?"  # Example.com
    r"|[^\W\d_]\w*(?:[-&/\u00ad][^\W_]+)*(?:['’][^\W\d_]*|\(e?s\)|\[e?s\])?"  # words, 's, (s)
    r"|\w+|[^\w\s[\]]"  # square brackets only mark a template's choices and blanks
)
# A colon in "by 17:30" must not start a list. Leave the model's window boundaries
# alone: its input was split using the original tokens.
_RULE_TOKEN = re.compile(
    r"\d{1,2}:\d{2}(?::\d{2})?(?![\d:])"
    r"|(?i:utc|gmt|am|pm)(?=-\d)"
    r"|(?i:jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.(?=\s+\d)"
    r"|" + _TOKEN.pattern
)
# Page furniture left behind by filings: footers and lone page numbers.
_NOISE = re.compile(
    r"^[ \t]*(?:Source:[^\n]*\d{4}"
    r"|(?:Page\s+)?-?\s?\d{1,3}\s?-?(?:\s+of\s+\d{1,3})?|[A-Z]-\d{1,3})[ \t]*$"
    r"|Source:\s[^\n]{3,90}?\b\d{1,2}/\d{1,2}/\d{4}",
    re.M,
)
_LABEL = Scanner(
    r"\((?:[a-z]{1,2}|[ivx]{1,6}|[IVX]{1,6}|[A-Z]|\d{1,2})\)|(?<![\w(.])(?:[a-zA-Z]|[ivx]{1,5}|\d{1,2})\)"
)
# Labels with no bracket. These count only at the start of a line or right after ":" or ";".
_BARE_LABEL = Scanner(
    r"(?:(?<=\n)[ \t]{0,40}|(?:(?<=[:;])|(?<=:-)|(?<=[;,] and)|(?<=[;,] or))\s{0,9})"
    r"(\d{1,2}(?:\.\d{1,2}){2,3}\.?|(?:[a-zA-Z]|[IVX]{2,4})\.)(?=\s)"
    r"|([•●▪◦])(?=\s)"
)
_PLURAL = re.compile(r"[(\[]e?s[)\]]$")
_SHORT = re.compile(r"(\w+?)(n't|'ll|'re|'ve)")
_EITHER = {"is/are": "are", "has/have": "have", "his/her": "his", "he/she": "he"}
_FULL = {"n't": "not", "'ll": "will", "'re": "are", "'ve": "have"}
_CITES = frozenset(
    [
        "section",
        "sections",
        "clause",
        "clauses",
        "paragraph",
        "paragraphs",
        "subsection",
        "subsections",
        "subparagraph",
        "subparagraphs",
        "article",
        "articles",
        "sub-section",
        "sub-clause",
        "item",
        "items",
        "exhibit",
        "schedule",
        "subclause",
        "subclauses",
        "sec",
    ]
)
_ROMAN = {"i": 1, "v": 5, "x": 10}


@dataclass(slots=True)
class Token:
    """A word, number, mark or list label."""

    start: int
    end: int
    text: str
    low: str
    gap: str
    """What stands before the token: white space, and any square brackets."""
    label: str | None = None
    """Set on the single token that stands for a list label."""

    @property
    def word(self) -> bool:
        """Whether this is a word or number."""
        return (self.text[0].isalnum() or self.text[1:2].isalpha()) and self.label is None

    @property
    def cap(self) -> bool:
        """Whether it is written like a name: a capital anywhere ("eShop") or "plan_b"."""
        text = self.text
        if text.islower() and "_" not in text:
            return False  # most words, and quick to tell
        return any(c.isupper() or c == "_" for c in text)


def tokenize(text: str, *, rules: bool = False) -> list[Token]:
    """Split a text into tokens, leaving out page furniture."""
    dead = [(m.start(), m.end()) for m in _NOISE.finditer(text)]
    labels = {m.start(): m.end() for m in _LABEL.finditer(text)}
    bare = {m.start(m.lastindex or 0): m.end() for m in _BARE_LABEL.finditer(text)}
    out: list[Token] = []
    last, d = 0, 0
    pattern = _RULE_TOKEN if rules else _TOKEN
    found = pattern.finditer(text)
    while m := next(found, None):
        s, e = m.span()
        while d < len(dead) and dead[d][1] <= s:
            d += 1
        if d < len(dead) and dead[d][0] <= s:
            last = dead[d][1]
            found = pattern.finditer(text, last)
            continue
        label = None
        if s in labels and not _is_reference(text, s, out):
            e = labels[s]
            label = text[s:e].strip("()")
        elif s in bare:
            e = bare[s]
            label = text[s:e].rstrip(".")
        tok = text[s:e]
        low = tok.lower().replace("’", "'")
        low = _EITHER.get(low, _PLURAL.sub("", low) if low[-1] in ")]" else low)
        if label is None and "'" in low and (short := _SHORT.fullmatch(low)):  # "we'll", "won't"
            cut = s + short.end(1)
            first = {"wo": "will", "sha": "shall", "ca": "can"}.get(short[1], short[1])
            out.append(Token(s, cut, text[s:cut], first, text[last:s]))
            out.append(Token(cut, e, text[cut:e], _FULL[short[2]], ""))
        else:
            out.append(Token(s, e, tok, low, text[last:s], label))
        last = e
        if e != m.end():
            found = pattern.finditer(text, e)
    return out


def _is_reference(text: str, s: int, out: list[Token]) -> bool:
    """Return True for "(a)" in "Section 2(a)", "clause (b)" and "clauses (a) or (b)"."""
    if s and (text[s - 1].isalnum() or text[s - 1] == ")"):
        return True
    if re.match(
        r"\(?[a-z]+\)\s+(?:above|below|hereof|of (?:this|the|such) (?:section|clause|paragraph))\b",
        text[s : s + 40],
        re.I,
    ):
        return True
    i = len(out) - 1
    if (
        i >= 0
        and text[s : s + 1] == "("
        and re.fullmatch(r"\d+", text[s + 1 : text.find(")", s)] or "")
        and out[i].text[0].isalnum()
        and not out[i].cap
    ):
        # "thirty (30) days" is a number and not a label
        return True
    while i >= 0 and (
        out[i].low in ("and", "or", ",", "to", "through", "(", ")") or len(out[i].low) <= 2
    ):
        i -= 1
        if len(out) - i > 9:
            return False
    return i >= 0 and (
        out[i].low in _CITES
        or (bool(re.fullmatch(r"\d+(\.\d+)+", out[i].low)) and i == len(out) - 1)
    )


def blocks(toks: list[Token], *, rules: bool = False) -> list[tuple[int, int]]:
    """Split into sentences. A labelled list stays with the words that introduce it."""
    cuts = [0]
    open_list = False
    line = 0  # where the current line starts
    listed = bool(toks and toks[0].label)  # whether a list was open before this line
    for i in range(1, len(toks)):
        p, t = toks[i - 1], toks[i]
        cut = False
        if "\n" in t.gap:
            title = not listed and _is_title(toks, line, i)
            line, listed = i, open_list and not title
            if title:
                cuts.append(i)
                open_list = bool(t.label)
                continue
        if (
            rules
            and p.low in ("p.m.", "a.m.")
            and t.cap
            and t.gap
            and (
                t.low in lx.SENTENCE_STARTERS
                or (i + 1 < len(toks) and toks[i + 1].low in lx.MODALS)
            )
        ):
            cut = True  # The full stop also belongs to the clock abbreviation.
        elif ends_sentence(toks, i):
            cut = not (t.label and open_list) or _outer(toks, cuts[-1], i)
        elif open_list and p.text != ":" and _outer(toks, cuts[-1], i):
            cut = True
        elif "\n" in t.gap and t.gap.count("\n") >= 2:
            starts = t.cap or t.label is not None or t.text[0].isdigit()
            ends = p.text in ".:;" or (p.word and p.cap)
            cut = starts and ends and not (p.text in ":;" or (t.label and open_list))
        if p.text == ":":
            open_list = True
        if t.label:
            open_list = True
        if cut:
            cuts.append(i)
            open_list = False
    cuts.append(len(toks))
    return [(a, b) for a, b in itertools.pairwise(cuts) if b > a]


def _outer(toks: list[Token], a: int, i: int) -> bool:
    """Return whether the next clause starts at ``i``, after a list: "22.2 The Buyer", "D. The"."""
    t = toks[i]
    if "\n" not in t.gap or i + 1 >= len(toks) or not toks[i + 1].cap:
        return False
    if t.label is None:
        return re.fullmatch(r"\d{1,2}\.\d{1,2}", t.text) is not None
    if not t.text[0].isupper() or not t.text.endswith("."):
        return False
    first = toks[a].label
    return t.label != "A" and (
        (first is not None and first.isupper())
        or not any(q.label and q.label.isupper() for q in toks[a:i])
    )


def _is_title(toks: list[Token], a: int, i: int) -> bool:
    """Return whether the line ``[a, i)`` is a clause title: "3. Fees and payment"."""
    k = a + (toks[a].low in ("section", "article", "clause", "schedule", "part"))
    numbered = k < i and toks[k].text[0].isdigit()
    if not numbered and not (a < k < i and toks[k].cap):
        return False
    k += 1
    if k < i and toks[k].text in ".:)":
        k += 1
    words, nxt = toks[k:i], toks[i]
    if not words or len(words) > 9 or not words[0].cap or nxt.low in lx.MODALS:
        return False
    if any(t.low in lx.MODALS or t.text in '.;:"“' for t in words) or words[-1].text == ",":
        return False
    if words[-1].low in lx.CONJ | lx.PREPOSITIONS | lx.DETERMINERS:
        return False
    if nxt.text[0].isdigit() or nxt.label:
        return True
    return nxt.cap and (nxt.gap.count("\n") > 1 or toks[i - 1].end - toks[a].start < 45)


def ends_sentence(toks: list[Token], i: int) -> bool:
    """Return whether a sentence ends right before token ``i``, a closing quote allowed."""
    p = toks[i - 1]
    if p.text == ".":
        return _sentence_end(toks, i)
    return (
        p.text in '"”)'
        and i >= 3
        and toks[i - 2].text == "."
        and bool(toks[i].gap)
        and (toks[i].cap or toks[i].text[0].isdigit() or toks[i].label is not None)
    )


def _sentence_end(toks: list[Token], i: int) -> bool:
    t = toks[i]
    if not t.gap or not (t.cap or t.label or t.text[0].isdigit() or t.text in "\"“'("):
        return False
    prev = toks[i - 2] if i >= 2 else None
    if prev is None:
        return False
    if prev.text.isdigit() and (i < 3 or toks[i - 3].text in ".;" or "\n" in prev.gap):
        return False  # "10. Notices"
    if prev.low in lx.ABBREVIATIONS or (len(prev.text) == 1 and prev.cap):
        return t.low in lx.SENTENCE_STARTERS and t.cap
    return True


def label_style(label: str, previous: str | None) -> str:
    """Name the numbering a label belongs to, so that "(i)" after "(h)" is a letter."""
    if label.isdigit():
        return "1"
    if "." in label:
        return "1" + ".1" * label.count(".")
    if not label.isalpha():
        return "•"
    if label.isupper():
        return "A"
    if set(label) <= set("ivx"):
        if len(label) == 1 and previous and len(previous) == 1 and ord(previous) + 1 == ord(label):
            return "a"
        return "i"
    return "a"


@dataclass(slots=True)
class Item:
    """One labelled list item: tokens ``start`` (the label) up to ``end``."""

    start: int
    end: int
    group: int
    depth: int


def items(toks: list[Token], a: int, b: int) -> list[Item]:
    """Labelled items in one block, nested by label style."""
    out: list[Item] = []
    stack: list[tuple[str, int, str]] = []  # style, group, last label
    groups = 0
    for i in range(a, b):
        lab = toks[i].label
        if not lab:
            continue
        style = label_style(lab, next((s[2] for s in reversed(stack) if s[0] == "a"), None))
        styles = [s[0] for s in stack]
        first = lab.lower() in ("a", "i", "1") or lab.endswith(".1")
        if style in styles and not (first and styles[-1] != style):
            while stack[-1][0] != style:
                stack.pop()
            if first:
                groups += 1
                stack[-1] = (style, groups, lab)
            else:
                stack[-1] = (style, stack[-1][1], lab)
        else:
            groups += 1
            stack.append((style, groups, lab))
        out.append(Item(i, b, stack[-1][1], len(stack)))
    for k, it in enumerate(out):
        for nx in out[k + 1 :]:
            if nx.depth <= it.depth:
                it.end = nx.start
                break
    return out
