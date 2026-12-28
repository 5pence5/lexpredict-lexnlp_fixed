# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Tokens, noise, sentences and list labels, all with offsets into the source."""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from unicodedata import category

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
_MIDDLE_DOT = Scanner(r"(:|;(?: and| or)?)\s{0,40}(·)(?=\s+[A-Za-z])")
# A single '1.2' might be a quantity. Require an ordered run of actions below
# a colon before treating shorter numbers and mixed references as list labels.
_CHILD = Scanner(
    r"(?:(?<=\n)[ \t]{0,40}|(?:(?<=[:;])|(?<=[;,] and)|(?<=[;,] or))\s{0,9})"
    r"((?:\d{1,2}(?:\.[A-Za-z])?|[A-Za-z])\.)(\d{1,2})\.?(?=\s+([A-Za-z]+)\b)"
)
_ITEM_WORDS = lx.LIST_VERBS | lx.word_set(
    "if where when unless upon within provided subject be to not never immediately promptly"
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
_CLAUSE_NO = re.compile(r"\d{1,3}(?:\.\d{1,3}){0,3}")
_CLAUSE_WORDS = frozenset({"section", "article", "clause", "paragraph", "§"})
_SUBLABEL = re.compile(r"\d{1,2}|[a-zA-Z]|[ivxIVX]{2,6}")
_CONTINUES = _CITES | lx.PREPOSITIONS | lx.CONJ | lx.DETERMINERS | {",", ":", ";"}
_TITLE_LINKS = frozenset({"and", "of", "for", "the", "-", "—", "–"})
_TIME_OPTION = re.compile(
    r"\(\d{1,2}\)\s+(?:(?:if|where)\s+[^,.;:]{1,64},\s+)?"
    r"(?:within|before|after|on\s+or\s+(?:before|after)|not?\s+later\s+than"
    r"|by\s+(?:\d{1,4}|[a-z]+\s+\d{1,2}|the\s+(?:\w+\s+){0,3}date))\b",
    re.I,
)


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


def _child_labels(text: str) -> Iterator[tuple[int, int]]:
    """Recognise a list starting with '2.a.1 deliver ...; 2.a.2 install ...'."""
    previous: tuple[int, int] | None = None
    parent, number = "", 0
    for mark in _CHILD.finditer(text):
        here = mark.start(1), mark.end()
        n = int(mark[2])
        # A semicolon can separate a later item with an unfamiliar verb.
        # A complete sentence can instead introduce a new numbered section.
        lead = text[max(0, here[0] - 60) : here[0]].rstrip()
        if mark[3].lower() not in _ITEM_WORDS and (
            n <= 2 or not lead.endswith((";", "; and", "; or", "; and/or"))
        ):
            previous = None
            continue
        if n == 1:
            previous = here if lead.endswith(":") else None
        elif previous and mark[1] == parent and n == number + 1 and here[0] - previous[1] <= 1600:
            if number == 1:
                yield previous
            yield here
            previous = here
        else:
            previous = None
        parent, number = mark[1], n


def _dot_labels(text: str) -> Iterator[tuple[int, int]]:
    """Require a run of middle dots after a colon, as in “: · sign; · return”."""
    first: tuple[int, int] | None = None
    last = -1
    for mark in _MIDDLE_DOT.finditer(text):
        here = mark.span(2)
        if mark[1] == ":":
            first = here
        elif last < 0 or here[0] - last > 1600:
            first = None
            last = -1
            continue
        else:
            if first:
                yield first
                first = None
            yield here
        last = here[1]


def tokenize(text: str, *, rules: bool = False) -> list[Token]:
    """Split a text into tokens, leaving out page furniture."""
    dead = [(m.start(), m.end()) for m in _NOISE.finditer(text)]
    labels = {m.start(): m.end() for m in _LABEL.finditer(text)}
    bare = {m.start(m.lastindex or 0): m.end() for m in _BARE_LABEL.finditer(text)}
    if rules and "·" in text:
        # A middle dot can also separate quantities or units.
        bare.update(_dot_labels(text))
    if rules and ":" in text and "." in text:
        bare.update(_child_labels(text))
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
        if s in labels and not _is_reference(text, s, out, rules=rules):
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


def _time_option(text: str, s: int, out: list[Token]) -> bool:
    """Recognize 'send the form either (1) within ... or (2) by ...' after an action."""
    if out[-1].low not in ("either", "or") or not _TIME_OPTION.match(text, s):
        return False
    if out[-1].low == "either":
        return (
            len(out) > 1
            and out[-2].word
            and out[-2].low not in lx.MODALS
            and text.startswith("(1)", s)
        )
    if not text.startswith("(2)", s):
        return False
    for j in range(len(out) - 2, max(0, len(out) - 80), -1):
        if out[j].label:
            either = j - 1 - (out[j - 1].text in (":", "—", "–", "-"))
            return (
                out[j].label == "1"
                and either > 0
                and out[either].low == "either"
                and out[either - 1].low not in lx.MODALS
                and _TIME_OPTION.match(text, out[j].start) is not None
            )
        if out[j].text == ".":
            break
    return False


def _is_reference(text: str, s: int, out: list[Token], *, rules: bool = False) -> bool:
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
        # "thirty (30) days" is a number. In "(1) boxes; and (2) labels"
        # a conjunction can instead introduce the next numbered item.
        if rules and _time_option(text, s, out):
            return False
        if not (rules and out[i].low == "and" and i > 0):
            return True
        number = int(text[s + 1 : text.find(")", s)])
        prior = next((t for t in reversed(out[-80:-1]) if t.label or t.text in ".:"), None)
        if prior is None or prior.label != str(number - 1):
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


def ends_citation(toks: list[Token], a: int, b: int) -> bool:
    """Recognize a final citation such as 'Section 2(a)' or 'paragraph (3) above'."""
    if b > a and toks[b - 1].low in ("above", "below", "hereof"):
        b -= 1
    end = b
    while (
        b - a >= 3
        and toks[b - 1].text == ")"
        and _SUBLABEL.fullmatch(toks[b - 2].text)
        and toks[b - 3].text == "("
    ):
        b -= 3
    if b > a and (_SUBLABEL.fullmatch(toks[b - 1].text) or _CLAUSE_NO.fullmatch(toks[b - 1].text)):
        b -= 1
    return a < b < end and toks[b - 1].low in _CITES | {"annex", "appendix"}


def reference_letter(toks: list[Token], k: int) -> bool:
    """Recognise an upper-case reference label such as the A in Annex A."""
    return (
        k > 0
        and len(toks[k].text) == 1
        and toks[k].cap
        and (
            ends_citation(toks, k - 1, k + 1)
            or toks[k - 1].low in {"addendum", "amendment", "attachment", "part"}
        )
    )


def role_marker(toks: list[Token], start: int) -> bool:
    """Recognise a separate symbol at the start of a line before a possible role."""
    mark = toks[start]
    return (
        start + 2 < len(toks)
        and (not start or "\n" in mark.gap)
        and len(mark.text) == 1
        and category(mark.text) == "So"
        and bool(toks[start + 1].gap)
        and toks[start + 1].low in ("the", "each", "any")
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
            title = (not listed and _is_title(toks, line, i)) or (
                rules and not open_list and _numbered_rule(toks, line, i)
            )
            line, listed = i, open_list and not title
            if title or (rules and p.text in (".", ";") and role_marker(toks, i)):
                cuts.append(i)
                open_list = bool(t.label)
                continue
        if (
            rules
            and (
                p.low in ("p.m.", "a.m.")
                or (
                    i >= 2
                    and p.text.endswith(".")
                    and p.text.isupper()
                    and p.text.count(".") >= 2
                    and toks[i - 2].low in _CITES
                )
            )
            and t.cap
            and t.gap
            and (
                t.low in lx.SENTENCE_STARTERS
                or (i + 1 < len(toks) and toks[i + 1].low in lx.MODALS)
            )
        ):
            cut = True  # The stop also belongs to “p.m.” or “paragraph I.C.”
        elif rules and (
            (p.text == "." and _number_after_reference(toks, i))
            or (t.text == "Failure" and _failure_after_citation(toks, cuts[-1], i))
        ):
            cut = True
        elif ends_sentence(toks, i):
            cut = not (t.label and open_list) or _outer(toks, cuts[-1], i)
        elif open_list and p.text != ":" and _outer(toks, cuts[-1], i):
            cut = True
        elif "\n" in t.gap and t.gap.count("\n") >= 2:
            starts = t.cap or t.label is not None or t.text[0].isdigit()
            ends = p.text in ".:;" or (p.word and p.cap)
            if rules and starts and p.low not in _CONTINUES and _fresh_opening(toks, i):
                ends = True
            cut = starts and ends and not (p.text in ":;" or (t.label and open_list))
        if p.text == ":":
            open_list = True
        if t.label:
            open_list = True
        if cut:
            cuts.append(i)
            open_list = False
            if rules and i == line and not t.label:
                # A heading on a new line can follow the final list item.
                # Its words, such as "before opening", cannot time the next duty.
                listed = False
    cuts.append(len(toks))
    return [(a, b) for a, b in itertools.pairwise(cuts) if b > a]


def _failure_after_citation(toks: list[Token], a: int, i: int) -> bool:
    """Find a lost stop in '... in Exhibit D Failure to file may result in ...'."""
    if (
        i - a < 5
        or i + 4 >= len(toks)
        or toks[i - 3].low not in lx.PREPOSITIONS
        or toks[i - 2].low not in _CITES | {"appendix", "annex"}
        or not (_SUBLABEL.fullmatch(toks[i - 1].text) or _CLAUSE_NO.fullmatch(toks[i - 1].text))
        or toks[i + 1].low != "to"
        or toks[i + 2].cap  # a heading such as "Failure to Pay"
        or not any(t.low in lx.MODALS and t.text != "May" for t in toks[max(a, i - 48) : i - 3])
    ):
        return False
    for k in range(i + 3, min(len(toks) - 1, i + 24)):
        if toks[k].text in ".;:" or toks[k].label:
            break
        if toks[k].low in lx.MODALS and toks[k].text != "May":
            return toks[k + 1].low in lx.EFFECTS | {"entitle"}
    return False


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


def _subclauses(toks: list[Token], start: int, end: int) -> int:
    """Pass over the bracketed part of a clause number such as "1.2(b)(ii)"."""
    end = min(end, start + 12)
    while start + 2 < end and toks[start].text == "(" and _SUBLABEL.fullmatch(toks[start + 1].text):
        close = start + 2
        # A newly inserted provision can have a suffix, as in “(3A)”.
        letter = toks[close]
        if (
            close + 1 < end
            and toks[start + 1].text.isdigit()
            and not letter.gap
            and len(letter.text) == 1
            and letter.text.isupper()
        ):
            close += 1
        if toks[close].text != ")":
            break
        start = close + 1
    return start


def after_reference(toks: list[Token], lo: int, end: int) -> int:
    """Find the end of a named cross-reference such as 'clauses 4.2(b) and 5'."""
    if lo >= end or (toks[lo].low not in _CITES and toks[lo].text != "§"):
        return lo
    number = lo + 1
    if number < end and toks[number].text == "§" and toks[lo].text == "§":
        number += 1
    while number < end:
        if _CLAUSE_NO.fullmatch(toks[number].text):
            finish = _subclauses(toks, number + 1, end)
        elif (finish := _subclauses(toks, number, end)) == number:
            return lo
        if finish >= end or toks[finish].low not in ("and", "or"):
            return finish
        number = finish + 1
        if number < end and toks[number].low in _CITES:
            number += 1
    return lo


def after_number(toks: list[Token], lo: int, end: int) -> int:
    """Find the subject after "Section 1.2(a)" or "1. DELIVERY 1.1"."""
    if lo >= end:
        return lo
    number = lo + (toks[lo].low in _CLAUSE_WORDS)
    explicit = number > lo
    k = lo
    if number < end and toks[number].text[0].isdigit():
        k = number + 1
        if "." in toks[number].text and _CLAUSE_NO.fullmatch(toks[number].text):
            explicit = True
        if k < end and toks[k].text in ".:":
            k += 1
        # Some flattened contracts have lost every line break. A punctuated
        # parent number can also precede a mixed-case title. “4. Duties of
        # the Agent 4.1 The Buyer shall …” binds the Buyer, not the Agent.
        title = (
            k > number + 1
            and k + 2 < end
            and toks[k].cap
            and toks[k + 1].low in ("of", "for", "and")
        )
        for j in range(k, min(end, k + 11)):
            token = toks[j]
            if (
                j > k
                and token.text.startswith(toks[number].text + ".")
                and _CLAUSE_NO.fullmatch(token.text)
            ):
                k = j + 1
                explicit = True
                break
            if token.low in lx.MODALS or not (
                token.text.isupper()
                or token.low in _TITLE_LINKS
                or (title and token.cap and token.word)
            ):
                break
    elif toks[lo].text != "(" or (lo > 0 and "\n" not in toks[lo].gap):
        return lo
    first = _subclauses(toks, k, end)
    return first if (explicit or first > k) and first < end and toks[first].cap else lo


def after_opening(toks: list[Token], start: int, end: int) -> int:
    """Skip a complete introductory phrase when the following party lacks a comma."""
    if (
        start + 3 < end
        and toks[start].low == "as"
        and toks[start + 1].low == "a"
        and toks[start + 2].low == "result"
        and toks[start + 3].low != "of"
    ):
        return start + 3
    # “Depending on the length of the lease the Tenant must …”.
    # Require both nouns, keeping “depending on whether the Tenant
    # must …” inside the condition.
    k = start + 2
    if (
        k + 5 < end
        and toks[start].low == "depending"
        and toks[start + 1].low == "on"
        and toks[k].low in ("the", "a", "an")
        and toks[k + 1].word
        and toks[k + 2].low == "of"
        and toks[k + 3].low in ("the", "a", "an", "this", "that")
        and toks[k + 4].word
        and toks[k + 5].low in lx.DETERMINERS
    ):
        return k + 5
    return start


def _fresh_opening(toks: list[Token], i: int) -> bool:
    """Recognise a complete new clause after a heading or a table without a full stop."""
    start = after_number(toks, i, len(toks)) if "." in toks[i].text else i
    who = after_opening(toks, start, len(toks))
    return who > start and _with_modal(toks, who, allow_article=True)


def _with_modal(toks: list[Token], start: int, *, allow_article: bool = False) -> bool:
    """Check for an explicit subject and modal before a line or punctuation break."""
    if (
        start >= len(toks)
        or not (toks[start].cap or (allow_article and toks[start].low in lx.DETERMINERS))
        or "\n" in toks[start].gap
        or toks[start].low in lx.MONTHS
    ):
        return False
    for j in range(start + 1, min(start + 9, len(toks))):
        word = toks[j]
        if "\n" in word.gap or not word.word or word.text[0].isdigit():
            break
        if word.low in lx.MODALS or (
            word.low == "need" and j + 1 < len(toks) and toks[j + 1].low == "not"
        ):
            return toks[j - 1].low not in lx.CONJ
        if word.low in lx.SUBORDINATORS or not (
            word.cap or word.low in lx.PERSON_NOUNS or word.low in _TITLE_LINKS
        ):
            break
    return False


def _number_after_reference(toks: list[Token], i: int) -> bool:
    """Keep a fresh numbered rule after “Annex B.” out of the previous sentence."""
    if i < 3 or not toks[i].gap or not reference_letter(toks, i - 2):
        return False
    number = i + (toks[i].low in _CLAUSE_WORDS)
    if number + 1 >= len(toks) or not _CLAUSE_NO.fullmatch(toks[number].text):
        return False
    first = number + 1 + (toks[number + 1].text in (".", ")"))
    return (
        first < len(toks)
        and toks[first].cap
        and (toks[first].low in lx.SENTENCE_STARTERS or _with_modal(toks, first))
    )


def _numbered_rule(toks: list[Token], a: int, i: int) -> bool:
    """Keep "DELIVERY" and a previous numbered duty out of "1.2 Orla shall ..."."""
    if toks[i - 1].low in _CONTINUES:
        return False
    if toks[i].text == "(" and toks[a].text[0].isdigit() and i - a <= 18:
        # "(1)" below a numbered title may have been read as a number in
        # words, as in "thirty (30) days". Leave the latter together.
        who = _subclauses(toks, i, len(toks))
        return who > i and _with_modal(toks, who) and not any(t.low in lx.MODALS for t in toks[a:i])
    number = i + (toks[i].low in _CLAUSE_WORDS)
    if number + 1 >= len(toks) or not _CLAUSE_NO.fullmatch(toks[number].text):
        return False
    start = number + 1 + (toks[number + 1].text in (".", ")"))
    start = _subclauses(toks, start, len(toks))
    if (
        start >= len(toks)
        or not toks[start].cap
        or toks[start].low in lx.MODALS
        or "\n" in toks[start].gap
    ):
        return False
    if (
        i - a <= 10
        and toks[a].cap
        and toks[a].low not in lx.SUBORDINATORS | lx.PREPOSITIONS
        and not any(t.low in lx.MODALS for t in toks[a:i])
    ):
        return all(t.cap or t.low in _TITLE_LINKS for t in toks[a:i]) or (
            (toks[i].gap.count("\n") >= 2 or _with_modal(toks, start))
            and all(t.word for t in toks[a:i])
        )
    # Require consecutive numbers and a fresh modal so a wrapped amount
    # such as "1.2 percent" stays with its price.
    earlier = a + (toks[a].low in _CLAUSE_WORDS)
    if earlier >= i or not _CLAUSE_NO.fullmatch(toks[earlier].text):
        return False
    left, _, before = toks[earlier].text.rpartition(".")
    right, _, now = toks[number].text.rpartition(".")
    return left == right and int(now) == int(before) + 1 and _with_modal(toks, start)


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


def _after_list(toks: list[Token], i: int, b: int) -> bool:
    """Find an independent numbered duty after a complete list sentence."""
    if "\n" not in toks[i].gap or i + 1 >= b or not ends_sentence(toks, i):
        return False
    who = i + 1
    if toks[who].low in lx.PREPOSITIONS | lx.SUBORDINATORS:
        for j in range(who + 1, min(b, who + 16)):
            if toks[j].text == ",":
                who = j + 1
                break
            if toks[j].label or toks[j].text in ".;:":
                return False
    if who < b and toks[who].low == "the" and not toks[who].cap:
        who += 1
    return who < b and _with_modal(toks, who)


def items(toks: list[Token], a: int, b: int) -> list[Item]:
    """Labelled items in one block, nested by label style."""
    out: list[Item] = []
    stack: list[str] = []
    active: dict[str, list[Item]] = defaultdict(list)
    groups = 0
    for i in range(a, b):
        lab = toks[i].label
        if not lab:
            continue
        letters = active["a"]
        style = label_style(lab, toks[letters[-1].start].label if letters else None)
        previous = active[style][-1] if active[style] else None
        first = lab.lower() in ("a", "i", "1") or lab.endswith(".1")
        depth = len(stack) + 1
        if previous and (not first or stack[-1] == style):
            depth = previous.depth
        elif stack and not previous and _after_list(toks, i, b):
            # "(b) return the goods. (2) The Seller shall pay" starts a new
            # clause even when the earlier "(1)" is in a different sentence.
            depth = 1
        if previous is None or first:
            groups += 1
            group = groups
        else:
            group = previous.group
        # The next label at this depth or higher closes each open item once.
        while len(stack) >= depth:
            active[stack.pop()].pop().end = i
        item = Item(i, b, group, depth)
        out.append(item)
        stack.append(style)
        active[style].append(item)
    return out
