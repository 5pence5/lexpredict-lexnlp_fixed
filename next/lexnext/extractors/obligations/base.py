# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Small steps over tokens that every reading step uses."""

from __future__ import annotations

import re
import unicodedata

from . import lexicon as lx
from .model import Span
from .people import People, is_adverb
from .phrases import CLOSED, PROMPTS, TIME_NOUNS, cue_at, prompt_anchor, request_end
from .records import Draft
from .times import date_comma
from .tokens import Token, tokenize

LIST_OPENERS = lx.word_set("""
    either during whether without save except at in other within on upon
""")
PLAIN_VERBS = lx.word_set("""
    pay give enter submit provide deliver notify furnish return repay refund make perform
    commence supply appoint prepare obtain
""")
"""Verbs that are seldom nouns, or that an article follows when they are verbs."""


FORCES = lx.MODALS | lx.PROMISE_VERBS
"""Words that can bind someone."""

_CLOSE_FIELD = re.compile(r"[ \t]*\]")
_EMPTY_FIELD = re.compile(r"[ \t]*\[[ \t]*\]")
_OPEN_FIELD = re.compile(r"\[[ \t]*\Z")

NEGATIVES = (
    ("in", "no", "event"), ("under", "no", "circumstances"), ("at", "no", "time"),
    ("in", "no", "case"), ("in", "no", "way"), ("on", "no", "account"),
    ("in", "no", "circumstances"), ("under", "no", "circumstance"),
)  # fmt: skip
"""Phrases that can stand before or after a modal."""


class TextReader:
    """Holds one text and moves over its tokens."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.toks: list[Token] = tokenize(text, rules=True)
        self.people = People(self.toks)
        self._loose = False
        self._ghost: Draft | None = None

    def _low(self, i: int) -> str:
        return self.toks[i].low if 0 <= i < len(self.toks) else ""

    def _comma_close(self, k: int, b: int) -> int | None:
        depth, first = 0, None
        for j in range(k, min(b, k + 70)):
            t = self.toks[j]
            if t.text == "(":
                depth += 1
            elif t.text == ")":
                depth -= 1
            elif depth <= 0 and t.text in ";.":
                return first
            elif depth <= 0 and self._comma(j):
                n = self._low(j + 1)
                if first is None and n in ("either", "at", "during", "whether"):
                    first = j  # a second inserted phrase: "not, without consent, at any time use"
                if n == "to" and self._low(j + 2) not in lx.DETERMINERS | {"the"}:
                    return j
                if (
                    n
                    in lx.CONJ
                    | lx.PREPOSITIONS
                    | lx.DETERMINERS
                    | lx.RELATIVES
                    | lx.SUBORDINATORS
                    | lx.PRONOUNS
                ):
                    continue
                if self.toks[min(j + 1, b - 1)].word:
                    return j
        for j in range(k, min(b, k + 40)):
            if self.toks[j].text == ",":
                return j
        return None

    def _paren_close(self, k: int, b: int) -> int | None:
        depth = 0
        for j in range(k, min(b, k + 80)):
            if self.toks[j].text == "(":
                depth += 1
            elif self.toks[j].text == ")":
                depth -= 1
                if depth == 0:
                    return j
        return None

    def _month_of_may(self, i: int) -> bool:
        """Check both orders of a date, including '7 May' without a year."""
        if self._low(i) != "may":
            return False
        day = i - 1
        if self._low(day) == "of":
            if self._low(day - 1) in ("day", "month"):
                return True
            day -= 1
        day -= self._low(day) in ("st", "nd", "rd", "th")
        return self._low(i + 1)[:1].isdigit() or (self.toks[i].cap and self._low(day).isdigit())

    def _phrase_before_verb(self, k: int, b: int) -> int | None:
        """Find the end of "at its own expense" in "shall at its own expense deliver"."""
        for j in range(k + 2, min(b, k + 16)):
            t = self.toks[j]
            if t.low == "may" and self._month_of_may(j):
                continue
            if t.text == "(" and (e := self._paren_close(j, b)) and self._starts_np(e + 2):
                if self._low(e + 1) in lx.PREPOSITIONS | lx.CONJ | lx.DETERMINERS | lx.RELATIVES:
                    return None
                return e + 1  # "without the approval of the Artist (which ...) change"
            if t.text in ".;:" or t.label or t.low in lx.MODALS:
                return None
            if self._comma(j) or t.low == "nor":
                return None
            if t.low in ("request", "demand") and request_end(self.toks, k, j + 1) == j + 1:
                continue  # “on reasonable request” modifies the following verb.
            if t.low == "to" and self._low(j + 1) in lx.ACTION_VERBS:
                return j
            if t.low == "set" and self._low(k) == "within" and self._low(j - 1) in TIME_NOUNS:
                # 'within the deadline set by the Buyer', but 'within the deadline set the fee'.
                following = self._low(j + 1)
                if following == "by" or (
                    following == "out"
                    and self._low(j + 2) in ("in", "under", "by")
                    and self._low(j + 3) not in ("writing", "full", "detail")
                ):
                    continue
            before_noun = lx.DETERMINERS | lx.PREPOSITIONS
            before_noun |= {"and", "or", "written", "prior", "'s", "purchase"}
            if t.low in lx.ACTION_VERBS | {"be", "have"} and self._low(j - 1) not in before_noun:
                return j
        return None

    def _far_verb(self, k: int, b: int) -> int | None:
        """Find the verb after a long phrase: "upon request by the State at any time enter into"."""
        before_noun = lx.DETERMINERS | lx.PREPOSITIONS | lx.CONJ | {"written", "prior", "such"}
        for j in range(k + 2, min(b - 1, k + 30)):
            t = self.toks[j]
            if t.text in ".;:,—" or t.label or t.low in lx.MODALS | lx.RELATIVES:
                return None
            object_follows = self._starts_np(j + 1) or self._low(j + 1) in ("to", "into")
            if t.low in PLAIN_VERBS and object_follows and self._low(j - 1) not in before_noun:
                return j
        return None

    def _negative_end(self, k: int, b: int) -> int | None:
        """Find a negative applying to the verb, including 'at no time'."""
        if k >= b:
            return None
        word = self.toks[k].low
        if (
            word == "not"
            and self._low(k + 1) == "only"
            and any(self._low(j) == "but" for j in range(k + 2, min(b, k + 60)))
        ):
            return None  # "must not only inspect but also repair"
        if word in ("not", "never"):
            return k + 1
        if word == "no" and k + 1 < b and self.toks[k + 1].low == "longer":
            return k + 2
        if (
            k + 2 < b
            and self.toks[k + 1].low == "no"
            and (word, "no", self.toks[k + 2].low) in NEGATIVES
        ):
            return k + 3
        return None

    def _time_before_action(self, k: int, b: int, mid: list[tuple[int, int]]) -> int:
        """Pass 'not later than ...' without making the action a prohibition."""
        end = self._phrase_before_verb(k, b)
        if end is None:
            end = next((j for j in range(k + 3, min(b, k + 30)) if self._comma(j)), b)
        mid.append((k, end))
        return end + (end < b and self._comma(end))

    def _timed_adverb(self, k: int, cue: str, end: int, b: int, mid: list[tuple[int, int]]) -> int:
        """Keep a following event together with 'immediately' or 'promptly'."""
        if prompt_anchor(self.toks, end, b, cue):
            end = self._phrase_before_verb(end, b) or next(
                (j for j in range(end, min(b, end + 40)) if self._comma(j)), end
            )
        mid.append((k, end))
        return end + (end > k + 1 and end < b and self._comma(end))

    def _between_adverbs(self, k: int, b: int) -> bool:
        """Read the conjunction in “duly and punctually” or “directly or indirectly”."""
        return (
            0 < k < b - 1
            and self._low(k) in ("and", "or")
            and is_adverb(self.toks[k - 1])
            and is_adverb(self.toks[k + 1])
        )

    def _skip(self, k: int, b: int, mid: list[tuple[int, int]], plain: bool = False) -> int:
        """Pass over adverbs and inserted phrases between a modal and its verb."""
        while k < b:
            t = self.toks[k]
            hit = cue_at(self.toks, k, b)
            if (
                hit
                and hit[0] in ("recurrence", "calendar")
                and self._low(hit[2]) not in ("of", "from", "for")
            ):
                mid.append((k, hit[2]))
                k = hit[2] + (hit[2] < b and self._comma(hit[2]))
            elif (
                hit
                and hit[1] == "timing"
                and (t.low in ("no", "not") or hit[0] in ("recurrence", "calendar"))
            ):
                k = self._time_before_action(k, b, mid)
            elif t.label or self._negative_end(k, b):
                break
            elif e := self._through_others(k + (t.text == ","), b):
                k = e
            elif hit and (hit[0] in PROMPTS or (hit[2] == k + 1 and is_adverb(t))):
                k = self._timed_adverb(k, hit[0], hit[2], b, mid)
            elif (
                is_adverb(t)
                or t.low == "and/or"
                or self._between_adverbs(k, b)
                or (
                    t.text == ","
                    and self._between_adverbs(k - 2, b)
                    and self._low(k + 1) in lx.ACTION_VERBS | LIST_OPENERS
                )
                or (
                    t.low in ("and", "or")
                    and k > 0
                    and is_adverb(self.toks[k - 1])
                    and self._low(k + 1) in ("without", "at", "in")
                )
            ):
                k += 1
            elif t.low in LIST_OPENERS and not plain and (e := self._list_after(k, b)):
                mid.append((k, e))  # "shall not, either during the Term or later: (a) use"
                k = e
            elif t.text == "," or t.low == "whether":
                pause = self._pause_end(k, b)
                if pause is None:
                    break
                mid.append((k + 1, pause[0]))
                k = pause[1]
            elif t.text == "(":
                e = self._paren_close(k, b)
                if e is None:
                    break
                k = e + 1
            elif (
                hit
                and hit[1] == "timing"
                and hit[0] in CLOSED
                and (self._low(hit[2]) == "to" or (not plain and hit[0] == "from time to time"))
            ):
                mid.append((k, hit[2]))  # "the right at any time to inspect"
                k = hit[2]
            elif (
                not plain
                and hit
                and hit[1] == "timing"
                and (e := next((q for q in range(k, min(b, k + 16)) if self._comma(q)), 0))
                and self.toks[min(e + 1, b - 1)].low
                not in lx.CONJ | lx.PREPOSITIONS | lx.DETERMINERS
                and not self._phrase_before_verb(k, b)
            ):
                mid.append((k, e))
                k = e + 1
            elif (
                not plain
                and t.low
                in (
                    "without",
                    "at",
                    "in",
                    "within",
                    "during",
                    "upon",
                    "from",
                    "for",
                    "on",
                    "after",
                    "before",
                    "prior",
                    "until",
                    "as",
                    "by",
                    "under",
                )
                and (e := self._phrase_before_verb(k, b) or self._far_verb(k, b))
            ):
                mid.append((k, e))
                k = e
            elif (
                not plain
                and t.low in ("upon", "by", "on", "with", "without", "at", "in", "after", "subject")
                and (c := self._comma_before_verb(k, b))
            ):
                mid.append((k, c))
                k = c + 1
            else:
                break
        return k

    def _pause_end(self, k: int, b: int) -> tuple[int, int] | None:
        """Return where the words after a comma end, and where the sentence goes on."""
        if e := self._whether_aside(k, b):
            return e, e + 1
        if self.toks[k].text != ",":
            return None
        if e := self._comma_close(k + 1, b):
            return e, e + 1
        e = self._list_after(k, b)
        return None if e is None else (e, e)

    def _through_others(self, k: int, b: int) -> int | None:
        """Pass "itself or through any agent" in "shall not itself or through any agent sell"."""
        by = k + (self._low(k) == "either")
        by += self._low(by) == "by"
        if self._low(by) not in ("itself", "themselves", "himself", "herself"):
            return None
        if self._low(by + 1) == "or" and self._low(by + 2) in ("through", "by", "via"):
            for j in range(by + 4, min(b - 2, by + 24)):
                if self.toks[j].text in ".;:" or self._low(j) in lx.MODALS:
                    break
                verb = self._comma(j) and self._low(j + 1) in lx.ACTION_VERBS
                if verb and self._low(j + 2) not in ("or", "and", ","):
                    return j + 1
            return self._phrase_before_verb(by + 2, b)
        return k + 1 if by == k else None

    def _whether_aside(self, k: int, b: int) -> int | None:
        """Close the aside in "shall not, whether as owner, partner or adviser, hire"."""
        if self._low(k) != "whether" and (self._low(k) != "," or self._low(k + 1) != "whether"):
            return None
        for j in range(k + 2, min(b - 1, k + 30)):
            if self.toks[j].text in ".;:" or self._low(j) in lx.MODALS:
                return None
            if self._comma(j) and self._low(j + 1) in lx.ACTION_VERBS:
                after = self._low(j + 2)
                if after not in ("and", "or", ",") or self._low(j - 1) in lx.PERSON_NOUNS:
                    return j
        return None

    def _modifiers(
        self, k: int, b: int, mid: list[tuple[int, int]], *, plain: bool = False
    ) -> tuple[int, int]:
        """Read modifiers, keeping the end of any negative for the trigger."""
        first = len(mid)
        k = self._skip(k, b, mid, plain)
        end = self._negative_end(k, b)
        if end:
            if e := self._others_too(end, b):
                mid.append((end, e))
                k = e
            else:
                k = end
            return self._skip(k, b, mid, plain), end
        # "shall, in no event, ..." but not "may, unless X is not available, ...".
        for start, stop in mid[first:]:
            if self._negative_end(start, stop) == stop:
                return k, stop
        return k, 0

    def _item_opening(self, k: int, b: int, mid: list[tuple[int, int]]) -> int:
        """Pass over the condition in '(b) if no payments remain, issue a refund'."""
        hit = cue_at(self.toks, k, b) if k < b else None
        if not hit or hit[1] not in ("condition", "exception"):
            return k
        for j in range(hit[2], min(k + 36, b - 1)):
            if self.toks[j].label or self.toks[j].text in ".;:":
                break
            if not self._comma(j):
                continue
            first = j + 1 + (self._low(j + 1) == "then")
            if first >= b:
                break
            if (
                (who := self.people.full_phrase(first, b))
                and who < b
                and self._low(who) in lx.MODALS
            ):
                return b  # "If late, the Buyer shall ..." supplies its own subject and modal.
            v, _ = self._modifiers(first, b, [])
            v += self._low(v) == "to"
            if v < b and (self._low(v) in lx.LIST_VERBS or self._low(v) == "be"):
                mid.append((k, j))
                return first
            break
        return k

    def _list_action(self, k: int, b: int, mid: list[tuple[int, int]]) -> tuple[int, bool]:
        """Find the verb in an item like 'never to sell' or 'to never sell'."""
        k = self._item_opening(k, b, mid)
        if self._low(k) == "do" and self._low(k + 1) == "not" and self._negative_end(k + 1, b):
            k += 1
        k, before = self._modifiers(k, b, mid)
        if k < b and self.toks[k].low == "to":
            k, after = self._modifiers(k + 1, b, mid)
            return k, bool(before or after)
        return k, bool(before)

    def _others_too(self, k: int, b: int) -> int | None:
        """Find the end of "and shall procure that its agents shall not" after "shall not"."""
        if self._low(k - 1) != "not":
            return None
        k += self._low(k) == ","
        if self._low(k) not in ("and", "or"):
            return None
        near = range(k + 1, min(b, k + 7))
        verb = next((j for j in near if self._low(j) in ("procure", "ensure", "cause")), None)
        if verb is None or not any(self._low(j) in FORCES for j in range(k + 1, verb)):
            return None
        for j in range(verb + 1, min(b - 1, verb + 30)):
            if self.toks[j].text in ".;:":
                return None
            if self._low(j) == "not" and self._low(j - 1) in FORCES | {"do", "does"}:
                e = j + 1
                return e + (self._low(e) == "," and self._low(e + 1) in lx.ACTION_VERBS)
        return None

    def _list_after(self, k: int, b: int) -> int | None:
        """Return where the colon before a labelled list is, if no clause ends before it."""
        for j in range(k + 1, min(b - 1, k + 25)):
            if self.toks[j].text in ".;" or self.toks[j].low in lx.MODALS:
                return None
            if self._low(j) in ("liable", "responsible") and self._low(j - 1) == "be":
                return None
            if self.toks[j].text in (":", "—"):
                # In "may at any time request: (a) a change" the verb comes before the list.
                verb = self.toks[j - 1].low in lx.ACTION_VERBS and self.toks[j - 2].word
                verb = verb and self.toks[j - 2].low not in lx.DETERMINERS | lx.PREPOSITIONS
                return j if self.toks[j + 1].label and not verb else None
        return None

    def _comma(self, k: int) -> bool:
        """Return whether this is a comma outside a date, unlike the one in "May 1, 2026"."""
        return self.toks[k].text == "," and not date_comma(self.toks, k)

    def _comma_before_verb(self, k: int, b: int) -> int | None:
        """Find the comma in "may upon written notice to Acme, terminate"."""
        for j in range(k + 1, min(b - 1, k + 25)):
            if self.toks[j].text in ".;:":
                return None
            if self._comma(j):
                return j if self._low(j + 1) in lx.ACTION_VERBS else None
        return None

    def _participle(self, k: int) -> bool:
        low = self._low(k)
        return low in lx.IRREGULAR_PARTICIPLES or (
            (low.endswith("ed") and low not in lx.NOT_PARTICIPLES) or low.endswith("-paid")
        )

    def _base_verb(self, k: int) -> bool:
        return self._low(k) in lx.ACTION_VERBS and self._low(k - 1) not in lx.DETERMINERS

    def _starts_np(self, k: int) -> bool:
        t = self.toks[k]
        return (
            t.low in lx.DETERMINERS | lx.PRONOUNS
            or t.cap
            or self.people.noun(k)
            or t.low in lx.THING_NOUNS
        )

    def _neg(self, k: int) -> bool:
        return self._low(k) in lx.NEG_DETERMINERS

    def _name_like(self, a: int, b: int) -> bool:
        """Return whether this is an unknown name with no article, such as "Valeant"."""
        toks = self.toks[a:b]
        if (
            len(toks) > 2
            and toks[1].low == "of"
            and toks[0].low in ("each", "either", "neither", "both")
        ):
            toks = toks[2:]
        if (
            len(toks) > 8
            or not toks
            or not all(t.word and (t.cap or t.low in ("and", "or", "&")) for t in toks)
        ):
            return False
        if len(toks) == 1 and len(toks[0].text) > 1 and set(toks[0].text) <= set("IVXLC"):
            return False  # "the fees on Annex IV"
        if toks[0].low in lx.DETERMINERS or not toks[-1].cap or not toks[0].cap:
            return False
        if len(toks) > 1 and toks[-1].low in (
            "communications",
            "technologies",
            "holdings",
            "industries",
            "media",
            "time",
            "networks",
        ):
            toks = toks[:-1]
        if any(t.low in lx.THING_NOUNS | lx.PREPOSITIONS for t in toks):
            return False
        return toks[-1].low[-3:] not in ("ion", "ing", "ent", "nce", "ity", "ure")

    def _span(self, a: int, b: int) -> Span:
        """Return the source span of tokens ``[a, b)``, without loose punctuation at the ends."""
        toks = self.toks
        while (
            b - 1 > a
            and (toks[b - 1].text in ",;:.—–-" or toks[b - 1].low in ("and", "or", "but"))
            and not (toks[b - 1].text == "." and toks[b - 2].low in lx.ABBREVIATIONS)
        ):
            b -= 1
        if (
            b - 1 > a
            and toks[b - 1].text in '"”'
            and not any(t.text in '"“' for t in toks[a : b - 1])
        ):
            return self._span(a, b - 1)  # the quotation opened before this span
        while a < b - 1 and toks[a].text in ",;:.—–-":
            a += 1
        opened = sum((t.text == "(") - (t.text == ")") for t in toks[a:b])
        if opened < 0 and toks[b - 1].text == ")":
            b -= 1
        if opened > 0 and b < len(toks) and toks[b].text == ")":
            b += 1
        s, e = toks[a].start, toks[b - 1].end
        # Brackets sit in the gaps between tokens. Include a closing mark
        # only for a field opened here, never a bracket around the sentence.
        if (close := _CLOSE_FIELD.match(self.text, e)) and self.text.rfind(
            "[", s, e
        ) > self.text.rfind("]", s, e):
            e = close.end()
        elif empty := _EMPTY_FIELD.match(self.text, e):
            # An unfilled price like "US$[ ]" ends at the currency token.
            last = toks[b - 1].text
            if unicodedata.category(last[-1]) == "Sc" or re.fullmatch("[A-Z]{3}", last):
                e = empty.end()
        return self._quote(s, e)

    def _quote(self, start: int, end: int) -> Span:
        """Keep the opening bracket of a field that ends inside this quotation."""
        # The actor in "[Tenant] must pay" stays "Tenant", while the full
        # quotation starts at the bracket. A choice around the whole duty
        # has no closing bracket inside the quotation.
        if (
            (opening := _OPEN_FIELD.search(self.text, max(0, start - 32), start))
            and (close := self.text.find("]", start, end)) >= 0
            and self.text.find("[", start, close) < 0
        ):
            start = opening.start()
        return Span(start, end, self.text[start:end])
