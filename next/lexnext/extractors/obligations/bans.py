# SPDX-License-Identifier: MIT
"""Tell a ban from what only sounds like one: a condition, a fact, a freedom, a relief."""

from __future__ import annotations

from typing import Final

from . import lexicon as lx
from .base import TextReader
from .model import NormKind, Span
from .records import Draft, Subject, Trigger
from .tokens import ends_sentence

type Reading = tuple[NormKind, tuple[int, int] | None] | None
"""The kind of the norm and who is bound. None if the words lay down no rule."""

_OPENERS: Final = lx.word_set("if where when whenever wherever unless whether because since once")
_EVENTS: Final = lx.word_set("""
    if where when event events case cases circumstances grounds reasons occurrences situations
""")
_JOINS: Final = lx.word_set("and or but")
_SENTENCE: Final = 80
_REASONS: Final = lx.word_set("although though because why since therefore hence example instance")
_UNKNOWN: Final = lx.word_set("""
    confirmed estimated predicted foreseen known determined verified ascertained ruled quantified
    forecast measured
""")
_FOR_NOW: Final = lx.word_set("stage time moment present")
_HOLD_BACK: Final = lx.word_set("""
    prevented precluded prohibited restricted barred stopped hindered restrained debarred
""")
_ASK: Final = lx.word_set("expected obliged obligated bound required compelled forced")
_PROMISES: Final = lx.word_set("promise agreement undertaking confirmation assurance word")
_FORBIDDEN: Final = lx.word_set("prohibited forbidden")
_CHOICE: Final = lx.word_set("discretion judgment judgement option choice election")
_CHARGES: Final = lx.word_set("""
    tax taxes levy levies toll tolls duty duties charge charges fee fees interest rent penalty
    commission deposit
""")
_TAXES: Final = lx.word_set("tax taxes levy levies toll tolls dues")
_SILENCE: Final = lx.word_set("failure delay omission forbearance indulgence")
_STATES: Final = lx.word_set("""
    represents represent warrants warrant confirms confirm declares declare certifies certify
""")
_OWED: Final = lx.word_set("payable due owed owing charged charge chargeable levied")
_EFFECTS: Final = {
    "serve": {"as"}, "operate": {"as", "to"}, "amount": {"to"}, "constitute": None, "affect": None,
    "bar": None, "prejudice": None, "impair": None, "taken": {"as", "to"}, "construed": None,
    "considered": None, "confused": {"with"}, "deemed": None, "regarded": None, "treated": {"as"},
    "interpreted": None,
    "grounds": None, "ground": None, "evidence": None, "waive": None,
}  # fmt: skip
"""Verbs that say what words or events do, with the word that has to follow, if any."""
_COUNTED: Final = lx.word_set("included counted")
_SUMS: Final = lx.word_set("""
    means mean counting count calculation calculating computing calculated computed determining
    divided multiplied average formula
""")
_BREACH: Final = lx.word_set("""
    conflict breach violate contravene cause result constitute infringe require default
""")
_SIGNING: Final = lx.word_set("""
    signing execution executing entry entering delivery performance performing signature completion
    consummation
""")
_STATUS: Final = lx.word_set("registered listed qualified")
_PAST: Final = lx.word_set("has have had does do did is are was were")
_UNLUCKY: Final = lx.word_set("get recover receive achieve")


class BanReader(TextReader):
    """Reads what a supposed ban really says."""

    def _reread(self, t: Trigger, s: Subject, b: int, bearer: tuple[int, int] | None) -> Reading:
        """Return what the ban at ``t`` is. It stays a ban with the same actor in most cases."""
        verb = self._low(t.verb)
        if self._supposed_fact(t, s, b) or self._no_rule(t, s, b, person=s.person):
            return None
        if self._free_choice(t):
            return "right", bearer
        who = (s.a, s.b) if s.person else bearer
        free = (who[0] + 1, who[1]) if who and self._low(who[0]) == "no" else who
        if s.negative and t.rule.removeprefix("be-") in _HOLD_BACK:
            return "right", free  # "No Member shall be precluded from keeping bees."
        if t.modal and self._low(t.verb) == "indemnified":
            return "exemption", None
        if t.passive or verb in _ASK:
            after = self._low(t.verb + 1)
            if (verb in _HOLD_BACK and after == "from") or (verb in _ASK and after == "to"):
                # Name the act itself: "shall not be prevented from | joining another club".
                t.verb = t.act = t.b = t.verb + 2
                t.passive = False
                return ("right", free) if after == "from" else ("exemption", who)
        if relief := self._owes_nothing(t, s, verb, b):
            return "exemption", who if relief == "person" else None
        if s.a + 1 == s.b and self._low(s.a) in ("it", "they"):
            after = self._low(t.verb + 1)
            if verb == "apply" and after == "to":
                return "prohibition", None  # "They shall not apply to shows begun before 1 May."
            if verb.endswith("er") and after == "than" and t.rule == "modal-be":
                return "prohibition", None  # "It shall not be larger than one metre."
            if verb == "necessary":
                return "exemption", None
            general = t.rule in ("be-prohibited", "be-forbidden") or verb in _FORBIDDEN
            if general or (verb in ("bear", "carry") and after == "interest"):
                return "prohibition", None  # "It shall be prohibited to ..." binds everybody.
        if bearer and self._only_exempted(bearer[0]):
            return "prohibition", None
        return "prohibition", bearer

    def _sentence(self, i: int) -> int:
        """Return where the sentence, or the part after a semicolon, begins."""
        k = i
        while k > 0 and i - k < _SENTENCE:
            if self.toks[k - 1].text == ";" or ends_sentence(self.toks, k):
                break
            k -= 1
        return k

    def _supposed_fact(self, t: Trigger, s: Subject, b: int) -> bool:
        """Return whether "cannot" or "does not and will not" is part of a condition."""
        first = min(s.a, t.a)
        paired = self._low(t.a - 1) in _JOINS and (
            self._low(t.a - 2) in _PAST
            or (self._low(t.a - 2) == "not" and self._low(t.a - 3) in _PAST)
        )
        agrees = t.modal == "" and self._low(t.a) in lx.PROMISE_VERBS
        if t.modal not in ("can", "cannot") and not paired and not agrees:
            return False
        if t.modal in ("can", "cannot") and (self._listed_event(first) or self._in_table(first)):
            return True
        start = self._sentence(first)
        opener = next((k for k in range(start, t.a) if self._supposes(k)), None)
        if opener and t.modal in ("can", "cannot"):
            # "The pumps shall run when, for any reason, the oil cannot be received."
            ahead = [k for k in range(start, t.a) if self._low(k) in lx.MODALS]
            if ahead and ahead[-1] < opener:
                return True
        if opener is None or (opener > first and not paired):
            return False
        between = range(opener + 1, t.a)
        if any(self._low(k) in lx.MODALS and not self._month_of_may(k) for k in between):
            return False
        if not any(self._comma(k) for k in between):
            return True
        # "If A, B or C happens and the Buyer cannot pay, the Seller may ..."
        joined = any(self._low(k) in _JOINS for k in range(max(start, first - 2), t.a))
        for k in range(t.verb, min(b, t.verb + 40)):
            if self.toks[k].text in ".;":
                break
            if joined and self._comma(k):
                return any(self._low(q) in lx.MODALS for q in range(k + 1, min(b, k + 14)))
        return False

    def _supposes(self, k: int) -> bool:
        """Return whether a condition opens here."""
        if self._low(k) in _OPENERS:
            return True
        return self._low(k) == "event" and self._low(k - 1) == "the" and self._low(k - 2) == "in"

    def _in_table(self, first: int) -> bool:
        """Return whether a cell of a table names a case: "Site cannot be entered | More time"."""
        toks = self.toks
        gap = toks[first].gap
        if toks[first].low in lx.DETERMINERS or not ("\n" in gap or "\t" in gap):
            return False
        for k in range(first + 1, min(len(toks), first + 20)):
            if "\n" in toks[k].gap:
                return False
            if "\t" in toks[k].gap:
                return toks[k - 1].text not in (":", ".")
        return False

    def _listed_event(self, first: int) -> bool:
        """Return whether this is an item of a list such as "if: (a) the Buyer cannot pay"."""
        k = first
        while k > 0 and self.toks[k].label is None:
            if first - k > 25 or self.toks[k - 1].text in ".;:":
                break
            k -= 1
        if self._low(k - 1) == "." and self._low(k - 2).isdigit() and "\n" in self.toks[k - 2].gap:
            k -= 2  # "any of these events: / 1. the seller cannot deliver"
        elif self.toks[k].label is None and not (k and self.toks[k - 1].text == ";"):
            return False
        while k > 0 and first - k < 4 * _SENTENCE:
            k -= 1
            if self.toks[k].text in ":—" or (
                self.toks[k + 1].label and self._low(k) in _EVENTS and "\n" in self.toks[k + 1].gap
            ):
                near = {self._low(q) for q in range(max(0, k - 7), k + 1)}
                return bool(near & _EVENTS)
            if ends_sentence(self.toks, k + 1) and self.toks[k + 1].label is None:
                return False
        return False

    def _no_rule(self, t: Trigger, s: Subject, b: int, *, person: bool) -> bool:
        """Return whether the words state a fact, or what something means or does."""
        verb, after = self._low(t.verb), self._low(t.verb + 1)
        start = self._sentence(min(s.a, t.a))
        before = {self._low(k) for k in range(start, t.a)}
        inside = {self._low(k) for k in range(t.verb, min(b, t.verb + 14))}
        about = {self._low(k) for k in range(s.a, s.b)}
        if t.modal in ("can", "cannot"):
            if before & _REASONS or "certainty" in inside:
                return True
            if t.passive and (verb in _UNKNOWN or (inside & _FOR_NOW and "this" in inside)):
                return True
        if t.modal in ("may", "can") and self._risk(t, before, inside):
            return True
        pointer = s.b - s.a == 1 and self._low(s.a) in ("it", "this", "they", "these")
        if (pointer or not person) and verb in _EFFECTS:
            needed = _EFFECTS[verb]
            if (pointer or verb in ("serve", "amount", "taken", "confused")) and (
                needed is None or after in needed
            ):
                return True
        account = verb == "taken" and after == "into"
        if (verb in _COUNTED or account) and t.passive and not person:
            while start > 0 and t.a - start < _SENTENCE and not ends_sentence(self.toks, start):
                start -= 1
            sentence = {self._low(k) for k in range(start, min(b, t.verb + 14))}
            return bool(sentence & _SUMS or (verb != "taken" and about & {"day", "days"}))
        if verb == "entered" and t.modal == "will" and self._low(t.a - 1) == "or":
            return True  # "will be entered into under clause 3 or will not be entered into"
        if verb in _BREACH and any(
            self._low(k) in _SIGNING and not any(self._comma(q) for q in range(k, t.a))
            for k in range(start, min(start + 5, t.a))
        ):
            return True
        if (
            verb == "used"
            and t.passive
            and inside & {"interpreting", "interpretation", "construing"}
        ):
            return True  # "Headings are not to be used in interpreting this Deed."
        if pointer and before & _SILENCE:
            return True  # "Failure to send a bill does not end the debt, nor shall it extend ..."
        past = any(self._low(t.a - n) in _PAST for n in (2, 3, 4))
        if not past or self._low(t.a - 1) not in _JOINS:
            return False
        if t.list_next:
            return bool(about & _SIGNING)
        stated = t.modal == "will" and before & _STATES
        return not person and bool(verb in _BREACH or verb in _STATUS or stated)

    def _risk(self, t: Trigger, before: set[str], inside: set[str]) -> bool:
        """Return whether "may not" warns that something could fail to happen."""
        if t.modal != "may":
            return False
        verb = self._low(t.verb)
        if verb in ("get", "receive") and "back" in inside:
            return True
        chance = {"all", "time"} & inside or {"risk", "risks"} & before
        return bool(chance and t.passive and verb in ("granted", "issued", "given", "approved"))

    def _free_choice(self, t: Trigger) -> bool:
        """Return whether this is "may, in its sole judgment, not open": a choice, not a ban."""
        if t.modal != "may" or self._low(t.a + 1) == "not":
            return False
        for k in range(t.a + 1, t.verb):
            if self._low(k) == "not":
                t.act = k  # "may, in its sole judgment, | not open the rink"
                return any(self._low(q) in _CHOICE for q in range(t.a + 1, k))
        return False

    def _owes_nothing(self, t: Trigger, s: Subject, verb: str, b: int) -> str | None:
        """Return "sum" for "no toll shall be payable", "person" for "are not charged a fee"."""
        about = {self._low(k) for k in range(s.a, s.b)}
        near = [self._low(k) for k in range(t.verb + 1, min(b, t.verb + 5))]
        if verb in _OWED and about & _CHARGES and self._low(s.a) not in ("such", "said"):
            return "sum"
        if verb == "charged" and t.passive and set(near) & _CHARGES:
            return "person" if near[:1] and near[0] in lx.DETERMINERS else None
        if s.person and verb == "pay" and near[:1] and near[0] not in ("the", "its", "such"):
            return "person" if set(near[:2]) & _TAXES else None
        return None

    def _only_exempted(self, k: int) -> bool:
        """Return whether "by X" follows "except", which leaves X as the only one who may act."""
        return self._low(k - 1) == "by" and self._low(k - 2) in ("except", "save", "than", "unless")

    def _below_heading(self, a: int, b: int) -> int:
        """Return where a name begins without the title above it: "QUIET HOURS / Tenant"."""
        for k in range(a + 1, b):
            if "\n" in self.toks[k].gap and not self.toks[k].text.isupper():
                above = self.toks[a:k]
                if all(t.text.isupper() or not t.word for t in above):
                    return k
        return a

    def _acts_for(self, bearer: tuple[int, int]) -> tuple[int, int]:
        """Return the Hirer in "The Hirer, on behalf of its members and guests, will"."""
        start = self._sentence(bearer[0])
        e = self.people.full_phrase(start, bearer[0]) if start < bearer[0] else None
        if e is None or [self._low(e + n) for n in range(4)] != [",", "on", "behalf", "of"]:
            return bearer
        if any(self._low(k) in lx.MODALS | lx.BE_FORMS for k in range(e, bearer[0])):
            return bearer
        return start, e

    def _in_brackets(self, a: int, b: int) -> bool:
        """Return whether a bracket opened after ``a`` is still open at ``b``."""
        depth = 0
        for k in range(a, b):
            depth = max(0, depth + (self.toks[k].text == "(") - (self.toks[k].text == ")"))
        return depth > 0

    def _carved_out(self, d: Draft, b: int) -> tuple[int, int] | None:
        """Find a whole carve-out: "except that: (a) Orion may ...; and (b) Tarn may ..."."""
        toks = self.toks
        for k in range(d.trig.verb + 1, min(b, d.end + 4)):
            word = self._low(k)
            if word == "it" and self._low(k + 1) == "being" and self._low(k - 1) == ",":
                that = next((q for q in range(k + 2, k + 6) if self._low(q) == "that"), None)
                if that is None:
                    continue
                ends = that + 1
                while ends < b and self.toks[ends].text not in ".;":
                    ends += 1
                allowed = any(self._low(q) == "may" for q in range(that, ends))
                return (k, ends) if allowed else (k, k)
            if word not in ("except", "save", "provided") or k > d.end + 1:
                continue
            n = k + 1
            n += self._comma(n)
            n += self._low(n) == "however"
            n += self._comma(n)
            if (n == k + 1 or word != "provided") and self._low(n) != "that":
                continue
            if word == "provided" and n == k + 1 and toks[k - 1].text != ";":
                continue
            stop, listed = n, toks[min(n + 1, b - 1)].label is not None
            while stop < b and stop - k < 2 * _SENTENCE:
                listed = listed or toks[stop].text == ":"
                if toks[stop].text == ";" and not listed:
                    break
                if stop > n and ends_sentence(toks, stop) and not (listed and toks[stop].label):
                    stop -= 1
                    break
                stop += 1
            words = range(n, stop)
            if any(self._low(q) in lx.MODALS | lx.BE_FORMS | {"has", "have"} for q in words):
                return k, stop
        return None

    def _whose_promise(self, he: int) -> Span | None:
        """Return the Minister in "obtain the Minister's promise that he will not close it"."""
        for k in range(he - 1, max(2, he - 14), -1):
            if self.toks[k].text in ".;":
                return None
            if self._low(k) != "that" or self._low(k - 1) not in _PROMISES:
                continue
            owner = self.toks[k - 2]
            if not owner.low.endswith(("'s", "\u2019s")):
                return None
            a = k - 2
            while a > 0 and (self.toks[a - 1].cap or self._low(a - 1) == "the"):
                a -= 1
            name = self._span(a, k - 1)
            return Span(name.start, name.end - 2, name.text[:-2])
        return None
