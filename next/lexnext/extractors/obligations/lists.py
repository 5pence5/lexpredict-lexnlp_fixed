# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Read lists whose items are sentences or more, far from the words that open the list.

"The Tenant covenants with the Landlord: 1. To pay the rent. ... 2. Not to assign."
"You agree to:" and then one line for each duty.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

from . import lexicon as lx
from .model import NormKind
from .people import is_adverb
from .phrases import cue_at
from .records import Trigger
from .subjects import SubjectReader
from .times import NUMBERS
from .tokens import ends_citation, ends_sentence, label_style

PROMISES = lx.word_set("""
    covenants covenant agrees agree undertakes undertake promises promise
""")
_COMMIT = lx.word_set("commit commits pledge pledges")
_PROMISE_HEAD = PROMISES | _COMMIT
FORCE: dict[str, NormKind] = {
    "shall": "obligation",
    "must": "obligation",
    "will": "obligation",
    "may": "right",
    "can": "right",
}
NO_VERBS = lx.DETERMINERS | lx.PREPOSITIONS | lx.PRONOUNS | lx.SUBORDINATORS | lx.CONJ
ORDINALS = lx.word_set("""
    first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth
""")
OPENERS = lx.word_set("""
    within on at by before after from if during upon when where in as throughout promptly
""")
"""Words that can stand before the "to" of a promise: "Within two months to send a plan"."""
CONTROL_VERBS = lx.word_set("""
    allow permit authorize authorise require direct instruct cause enable invite compel
    ask request encourage appoint order
""")
"""In "allow the Buyer to inspect and to copy", the Buyer does both."""
_PARALLEL_VERBS = (
    lx.ACTION_VERBS - CONTROL_VERBS - lx.word_set("ensure procure help agree undertake do not")
) | lx.word_set("amend revise transmit forward follow upload download analyse analyze consider")
_OBJECTS = lx.DETERMINERS | lx.word_set("it them us me him")
_AFTER_TO = _OBJECTS | lx.PREPOSITIONS
_DIRECT_RECIPIENT = lx.word_set("notify inform advise pay reimburse refund indemnify")
_WITH_OBJECT = lx.word_set("meet cooperate comply")
_TO_OBJECT = lx.word_set("report respond")
_EVIDENCE = lx.word_set("evidence proof confirmation documentation")
_DESCRIPTORS = lx.word_set("documentary written supporting satisfactory sufficient")
_PROOF_VERBS = lx.word_set("submit furnish provide supply send produce obtain deliver give retain")
_NESTED = (
    lx.RELATIVES
    | lx.SUBORDINATORS
    | lx.MODALS
    | lx.word_set("either neither nor or provided except without otherwise whether including")
)
JOINS = ("and", "or", "but")
SEPARATORS = (*JOINS, ",", ";")
REACH = 400
"""How many words after its last item a list may still go on."""
MISFITS = 2
"""How many items in a row may be something else before the list counts as over."""

_DUTIES = lx.word_set("responsibilities duties obligations tasks")
_DUTY_DESCRIPTORS = NUMBERS | lx.word_set(
    "the these following specific additional other main key only all each of such"
)
_PERFORM = lx.word_set("perform discharge undertake meet fulfill fulfil assume accept")


def _assignment(force: str, between: list[str]) -> Literal["heading", "action"] | None:
    """Distinguish having or performing duties from passing them on or being released."""
    stop = len(between) - 1
    if stop >= 2 and between[stop - 1] == "and" and between[stop - 2] in _DUTIES:
        stop -= 2  # "duties and responsibilities"
    while stop and (between[stop - 1] in _DUTY_DESCRIPTORS or between[stop - 1].isdecimal()):
        stop -= 1
    verbs = [w for w in between[:stop] if w != "also"]
    if force in ("has", "have"):
        if not verbs or verbs in (["assumed"], ["accepted"], ["undertaken"]):
            return "heading"
        if verbs[:1] != ["to"]:
            return None
        verbs = verbs[1:]
    elif verbs in (["have"], ["be", "responsible", "for"]):
        return "heading"
    elif verbs[:3] in (["be", "required", "to"], ["be", "obliged", "to"]):
        verbs = verbs[3:]
    if verbs[:1] in (["not"], ["never"]):
        verbs = verbs[1:]  # "shall not perform", unlike "shall not have"
    if (
        verbs in (["carry", "out"], ["take", "on"])
        or (len(verbs) == 1 and verbs[0] in _PERFORM)
        or (len(verbs) >= 3 and verbs[-2] == "and" and verbs[-1] in _PERFORM)
    ):
        return "action"
    return None


@dataclass(slots=True)
class Lead:
    """The words that open a list, as token positions."""

    trigger: tuple[int, int]
    kind: NormKind
    promise: bool
    actor: tuple[int, int] | None
    other: tuple[int, int] | None
    first: int
    """Where the first item starts."""
    heading: bool = False
    """A bare heading, such as 'must have these duties', adds no separate action."""


@dataclass(slots=True)
class Action:
    """One joined action, with the words that modify just this infinitive."""

    verb: int
    end: int
    negative: bool
    negative_words: tuple[int, int] | None = None
    mid: tuple[tuple[int, int], ...] = ()
    act: int | None = None

    @property
    def start(self) -> int:
        """Include 'be' before a passive verb."""
        return self.act if self.act is not None else self.verb


@dataclass(slots=True)
class Entry:
    """One duty from a list."""

    lead: Lead
    action: Action
    label: str | None


class ListReader(SubjectReader):
    """Finds the lists and their items."""

    def _limited_choice(self, k: int) -> bool:
        """Keep an instruction to choose a subset distinct from one requiring every item."""
        if self._low(k) == "at" and self._low(k + 1) in ("least", "most"):
            k += 2
        k += self._low(k) in ("only", "exactly", "any")
        word = self._low(k)
        if word not in NUMBERS | {"either"} and not word.isdigit():
            return False
        k += 1
        if self._low(k) == "or" and self._low(k + 1) in NUMBERS | {"more", "fewer"}:
            k += 2
        return self._low(k) == "of"

    def _entries(self) -> Iterator[Entry]:
        toks = self.toks
        schedules = self._schedules()
        for colon, t in enumerate(toks):
            if (t.text == ":" and (lead := self._lead(colon))) or (
                t.low in PROMISES and (lead := self._schedule_lead(colon, schedules))
            ):
                yield from self._items_of(lead)

    def _schedules(self) -> dict[str, list[tuple[int, int]]]:
        """Return each schedule's heading and first item, by the schedule's number."""
        found: dict[str, list[tuple[int, int]]] = {}
        for h, t in enumerate(self.toks):
            if t.low != "schedule":
                continue
            numbered = self._low(h - 1) in ORDINALS
            start = h - numbered
            start -= self._low(start - 1) == "the"
            if start < 0 or "\n" not in self.toks[start].gap:
                continue
            name = self._low(h - 1) if numbered else self._low(h + 1)
            first = next(
                (k for k in range(h + 1, min(h + 40, len(self.toks))) if self._mark(k)), None
            )
            if first is not None:
                found.setdefault(name, []).append((h, first))
        return found

    def _schedule_lead(self, i: int, schedules: dict[str, list[tuple[int, int]]]) -> Lead | None:
        """Read "The Tenant covenants to observe the Fifth Schedule", and find that schedule.

        Each schedule is read once, for the first who promises to observe it.
        """
        toks = self.toks
        end = next((j for j in range(i, min(len(toks), i + 45)) if toks[j].text in ".;:"), None)
        if end is None or not any(
            self._low(j) == "to" and self._low(j + 1) in ("observe", "perform", "comply")
            for j in range(i + 1, end)
        ):
            return None
        at = next((j for j in range(i, end) if self._low(j) == "schedule"), None)
        actor = self._who(i)
        if at is None or actor is None:
            return None
        name = self._low(at - 1) if self._low(at - 1) in ORDINALS else self._low(at + 1)
        headings = schedules.get(name, [])
        here = next((n for n, (h, _) in enumerate(headings) if h >= end), None)
        if here is None:
            return None
        first = headings[here][1]
        del schedules[name]
        return Lead((i, i + 1), "obligation", True, actor, None, first)

    def _items_of(self, lead: Lead) -> Iterator[Entry]:
        toks = self.toks
        k = last = lead.first
        if k >= len(toks):
            return
        marked = self._mark(k) is not None
        style: str | None = None
        label, misfits = None, 0
        seen = k
        while k < len(toks) and k - last < REACH:
            if any(toks[j].text == ":" and self._new_list(j) for j in range(seen, k)):
                return  # another list has begun
            seen = k
            mark = self._mark(k)
            if style is not None and mark and "\n" in toks[k].gap:
                if mark == style and mark != label and mark in ("a", "A", "i", "1"):
                    return  # A restart after a sequence, unlike a repeated bullet.
                if label and "." in label and label[0].isdigit() and mark[0].isdigit():
                    # A new section's 5.1 does not continue a list of 4.1, 4.2, ...
                    parent = label.rpartition(".")[0]
                    if "." in mark and not mark.startswith(parent + "."):
                        return
                elif not marked and mark.isdigit() and self._low(k + 1) == ".":
                    return  # an unnumbered list followed by "12. Interest"
            if (mark is None) if marked else not (k == lead.first or "\n" in toks[k].gap):
                k += 1
                continue
            if self._opens(k, lead):
                return
            if lead.promise and (nested := self._nested(lead, k)):
                yield from self._items_of(nested)
                if mark:
                    style, label = label_style(mark, label), mark
                last = k = nested.first
                continue
            this = label_style(mark, label) if mark else ""
            entry = self._entry(lead, k, mark) if style in (None, this) else None
            if entry is None:
                if style in (None, this):
                    misfits += 1
                    if misfits > MISFITS or style is None:
                        return
                k += 1
                continue
            style, label, last, misfits = this, mark, k, 0
            k = max(entry.action.end, k + 1)
            for part in self._actions(entry.action, listed=True):
                yield Entry(lead, part, mark)

    def _with_object(self, verb: int, end: int) -> bool:
        """Prefer a determiner or pronoun to a possible noun such as 'support costs'."""
        if verb + 1 >= end or self._low(verb) not in _PARALLEL_VERBS:
            return False
        obj = self._low(verb + 1)
        if obj in _OBJECTS:
            return obj not in lx.DETERMINERS or (verb + 2 < end and self.toks[verb + 2].word)
        if obj in ("$", "£", "€"):
            return verb + 2 < end and self._low(verb + 2)[:1].isdigit()
        v = self._low(verb)
        if verb + 2 < end:
            if v in _PROOF_VERBS and obj in _DESCRIPTORS and self._low(verb + 2) in _EVIDENCE:
                return True
            if (obj == "with" and v in _WITH_OBJECT) or (obj == "to" and v in _TO_OBJECT):
                target = self.toks[verb + 2]
                return target.cap or (target.low in _OBJECTS and verb + 3 < end)
        # "notify Pike" and "pay Moss" even in a short fragment without a preamble.
        return v in _DIRECT_RECIPIENT and self.toks[verb + 1].cap

    def _aside(self, start: int, end: int) -> int | None:
        """Pass a short attachment or title, never a second clause or instruction."""
        k = start + 1
        if k >= end:
            return None
        if self._low(k) in ("along", "together") and self._low(k + 1) == "with":
            k += 2
        elif not self.toks[k].cap or not (
            ends_citation(self.toks, max(0, start - 6), start)
            or (start > 0 and self.toks[start - 1].cap and self._low(start - 1).count(".") >= 2)
        ):
            return None
        for j in range(k, min(k + 10, end)):
            token = self.toks[j]
            if token.text == ")":
                return j if j > k else None
            if not token.word or token.low in _NESTED | lx.BE_FORMS | _PARALLEL_VERBS | {"to"}:
                return None
        return None

    def _nested_action(self, i: int, end: int) -> bool:
        """Check whether another actor could govern the rest of the sentence."""
        word = self._low(i)
        if word == "to" and i + 1 < end:
            # "a licence to copy" vs "deliver the goods to the Buyer".
            after = self.toks[i + 1]
            return after.word and not after.cap and after.low not in _AFTER_TO
        if self.toks[i].label or word in ("(", ")", ":", ";"):
            return True
        return word in _NESTED and not self._month_of_may(i)

    def _modal_actions(
        self, first: int, end: int, *, allow_ban: bool, repeat_to: bool = False
    ) -> list[Action]:
        """Separate 'shall inspect the goods and sign the receipt' under one actor.

        Require an object for each verb, a final 'and' for a series, and no
        intervening condition or infinitive that could introduce another actor.
        A shared negative can forbid the combination rather than either act.
        """
        if end - first > 80 or not self._with_object(first, end):
            return []
        out: list[Action] = []
        current = Action(first, end, False)
        closing = False
        through = first
        for j in range(first + 1, end):
            if j <= current.verb or j <= through:
                continue
            if self._low(j) == "(" and (close := self._aside(j, end)):
                through = close
                continue
            if self._nested_action(j, end):
                return []
            word = self._low(j)
            if word not in ("and", ",") or j <= current.verb + 1:
                continue
            if repeat_to and (word != "and" or self._low(j + 1) != "to"):
                continue
            mid: list[tuple[int, int]] = []
            verb, neg = (
                self._modifiers(j + 1 + repeat_to, end, mid) if word == "and" else (j + 1, 0)
            )
            if not self._with_object(verb, end) or self.toks[verb].cap:
                continue
            if current.negative or (neg and not allow_ban):
                return []
            out.append(replace(current, end=j))
            marker = None
            if neg:
                start = neg - 1 if self._low(neg - 1) in ("not", "never") else j + 1
                marker = start, neg
            current = Action(verb, end, bool(neg), marker, tuple(mid))
            closing = word == "and"
        return [*out, current] if closing else []

    def _actions(self, current: Action, *, listed: bool) -> Iterator[Action]:
        """Keep the opening and any intervening modifiers with their own action."""
        end = current.end
        for j in range(current.verb + 1, end - 2):
            if j <= current.verb:
                continue
            word = self._low(j)
            if word == "to" and (not listed or self._low(current.verb) in CONTROL_VERBS):
                before = j - 1 - (self._low(j - 1) in ("not", "never"))
                after = j + 1 + (self._low(j + 1) in ("not", "never"))
                if self._low(before) not in SEPARATORS and self._low(after) in lx.ACTION_VERBS:
                    break  # "allow the Seller to inspect and to copy"
            if word not in SEPARATORS:
                continue
            another = self._another_action(j, end)
            if another is None:
                continue
            if word == "or" and not another.negative:
                continue  # "pay or to give security" does not require both.
            if word in (",", ";") and not another.negative:
                closing = self._series_end(j, end)
                if not listed and not closing:
                    continue  # A comma and "to" alone can introduce the purpose of an action.
                if closing == "or":
                    continue  # "not to sell, to lease, or to assign"
            yield replace(current, end=j)
            current = another
        yield current

    def _another_action(self, join: int, b: int) -> Action | None:
        """Read a second infinitive without borrowing its modifiers for the first."""
        k = join + 1
        mid: list[tuple[int, int]] = []
        if self._low(join) in JOINS and self._low(k) != "to":
            k = self._before_infinitive(k, b, mid)
        if self._low(join) == "or" and self._low(join - 1) == "whether":
            return None  # "decide whether or not to sell" leaves the choice open.
        before = self._low(k) in ("not", "never")
        to = k + before
        if to + 1 >= b or self._low(to) != "to":
            return None
        limit = min(b, to + 40)
        verb, after = self._modifiers(to + 1, limit, mid)
        if verb >= limit or not self.toks[verb].word:
            return None
        token = self.toks[verb]
        negative = bool(before or after)
        if token.cap and not self.toks[to].cap and not token.text.isupper():
            return None  # "to Finance and not to Support"
        if token.low not in lx.ACTION_VERBS:
            if not negative or token.low in NO_VERBS | {"be", "exceed"}:
                return None
            if token.low in lx.THING_NOUNS or self.people.noun(verb) or token.low.endswith("s"):
                return None  # "to the Bank and not to creditors"
        words = (k, after or to + 1) if negative else None
        return Action(verb, b, negative, words, tuple(mid))

    def _before_infinitive(self, k: int, b: int, mid: list[tuple[int, int]]) -> int:
        """Pass over 'and, if asked, to' or 'and within 30 days to'."""
        first = k + (self._low(k) == ",")
        if first >= b or not (hit := cue_at(self.toks, first, b)):
            return k
        limit = min(b, first + 40)
        for j in range(hit[2], limit):
            if self.toks[j].label or self.toks[j].text in ".;:":
                break
            if hit[1] == "timing":
                if self._low(j) in JOINS:
                    break  # "and at all times secure and to pay" ends at "secure".
                if self._low(j + (self._low(j) in ("not", "never"))) == "to":
                    mid.append((first, j))
                    return j
            if self._comma(j):
                if self._low(j + 1) in ("to", "not", "never"):
                    mid.append((first, j))
                    return j + 1
                break
        return k

    def _series_end(self, separator: int, end: int) -> str | None:
        """Find the final conjunction in "to pay, to insure, and to notify"."""
        mark = self._low(separator)
        for j in range(separator + 1, min(end, separator + 60)):
            tok = self.toks[j]
            if tok.label or tok.text in ".:" or (tok.text == ";" and mark != ";"):
                break
            if tok.low in JOINS and (mark == "," or self._low(j - 1) in (",", ";")):
                final = self._another_action(j, end)
                if final:
                    return tok.low
        return None

    def _promise_goes_on(self, separator: int, end: int) -> bool:
        """Continue past a semicolon only for a series of joined infinitives."""
        joined = self._low(separator + 1) in JOINS
        next_act = self._another_action(separator + joined, end)
        return bool(next_act and (joined or next_act.negative or self._series_end(separator, end)))

    def _opens(self, k: int, lead: Lead) -> bool:
        """Return whether another list opens on this line."""
        for j in range(k, min(k + 25, len(self.toks))):
            if j > k and (self._mark(j) or "\n" in self.toks[j].gap):
                return False
            if self.toks[j].text == ":" and j > lead.first and self._new_list(j):
                return True
        return False

    def _new_list(self, colon: int) -> bool:
        """End the previous actor's list even when the next actor is unclear."""
        objects = self._low(colon - 2) == "to" and self._low(colon - 3) in ("obligation", "duty")
        return objects or self._duties(colon) or self._lead(colon) is not None

    def _disclaimed_promise(self, actor: int, verb: int) -> bool:
        """Check whether 'never commits to' or similar wording denies the promise itself."""
        before = verb - 1 - (self._low(verb - 1) == "hereby")
        return self._neg(actor) or self._low(before) in ("never", "not")

    def _own_choice(self, actor: tuple[int, int], act: int) -> tuple[int, int] | None:
        """Read 'at the Seller's discretion, to ...' only for that same Seller's promise."""
        if self._low(act - 1) != "to":
            return None
        end = act - 1 - (self._low(act - 2) == ",")
        if self._low(end - 1) != "discretion":
            return None
        stop = end - 1 - (self._low(end - 2) in ("sole", "absolute"))
        a, b = actor
        at = stop - (b - a) - 1
        if at < 1 or self._low(at) != "at" or not self._mark(at - 1):
            return None
        holder = " ".join(self._low(k) for k in range(at + 1, stop))
        subject = " ".join(self._low(k) for k in range(a, b))
        return (at, end) if holder == subject + "'s" else None

    def _entry(self, lead: Lead, k: int, mark: str | None) -> Entry | None:
        toks = self.toks
        first = k
        if mark is not None:
            first += 1 + (toks[k].label is None and self._low(k + 1) == ".")
        if lead.promise:
            first = self._after_heading(first)
        if first >= len(toks):
            return None
        end = first + 1
        while end < len(toks) and not (
            self._mark(end) or ends_sentence(toks, end) or "\n" in toks[end].gap[1:]
        ):
            end += 1
        prefix = self._low(first) in ("not", "never")
        to = self._item_verb(first + prefix, prefix)
        mid: list[tuple[int, int]] = []
        if to is not None and to < end:
            verb, neg = self._list_action(to, end, mid)
            neg = neg or prefix
        else:
            verb, neg = self._list_action(first, end, mid)
            word = self._low(verb)
            known = word in lx.ACTION_VERBS
            if self._duties(lead.trigger[1]):
                known = known or word.endswith("ing")
            elif not lead.promise and (mark or k == lead.first) and verb < end and not mid:
                known = known or (toks[verb].word and word not in NO_VERBS)
            if not known:
                return None
            if self._low(verb + 1) in lx.MODALS | {"of", ":"}:
                return None  # "Notice of ...", "Use: ..."
            if self._low(verb + 1) == "." and (
                mark is None
                or toks[verb].cap
                or word not in lx.ACTION_VERBS
                or self._low(k - 1) == "or"
            ):
                return None  # "3. report." is an action. "3. Reports." can be a heading.
        if verb >= end or not toks[verb].word:
            return None
        act = verb
        if self._low(verb) == "be" and verb + 1 < end:
            verb += 1
        if to is not None and first + prefix < to < end:
            # The infinitive belongs to the action, not the introductory condition.
            mid.insert(0, (first, to))
        return Entry(lead, Action(verb, end, neg, mid=tuple(mid), act=act), mark)

    def _after_heading(self, k: int) -> int:
        """Pass over an item's heading, as in "Dealings: not to assign" or "Rent" on its line."""
        toks = self.toks
        if k >= len(toks) or not toks[k].cap:
            return k
        for j in range(k + 1, min(k + 9, len(toks) - 1)):
            colon = toks[j].text == ":"
            if colon or "\n" in toks[j].gap:
                at = j + colon
                to = at + (self._low(at) in ("not", "never"))
                return at if self._low(to) == "to" else k
            if not toks[j].word:
                break
        return k

    def _nested(self, lead: Lead, k: int) -> Lead | None:
        """Read "Not to:" inside a list of promises. It opens a list of bans."""
        k += 1 + (self.toks[k].label is None and self._low(k + 1) == ".") if self._mark(k) else 0
        if k >= len(self.toks):
            return None
        k = self._after_heading(k)
        neg = self._low(k) in ("not", "never")
        k += neg
        if self._low(k) != "to" or self._low(k + 1) != ":":
            return None
        first = k + 2
        if first >= len(self.toks) or self._mark(first) is None:
            return None
        kind: NormKind = "prohibition" if neg else lead.kind
        return replace(lead, kind=kind, promise=False, first=first)

    def _mark(self, k: int) -> str | None:
        """Return the list label at ``k``, or what starts its line, as in "4.1 To" or "- To"."""
        t = self.toks[k]
        if t.label:
            return t.label
        starts = "\n" in t.gap and (t.text[0].isdigit() or t.text in ("-", "–", "*", "·"))
        return t.text if starts else None

    def _lead(self, colon: int) -> Lead | None:
        """Return who must or may do what the list after this colon says."""
        toks = self.toks
        list_at = colon
        if toks[colon - 1].text == ")":  # "You must (where you do any of these):"
            opened = (k for k in range(colon - 2, max(0, colon - 40), -1) if toks[k].text == "(")
            colon = next(opened, colon)
        for i in range(colon - 1, max(-1, colon - 30), -1):
            low = toks[i].low
            if low == "free" and self._low(i - 1) in lx.BE_FORMS and self._low(colon - 1) == "to":
                break
            if toks[i].text in ".;:" or toks[i].label:
                return None
            if (low in _PROMISE_HEAD and self._low(i - 1) not in lx.MODALS) or (
                low in FORCE
                and (
                    colon - i <= 3
                    or self._low(i + 1) == ","
                    or self._duties(colon)
                    or self._only_when(i + 1, colon)
                )
            ):
                break
            if low in ("has", "have") and self._duties(colon):
                before = self._low(i - 1 - (self._low(i - 1) == "also"))
                if low == "have" and before in ("will", "shall", "must"):
                    continue  # "Orla will have the following duties" starts at "will".
                if before in lx.MODALS | {"not", "never", "could", "might", "would", "to"}:
                    return None
                break
        else:
            return None
        promise = low in _PROMISE_HEAD
        between = [self._low(j) for j in range(i + 1, colon)]
        negative = "not" in between or "never" in between
        assignment = _assignment(low, between) if self._duties(colon) else "action"
        if assignment is None:
            return None
        if any(w in lx.MODALS or w == "that" for w in between):
            return None
        if promise:
            if low in _COMMIT and between not in (["to"], ["to", "the", "following"]):
                return None
            if not (
                between[:1] == ["with"]
                or between
                in ([], ["to"], ["not", "to"], ["never", "to"], ["to", "the", "following"])
                or "follows" in between
            ):
                return None
        elif low != "free" and not (
            between in ([], ["not"], ["never"], ["also"])
            or between[:1] == [","]
            or self._duties(colon)
            or self._only_when(i + 1, colon)
        ):
            return None
        kind = "obligation" if promise else FORCE.get(low, "obligation")
        if low == "free":  # "You are free, subject to the conditions below, to:"
            kind, i = "right", i - 1
        if negative:
            kind = "prohibition"
        k = list_at + 1
        while k < len(toks) and not toks[k].word and self._mark(k) is None:
            k += 1
        if k + 1 < len(toks) and self._mark(k) in ("-", "–") and "\n" in toks[k + 1].gap:
            k += 1  # "agree to: -" and then the first line
        actor = self._who(i)
        if promise and actor and self._disclaimed_promise(actor[0], i):
            return None
        if actor and self._duties(colon) and self._neg(actor[0]):
            return None
        if actor is None and not (promise and toks[i].cap and "\n" in toks[i].gap):
            return None
        other = None
        if between[:1] == ["with"]:
            stop = self.people.full_phrase(i + 2, colon)
            other = (i + 2, stop) if stop else None
        return Lead((i, colon), kind, promise, actor, other, k, heading=assignment == "heading")

    def _only_when(self, a: int, colon: int) -> bool:
        """Return whether only a time stands before the colon: "will within seven days of it:"."""
        return (
            self._low(a) in ("within", "on", "upon", "before", "after", "during", "from")
            and colon - a < 16
            and not any(self._participle(q) or self._low(q) == "," for q in range(a, colon))
        )

    def _duties(self, colon: int) -> bool:
        """Return whether the lead-in ends "the following responsibilities:"."""
        return self._low(colon - 1) in _DUTIES

    def _who(self, i: int) -> tuple[int, int] | None:
        """Return the actor that ends right before the words of force at ``i``."""
        toks = self.toks
        e = i
        while e > 0 and (toks[e - 1].low in PROMISES | {"and", "also"} or is_adverb(toks[e - 1])):
            e -= 1
        lo = max(0, e - 8)
        if (actor := self._paragraph_actor(lo, e)) is not None:
            return actor, e
        for s in range(lo, e):
            if s and toks[s - 1].low == "the" and not toks[s].gap.count("\n"):
                continue
            if self.people.full_phrase(s, e) == e:
                return s, e
            if (
                (not s or (toks[s].gap.count("\n") >= 2 and toks[s - 1].text == "."))
                and "\n" not in toks[e].gap
                and toks[s].text[0].isalpha()
                and self._named_actor(s, e)
            ):
                return s, e
        if self._low(e - 1) == ")" and self._low(e - 2) == "name":  # "(Supplier name) agrees to:"
            return next(
                ((s, e) for s in range(e - 2, max(-1, e - 7), -1) if toks[s].text == "("), None
            )
        return None

    def _item_verb(self, k: int, neg: bool) -> int | None:
        """Return where the "to" of an item is, right away or after "without consent"."""
        if self._low(k) == "to":
            return k
        openers = ("without", "at", "during", "except") if neg else OPENERS
        if self._low(k) in openers:
            for j in range(k + 1, min(k + 25, len(self.toks))):
                if self.toks[j].text in ".;:":
                    return None
                if self._low(j) == "to" and self._low(j + 1) in lx.ACTION_VERBS | {"be"}:
                    return j
        return None


def trigger_of(entry: Entry, kind: NormKind) -> Trigger:
    """Return the trigger for one item: the verb of force in the lead-in."""
    a = entry.lead.trigger[0]
    start, end = entry.action.negative_words or (a, a + 1)
    return Trigger(start, end, kind, entry.action.verb, "far-list")
