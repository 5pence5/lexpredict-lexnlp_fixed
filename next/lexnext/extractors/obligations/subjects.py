# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Read the clause left of a trigger to find whose rule it is."""

from __future__ import annotations

from . import custody, quality, referrals
from . import lexicon as lx
from .base import TextReader
from .people import _COMPANY, is_adverb
from .phrases import EVENTS, cue_at, phrases, time_reference
from .records import Draft, Subject, Trigger
from .tokens import after_number, after_opening, after_reference

_HEADINGS = lx.word_set(
    "responsibilities duties requirements obligations restrictions terms conditions rules "
    "provisions arrangements"
)
_EMBEDDED = lx.word_set("as which who whom if unless whether when where whenever while until")
_AGREED = lx.word_set("agreed provided stated directed specified authorised authorized permitted")
_CONSENT = lx.word_set("consent permission approval authorisation authorization")
_QUALIFIERS = lx.word_set("the prior written express specific signed advance")
_STATE = lx.word_set("late overdue due complete correct valid final outstanding unpaid")
_OPENING = lx.word_set("""
    subject unless provided in after before on at by from until following prior as no not if when
    depending
""")


class SubjectReader(TextReader):
    """Finds the subject of a trigger, or that the clause lays down no rule."""

    def _named_actor(self, start: int, end: int) -> bool:
        """Include plural roles such as 'Regional operators' at the start of a paragraph."""
        last = self.toks[end - 1]
        return self._name_like(start, end) or (
            end > start + 1
            and not last.cap
            and last.low.endswith("s")
            and last.low[:-1] in lx.PERSON_NOUNS
            and last.low not in lx.THING_NOUNS
            and self._name_like(start, end - 1)
        )

    def _paragraph_actor(self, lo: int, end: int) -> int | None:
        """Find a complete name after a heading or the final item of an unpunctuated list."""
        toks = self.toks
        if end >= len(toks) or toks[end].gap.count("\n") >= 2:
            return None  # A detached "Agree to:" after a heading has no named subject.
        for q in range(max(lo + 1, end - 18), end):
            word, before = toks[q], toks[q - 1]
            if word.gap.count("\n") < 2:
                continue
            # A page number can precede a fresh dotted clause. A citation
            # in a new paragraph can also have a parenthesised title.
            actor = q
            if before.text[0].isdigit() and word.text[0].isdigit() and "." in word.text:
                actor = after_number(toks, q, end)
            elif (
                word.low == "under"
                and q + 1 < (ref := after_reference(toks, q + 1, end)) < end
                and self._low(ref) == "("
                and ref + 1 < end
                and toks[ref + 1].cap
            ):
                for k in range(ref + 1, min(ref + 9, end)):
                    if self._low(k) == ")" and k > ref + 1:
                        actor = k + 1
                        break
                    if not toks[k].word or self._low(k) in lx.MODALS | _EMBEDDED:
                        break
            if q < actor < end and self.people.full_phrase(actor, end) == end:
                return actor
            if end - q > 8 or not word.cap or not word.text[0].isalpha() or word.low in _COMPANY:
                continue
            if (
                before.low in lx.DETERMINERS | lx.CONJ | lx.PREPOSITIONS | lx.RELATIVES
                or before.low.endswith(("'", "'s"))
            ):
                continue  # "the", "Orla and" and "the University of" all need the next line.
            item = lo > 0 and toks[lo - 1].label is not None
            if (
                not item
                and (not lo or "\n" in toks[lo].gap)
                and toks[lo].low in lx.DETERMINERS
                and word.low not in lx.DETERMINERS
            ):
                continue
            heading = (
                before.word
                and not before.cap
                and (before.low.endswith("s") or before.low in lx.THING_NOUNS)
            )
            if not (
                before.low in _HEADINGS
                or heading
                or (item and (before.text == ")" or (before.word and not before.cap)))
            ):
                continue
            if self.people.full_phrase(q, end) == end or self._named_actor(q, end):
                return q
        return None

    def _wrapped_actor(self, lo: int, end: int) -> int:
        """Rejoin an article or company suffix split off by a paragraph break."""
        toks = self.toks
        if not lo or lo >= end or toks[lo].gap.count("\n") < 2:
            return lo
        if toks[lo - 1].low in lx.DETERMINERS and self.people.full_phrase(lo - 1, end) == end:
            return lo - 1
        if toks[lo].low not in _COMPANY or end != lo + 1:
            return lo
        start = lo
        while start > max(0, lo - 6) and toks[start - 1].cap and toks[start - 1].word:
            start -= 1
            if "\n" in toks[start].gap:
                break
        if (
            start < lo
            and (not start or "\n" in toks[start].gap)
            and toks[lo - 1].low not in _HEADINGS
            and self.people.full_phrase(start, end) == end
        ):
            return start
        return lo

    def _subject(self, t: Trigger, lo: int, prev: Draft | None) -> Subject | None:
        """Read the clause left of the trigger. ``None`` means the clause lays down no rule."""
        if t.modal == "need":
            if self._low(lo) in _EMBEDDED and not any(self._comma(i) for i in range(lo, t.a)):
                return None  # “If ... and no notice need be given, ...”
            # In “and in such event no notice need be given”, the earlier
            # subject does not carry over to the exemption.
            for i in range(max(lo, t.a - 6), t.a):
                if self._low(i) != "no":
                    continue
                j = i - (self._low(i - 1) == ",")
                clause = i
                if j >= lo + 3 and (cue := cue_at(self.toks, j - 3, j)) and cue[0] in EVENTS:
                    clause = j - 3
                if clause == lo or self._low(clause - 1) in ("and", "but"):
                    return Subject(i, t.a, clause, False, True)
        if not t.inverted and (actor := self._paragraph_actor(lo, t.a)) is not None:
            return Subject(actor, t.a, actor, True, self._neg(actor))
        lo = self._wrapped_actor(lo, t.a)
        first = after_number(self.toks, lo, t.a)
        if first > lo and self.toks[first].low not in _COMPANY:
            lo = first  # Keep "ORLA 1.1 Ltd" together when it names the company.
        if t.rule == "defect-warranty" and (end := self._warrantor_end(lo, t.a)):
            return Subject(lo, end, lo, True)
        if (
            t.passive
            and t.modal in ("shall", "must", "will", "may")
            and self._low(t.verb) == "referred"
            and (issue := referrals.issue(self.toks, lo, t.a))
        ):
            t.rule = "modal-referral"
            return issue
        if (
            not t.inverted
            and t.a - lo > 2
            and self._low(lo) in _OPENING
            and (actor := self._qualified_actor(lo, t.a)) is not None
        ):
            return Subject(actor, t.a, lo, True, self._neg(actor))
        s = self._subject_of(t, lo, prev)
        joined = s and not s.person and not t.inverted and self._low(s.b - 2) in ("and", "but")
        if s and joined and self._low(s.b - 1) in lx.PRONOUNS:  # "... has read this and it shall"
            return Subject(s.b - 1, s.b, s.b - 2, True)
        if (s is None or not s.person) and self._low(t.a - 1) == "and" and not t.inverted:
            s = self._sharing(t.a - 1, lo) or s
        if (s is None or not s.person) and self._low(t.a - 1) == "," and not t.inverted:
            e = self.people.full_phrase(lo, t.a)
            if e and self._low(e) == "," and self._low(e + 1) in ("and", "or"):
                s = Subject(lo, e, lo, True, self._neg(lo))  # "The Tenant, and any guest, shall"
        if s is None and not t.inverted and t.a > lo:
            s = self._after_opening(t, lo)
        if s and s.a >= lo + 3 and time_reference(self.toks, s.a - 3, s.a):
            s.clause = s.a - 3
        if t.passive and self._low(t.verb) == "held" and (s is None or not s.person):
            # A heading may precede “Contact information for … managers”.
            start = s.a if s else lo
            for k in range(t.a - 1, max(start, t.a - 24), -1):
                if self.toks[k].gap.count("\n") >= 2:
                    start = k
                    break
            if (
                (s is None or start > s.a)
                and 0 < t.a - start <= 24
                and custody.asset(self.toks, start, t.a)
                and all(
                    w.word and w.low not in lx.MODALS | lx.BE_FORMS for w in self.toks[start : t.a]
                )
            ):
                return Subject(start, t.a, start, False, self._neg(start))
        if (
            s
            and not s.inherited
            and quality.standard(self.toks, t)
            and quality.product(self.toks, s.a, s.b)
        ):
            return self._warranty_subject(s, lo)
        return s

    def _warrantor_end(self, lo: int, verb: int) -> int | None:
        end = quality.speaker_end(self.toks, lo, verb)
        if end and (self.people.full_phrase(lo, end) == end or self._named_actor(lo, end)):
            return end
        return None

    def _warranty_subject(self, s: Subject, lo: int) -> Subject | None:
        """Read “Orla warrants that for one year, the products shall …” as one clause."""
        that = s.a - 1
        if self._low(that) == ",":
            that = next(
                (i for i in range(that - 1, max(lo - 1, that - 32), -1) if self._low(i) == "that"),
                -1,
            )
            if that < lo:
                return s
            p = that + 1 + (self._low(that + 1) == ",")
            times = phrases(self.toks, p, s.a - 1, True)
            if len(times) != 1 or (times[0].kind, times[0].a, times[0].b) != ("timing", p, s.a - 1):
                return s
        if that < lo or self._low(that) != "that" or self._low(that - 1) in lx.PROMISE_VERBS:
            return s
        if self._low(that - 1) not in quality.WARRANTIES:
            return None  # An assertion or disclaimer of warranty does not establish a duty.
        if not (end := self._warrantor_end(lo, that - 1)):
            return None
        s.promisor = lo, end
        return s

    def _qualified_actor(self, start: int, end: int) -> int | None:
        """Split an unpunctuated qualifier only if a complete party follows it."""
        actor = after_opening(self.toks, start, end)
        if actor > start:
            if self.people.full_phrase(actor, end) == end or self._named_actor(actor, end):
                return actor
            return None
        hit = cue_at(self.toks, start, end)
        if not hit:
            return None
        cue, _, k = hit
        if cue == "calendar":
            actor = k  # “After the due date Orla may …”
        elif cue == "subject to":
            actor = after_reference(self.toks, k, end)
            if actor == k:
                while k < end and self._low(k) in _QUALIFIERS:
                    k += 1
                if self._low(k) not in _CONSENT:
                    return None
                actor = k + 1
        elif cue == "unless" and self._low(k) == "otherwise" and self._low(k + 1) in _AGREED:
            actor = k + 2
        elif cue in ("if", "when"):
            # “If the rules require that notice be sent the Agent shall …”
            if end - k > 30 or any(w.low in lx.SUBORDINATORS for w in self.toks[k:end]):
                return None
            for q in range(k + 1, min(k + 9, end)):
                if self._low(q) in lx.MODALS or self.toks[q].text in ",;:":
                    break
                if self._low(q) == "that" and self._low(q - 1) in (
                    "require",
                    "requires",
                    "order",
                    "orders",
                    "direct",
                    "directs",
                ):
                    k = q + 1
                    break
            return self._after_predicate(k, end)
        elif cue == "provided that" or (cue == "in the event" and self._low(k) == "that"):
            return self._after_predicate(k + (cue == "in the event"), end)
        else:
            return None
        if actor < end and (
            self.people.full_phrase(actor, end) == end or self._named_actor(actor, end)
        ):
            return actor
        return None

    def _after_predicate(self, start: int, end: int) -> int | None:
        """Find the new actor in 'provided that payment is received the Seller shall'."""
        for k in range(start, min(end - 1, start + 22)):
            w = self._low(k)
            if w in lx.MODALS | lx.RELATIVES or self.toks[k].text in ",;:":
                break
            if k < start + 2:
                continue
            if w in _STATE or self._participle(k):
                if self._low(k - 1) not in lx.BE_FORMS:
                    continue
            elif not (
                w in lx.ACTION_VERBS
                and self._low(k - 1) == "to"
                and self._low(k - 2) in ("fail", "fails", "failed")
            ):
                continue
            if self.people.full_phrase(k + 1, end) == end or self._named_actor(k + 1, end):
                return k + 1
        return None

    def _sharing(self, end: int, lo: int) -> Subject | None:
        """Read "Defendant waives and shall not plead": two verbs with one subject."""
        for v in range(end - 1, max(lo, end - 6), -1):
            if (
                self._low(v) in ("is", "was", "has", "does")
                or not self._low(v).endswith("s")
                or not self.toks[v].word
                or self.toks[v].cap
            ):
                continue
            for s in range(max(lo, v - 6), v):
                if self.people.full_phrase(s, v) == v and self._low(s - 1) not in lx.PREPOSITIONS:
                    return Subject(s, v, s, True, self._neg(s))
        return None

    def _after_opening(self, t: Trigger, lo: int) -> Subject | None:
        """Read "Upon termination of this Agreement Acme shall", where a comma is missing."""
        toks, e, start = self.toks, t.a, lo
        while e > lo and is_adverb(toks[e - 1]):
            e -= 1
        while start < e and toks[start].text[0].isdigit():
            start += 1
        event = self._low(start) == "in" and self._low(start + 2) in ("event", "case")
        if start >= e or not (
            event or toks[start].low in ("upon", "on", "following", "after", "during")
        ):
            return None
        for s in range(start + 2, e):
            before = toks[s - 1]
            if (
                before.word
                and (before.low in lx.THING_NOUNS or (event and s == start + 3))
                and self.people.full_phrase(s, e) == e
                and (toks[s].cap or (event and toks[s + 1].cap))
            ):
                return Subject(s, e, start, True, self._neg(s))
        return None

    def _subject_of(self, t: Trigger, lo: int, prev: Draft | None) -> Subject | None:  # noqa: PLR0915
        """Read the clause left of the trigger. ``None`` means the clause lays down no rule."""
        toks = self.toks
        if t.inverted:
            a, b = t.inverted
            return Subject(a, b, t.a, t.rule == "task" or self._is_person(a, b))
        e = t.a
        while (
            e > lo
            and (is_adverb(toks[e - 1]) or toks[e - 1].low in ("hereby", "hereto"))
            and (
                toks[e - 1].low not in ("both", "each", "either", "all")
                or (
                    e - 2 > lo
                    and toks[e - 2].word
                    and toks[e - 2].low not in lx.CONJ | lx.PREPOSITIONS
                )
            )
        ):
            e -= 1
        if e - 2 > lo and self._low(e - 1) == "particular" and self._low(e - 2) == "in":
            e -= 2  # "and in particular must"
        inner: tuple[int, int] | None = None
        if e > lo and toks[e - 1].text == ",":
            j = e - 2
            depth = 0
            while j > lo and (toks[j].text != "," or depth):
                depth += (toks[j].text == ")") - (toks[j].text == "(")
                j -= 1
            head = self._low(j + 1)
            # A name like "Alder Labs, L.L.C., shall ..." spans the first comma.
            # Ask the noun reader before setting the words between commas aside.
            if (
                j > lo
                and head not in ("and", "or", "but")
                and self.people.phrase(j - 1, e - 1) != e - 1
            ):
                inner = (j + 1, e - 1)
                e = j
            else:
                e -= 1
        if e > lo and toks[e - 1].text == ")":
            d = 0
            for j in range(e - 1, lo - 1, -1):
                d += (toks[j].text == ")") - (toks[j].text == "(")
                if d == 0:
                    e = j
                    break
        if inner:
            t.mid.append(inner)
        for j in range(max(lo, e - 60), e):
            if self._low(j) == "neither" and any(self._low(q) == "nor" for q in range(j, e)):
                return Subject(j, e, j, self._is_person(j + 1, e), True)
        # walk left to the start of the clause
        cs, depth = e, 0
        while cs > lo:
            p = toks[cs - 1]
            depth += (p.text == ")") - (p.text == "(")
            if depth < 0:
                break
            if depth == 0:
                if p.text in ',;:—–"”' or p.label:
                    break
                if p.text == "-" and p.gap and cs < e and toks[cs].gap:
                    break  # "Assignment - Neither party will"
                if (
                    p.text == "."
                    and (toks[cs].gap or toks[cs].cap)
                    and self._low(cs - 2) not in lx.ABBREVIATIONS
                ):
                    break
                if (
                    p.low == "that"
                    and (role := self._that(cs - 1)) != "det"
                    and (
                        role != "relative"
                        or not (self._has_finite(cs, e) or (cs < e and not self._starts_np(cs)))
                    )
                ):
                    break
                if (
                    "\n" in toks[cs].gap
                    and p.word
                    and p.cap
                    and toks[cs].cap
                    and p.low not in lx.DETERMINERS
                    and not p.low.endswith("'s")
                    and not self.people.noun(cs - 1)
                ):
                    break
            cs -= 1
        for j in range(e - 2, max(lo, e - 9), -1):  # "shall have 5 days during which it shall"
            if self._low(j) == "which" and self._low(j - 1) in ("during", "within"):
                named = self.people.full_phrase(lo, e)
                if named is None or self._low(named) not in lx.MODALS | {"has", "have"}:
                    break
                if self.people.full_phrase(j + 1, e) == e or self._low(e - 1) in lx.PRONOUNS:
                    return Subject(j + 1, e, j - 1, True, promisor=(lo, named))
        if e > lo + 3 and toks[e - 1].low == "and" and prev is None:
            for j in range(e - 2, lo, -1):
                if self._low(j) == "that" and self._low(j - 1) in lx.ACK_VERBS:
                    speaker = self._promisor(j, lo)  # "acknowledges that it is watched and shall"
                    if speaker:
                        return Subject(*speaker, e - 1, True, self._neg(speaker[0]))
                    break
        # "A, B and C shall"
        best = None
        for s in range(lo, e):
            if self._np_edge(s, lo) and self.people.full_phrase(s, e) == e:
                best = s
                break
        who = self.people.full_phrase(lo, e) if lo < e else None
        if who and who < e and self._low(who) in ("that", "who", "which") and best is None:
            return Subject(lo, e, lo, True, self._neg(lo))
        post = cs < e and self._low(cs) in (
            "including",
            "excluding",
            "whether",
            "together",
            "such",
            "other",
            "plus",
        )
        if (
            (inner or post)
            and cs < e
            and lo < cs
            and (best is None or self._low(best - 1) in lx.PREPOSITIONS)
            and not self._starts_np(cs)
            and not (quality.standard(self.toks, t) and quality.product(self.toks, cs, e))
            and toks[cs - 1].text == ","
        ):
            t.a, keep = cs, t.a  # another inserted phrase: look further left
            if inner:
                t.mid.pop()
            try:
                return self._subject(t, lo, prev)
            finally:
                t.a = keep
        if e > lo and toks[e - 1].low in ("and", "or", "but", "nor") and prev is not None:
            return self._inherit(prev, e - 1)
        if e > lo and toks[e - 1].low in lx.SUBORDINATORS | {"than"}:
            return None
        clause = cs
        start = cs
        while start < e and (
            toks[start].low
            in lx.CONJ | {",", "however", "further", "then", "therefore", "accordingly", ")", "."}
            or toks[start].text[0].isdigit()
        ):
            start += 1
        while start < e - 1 and toks[start].low in ("although", "though", "whereas"):
            start += 1
        joined = start > cs or (cs > lo and toks[cs - 1].text == ",")
        if start >= e:
            if prev is None or (cs > lo and self._low(cs - 1) == "that" and start == cs):
                return None  # "any suit that may arise"
            return self._inherit(prev, cs)
        if (
            cs > lo
            and self._low(cs - 1) == "that"
            and all(is_adverb(toks[q]) for q in range(cs, e))
        ):
            return None  # "in a manner that will not delay the work"
        if (
            best is not None
            and best - 2 >= lo
            and self._low(best - 1) in ("and", "or")
            and toks[best - 2].cap
            and self._name_like(best - 2, best - 1)
        ) and (
            best - 2 == lo
            or not toks[best - 3].word
            or toks[best - 3].low in lx.CONJ | {"foregoing"}
        ):
            best -= 2
        rel = toks[e - 1].low in ("which", "who", "that") and e - 1 >= start
        if rel or (toks[start].low == "which" and best is None):
            return self._relative(t, start, e, lo)
        if best is not None and best < start:
            start = best
            clause = best
        before = self._low(cs - 1)
        if before == "that":
            role = self._that(cs - 1)
            if role in ("relative", "subordinate", "ensure"):
                return None
            person = self._is_person(start, e)
            promisor = self._promisor(cs - 1, lo) if role == "promise" else None
            clause = self._matrix_start(cs - 1, lo)
            if best is not None and best > start and not self._starts_np(start):
                start = best
            return Subject(start, e, clause, person, self._neg(start), promisor=promisor)
        first = toks[start].low
        if (
            start + 3 < e
            and time_reference(toks, start, e)
            and t.passive
            and not self._has_finite(start + 3, e)
        ):
            who = start + 3
            return Subject(who, e, start, self._is_person(who, e), self._neg(who))
        if (
            best == start
            and (prev is None or cs > lo or (lo and (toks[lo - 1].label or before == ";")))
            and any(self._low(j) in ("and", "or") for j in range(start + 1, e - 1))
        ):
            # A complete group at the start of a fresh clause acts together.
            # In "pay A and B shall sign" the same words start with a payee.
            return Subject(start, e, clause, True, self._neg(start))
        if prev is not None and cs == lo:
            for k in range(e - 1, lo, -1):
                if (
                    toks[k].low in ("and", "but", "or")
                    and self._starts_np(k + 1)
                    and self.people.full_phrase(k + 1, e) == e
                ):
                    if toks[k].low in ("and", "or") and self._embedded_pair(lo, k):
                        return None
                    # "Pay A or B shall sign" has a payee before "or".
                    if toks[k].low == "or" and not (
                        lo == prev.trig.verb + 1
                        and (
                            self.people.phrase(lo, k) == k
                            or (k == lo + 1 and self._name_like(lo, k))
                        )
                    ):
                        continue
                    return Subject(k + 1, e, k, True, self._neg(k + 1))
        if prev is None and self._has_finite(start, e):
            for k in range(e - 1, start, -1):
                if (
                    toks[k].low in ("and", "but")
                    and self._starts_np(k + 1)
                    and self._has_finite(start, k)
                    and not self._has_finite(k, e)
                ):
                    return Subject(k + 1, e, k, self._is_person(k + 1, e), self._neg(k + 1))
        if first == "whose" or (
            best is None
            and any(
                self._low(q) in ("when", "whether", "how", "where", "if") for q in range(start, e)
            )
        ):
            return None
        if best is not None and best > start and self._low(best - 1) in lx.PROMISE_VERBS:
            return Subject(best, e, start, True, self._neg(best), promisor=self._promisor(best, lo))
        if (
            self._low(start) in ("in", "to")
            and best is not None
            and first == "in"
            and self._low(start + 1) == "addition"
        ):
            return Subject(best, e, clause, True, self._neg(best))
        if first in lx.SUBORDINATORS or self._subordinate_opening(start, e):
            if best is None or best <= start + self._opening_len(start, e):
                return None
            if first == "whether" and self._low(best - 1) in ("or", "whether"):
                return None  # "whether A must pay or B must deliver"
            if self._finite_between(start, best):
                return Subject(best, e, best, True, self._neg(best))
            return None
        if best is not None and best > start:
            left = toks[best - 1]
            if first in lx.PREPOSITIONS and prev is not None and cs == lo:
                return None
            if first in lx.PREPOSITIONS and left.low not in lx.PREPOSITIONS | lx.CONJ:
                return Subject(best, e, clause, True, self._neg(best))
            if left.low in ("and", "or", "but", "nor") and prev is not None:
                if left.low in ("and", "or") and self._embedded_pair(lo, best - 1):
                    return None
                return Subject(best, e, best - 1, True, self._neg(best))
            if left.low in ("whom", "which", "that", "as", "what", "whatever"):
                return None
            if (
                left.word
                and left.low not in lx.PREPOSITIONS | lx.CONJ | lx.DETERMINERS
                and not left.low.endswith("'s")
            ):
                if (
                    left.cap
                    or (toks[best].cap and (len(toks[best].gap) > 1 or "\n" in toks[best].gap))
                    or self._neg(best)
                ):
                    return Subject(best, e, best, True, self._neg(best))
                return None  # "all information Licensor may request"
        if prev is not None and prev.trig.verb >= lo - 1:
            for k in range(e - 1, start, -1):
                if (
                    toks[k].low in ("and", "or", "but")
                    and self._starts_np(k + 1)
                    and (best is None or best > k)
                ) and k > start:
                    return Subject(k + 1, e, k, self._is_person(k + 1, e), self._neg(k + 1))
            if not joined and not self._starts_np(start):
                return None
        if first in lx.PREPOSITIONS and best is None:
            for k in range(e - 2, start + 2, -1):
                if (
                    toks[k].low in ("the", "any", "all", "each", "such")
                    and toks[k - 1].word
                    and toks[k - 1].low
                    not in (lx.PREPOSITIONS | lx.CONJ | lx.DETERMINERS | lx.RELATIVES | lx.BE_FORMS)
                ):
                    return Subject(k, e, clause, self._is_person(k, e), self._neg(k))
        if first in lx.PREPOSITIONS and not (toks[start].cap and start > lo and e - start == 1):
            return None
        if (
            self._has_finite(start, e)
            and best is not None
            and best > start
            and self._low(best - 1) in ("and", "but")
        ):
            return Subject(best, e, best - 1, True, self._neg(best))
        return Subject(start, e, clause, self._is_person(start, e), self._neg(start))

    def _embedded_pair(self, lo: int, join: int) -> bool:
        """In "if Pike and Orla can agree", Orla has no separate permission."""
        for cue in range(join - 2, max(lo - 1, join - 14), -1):
            if self._low(cue) not in _EMBEDDED:
                continue
            if self._low(cue) == "as" and cue == lo:
                return False  # "serve as the Agent and the Seller must sign"
            if self._low(cue) == "which" and self._low(cue - 1) in ("during", "within"):
                return False  # "five days during which ... may respond"
            start = cue + 1
            if (
                self._low(cue) == "whether"
                and self._low(start) == "or"
                and self._low(start + 1) == "not"
            ):
                start += 2
            return start < join and (
                self.people.full_phrase(start, join) == join or self._name_like(start, join)
            )
        return False

    def _has_finite(self, a: int, b: int) -> bool:
        return any(
            self._low(k) in lx.BE_FORMS - {"be", "been", "being"} | {"has", "have", "does", "do"}
            for k in range(a, b)
        )

    def _np_edge(self, s: int, lo: int) -> bool:
        if s == lo:
            return True
        p = self.toks[s - 1]
        return (
            not (p.low in lx.DETERMINERS and p.low not in ("that",))
            and not (
                p.low == "of"
                and self._low(s - 2) in ("each", "either", "neither", "both", "all", "any", "none")
            )
            and not (
                p.cap
                and self.toks[s].cap
                and p.word
                and p.low not in lx.THING_NOUNS
                and p.low not in lx.PREPOSITIONS | lx.CONJ | lx.SUBORDINATORS
                and self.people.phrase(s - 1, s + 1) == s + 1
            )
        )

    def _opening_len(self, s: int, e: int) -> int:
        hit = cue_at(self.toks, s, e)
        return (hit[2] - s) if hit else 1

    def _subordinate_opening(self, s: int, e: int) -> bool:
        hit = cue_at(self.toks, s, e)
        if hit is None or hit[1] not in ("condition", "exception"):
            return False
        cue = hit[0]
        return (
            cue.split()[0] not in ("on", "with", "following", "only", "provided", "upon")
            and not cue.startswith("in any")
            and cue not in ("subject to", "at the request")
        )

    def _second_subject(self, t: Trigger, s: Subject) -> bool:
        """Start at "no refund" in "has no rights and no refund shall be made"."""
        for k in range(s.b - 1, s.a + 1, -1):
            if self._low(k) not in ("no", "such") or self._low(k - 1) not in ("and", "but"):
                continue
            if self._low(k) == "such" and s.person and not self._finite_between(s.a, k - 1):
                continue
            s.a = s.clause = k
            s.negative = s.negative or (self._low(k) == "no" and not t.negative)
            s.person = False
            return True
        return False

    def _finite_between(self, a: int, b: int) -> bool:
        return b - a > 3

    def _that(self, k: int) -> str:
        """Say what the word "that" at ``k`` introduces."""
        p = self._low(k - 1)
        j = k - 1
        if p == ",":
            j -= 1
            p = self._low(j)
        if p in ("provided", "except", "proviso", "providing", "however", "save"):
            return "proviso"
        if p in (
            "agrees",
            "agree",
            "agreed",
            "covenants",
            "covenant",
            "undertakes",
            "undertake",
            "warrants",
            "warrant",
            "guarantees",
            "guarantee",
            "represents",
            "represent",
            "promises",
            "confirms",
            "confirm",
            "certifies",
            "stipulate",
        ):
            return "promise"
        if p in lx.ACK_VERBS | {"understood", "acknowledged", "notes"}:
            return "ack"
        if p in (
            "event",
            "extent",
            "condition",
            "so",
            "case",
            "such",
            "believes",
            "determines",
            "reason",
            "conclude",
        ):
            return "subordinate"
        if p in (
            "ensure",
            "ensuring",
            "require",
            "requires",
            "provide",
            "provides",
            "assure",
            "procure",
            "sure",
            "see",
            "requiring",
            "specify",
            "stating",
            "request",
        ):
            return "ensure"
        if (
            self._low(k + 1) in lx.PERSON_NOUNS
            and not self.toks[k + 1].cap
            and p not in ("agrees", "agree")
        ):
            return "det"
        if self._low(k - 1) == "," and not self._agree_before(k):
            return "relative"
        if p in lx.PREPOSITIONS | lx.CONJ or not p[:1].isalnum():
            return "promise" if self._agree_before(k) else "det"
        if (
            self.toks[k - 1].word
            and self._agree_before(k)
            and self._low(k + 1) in lx.DETERMINERS | lx.PRONOUNS
        ):
            return "promise"
        return "relative"

    def _agree_before(self, k: int) -> bool:
        for j in range(k - 1, max(-1, k - 14), -1):
            if self.toks[j].text in ".;":
                return False
            if self._low(j) in lx.PROMISE_VERBS | {"agreed", "warrants"}:
                return True
        return False

    def _promisor(self, that: int, lo: int) -> tuple[int, int] | None:
        """Find who agrees, in "Acme agrees with Buyer that ..."."""
        speak = lx.PROMISE_VERBS | lx.WARRANT_VERBS | lx.ACK_VERBS
        verb = next(
            (j for j in range(that - 1, max(lo - 1, that - 9), -1) if self._low(j) in speak), None
        )
        if verb is not None:
            if (
                self._low(verb + 1) in ("to", "with")
                and self.people.full_phrase(verb + 2, that) == that
            ):
                that = verb + 1
            if self._low(verb - 1) == "and":  # "Smith acknowledges ... and covenants that"
                for s in range(max(lo, verb - 80), verb - 1):
                    e = self.people.full_phrase(s, verb)
                    if e is not None and self._low(e) in speak:
                        return s, e
        for j in range(that - 1, max(lo - 1, that - 16), -1):
            if self._low(j) in lx.PROMISE_VERBS | lx.WARRANT_VERBS | lx.ACK_VERBS | {
                "hereby",
                "and",
                ",",
            } or is_adverb(self.toks[j]):
                continue
            for s in range(max(lo, j - 12), j + 1):
                if self._np_edge(s, lo) and self.people.full_phrase(s, j + 1) == j + 1:
                    return s, j + 1
            break
        return None

    def _matrix_start(self, that: int, lo: int) -> int:
        if self._low(that - 1) in ("provided", "except", "however", ","):
            j = that
            while j > lo and self._low(j - 1) in (
                "provided",
                "except",
                "however",
                ",",
                "further",
                "and",
            ):
                j -= 1
            return j
        p = self._promisor(that, lo)
        return p[0] if p else that

    def _relative(self, t: Trigger, start: int, e: int, lo: int) -> Subject | None:
        """Relative clauses count only when they lay down a rule of their own."""
        toks = self.toks
        w = toks[start].low
        comma = start > lo and toks[start - 1].text in ",("
        if w == "which" and e - 1 > start:  # "which consent shall not be unreasonably withheld"
            return Subject(start, e, start, False, relative=True)
        comma = comma or (t.passive and t.modal in ("shall", "must"))
        if (
            not comma
            or (t.modal not in ("shall", "must", "will") and not (t.modal == "may" and t.passive))
            or toks[e - 1].low == "that"
        ):
            return None
        if w == "who":
            for s in range(max(lo, start - 12), start - 1):
                if self._np_edge(s, lo) and self.people.full_phrase(s, start - 1) == start - 1:
                    return Subject(s, start - 1, start - 1, True, relative=True)
            return None
        return Subject(start, e, start - 1, False, relative=True)

    def _inherit(self, prev: Draft, cs: int) -> Subject | None:
        if prev.subj is None:
            return None
        s = prev.subj
        return Subject(
            s.a,
            s.b,
            cs,
            s.person,
            s.negative,
            inherited=True,
            promisor=s.promisor,
            relative=s.relative,
        )

    def _is_person(self, a: int, b: int) -> bool:
        """Return whether the noun phrase ``[a, b)`` is headed by a person or body."""
        toks = self.toks
        if toks[a].low in lx.PRONOUNS:
            return toks[a].low != "it" or b - a == 1
        e = self.people.full_phrase(a, b)
        if e is None:
            return False
        if e >= b:
            return True
        n = toks[e]
        return n.low in lx.PREPOSITIONS | lx.RELATIVES | {
            ",",
            "(",
            "to",
            "so",
            "each",
            "and",
            "or",
            "and/or",
        } or n.low.endswith(("ing", "ed"))
