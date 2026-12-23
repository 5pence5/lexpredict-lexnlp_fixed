# SPDX-License-Identifier: MIT
"""Find norms: match the words of force, then read the clause around them.

For each sentence: find a trigger, find its subject to the left, decide whether
the clause is a rule about conduct at all, then find how far the action runs to
the right and cut conditions, exceptions and timing out of it.
"""

from __future__ import annotations

from . import lexicon as lx
from .judge import JudgeReader
from .model import Consequence, Norm, NormKind, Result, Span
from .people import is_adverb
from .phrases import STARTS_TAIL, Phrase, cue_at, phrases
from .records import Draft, Subject, Trigger
from .subjects import SubjectReader
from .tokens import Item, blocks, ends_sentence, items
from .triggers import FLIP, TriggerReader


def extract(text: str) -> Result:
    """Every norm and consequence in ``text``, in reading order."""
    return _Reader(text).run()


class _Reader(TriggerReader, SubjectReader, JudgeReader):
    """Runs the steps over a whole text."""

    def run(self) -> Result:
        norms: list[Norm] = []
        effects: list[Consequence] = []
        last_bearer: tuple[int, int] | None = None
        for a, b in blocks(self.toks):
            drafts = self._block(a, b)
            for d in drafts:
                n, last_bearer = self._norm(d, len(norms), last_bearer)
                norms.extend(n)
            if (c := self._consequence(a, b, drafts, len(effects))) is not None:
                effects.append(c)
        return Result(tuple(norms), tuple(effects))

    def _twin(self, d: Draft, b: int) -> Draft | None:
        """Read the second norm in "may, but shall not be obligated to, inspect"."""
        for lo, hi in d.trig.mid:
            for j in range(lo, hi):
                if self._low(j) in ("shall", "will", "is", "are", "must") and self._low(j - 1) in (
                    "but",
                    "and",
                ):
                    self._loose = True
                    t = self._trigger(j, b)
                    self._loose = False
                    if t and t.kind == "exemption" and hi - 1 <= t.b <= hi + 1:
                        d.trig.mid.remove((lo, hi))
                        t.verb, t.act, t.mid = d.trig.verb, d.trig.act, []
                        return Draft(
                            t,
                            d.subj,
                            "exemption",
                            d.act,
                            d.end,
                            list(d.fronted),
                            d.bearer,
                            [],
                            d.score,
                            clause=t.a,
                        )
        return None

    def _block(self, a: int, b: int) -> list[Draft]:
        self._ghost = None
        its = items(self.toks, a, b)
        out: list[Draft] = []
        i = a
        while i < b:
            t = self._trigger(i, b)
            if t is None:
                i += 1
                continue
            d = self._draft(t, a, b, its, out)
            if d is None:
                i += 1
                continue
            twin = self._twin(d, b)
            if out and not out[-1].spread and out[-1].end > d.clause:
                out[-1].end = max(d.clause, out[-1].trig.verb + 1)
            out.append(d)
            if twin:
                out.append(twin)
            i = max(t.b, t.verb if not t.list_next else t.b)
        return out

    def _draft(self, t: Trigger, a: int, b: int, its: list[Item], out: list[Draft]) -> Draft | None:  # noqa: PLR0915
        toks = self.toks
        if t.verb >= len(toks):  # the text stops before saying what is to be done
            return None
        prev = out[-1] if out else None
        if self._ghost and (prev is None or self._ghost.trig.a > prev.trig.a):
            prev = self._ghost
        item = next((x for x in reversed(its) if x.start < t.a < x.end), None)
        lo = self._left_edge(t, a, prev)
        unit = lo
        if item and lo <= item.start:
            lo = item.start + 1
        if item and (lo >= t.a or all(is_adverb(toks[k]) for k in range(lo, t.a))):
            group = next(x for x in its if x.group == item.group)
            owner = next((d for d in reversed(out) if d.trig.a < group.start and not d.label), None)
            sib = next((d for d in reversed(out) if d.subj and d.subj.inherited), None)
            lead_lo = self._left_edge_at(group.start, a)
            s = None
            if lead_lo < group.start:
                fake = Trigger(group.start, group.start, t.kind, t.verb, "")
                end = group.start
                while end > lead_lo and toks[end - 1].text in ":,—-":
                    end -= 1
                fake.a = end
                s = self._subject(fake, lead_lo, None)
            if s is None and (owner or sib):
                s = (owner or sib).subj  # type: ignore[union-attr]
            if s is None:
                return None
            s = Subject(s.a, s.b, item.start, s.person, s.negative, True, s.promisor)
        else:
            s = self._subject(t, lo, prev if prev and prev.trig.a >= unit - 400 else None)
        if s is None and not t.grantee:
            return None
        if t.rule == "nothing":
            d = Draft(
                t,
                s,
                t.kind,
                t.act if t.act >= 0 else t.verb,
                0,
                [],
                t.grantee,
                [],
                0.8,
                clause=s.clause if s else t.a,
            )
        elif t.grantee:
            grantor = (s.a, s.b) if s and s.person else None
            d = Draft(
                t,
                s,
                "right",
                t.act,
                0,
                [],
                t.grantee,
                [grantor] if grantor else [],
                0.85,
                clause=s.clause if s else t.a,
            )
        else:
            if s is None:
                return None
            if (
                not any(self._low(q) in ("which", "that", "who") for q in range(s.a + 1, s.b))
                or s.person
            ):
                self._ghost = Draft(
                    t, s, t.kind, t.verb, t.verb + 1, [], None, [], 0.0, clause=s.clause
                )
            if item and not s.person and s.promisor is None:
                g = next(x for x in its if x.group == item.group).start
                if any(self._low(q) in lx.PROMISE_VERBS for q in range(max(a, g - 7), g)):
                    q = next(q for q in range(g - 1, -1, -1) if self._low(q) in lx.PROMISE_VERBS)
                    s.promisor = self._promisor(q, a)
            receivers: list[tuple[int, int]] = []
            judged = self._judge(t, s, b, receivers)
            if s.clause > lo and not s.inherited and not s.relative:
                s.clause = self._clause_back(s.clause, lo)
            if judged is None:
                if (
                    out
                    and not s.relative
                    and out[-1].trig.verb < s.clause < out[-1].end
                    and not out[-1].spread
                ):
                    out[-1].end = s.clause
                if self._ghost and self._ghost.trig is t:
                    self._ghost.fronted = self._front(s, t, unit, prev)
                return None
            kind, bearer, score = judged
            d = Draft(
                t,
                s,
                kind,
                t.act if t.act >= 0 else t.verb,
                0,
                [],
                bearer,
                receivers,
                score,
                clause=s.clause,
            )
        if (
            not t.list_next
            and not t.passive
            and self._low(t.verb)
            in ("take", "do", "choose", "elect", "have", "undertake", "perform", "engage")
        ):
            k = t.verb + 1
            told = "following" in (self._low(k), self._low(k + 1))
            while (
                k < min(b, t.verb + (45 if told else 18))
                and not toks[k].label
                and toks[k].text not in ".;"
            ):
                k += 1
            if (
                k < b - 1
                and toks[k].label
                and (toks[k - 1].text == ":" or self._low(k - 1) == "to")
            ):
                v = self._skip(k + 1, b, [])
                if v < b and (told or (self._low(v) in lx.ACTION_VERBS and not toks[v].cap)):
                    t.list_next, t.verb = True, k
        if t.list_next:
            k = t.verb
            while k < b and not toks[k].label:
                k += 1
                if k - t.verb > 12:
                    return None
            if k >= b:
                return None
            first = next((x for x in its if x.start == k), None)
            if first is None:
                return None
            d.spread = [x for x in its if x.group == first.group and x.start >= k]
            d.end = b
        else:
            d.end = self._right_edge(t, b, item)
        if s and not s.relative:
            d.fronted = self._front(s, t, unit, prev)
        return d

    def _clause_back(self, c: int, lo: int) -> int:
        """Move a clause start back over "and if no notice is given," before it."""
        for _ in range(3):
            if c - 1 <= lo or self.toks[c - 1].text != ",":
                return c
            for p in range(c - 2, lo, -1):
                conj = self._low(p) in ("and", "or", "but")
                if self.toks[p].text == "," or conj:
                    if cue_at(self.toks, p + 1, c):
                        c = p
                        break
                    if self.toks[p].text == "," and not conj:
                        return c
            else:
                return c
        return c

    def _front(self, s: Subject, t: Trigger, unit: int, prev: Draft | None) -> list[Phrase]:
        """Conditions and timing that stand before the subject, shared ones included."""
        toks = self.toks
        f_lo, f_hi = unit, min(s.a, t.a)
        same = prev is not None and prev.trig.a >= self._left_edge_at(t.a, 0)
        out: list[Phrase] = []
        if s.inherited and prev:
            out = list(prev.fronted)
            if f_lo < s.clause < t.a and s.clause >= prev.trig.verb:
                out += phrases(toks, s.clause, t.a, True)
        elif f_lo < f_hi:
            if prev and same:
                f_lo = max(f_lo, s.clause)
                if self._low(s.clause) == "and" or self._low(s.clause - 1) == "and":
                    out = [p for p in prev.fronted if p.a < prev.trig.a]
            if f_lo < f_hi:
                out += [
                    p
                    for p in phrases(toks, f_lo, f_hi, True)
                    if not (
                        p.b - p.a < 7
                        and p.cue.startswith(("except", "provided"))
                        and "that" in (self._low(p.a + 1), self._low(p.b - 1))
                    )
                ]
        return out

    def _left_edge(self, t: Trigger, a: int, prev: Draft | None) -> int:
        lo = self._left_edge_at(t.a, a)
        if prev is not None and prev.trig.verb + 1 > lo and prev.trig.verb < t.a:
            lo = prev.trig.verb + 1 if not prev.trig.list_next else max(lo, prev.trig.b)
        return lo

    def _left_edge_at(self, i: int, a: int) -> int:
        """Find the start of the sentence or semicolon-separated part that holds ``i``."""
        depth = 0
        k = i
        while k > a:
            p = self.toks[k - 1]
            depth += (p.text == ")") - (p.text == "(")
            if depth <= 0:
                if p.text == ";" and self._low(k) != "provided":
                    return k
                if ends_sentence(self.toks, k):
                    return k
            k -= 1
        return a

    def _right_edge(self, t: Trigger, b: int, item: Item | None) -> int:
        end = min(b, item.end) if item else b
        depth, listing = 0, False
        k = t.verb
        while k < end:
            tok = self.toks[k]
            if tok.text == ":" and self._low(k - 1) in (
                "follows",
                "formula",
                "address",
                "addresses",
            ):
                return k
            if (
                tok.text == ","
                and self._low(k + 1) in ("each", "all", "any")
                and "of which" in " ".join(self._low(q) for q in range(k + 2, k + 6))
            ):
                return k
            if tok.low == "failing" and self._low(k + 1) in ("which", "that"):
                return k
            if tok.label or tok.text == ":":
                listing = True
            depth += (tok.text == "(") - (tok.text == ")")
            if depth < 0:
                return k
            if (
                k + 1 < end
                and ends_sentence(self.toks, k + 1)
                and not (listing and self.toks[k + 1].label)
            ):
                return k
            if tok.text == ";" and depth == 0 and not (listing and self._list_goes_on(k, end)):
                return k
            k += 1
        return end

    def _list_goes_on(self, k: int, end: int) -> bool:
        n = k + 1
        while n < end and self._low(n) in ("and", "or"):
            n += 1
        return n < end and self.toks[n].label is not None

    def _norm(
        self, d: Draft, count: int, last: tuple[int, int] | None
    ) -> tuple[list[Norm], tuple[int, int] | None]:
        resolved = None
        if d.bearer and self._low(d.bearer[0]) in ("it", "they", "he", "she", "such"):
            ref = (
                d.subj.promisor
                if d.subj and d.subj.promisor and d.subj.promisor != d.bearer
                else last
            )
            if self._low(d.bearer[0]) == "such" and self._low(d.bearer[1] - 1) not in (
                "party",
                "parties",
            ):
                ref = None
            if self._low(d.bearer[0]) in ("it", "he", "she") and ref is last:
                ref = self._named_before(d.bearer[0]) or ref
            resolved = self._span(*ref) if ref else None
        elif d.bearer:
            last = d.bearer
        out: list[Norm] = []
        if d.spread:
            for it in d.spread:
                start = it.start + 1
                end = it.end
                start += self._low(start) == "to"
                neg = self._low(start) == "not"
                start += neg and self._low(start + 1) == "to"
                verb = self._skip(start + neg, end, [])
                if verb >= end or not self.toks[verb].word:
                    continue
                if self._own_clause(start, end):
                    continue
                act = verb
                if self._low(verb) == "be" and verb + 1 < end:
                    verb += 1
                neg = neg or self._low(verb + 1) == "no"
                kind = FLIP[d.kind] if neg and d.kind in ("obligation", "right") else d.kind
                out.append(
                    self._build(
                        d,
                        count + len(out),
                        kind,
                        verb,
                        act,
                        end,
                        resolved,
                        self.toks[it.start].text,
                    )
                )
        else:
            out.append(self._build(d, count, d.kind, d.trig.verb, d.act, d.end, resolved, d.label))
        return out, last

    def _named_before(self, i: int) -> tuple[int, int] | None:
        """Find who "it" is in "If the University receives a request, it shall"."""
        k = i - 1
        while k > 0 and not ends_sentence(self.toks, k) and i - k < 60:
            k -= 1
        for s in range(k, i - 1):
            if self.toks[s].low in lx.SUBORDINATORS | lx.PROMISE_VERBS:
                at = s + 1
                if self.toks[s].low in lx.PROMISE_VERBS:
                    for q in range(k, s):
                        e = self.people.full_phrase(q, s)
                        if e == s or (e is not None and is_adverb(self.toks[e])):
                            return q, e
                e = self.people.full_phrase(at, i)
                if e is not None and self.toks[at].low not in lx.PRONOUNS:
                    return at, e
        return None

    def _own_clause(self, a: int, b: int) -> bool:
        own = {"shall", "will", "must", "does", "do", "is", "are", "has"}
        return any(self._low(k) in own for k in range(a + 1, min(b, a + 8))) and self._starts_np(a)

    def _build(
        self,
        d: Draft,
        n: int,
        kind: NormKind,
        verb: int,
        act: int,
        end: int,
        resolved: Span | None,
        label: str | None,
    ) -> Norm:
        toks = self.toks
        k = act - 1
        while k > d.trig.a and is_adverb(toks[k]):
            k -= 1
        if k > d.trig.a and toks[k].low == "be":
            act = k  # "may not | be sold"
        found = list(d.fronted) + [Phrase("timing", x, y, "") for x, y in d.trig.times]
        for a, b in d.trig.mid:
            found += phrases(toks, a, b, True)
        inside = phrases(toks, max(verb + 1, act), end) if verb + 1 < end else []
        found += [p for p in inside if p.b > p.a]
        stop = end
        for p in reversed([p for p in inside if p.kind != "override"]):
            tail = p.b
            while (
                tail < stop
                and (not toks[tail].word or toks[tail].low in ("and", "or"))
                and not toks[tail].label
            ):
                tail += 1
            if p.a > verb and (tail >= stop or (p.cue in STARTS_TAIL and p.a > act + 1)):
                stop = p.a
        action = self._span(act, max(stop, verb + 1))
        groups: dict[str, list[Span]] = {"condition": [], "exception": [], "timing": []}
        for p in found:
            if p.kind in groups:
                sp = self._span(p.a, p.b)
                if sp not in groups[p.kind]:
                    groups[p.kind].append(sp)
        trigger = self._span(d.trig.a, max(d.trig.b, d.trig.a + 1))
        bearer = self._span(*d.bearer) if d.bearer else None
        about = self._about(d.subj) if d.subj and d.subj.b > d.subj.a else None
        counter = (
            [self._span(*c) for c in d.counter]
            if d.counter
            else self._counterparties(verb, max(stop, verb + 1), bearer)
        )
        parts = [
            trigger,
            action,
            *([bearer] if bearer else []),
            *([about] if about else []),
            *(s for g in groups.values() for s in g),
        ]
        lo, hi = min(p.start for p in parts), max(p.end for p in parts)
        return Norm(
            id=f"n{n + 1}",
            kind=kind,
            span=Span(lo, hi, self.text[lo:hi]),
            trigger=trigger,
            verb=Span(toks[verb].start, toks[verb].end, toks[verb].text),
            action=action,
            subject=about,
            bearer=bearer,
            bearer_resolved=resolved,
            counterparties=tuple(counter),
            conditions=tuple(groups["condition"]),
            exceptions=tuple(groups["exception"]),
            timing=tuple(groups["timing"]),
            label=label,
            rule=d.trig.rule,
            confidence=round(d.score, 2),
        )

    def _about(self, s: Subject) -> Span:
        """Return the subject without an earlier verb: "The Note has not been registered and"."""
        for k in range(s.a + 1, s.b):
            low = self._low(k)
            if low in lx.RELATIVES or low in lx.DETERMINERS:
                break
            if low in ("has", "have", "had", "is", "are", "was", "were"):
                return self._span(s.a, k)
        return self._span(s.a, s.b)

    def _counterparties(self, verb: int, end: int, bearer: Span | None) -> list[Span]:
        toks = self.toks
        out: list[Span] = []
        found = -9
        k = verb + 1
        while k < min(end, verb + 60):
            t = toks[k]
            direct = (
                (k == verb + 1 and toks[verb].low not in lx.NOT_DIRECT)
                or (k == found + 1 and toks[k - 1].low in ("and", "or", ","))
                or toks[k - 1].low in lx.GERUNDS
                or (
                    toks[k - 1].low in lx.ACTION_VERBS
                    and toks[k - 1].low
                    not in ("order", "name", "record", "report", "support", "act")
                    and toks[k - 1].low not in lx.NOT_DIRECT
                )
            )
            if toks[k - 2].low in (
                "belonging",
                "owned",
                "licensed",
                "due",
                "relating",
                "pertaining",
                "related",
                "available",
                "acceptable",
                "owed",
                "similar",
                "subject",
                "according",
            ):
                k += 1
                continue
            if (
                direct
                or toks[k - 1].low in ("to", "against", "with", "upon", "harmless")
                or (toks[k - 1].low == "of" and toks[k - 2].low in ("benefit", "behalf"))
                or (toks[k - 1].low == "for" and self._for_whom(verb))
            ) and t.word:
                e = self.people.phrase(k, end)
                if (
                    e is None
                    and self._name_like(k, k + 1)
                    and not (k + 1 < end and toks[k + 1].cap)
                ):
                    e = k + 1
                if (
                    e is None
                    and t.low == "the"
                    and k + 1 < end
                    and toks[k + 1].text.isupper()
                    and self._name_like(k + 1, k + 2)
                    and not (k + 2 < end and toks[k + 2].cap)
                ):
                    e = k + 2
                if t.low == "each" and self._low(k + 1) == "other":
                    out.append(self._span(k, k + 2))
                    found = k = k + 2
                    continue
                if (
                    e
                    and t.low
                    not in {"that", "engineer", "it", "they", "each", "you"} | lx.NEG_DETERMINERS
                    and not toks[e - 1].low.endswith("'s")
                    and t.low not in lx.MONTHS
                ):
                    if toks[e - 1].low in lx.PERSON_NOUNS:
                        e = self._more_people(e, end)
                    s = self._span(k, e)
                    known = [bearer, *out] if bearer else out
                    if all(s.text.lower() != o.text.lower() for o in known):
                        out.append(s)
                    found = k = e
                    continue
            if t.low in lx.RELATIVES:
                break
            k += 1
        return out

    def _for_whom(self, verb: int) -> bool:
        """Return whether "for X" after this verb names who is served."""
        return self._low(verb) in ("act", "acts", "prepare", "perform", "speak", "provide")

    def _more_people(self, k: int, end: int) -> int:
        """Extend over bare nouns that share an article: "its officers, agents and employees"."""
        toks = self.toks
        while k < end:
            n = k
            while n < end and toks[n].low in (",", "and", "or", "and/or", "&"):
                n += 1
            if n == k or n >= end or toks[n].cap or toks[n].low not in lx.PERSON_NOUNS:
                return k
            k = n + 1
        return k

    def _consequence(self, a: int, b: int, drafts: list[Draft], n: int) -> Consequence | None:
        """Effects of a failure or breach in a sentence that tells nobody to act.

        Looks for "failing which ..." anywhere, then for a sentence with no norm
        in it that names a failure and states an effect.
        """
        toks = self.toks
        for i in range(a, b - 2):
            if self._low(i) == "failing" and self._low(i + 1) in ("which", "that"):
                e = self._stop(i, b)
                return self._effect(n, (i, i + 2), (i + 2, e), None, 0.8) if e > i + 2 else None
        if drafts:
            return None
        verb = next(
            (
                i
                for i in range(a, b)
                if self._low(i) in lx.EFFECTS
                and self._low(i - 1) not in ("to", "the", "of", "any", "an", "no", "such")
            ),
            None,
        )
        if verb is None:
            return None
        cue = verb
        while cue > a and (
            self._low(cue - 1) in lx.MODALS | {"be", "not"} or is_adverb(toks[cue - 1])
        ):
            cue -= 1
        around = phrases(toks, a, cue, True) + phrases(toks, verb + 1, b)
        cond = next((p for p in around if p.kind == "condition" and self._failure(p.a, p.b)), None)
        if cond is None and not self._failure(max(a, cue - 40), cue):
            return None
        if any(
            self._low(q)
            in ("waiver", "waive", "represents", "means", "mean", "warrants", "conflict")
            or (self._low(q) == "lapse" and self._low(q + 1) == "of")
            for q in range(a, b)
        ):
            return None  # above all "will not conflict with ... or, with lapse of time, ..."
        start = a
        if cond is not None and cond.a <= a + 3:
            start = cond.b + (self._low(cond.b) == ",")
        end = self._stop(cue, b)
        if cond is not None and cond.a > cue:
            end = min(end, cond.a)
        if not start < cue < end:
            return None
        return self._effect(
            n, (cue, verb + 1), (start, end), (cond.a, cond.b) if cond else None, 0.65
        )

    def _failure(self, a: int, b: int) -> bool:
        return any(self._low(k) in lx.FAILURES for k in range(a, b))

    def _stop(self, k: int, b: int) -> int:
        while (
            k < b
            and self.toks[k].text != ";"
            and not (self.toks[k].text == "." and (k + 1 >= b or self.toks[k + 1].gap))
        ):
            k += 1
        return k

    def _effect(
        self,
        n: int,
        cue: tuple[int, int],
        effect: tuple[int, int],
        cond: tuple[int, int] | None,
        score: float,
    ) -> Consequence:
        c, e = self._span(*cue), self._span(*effect)
        w = self._span(*cond) if cond else None
        parts = [c, e, *([w] if w else [])]
        lo, hi = min(p.start for p in parts), max(p.end for p in parts)
        return Consequence(
            id=f"c{n + 1}",
            span=Span(lo, hi, self.text[lo:hi]),
            cue=c,
            effect=e,
            condition=w,
            confidence=score,
        )
