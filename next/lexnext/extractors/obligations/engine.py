# SPDX-License-Identifier: MIT
"""Find norms: match the words of force, then read the clause around them.

For each sentence: find a trigger, find its subject to the left, decide whether
the clause is a rule about conduct at all, then find how far the action runs to
the right and cut conditions, exceptions and timing out of it.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import replace

from . import activities
from . import lexicon as lx
from .bans import BanReader
from .judge import JudgeReader, rest_of
from .lists import Action, Entry, ListReader, trigger_of
from .model import Consequence, Norm, NormKind, Result, Span
from .people import is_adverb
from .phrases import STARTS_TAIL, Phrase, cue_at, notice_recipient, phrases
from .records import Draft, Subject, Trigger
from .tokens import Item, blocks, ends_sentence, items, role_marker
from .triggers import AT_LARGE, FLIP, TriggerReader

SAYING = lx.word_set("""
    acknowledges acknowledge confirms understands represents warrants agrees accepts undertakes
    covenants
""")

_SUMS = lx.word_set(
    "sum sums amount amounts payment payments fee fees money monies funds balance balances "
    "debt debts rent interest royalty royalties commission commissions charges"
)
_SUM_WORDS = lx.word_set(
    "the a an all any each such every full whole outstanding undisputed unpaid overdue accrued "
    "uncontested remaining principal gross net applicable"
)
_NOT_MADE_AVAILABLE = lx.word_set(
    "already that which also being made make not is are use reference warranty warranties "
    "representation representations guarantee whether efforts regarding sure"
)
_INDIRECT = lx.word_set(
    "belonging owned licensed relating pertaining related acceptable similar subject according "
    "relevant proprietary limited applicable pursuant equivalent"
)
_CLAIMS = lx.word_set(
    "claim claims loss losses demand demands action actions liability liabilities"
)
_QUESTIONS = lx.word_set(
    "advise ask assess ascertain check clarify confirm consider decide determine disclose "
    "establish evaluate explain identify indicate inform notify record report say specify "
    "state tell verify"
)
_QUESTIONS |= frozenset(v.removesuffix("e") + "ing" for v in _QUESTIONS)

DANGLING = (
    lx.DETERMINERS | lx.PREPOSITIONS | lx.CONJ | {"no", "its", "§", "§§", "("}
) - lx.word_set("""
    in out up down off on over under through by all any each both either neither this that these
    those
""")
"""Words that cannot end an action."""
LEFT, RIGHT = 400, 1500
"""How many words around itself a norm may reach. It keeps endless sentences fast."""
NEAR = 200
"""How many norms back in a sentence an item looks for its lead-in."""


def extract(text: str) -> Result:
    """Every norm and consequence in ``text``, in reading order."""
    return _Reader(text).run()


class ActionFinisher:
    """Finishes actions that a model cut off in the middle of a phrase."""

    def __init__(self, text: str) -> None:
        self._reader = _Reader(text)
        self._starts = [t.start for t in self._reader.toks]
        self._ends = [b for _, b in blocks(self._reader.toks, rules=True)]

    def finish(self, verb: int, action: Span) -> Span:
        """Return ``action``, or a longer one if its last word cannot end a phrase."""
        return self._reader.finish(self._starts, self._ends, verb, action)


NARROWING = lx.word_set("unreasonably arbitrarily knowingly wilfully willfully intentionally")
WITHHELD = lx.word_set("withheld delayed conditioned refused denied")
CURRENCIES = frozenset(
    (
        "USD", "EUR", "GBP", "CHF", "SEK", "NOK", "DKK", "CAD", "AUD", "NZD",
        "JPY", "CNY", "RMB", "HKD", "SGD", "INR", "ZAR", "PLN", "CZK", "HUF",
    )
)  # fmt: skip
PARTS = lx.word_set("schedule annex appendix exhibit part page")
_LINE = 14
_SHORT_TITLE = 4


class _Reader(TriggerReader, ListReader, JudgeReader, BanReader):
    """Runs the steps over a whole text."""

    def run(self) -> Result:
        norms: list[Norm] = []
        effects: list[Consequence] = []
        last_bearer: tuple[int, int] | None = None
        for a, b in blocks(self.toks, rules=True):
            drafts = self._block(a, b)
            for d in drafts:
                if d.kind == "prohibition" and not d.spread and (cut := self._carved_out(d, b)):
                    d.carved = cut
                    d.end = max(d.end, cut[1]) if cut[1] > cut[0] else cut[0]
                n, last_bearer = self._norm(d, len(norms), last_bearer)
                if n and norms and d.kind == "prohibition":
                    self._share_with_first(norms, n[0])
                norms.extend(n)
            if (c := self._consequence(a, b, drafts, len(effects))) is not None:
                effects.append(c)
        more, headings = self._far_lists(norms)
        if more:
            # Once the items have been read, "must have the following duties"
            # is their heading. Keep a separate clause if it carries more terms.
            norms = [
                n
                for n in norms
                if not (
                    (leaf := headings.get(n.trigger.start)) is not None
                    and n.kind == "obligation"
                    and n.label is None
                    and not n.counterparties
                    and all(p in leaf.conditions for p in n.conditions)
                    and all(p in leaf.exceptions for p in n.exceptions)
                    and all(p in leaf.timing for p in n.timing)
                )
            ]
            norms = sorted([*norms, *more], key=lambda n: (n.verb.start, n.span.start))
            norms = [replace(n, id=f"n{k}") for k, n in enumerate(norms, 1)]
        return Result(tuple(norms), tuple(effects))

    def finish(self, starts: list[int], ends: list[int], verb: int, action: Span) -> Span:
        """Run an action on to its end, as the rules would, if it stops at a word like "the"."""
        last = bisect_left(starts, action.end) - 1
        v = bisect_left(starts, verb)
        a = bisect_left(starts, action.start)
        if not a <= v <= last or not (
            self._low(last) in DANGLING or self._low(last).endswith(("'s", "s'"))
        ):
            return action
        index = bisect_right(ends, v)
        b = ends[index] if index < len(ends) else len(self.toks)
        end = self._right_edge(Trigger(v, v + 1, "obligation", v, ""), b, None)
        end = self._without_tail(phrases(self.toks, v + 1, end), v, a, end)
        return self._span(a, end) if end > last + 1 else action

    def _far_lists(self, known: list[Norm]) -> tuple[list[Norm], dict[int, Norm]]:
        """Build norms from lists that go on over many sentences."""
        seen = {n.verb.start for n in known}
        modals: dict[int, list[int]] = {}
        for i, n in enumerate(known):
            if (
                n.bearer
                and not n.label
                and n.rule == "modal"
                and n.kind in ("obligation", "prohibition")
                and n.trigger.text.lower().removesuffix(" not") in ("shall", "will", "must")
            ):
                modals.setdefault(n.trigger.start, []).append(i)
        out: list[Norm] = []
        headings: dict[int, Norm] = {}
        openings: dict[int, list[Phrase]] = {}
        for x in self._entries():
            part = x.action
            if self.toks[part.verb].start in seen:
                continue
            seen.add(self.toks[part.verb].start)
            end = self._resume_promise(x, known, modals)
            who, other = x.lead.actor, x.lead.other
            kind = x.lead.kind
            if part.negative and kind in ("obligation", "right"):
                kind = FLIP[kind]
            s = Subject(*who, who[0], True) if who else None
            t = trigger_of(x, kind)
            head = self.toks[x.lead.trigger[0]].start
            if x.lead.heading and s and head not in openings and self._low(s.a - 1) == ",":
                openings[head] = []
                unit = self._left_edge_at(s.a, 0)
                if cue_at(self.toks, unit, s.a) and not any(
                    w.label or w.text == ":" or w.gap.count("\n") >= 2
                    for w in self.toks[unit + 1 : s.a + 1]
                ):
                    openings[head] = self._front(s, t, unit, None)
            early = list(openings.get(head, ()))
            early.extend(p for start, end in part.mid for p in phrases(self.toks, start, end, True))
            score = 0.85 if who else 0.6
            d = Draft(t, s, kind, part.start, end, early, who, [other] if other else [], score)
            out.append(self._build(d, 0, kind, part.verb, part.start, end, None, x.label))
            if x.lead.heading:
                headings.setdefault(head, out[-1])
        return out, headings

    def _resume_promise(self, x: Entry, known: list[Norm], modals: dict[int, list[int]]) -> int:
        """Return to the promisor in “To repair (allowing entry by Orla) and will pay”."""
        part, who = x.action, x.lead.actor
        end = part.end
        if not (
            modals
            and x.label
            and x.lead.promise
            and who
            and not part.negative
            and self._low(part.start - 1) == "to"
        ):
            return end
        inside: set[int] = set()
        depth = 0
        for k in range(part.start, part.end):
            tok = self.toks[k]
            depth += (tok.text == "(") - (tok.text == ")")
            if depth < 0:
                break
            if depth:
                inside.add(tok.start)
                continue
            if not inside or self._low(k - 1) != "and":
                continue
            for i in modals.get(tok.start, ()):
                n = known[i]
                # Override only an impossible subject that starts inside a
                # parenthesis already closed before the new modal. An actor
                # supplied outside the parentheses keeps its own duty.
                if not n.bearer:
                    continue
                actor = self._span(*who)
                if n.bearer != actor and n.bearer.start not in inside:
                    continue
                known[i] = replace(
                    n,
                    span=self._quote(min(actor.start, n.span.start), n.span.end),
                    subject=actor,
                    bearer=actor,
                    bearer_resolved=None,
                    conditions=tuple(p for p in n.conditions if p.start not in inside),
                    exceptions=tuple(p for p in n.exceptions if p.start not in inside),
                    timing=tuple(p for p in n.timing if p.start not in inside),
                    label=x.label,
                )
                end = min(end, k - 1)
        return end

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
        self._firsts = {x.group: x for x in reversed(its)}
        stated = self._listed_conditions(its, a)
        out: list[Draft] = []
        i = a
        while i < b:
            t: Trigger | None
            if (
                self.toks[i].low in activities.AUXILIARIES
                and i not in stated
                and (reading := self._activity_rule(i, a, b, out))
            ):
                i, d = reading
                if d is None:
                    continue
                t = d.trig
            else:
                t = self._trigger(i, b)
                if t is None:
                    i += 1
                    continue
                # "If (A) the Company shall declare a dividend, it shall ..."
                d = None if t.a in stated else self._draft(t, a, b, its, out)
                if d is None:
                    i += 1
                    continue
            twin = self._twin(d, b)
            if out and not out[-1].spread and out[-1].end > d.clause:
                # A list of objects such as "supply: (a) boxes; (b) labels."
                # must not include the next label or its opening condition.
                first = min((p.a for p in d.fronted), default=d.clause)
                cut = d.clause
                if (
                    out[-1].trig.verb + 1 < first <= cut
                    and self.toks[first - 1].label
                    and ends_sentence(self.toks, first - 1)
                ):
                    cut = first - 1
                out[-1].end = max(cut, out[-1].trig.verb + 1)
            out.append(d)
            if twin:
                out.append(twin)
            i = max(t.b, t.verb if not t.list_next else t.b)
        if its and len(out) > 1:
            self._end_list_items(its, out)
        return out

    def _activity_rule(
        self, i: int, a: int, b: int, out: list[Draft]
    ) -> tuple[int, Draft | None] | None:
        """Read 'parking is prohibited' without inventing an actor.

        When only the possibility of a ban is mentioned, skip its predicate
        so that the ordinary passive reader cannot treat it as a duty.
        """
        if breach := activities.exclusion(self.toks, i, b):
            lo = self._left_edge_at(i, a)
            start = activities.excluded_act(self.toks, lo, i)
            if start is None or self.people.full_phrase(start, i) == i:
                return None
            verb, stop = breach
            trigger = Trigger(i, stop, "exemption", verb, "breach-exclusion", act=i)
            subject = Subject(start, i, lo, False)
            end = self._right_edge(trigger, b, None)
            if self._low(end - 1) == "?":
                return None
            return stop, Draft(trigger, subject, "exemption", i, end, [], None, [], 0.85, clause=lo)
        pred = activities.predicate(self.toks, i, b)
        if pred is None:
            return None
        lo = self._left_edge_at(i, a)
        cut = lo
        # "Smoking is prohibited, but vaping is permitted." A conjunction
        # after an exception or condition might still belong to that phrase.
        if out and out[-1].trig.rule == "activity" and out[-1].trig.a >= lo:
            join = out[-1].trig.b
            join += self._low(join) == ","
            if join < i and self._low(join) in ("and", "but", "whereas", "while", "yet"):
                lo = join + 1
                cut = join
        activity = activities.activity(self.toks, lo, i)
        if activity is None:
            return None
        start, act = activity
        kind = pred.kind
        if self._low(start) == "no":
            kind = "prohibition" if kind == "right" else None
        if not kind:
            return pred.end, None
        trigger = Trigger(i, pred.end, kind, pred.end - 1, "activity", passive=True)
        subject = Subject(start, i, lo, False)
        end = self._right_edge(trigger, b, None)
        return pred.end, Draft(trigger, subject, kind, act, end, [], None, [], 0.8, clause=cut)

    def _end_list_items(self, labels: list[Item], drafts: list[Draft]) -> None:
        """End '(b) inspect goods' before 'and the Seller shall pay' in that item."""
        # The drafts share these labels. Adjust their ends only once every
        # trigger has been read, so the next one still sees its enclosing item.
        listed = {x.start for d in drafts for x in d.spread}
        if not listed:
            return
        dependent = lx.SUBORDINATORS | lx.RELATIVES | lx.MODALS
        for d in drafts:
            s = d.subj
            if not s or not d.bearer or s.relative or s.inherited:
                continue
            cut = d.clause
            if s.a == cut and self._low(cut - 1) == ";":
                cut -= 1
            elif s.a != cut + 1 or self._low(cut) not in ("and", "but"):
                # "...; upon receipt, Pike shall" / "... and, if late, Pike shall"
                opening = next((p.a for p in d.fronted if p.b >= s.a - 1), None)
                if opening is None or self._low(s.a - 1) != ",":
                    continue
                cut = opening - 1
                if self._low(cut) == "," and self._low(cut - 1) in ("and", "but"):
                    cut -= 1
                elif self._low(cut) != ";":
                    continue
            i = bisect_left(labels, d.trig.a, key=lambda x: x.start)
            if not i:
                continue
            item = labels[i - 1]
            if (
                item.start not in listed
                or not item.start + 1 < cut < d.trig.a < item.end
                or cut - item.start > LEFT
            ):
                continue
            if any(t.low in dependent for t in self.toks[item.start + 1 : cut]):
                continue  # "inspect the goods which the Seller and the Agent may supply"
            item.end = cut
            if any(item.start < p.a < cut for p in d.fronted):
                # An opening "upon receipt," may qualify both actions. A
                # deadline after "inspect" only qualifies the first one.
                mid: list[tuple[int, int]] = []
                self._list_action(item.start + 1, cut, mid)
                shared = {p.a: p for a, b in mid for p in phrases(self.toks, a, b, True)}
                d.fronted = [
                    shared.get(p.a, p)
                    for p in d.fronted
                    if not item.start < p.a < cut or p.a in shared
                ]

    def _draft(self, t: Trigger, a: int, b: int, its: list[Item], out: list[Draft]) -> Draft | None:  # noqa: PLR0915
        toks = self.toks
        if t.verb >= len(toks):  # the text stops before saying what is to be done
            return None
        prev = out[-1] if out else None
        if self._ghost and (prev is None or self._ghost.trig.a > prev.trig.a):
            prev = self._ghost
        near = bisect_left(its, t.a, key=lambda x: x.start)
        item = next((its[n] for n in range(near - 1, -1, -1) if t.a < its[n].end), None)
        lo = self._left_edge(t, a, prev)
        unit = lo
        if item and lo <= item.start:
            lo = item.start + 1
        if item and (lo >= t.a or all(is_adverb(toks[k]) for k in range(lo, t.a))):
            group = self._firsts[item.group]
            before = bisect_left(out, group.start, key=lambda d: d.trig.a)
            owner = next((d for d in reversed(out[:before][-NEAR:]) if not d.label), None)
            sib = next((d for d in reversed(out[-NEAR:]) if d.subj and d.subj.inherited), None)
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
        if s and not s.relative and not s.inherited and self._second_subject(t, s):
            unit = s.a  # An exception before "and no refund shall be made" is not shared.
        if s and prev and self._shared_object(prev, s):
            # A reported question ("tell them who will sign") or a capacity
            # ("an officer who can drive") does not assign a new duty.
            if self._low(prev.trig.verb) in _QUESTIONS or t.modal == "can":
                return None
            # The person or thing before "who" or "which" is both the
            # object of the first duty and the subject of the next one.
            s.b -= 1
            s.clause = s.b
            s.relative = True
        if t.rule in AT_LARGE:
            s = None
        elif s is None and not t.grantee:
            return None
        if t.rule == "nothing" or t.rule in AT_LARGE:
            d = Draft(
                t,
                s,
                t.kind,
                t.act if t.act >= 0 else t.verb,
                0,
                [],
                t.grantee,
                [],
                0.8 if t.grantee else 0.6,
                clause=s.clause if s else t.a,
            )
        elif t.grantee:
            if t.rule == "entitle":
                if s is None or s.relative or (s.negative and t.negative):
                    return None
                if s.negative:
                    t.kind = "prohibition"  # "Neither provision shall entitle the Seller ..."
            grantor = (s.a, s.b) if s and s.person else None
            d = Draft(
                t,
                s,
                t.kind,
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
            if t.rule == "promise" and t.list_next and self._disclaimed_promise(s.a, t.a):
                return None
            opening = None
            if item and item.start <= s.clause <= item.start + 1:
                opening = self._firsts[item.group].start
                if self._dependent_item(opening, s):
                    return None
            if (
                not any(self._low(q) in ("which", "that", "who") for q in range(s.a + 1, s.b))
                or s.person
            ):
                self._ghost = Draft(
                    t, s, t.kind, t.verb, t.verb + 1, [], None, [], 0.0, clause=s.clause
                )
            if item and not s.person and s.promisor is None:
                g = self._firsts[item.group].start
                if any(self._low(q) in lx.PROMISE_VERBS for q in range(max(a, g - 7), g)):
                    q = next(q for q in range(g - 1, -1, -1) if self._low(q) in lx.PROMISE_VERBS)
                    s.promisor = self._promisor(q, a)
            receivers: list[tuple[int, int]] = []
            # “Orla agrees that ... it will take the following steps” has a
            # named promisor even if “it will take” alone looks like a forecast.
            if (
                s.promisor
                and not self._neg(s.promisor[0])
                and self._low(s.promisor[1]) in lx.PROMISE_VERBS
                and self._low(s.a) == "it"
                and t.modal == "will"
                and [self._low(j) for j in range(t.verb, t.verb + 4)]
                == ["take", "the", "following", "steps"]
            ):
                self._open_actions(t, b)
            judged = self._judge(t, s, b, receivers)
            if judged and judged[0] == "prohibition":
                reread = self._reread(t, s, b, judged[1])
                judged = (*reread, judged[2]) if reread else None
                if reread and reread[1] in receivers:
                    receivers.clear()
            if s.clause > lo and not s.inherited and not s.relative:
                s.clause = self._clause_back(s.clause, lo)
            if judged is None:
                # A description like "(b) what equipment is to be supplied" still
                # belongs to the list. Cutting at its subject leaves just "(b)".
                if (
                    out
                    and not s.relative
                    and out[-1].trig.verb < s.clause < out[-1].end
                    and not self._object_description(out[-1], s.clause, t.a)
                    and not out[-1].spread
                    and not self._within_a_form(t.a)
                    and not self._in_brackets(out[-1].trig.verb, s.clause)
                    and not (
                        opening is not None
                        and t.passive
                        and out[-1].trig.verb < opening
                        and self._low(opening - 1) in (":", "—")
                    )
                ):
                    out[-1].end = s.clause
                if self._ghost and self._ghost.trig is t:
                    self._ghost.fronted = self._front(s, t, unit, prev)
                return None
            kind, bearer, score = judged
            if (
                bearer
                and bearer[0] + 2 < bearer[1]
                and role_marker(toks, bearer[0])
                and self.people.full_phrase(bearer[0] + 1, bearer[1]) == bearer[1]
            ):
                # The original quote, including the marker, stays intact.
                bearer = (bearer[0] + 1, bearer[1])
            if bearer:
                name = self._below_heading(*bearer)
                if name > bearer[0] and s.b == bearer[1]:
                    s.a = max(s.a, name)
                bearer = self._acts_for((name, bearer[1]))
            if kind == "prohibition" and t.act < 0 and self._low(t.verb - 1) in NARROWING:
                t.act = t.verb - 1  # "shall not | unreasonably withhold its consent"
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
        self._open_actions(t, b)
        if self._exempt_list(t, its):
            # The shared verb belongs to the negative trigger. Each item
            # supplies an object, as in “has no duty to replace: (a) glass”.
            t.b += 1
            t.verb = t.b
            t.list_next = True
            t.rule = "exempt-objects"
        if t.list_next:
            k = t.verb
            while k < b and not toks[k].label:
                if t.rule in ("promise", "modal-list") and self._mark(k):
                    # Let the multi-sentence reader start at "1. Never to:".
                    # Jumping ahead to "(a)" would lose that prohibition.
                    return None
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
            if item and s.inherited:
                # The condition in "b) if it is late, pays a fee" does not go with item c).
                top = self._firsts[item.group].start
                d.fronted = [p for p in d.fronted if not top <= p.a < item.start]
        elif t.rule in AT_LARGE:
            ahead = phrases(toks, self._left_edge(t, a, prev), t.a, True)
            d.fronted = [p for p in ahead if p.kind == "condition"]
        return d

    def _exempt_list(self, t: Trigger, labels: list[Item]) -> bool:
        """Only split an explicit exemption with at least two labelled objects."""
        if (
            t.rule not in ("have-obligation", "have-duty")
            or t.kind != "exemption"
            or t.verb != t.b
            or self._low(t.verb) not in lx.ACTION_VERBS
            or self._low(t.verb + 1) != ":"
        ):
            return False
        first = next((it for it in labels if it.start == t.verb + 2), None)
        if first is None:
            return False
        objects = [it for it in labels if it.group == first.group and it.start >= first.start]
        return len(objects) > 1 and all(
            it.start + 1 < it.end
            and self.toks[it.start + 1].word
            and self._low(it.start + 1) not in lx.PREPOSITIONS | lx.SUBORDINATORS | {"not", "never"}
            and not self._own_clause(it.start + 1, it.end)
            for it in objects
        )

    def _open_actions(self, t: Trigger, b: int) -> None:
        """Find 'take the following steps' and similar lead-ins to a list of actions."""
        toks = self.toks
        if (
            not t.list_next
            and not t.passive
            and self._low(t.verb)
            in ("take", "do", "choose", "elect", "have", "undertake", "perform", "engage")
        ):
            k = t.verb + 1
            if self._limited_choice(k):
                return
            options = self._low(k) == "any" and self._low(k + 1) == "of"
            if options:
                # “May do any of” grants each right. “Must do any of” can
                # be satisfied by a single action.
                if (
                    t.kind not in ("right", "prohibition")
                    or self._low(t.verb) not in ("take", "do", "perform")
                    or self._low(k + 2) != "the"
                    or self._low(k + 3) != "following"
                    or self._low(k + 4) not in ("steps", "actions", "measures", "acts", ":", "—")
                ):
                    return
                k += 4 + (self._low(k + 4) not in (":", "—"))
            opening = k
            told = options or "following" in (self._low(k), self._low(k + 1))
            while (
                k < min(b, t.verb + (45 if told else 18))
                and not toks[k].label
                and toks[k].text not in ".;"
            ):
                k += 1
            if (
                k < b - 1
                and toks[k].label
                and (toks[k - 1].text in ":—" or self._low(k - 1) == "to")
            ):
                v = self._skip(k + 1, b, [])
                v += self._low(v) == "to"  # "take all steps in order— (a) to prevent"
                if options and self._low(v) not in lx.LIST_VERBS and not self._with_object(v, b):
                    return
                sure = told or self._low(v - 1) == "to"
                if v < b and (sure or (self._low(v) in lx.ACTION_VERBS and not toks[v].cap)):
                    if options and opening < k - 1:
                        t.mid.append((opening, k - 1))
                    t.list_next, t.verb = True, k

    def _shared_object(self, prev: Draft, s: Subject) -> bool:
        """Keep the officer in 'appoint an officer who shall deliver the report'."""
        return (
            s.a == prev.trig.verb + 1
            and s.b > s.a + 1
            and s.b <= prev.end
            and self._low(s.b - 1) in ("who", "which", "that")
            and (s.person or s.relative)
            and not s.inherited
            and not prev.spread
            and self._low(s.b - 2) not in (",", "and", "or", "but")
        )

    def _object_description(self, prev: Draft, start: int, end: int) -> bool:
        """Keep 'supply the information as the Buyer may require' in the first duty."""
        if (
            start != prev.trig.verb + 1
            or prev.trig.passive
            or self._low(start) not in lx.DETERMINERS
        ):
            return False
        for k in range(start, end):
            if self._low(k) in ("as", "that", "which", "who", "whose", "whom"):
                return True
            if self._low(k) in lx.MODALS or self.toks[k].text in (";", ":", "§"):
                return False
        return False

    def _dependent_item(self, opening: int, s: Subject) -> bool:
        """Recognise alternatives in a question and descriptions of a thing in a list."""
        head = opening - 1
        if self._low(head) in (":", "—", "\u2013", "-"):
            head -= 1
        # "Decide whether (a) A must pay or (b) B must ship" imposes neither outcome.
        if self._low(head) == "whether":
            return True
        # In "records that: (a) are ... (b) must ...", the records are the subject.
        return (
            s.inherited
            and self._low(head) in ("that", "which")
            and self._low(head - 1) in lx.THING_NOUNS
        )

    def _listed_conditions(self, its: list[Item], a: int) -> set[int]:
        """Return the tokens that state a condition in a list like "If (A) ..., or (B) ...,"."""
        found: set[int] = set()
        opened: dict[int, bool] = {}
        for x in its:
            if x.group not in opened:
                before = self._low(x.start - 1) if x.start > a else ""
                opened[x.group] = before in ("if", "when", "unless", "whenever")
            if opened[x.group]:
                for q in range(x.start + 1, x.end):
                    if self.toks[q].text == "," or q in found:
                        break
                    found.add(q)
        return found

    def _clause_back(self, c: int, lo: int) -> int:
        """Keep "and if no notice is given," or "as follows: By May 1, 2028," with its clause."""
        for _ in range(3):
            if c - 1 <= lo or not self._comma(c - 1):
                return c
            for p in range(c - 2, lo, -1):
                conj = self._low(p) in ("and", "or", "but")
                if self._comma(p) or self.toks[p].text == ":" or conj:
                    if cue_at(self.toks, p + 1, c):
                        c = p
                        break
                    if self.toks[p].text == ",":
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
            for start, end in prev.trig.mid:
                if s.b <= start < end <= prev.trig.a:
                    # “The parts, except the seals, shall … and shall …”
                    out.extend(p for p in phrases(toks, start, end, True) if p.kind == "exception")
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
                        and not (p.cue == "provided that" and self._has_finite(p.a + 2, p.b))
                    )
                ]
        return [self._until_next_rule(p, prev) for p in out]

    def _until_next_rule(self, p: Phrase, prev: Draft | None) -> Phrase:
        """End "If it rains" before "the Umpire shall cover the pitch, and the Players must"."""
        if (
            prev
            and prev.subj
            and p.kind == "condition"
            and p.a + 1 < prev.subj.a <= prev.trig.a < p.b
        ):
            return replace(p, b=prev.subj.a)
        return p

    def _left_edge(self, t: Trigger, a: int, prev: Draft | None) -> int:
        lo = self._left_edge_at(t.a, a)
        if prev is not None and prev.trig.verb + 1 > lo and prev.trig.verb < t.a:
            lo = prev.trig.verb + 1 if not prev.trig.list_next else max(lo, prev.trig.b)
        return lo

    def _left_edge_at(self, i: int, a: int) -> int:
        """Find the start of the sentence or semicolon-separated part that holds ``i``."""
        depth = 0
        k = i
        a = max(a, i - LEFT)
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
        end = min(b, item.end if item else b, t.verb + RIGHT)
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
            if (
                tok.text == ","
                and t.passive
                and depth == 0
                and self._low(k - 1) in WITHHELD
                and any(self._low(q) == "which" for q in range(max(0, t.a - 6), t.a))
            ):
                after = k + 1 + (self._low(k + 1) in ("and", "or", "nor"))
                if self._low(after) not in WITHHELD:
                    return k  # "with consent, which shall not be withheld, | a shed"
            if not listing and k > t.verb and self._new_matter(k, item):
                return k
            if tok.low == "failing" and self._low(k + 1) in ("which", "that"):
                return k
            if (
                t.rule == "entitle"
                and t.kind == "prohibition"
                and not t.negative
                and not depth
                and tok.low in ("and/or", "nor", "or")
                and self._low(k + 1) in ("prevent", "preclude", "prohibit", "restrict")
                and any(self._low(j) == "from" for j in range(k + 3, min(end, k + 12)))
            ):
                return k  # "Neither provision shall entitle A to act nor prevent B from ..."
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
            if (
                tok.text == ";"
                and depth == 0
                and not (
                    t.kind == "prohibition"
                    and self._low(k + 1) == "provided"
                    and "however" in rest_of(self.toks, k + 1)
                )
                and not (listing and self._list_goes_on(k, end))
                and not (t.rule == "promise" and self._promise_goes_on(k, end))
            ):
                return k
            k += 1
        return end

    def _new_matter(self, k: int, item: Item | None) -> bool:
        """Return whether a heading, a numbered title or a signature line begins here."""
        toks = self.toks
        if "\n" in toks[k].gap and toks[k].text[0] == "*" and ends_sentence(toks, k):
            return True
        if "\n" not in toks[k].gap or not toks[k].text[:1].isalnum():
            return False
        e = k + 1
        while e < len(toks) and "\n" not in toks[e].gap and e - k < _LINE:
            e += 1
        if e - k >= _LINE:
            return False
        line = toks[k:e]
        words = [t for t in line if t.word and t.text[0].isalpha()]
        if toks[k].low in PARTS and toks[k].cap and len(line) > 1 and line[1].text[0].isdigit():
            return len(line) == 2 or line[2].low == "of"  # "Schedule 2", "Page 3 of 9"
        if words and all(t.text.isupper() for t in words) and not toks[k - 1].text.isupper():
            return sum(len(t.text) for t in words) > _SHORT_TITLE
        if toks[k].low in ("signed", "executed") and self._low(k + 1) in ("at", "on", "by", "this"):
            return True
        return bool(
            item is None
            and toks[k].text[0].isdigit()
            and words
            and all(t.cap or t.low in lx.PREPOSITIONS | lx.CONJ | lx.DETERMINERS for t in words)
            and line[-1].text not in ".;,:"
            and e < len(toks)
            and toks[e].cap
        )

    def _list_goes_on(self, k: int, end: int) -> bool:
        n = k + 1
        while n < end and self._low(n) in ("and", "or"):
            n += 1
        return n < end and self.toks[n].label is not None

    def _norm(
        self, d: Draft, count: int, last: tuple[int, int] | None
    ) -> tuple[list[Norm], tuple[int, int] | None]:
        if d.trig.rule == "activity":
            # Keep any location or exception after the rule in the full quote.
            # Only the activity itself belongs in the action span.
            d.fronted.extend(phrases(self.toks, d.trig.b, d.end))
            norm = self._build(d, count, d.kind, d.act, d.act, d.trig.a, None, d.label)
            end = self._span(d.trig.a, max(d.trig.b, d.end)).end
            return [replace(norm, span=self._quote(norm.span.start, end))], last
        resolved = None
        if d.bearer and self._low(d.bearer[0]) in ("it", "they", "he", "she", "such"):
            ref = (
                d.subj.promisor
                if d.subj and d.subj.promisor and d.subj.promisor != d.bearer
                else self._supposed_person(d) or last
            )
            if self._low(d.bearer[0]) == "such" and self._low(d.bearer[1] - 1) not in (
                "party",
                "parties",
            ):
                ref = None
            if self._low(d.bearer[0]) in ("it", "he", "she") and ref is last:
                ref = self._pointed_at(d.bearer[0], last)
            resolved = self._whose_promise(d.bearer[0]) or (
                self._span(self._below_heading(*ref), ref[1]) if ref else None
            )
        elif d.bearer:
            last = d.bearer
        out: list[Norm] = []
        if d.spread:
            for it in d.spread:
                if d.trig.rule == "exempt-objects":
                    out.append(self._exempt_object(d, it, count + len(out), resolved))
                    continue
                start = it.start + 1
                end = it.end
                mid: list[tuple[int, int]] = []
                verb, neg = self._list_action(start, end, mid)
                if verb >= end or not self.toks[verb].word:
                    continue
                # The finite verb inside "If the goods are damaged, ..." says
                # nothing about whether the item supplies its own subject.
                if self._own_clause(verb if mid else start, end):
                    continue
                act = verb
                if self._low(verb) == "be" and verb + 1 < end:
                    verb += 1
                neg = neg or (
                    verb + 1 < end
                    and self._low(verb + 1) == "no"
                    and not cue_at(self.toks, verb + 1, end)
                )
                label = self.toks[it.start].text
                first = Action(verb, end, neg, mid=tuple(mid), act=act)
                for part in self._actions(first, listed=True):
                    kind = d.kind
                    if part.negative and kind in ("obligation", "right"):
                        kind = FLIP[kind]
                    item = d
                    v, stop = part.verb, part.end
                    if part.mid or part.negative_words:
                        a, b = part.negative_words or (d.trig.a, d.trig.b)
                        trig = replace(d.trig, a=a, b=b, mid=[*d.trig.mid, *part.mid])
                        item = replace(d, trig=trig)
                    out.append(
                        self._build(
                            item, count + len(out), kind, v, part.start, stop, resolved, label
                        )
                    )
            if d.trig.rule != "exempt-objects":
                self._share_ending(d.spread, out)
        else:
            for item in self._joined(d):
                n = count + len(out)
                out.append(
                    self._build(
                        item, n, item.kind, item.trig.verb, item.act, item.end, resolved, item.label
                    )
                )
        return out, last

    def _supposed_person(self, d: Draft) -> tuple[int, int] | None:
        """Find the member in "If a member is ill, they may send a deputy"."""
        if not d.bearer or self._low(d.bearer[0]) != "they":
            return None
        for p in d.fronted:
            k = p.a + 1
            if p.kind == "condition" and self._low(k) in ("a", "an", "any", "each", "the"):
                e = self.people.full_phrase(k, p.b)
                if e and e < p.b:
                    return k, e
        return None

    def _exempt_object(self, d: Draft, it: Item, n: int, resolved: Span | None) -> Norm:
        """Stop before a separate clause, keeping an item's own exclusions with it."""
        a, b = it.start + 1, it.end
        cut = next((j for j in range(a + 1, b) if self._low(j) == ";"), b)
        if any(self._low(k) in lx.MODALS for k in range(cut + 1, b)):
            b = cut
        # In "parts damaged by use" the object is parts, not use.
        head = next(
            (
                k
                for k in range(a + 1, min(a + 14, b - 1))
                if (self._participle(k) and self._low(k + 1) in lx.PREPOSITIONS)
                or (self._low(k) == "other" and self._low(k + 1) == "than")
            ),
            b,
        )
        # In “cracked, chipped or broken panes” all three words modify panes.
        first = a
        while first + 2 < head and self._participle(first):
            k = first + 1
            k += self._low(k) == ","
            k += self._low(k) in ("and", "or")
            if k == first + 1 or k + 1 >= head or not self._participle(k):
                break
            first = k
        noun = self._noun_action(replace(d.trig, b=first), head)
        verb = noun.verb if noun else a
        return self._build(d, n, d.kind, verb, a, b, resolved, self.toks[it.start].text)

    def _object_modifiers(self, a: int, b: int) -> list[Phrase]:
        """Keep 'other than the immediately previous version' as a single exception."""
        for i in range(a, b - 2):
            if self._low(i) != "other" or self._low(i + 1) != "than":
                continue
            stop = b
            for j in range(i + 3, b):
                # “use other than as specified, or other damage” resumes the object.
                if self._low(i + 2) == "as" and self._low(j) == "," and self._low(j + 1) == "or":
                    stop = j
                    break
                if self._low(j) in {"if", "unless", "provided", "except"}:
                    stop = j
                    break
            return [
                *phrases(self.toks, a, i),
                Phrase("exception", i, stop, "other than"),
                *phrases(self.toks, stop, b),
            ]
        return phrases(self.toks, a, b)

    def _share_ending(self, spread: list[Item], out: list[Norm]) -> None:
        """Give each item the ending of "shall not (a) settle or (b) admit it without consent"."""
        if len(out) < 2 or len(out) != len(spread) or not out[-1].exceptions:
            return
        words = self.toks[spread[0].start : spread[-1].end]
        if any(t.text == ";" or (t.label and "\n" in t.gap) for t in words):
            return
        shared = tuple(x for x in out[-1].exceptions if x.start > out[-1].verb.end)
        for n, norm in enumerate(out[:-1]):
            if shared and not any(x.start > norm.verb.end for x in norm.exceptions):
                hi = max(norm.span.end, shared[-1].end)
                span = Span(norm.span.start, hi, self.text[norm.span.start : hi])
                out[n] = replace(norm, span=span, exceptions=norm.exceptions + shared)

    def _share_with_first(self, norms: list[Norm], second: Norm) -> None:
        """Give both bans the ending of "shall not be sold, nor shall it be let without consent"."""
        first = norms[-1]
        after = tuple(x for x in second.exceptions if x.start > second.verb.end)
        between = self.text[first.action.end : second.trigger.start]
        if (
            after
            and first.kind == "prohibition"
            and not first.exceptions
            and second.trigger.text.lower().startswith("nor")
            and not between.strip(" ,\n")
        ):
            span = self._quote(first.span.start, max(first.span.end, after[-1].end))
            norms[-1] = replace(first, span=span, exceptions=after)

    def _joined(self, d: Draft) -> Iterator[Draft]:
        """Split joined promises once, keeping the opening and the local negative distinct."""
        t = d.trig
        ban = d.kind == "prohibition"
        parts: Iterable[Action]
        modal = t.rule == "modal" and (
            t.verb == t.b or (t.verb == t.b + 1 and self._low(t.b) == "also")
        )
        right = t.rule == "have-right" and d.kind == "right" and self._low(t.b - 1) == "to"
        if (modal or right) and d.bearer and d.kind in ("obligation", "right") and not t.negative:
            parts = self._modal_actions(
                t.verb, d.end, allow_ban=d.kind == "obligation", repeat_to=right
            )
            if not parts:
                yield d
                return
        elif (d.kind == "obligation" and self._low(t.b - 1) == "to") or (
            ban and t.rule == "promise"
        ):
            parallel = (
                self._modal_actions(t.verb, d.end, allow_ban=False)
                if t.rule == "promise" and not ban and d.bearer
                else []
            )
            parts = parallel or self._actions(Action(t.verb, d.end, ban), listed=False)
        else:
            yield d
            return
        for part in parts:
            if part.verb == t.verb:
                yield d if part.end == d.end else replace(d, end=part.end)
                continue
            # "agrees, if asked, to promptly pay and to insure" shares the
            # condition before "to", while "promptly" modifies only "pay".
            mid = [p for p in t.mid if p[0] < t.b]
            mid.extend(part.mid)
            kind: NormKind = "prohibition" if part.negative else ("obligation" if ban else d.kind)
            a, b = part.negative_words or (t.a, t.a + 1 if ban else t.b)
            rule = "promise-not" if part.negative and t.rule != "modal" else t.rule
            trig = replace(t, a=a, b=b, kind=kind, verb=part.verb, rule=rule, mid=mid)
            yield replace(d, trig=trig, kind=kind, act=part.start, end=part.end)

    def _named_before(self, i: int) -> tuple[int, int] | None:
        """Find who "it" is in "If the University receives a request, it shall"."""
        k = i - 1
        while k > 0 and not ends_sentence(self.toks, k) and i - k < 60:
            k -= 1
        for s in range(i - 2, k, -1):
            if self.toks[s].low in SAYING and self._low(s + 1) == "that":
                for q in range(max(k, s - 8), s):
                    e = self.people.full_phrase(q, s)
                    if e == s and self.toks[q].low not in lx.PRONOUNS:
                        return q, e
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
        k += ends_sentence(self.toks, k)
        e = self.people.full_phrase(k, i)
        if e is not None and self._low(k) not in lx.PRONOUNS and self._low(e) in lx.BE_FORMS:
            return k, e  # "The Buyer was offered the Shares, and it shall"
        return None

    def _pointed_at(self, it: int, last: tuple[int, int] | None) -> tuple[int, int] | None:
        """Return whom "it" means: a name just before, or the last person bound."""
        sure = last and self.people.full_phrase(*last) == last[1]
        named = self._named_before(it)
        if last and sure and (named is None or self._only_aside(last, named, it)):
            return last
        return named

    def _only_aside(self, last: tuple[int, int], ref: tuple[int, int], it: int) -> bool:
        """Prefer the Buyer in "The Buyer shall wait until the Seller signs. It shall ..."."""
        return (
            last[1] < ref[0]
            and ends_sentence(self.toks, it)
            and self._low(ref[0] - 1) in lx.SUBORDINATORS
            and not any(ends_sentence(self.toks, k) for k in range(last[1], ref[0]))
        )

    def _own_clause(self, a: int, b: int) -> bool:
        own = {"shall", "will", "must", "does", "do", "is", "are", "has"}
        for k in range(a + 1, min(b, a + 8)):
            if self._low(k) not in own:
                continue
            if (
                self._low(k) == "has"
                and self._low(k - 1) in lx.PRONOUNS
                and self._low(a) in lx.ACTION_VERBS
                and self._low(a + 1) in lx.DETERMINERS
            ):
                continue  # “Exercise any rights it has” is one instruction.
            return self._starts_np(a)
        return False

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
        if not toks[verb].word:
            # "(and the Supplier shall have no liability for)," says nothing after the trigger
            verb = act = self._last_word(d.trig.a, verb)
            end = act + 1
        k = act - 1
        while k > d.trig.a and is_adverb(toks[k]):
            k -= 1
        if k > d.trig.a and toks[k].low == "be":
            act = k - (kind == "prohibition" and self._low(k - 1) in NARROWING)
            # "may not | be sold", "shall not | unreasonably be withheld"
        found = list(d.fronted) + [Phrase("timing", x, y, "") for x, y in d.trig.times]
        if d.trig.rule == "breach-exclusion" and d.subj:
            # Keep the act with this exclusion so later duties do not inherit it.
            found.append(Phrase("condition", d.subj.a, d.subj.b, ""))
        for a, b in d.trig.mid:
            found += phrases(toks, a, b, True)
        if d.trig.rule == "exempt-objects":
            inside = self._object_modifiers(verb + 1, end)
        else:
            inside = phrases(toks, max(verb + 1, act), end) if verb + 1 < end else []
        if d.carved and d.carved[1] > d.carved[0]:
            inside = [p for p in inside if p.a < d.carved[0]]
            inside.append(Phrase("exception", *d.carved, "except"))
        found = [p for p in (*found, *inside) if p.b > p.a]
        stop = self._without_tail(inside, verb, act, end)
        action = self._span(act, max(stop, verb + 1))
        groups: dict[str, list[Span]] = {"condition": [], "exception": [], "timing": []}
        for p in found:
            if p.kind in groups:
                sp = self._span(p.a, p.b)
                if sp not in groups[p.kind]:
                    groups[p.kind].append(sp)
        trigger = self._span(d.trig.a, max(d.trig.b, d.trig.a + 1))
        if (
            label
            and kind == "obligation"
            and d.bearer
            and self._low(d.trig.a) in lx.PROMISE_VERBS
            and (choice := self._own_choice(d.bearer, act))
        ):
            kind = "right"
            trigger = self._span(*choice)
            groups["condition"] = [s for s in groups["condition"] if s.start != trigger.start]
        bearer = self._span(*d.bearer) if d.bearer else None
        about = self._about(d.subj) if d.subj and d.subj.b > d.subj.a else None
        counter = (
            [self._span(*c) for c in d.counter]
            if d.counter
            else self._counterparties(verb, max(stop, verb + 1), bearer)
        )
        if not d.counter:
            for phrase in found:
                if place := notice_recipient(toks, phrase):
                    self._notice_to(place, counter, bearer)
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
            span=self._quote(lo, hi),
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

    def _last_word(self, a: int, b: int) -> int:
        """Return the last word that can stand alone: "liability" in "no liability for"."""
        words = [k for k in range(a, b) if self.toks[k].word]
        firm = [k for k in words if self._low(k) not in DANGLING]
        return (firm or words or [a])[-1]

    def _without_tail(self, inside: list[Phrase], verb: int, act: int, end: int) -> int:
        """Return where the action stops once conditions and timing after it are cut off."""
        toks, stop = self.toks, end
        several_times = sum(p.kind == "timing" for p in inside) >= 2
        for p in reversed([p for p in inside if p.kind != "override"]):
            if p.kind == "timing" and p.a > verb and toks[p.a - 1].low == "only":
                continue  # 'enter only on the day of inspection' needs the restriction
            tail = p.b
            while (
                tail < stop
                and (not toks[tail].word or toks[tail].low in ("and", "or"))
                and not toks[tail].label
            ):
                tail += 1
            if p.a > verb and (tail >= stop or (p.cue in STARTS_TAIL and p.a > act + 1)):
                stop = p.a
                if stop > verb + 1 and toks[stop - 1].text == "(" and self._low(p.b) == ")":
                    stop -= 1  # Remove the opener with “(except ...)”.
                if several_times and stop > verb + 1 and toks[stop - 1].label:
                    stop -= 1  # 'or (b) if no time is specified, within four weeks'
                    either = stop - 1 - (toks[stop - 1].text in (":", "—", "\u2013", "-"))
                    if either > verb and toks[either].low == "either":
                        stop = either
        if stop - 2 > verb and [self._low(k) for k in (stop - 2, stop - 1)] == ["save", "and"]:
            return stop - 2  # "save and except"
        return stop

    def _about(self, s: Subject) -> Span:
        """Return the subject without an earlier verb: "The Note has not been registered and"."""
        for k in range(s.a + 1, s.b):
            low = self._low(k)
            if low in lx.RELATIVES or low in lx.DETERMINERS:
                break
            if low in ("has", "have", "had", "is", "are", "was", "were"):
                return self._span(s.a, k)
        return self._span(s.a, s.b)

    def _notice_to(self, place: tuple[int, int], counter: list[Span], bearer: Span | None) -> None:
        """Keep a named recipient when a notice period is split from the action."""
        start, end = place
        if self._low(end - 1) == ",":
            end -= 1  # "Upon written notice to the Tenant, the Landlord may ..."
        named = []
        while start < end and (k := self._counter_end(start, end)):
            named.append(self._span(start, k))
            if k == end or self._low(k) in ("(", "of", "in", "under", "at", "for"):
                break
            if self._low(k) != "and" or len(named) >= 4:
                return  # a choice of recipients or an unfinished list
            start = k + 1 + (self._low(k + 1) == "to")
        else:
            return
        known = {s.text.casefold().removeprefix("the ") for s in [bearer, *counter] if s}
        for span in named:
            name = span.text.casefold().removeprefix("the ")
            if name not in known:
                counter.append(span)
                known.add(name)

    def _counter_end(self, k: int, end: int) -> int | None:
        """Return the end of a possible counterparty starting here."""
        toks, t = self.toks, self.toks[k]
        if t.low in {"that", "engineer", "it", "they", "you"} | lx.NEG_DETERMINERS:
            return None
        if t.low == "each" and (k + 1 >= end or self._low(k + 1) not in lx.PERSON_NOUNS):
            return None
        if t.low in lx.MONTHS:
            return self.people.company_end(k, end)  # “to June & Coates Ltd”, never “to June”
        e = self.people.phrase(k, end)
        if e is None and self._name_like(k, k + 1) and not (k + 1 < end and toks[k + 1].cap):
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
        if e is None or toks[e - 1].low.endswith("'s"):
            return None
        return self._more_people(e, end) if toks[e - 1].low in lx.PERSON_NOUNS else e

    def _directed_to(self, verb: int, k: int, found: int) -> bool:
        """Check what 'to' introduces before treating a name as the recipient."""
        word = self._low(k - 2)
        if word in _INDIRECT:
            return False
        if word in ("election", "appointment") and self._low(k - 3) == "for":
            return False  # "nominate a candidate for election to the Board"
        if word in ("due", "owed"):
            # "Pay the sums due to X", unlike "report the sums due to X"
            # or "pay Y an amount due to X".
            return (
                found < 0
                and self._low(verb) in ("pay", "remit", "repay", "paid", "remitted", "repaid")
                and 4 <= k - verb <= 10
                and self._low(k - 3) in _SUMS
                and all(t.low in _SUM_WORDS for t in self.toks[verb + 1 : k - 3])
            )
        if word in ("available", "accessible"):
            # "Make records available to X", unlike "destroy records available to X".
            if k - 3 > verb and self._low(k - 3) in ("make", "made"):
                return self._low(k - 4) in ("and", "or", "to")
            return (
                self._low(verb) in ("make", "made")
                and k - verb <= 12
                and all(t.low not in _NOT_MADE_AVAILABLE for t in self.toks[verb + 1 : k - 2])
            )
        return True

    def _question_end(self, k: int, end: int) -> int:
        """Pass over the question in "notify A whether to pay B", keeping a later act."""
        start = k + 1
        if self._low(start) == "or" and self._low(start + 1) == "not":
            start += 2
        if start >= end or self._low(k - 1) == "(":
            return k + 1
        # "Report losses, whether to A or to B" still names A and B.
        if self._low(start) == "to":
            if start + 1 < end and self._starts_np(start + 1) and not self._base_verb(start + 1):
                return k + 1
        elif self._low(start) not in (":", "—") and not self.toks[start].label:
            for j in range(start, min(end, start + 12)):
                if (
                    self._low(j) in lx.MODALS
                    or self._participle(j)
                    or self._low(j) in ("is", "are", "was", "were", "has", "have", "had")
                ):
                    break
                if self._comma(j):
                    return k + 1
            else:
                return k + 1
        for j in range(start + 1, end - 1):
            if self._comma(j) and self._comma(k - 1):
                return j + 1  # "disclose records, whether or not X is true, to A"
            if self._low(j) in ("and", "but"):
                if self._low(j + 1) == "then":
                    return j + 2
                if self._comma(j - 1) and self._base_verb(j + 1):
                    return j + 1
        return end

    def _counterparties(self, verb: int, end: int, bearer: Span | None) -> list[Span]:
        toks = self.toks
        out: list[Span] = []
        found = -9
        k = verb + 1
        while k < min(end, verb + 60):
            t = toks[k]
            if bearer and bearer.start <= t.start < bearer.end:
                k += 1  # A word inside the agent's name cannot be a separate recipient.
                continue
            if t.low == "whether" and toks[verb].low in _QUESTIONS:
                k = self._question_end(k, min(end, verb + 60))
                continue
            before, prior = toks[k - 1].low, self._low(k - 2)
            direct = (
                (k == verb + 1 and toks[verb].low not in lx.NOT_DIRECT)
                or (k == found + 1 and before in ("and", "or", ","))
                or (k == found + 2 and prior == "," and before == "and")
                or before in lx.GERUNDS
                or (
                    before in ("bind", "represent", "obligate", "compensate")
                    and prior in ("and", "or", "nor", "and/or", "otherwise", "to", ",")
                )
                or (
                    before in lx.ACTION_VERBS
                    and before not in ("order", "name", "record", "report", "support", "act")
                    and before not in lx.NOT_DIRECT
                )
            )
            if (
                direct
                or (before == "to" and self._directed_to(verb, k, found))
                or before in ("against", "with", "upon", "harmless")
                or (before == "of" and prior in ("benefit", "behalf"))
                or (before == "for" and self._for_whom(verb))
            ) and t.word:
                if t.low == "each" and self._low(k + 1) == "other":
                    out.append(self._span(k, k + 2))
                    found = k = k + 2
                    continue
                if (e := self._counter_end(k, end)) and self._describes(k, e, end):
                    k = e
                    continue
                if e:
                    after = self._low(e) if e < end else ""
                    if (
                        (before == "against" and after in _CLAIMS)
                        or (k == found + 2 and prior == "," and after in lx.MODALS)
                        or (
                            self._low(e - 1) in ("administration", "service", "processing")
                            and after in ("fee", "fees", "charge", "charges")
                        )
                        or (
                            before == "to"
                            and prior in ("due", "owed")
                            and (
                                after.endswith("ing")
                                or after in lx.BE_FORMS | lx.MODALS
                                or after in ("has", "have", "failure", "breach", "default", "delay")
                            )
                        )
                    ):
                        k = e
                        continue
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

    def _describes(self, k: int, e: int, end: int) -> bool:
        """Return whether "bank" only describes a noun in "bank details", or is a currency."""
        toks = self.toks
        if e != k + 1 or e >= end:
            return False
        n = toks[e]
        if toks[k].text in CURRENCIES or (toks[k].text == "US" and n.text == "$"):
            return n.text[0].isdigit() or n.text == "$"
        return (
            not toks[k].cap
            and not toks[k].low.endswith("s")
            and toks[k].low in lx.PERSON_NOUNS
            and n.word
            and not n.cap
            and n.text[0].isalpha()
            and n.low not in ("harmless", "liable", "responsible", "free")
            and n.low
            not in lx.PREPOSITIONS
            | lx.DETERMINERS
            | lx.CONJ
            | lx.MODALS
            | lx.RELATIVES
            | lx.PRONOUNS
            | lx.SUBORDINATORS
            | lx.ADVERBS
            and not is_adverb(n)
            and not cue_at(toks, e, end)
            and not self._participle(e)
        )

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
        meaning = any(  # "Failure to return the form will mean that the grant is withdrawn"
            self._low(i) == "mean" and self._low(i + 1) == "that" and self._failure(a, a + 2)
            for i in range(a, b)
        )
        verb = next(
            (
                i
                for i in range(a, b)
                if (self._low(i) in lx.EFFECTS or (meaning and self._low(i) == "mean"))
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
            self._low(q) in ("waiver", "waive", "represents", "means", "warrants", "conflict")
            or (self._low(q) == "mean" and not meaning)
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
            span=self._quote(lo, hi),
            cue=c,
            effect=e,
            condition=w,
            confidence=score,
        )
