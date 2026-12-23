# SPDX-License-Identifier: MIT
"""Decide whether a clause is a rule about conduct, and of which kind."""

from __future__ import annotations

from . import lexicon as lx
from .base import TextReader
from .model import NormKind
from .phrases import cue_at
from .records import Subject, Trigger


class JudgeReader(TextReader):
    """Separates rules from definitions, facts and predictions."""

    def _judge(  # noqa: PLR0915
        self, t: Trigger, s: Subject, b: int, d_counter: list[tuple[int, int]]
    ) -> tuple[NormKind, tuple[int, int] | None, float] | None:
        """Is this a rule about conduct? If so: its kind, who is bound, and how sure."""
        if s.b <= s.a:
            return None
        kind = t.kind
        verb = self._low(t.verb)
        if verb in ("include", "mean", "refer") and any(
            self._low(q) in lx.READING_NOUNS for q in range(s.a, s.b)
        ):
            return None  # "Any reference to the Buyer shall include its successors"
        neg = s.negative
        if not s.person and not s.relative and self._name_like(s.a, s.b):
            s.person = True
        if (
            not s.person
            and verb in lx.ONLY_PEOPLE
            and not s.relative
            and not t.passive
            and self.toks[s.b - 1].cap
        ):
            s.person = True
        if not s.person and not s.relative and not t.passive and not t.soft and self._acts(s, verb):
            s.person = True
        if s.person and not s.relative:
            self._trim(s)
        if neg and not t.negative:
            if (
                (t.rule.startswith("be-") and t.rule[3:] in lx.BE_DUTY)
                or t.rule == "be-liable"
                or (t.rule.startswith("have-") and t.rule[5:] in lx.HAVE_DUTY)
            ):
                kind = "exemption" if kind == "obligation" else kind
            elif kind in ("obligation", "right"):
                kind = "prohibition"
        bearer = (s.a, s.b) if s.person else None
        if (
            kind == "prohibition"
            and verb == "in"
            and self._low(t.verb + 1) in ("breach", "default")
        ):
            kind = "exemption"  # "shall not be in breach if ..."
        special = not t.rule.startswith("modal")
        if t.rule == "promise-not" and (not s.inherited or verb in ("exceed", "be")):
            return None
        if special and not t.modal and self._warranty(s.a, t.a):
            return None
        score = 0.95 if s.person else 0.75
        if self._low(s.a) == "nothing":
            return None if t.rule != "nothing" else (kind, t.grantee, 0.85)
        if s.relative and not (t.negative or t.passive or s.person or s.b - s.a > 1):
            return None
        if t.list_next:
            return (
                (kind, bearer or s.promisor, score)
                if (s.person or t.passive or s.promisor or verb)
                else None
            )
        if special:
            if not s.person:
                if self._low(s.a) == "it" or t.rule in ("promise", "reserve", "be-to"):
                    return None
                if (
                    t.kind in ("obligation", "exemption", "right")
                    and self.toks[s.a].cap
                    and self._low(s.a) not in lx.DETERMINERS
                    and self._low(s.b - 1) not in lx.THING_NOUNS
                    and self.toks[s.b - 1].cap
                ):
                    return kind, (s.a, s.b), 0.6
                if t.rule in ("be-required", "be-entitled") and s.promisor is None and t.modal:
                    return kind, None, 0.5
                return None
            return kind, bearer, score
        if verb in ("held", "deemed") and self._low(t.verb + 1) in (
            "to",
            "invalid",
            "void",
            "unenforceable",
            "illegal",
            "by",
        ):
            return None
        if t.passive and t.modal == "can" and not t.negative:
            return None
        if s.person and not t.passive and not t.soft and kind == "obligation" and t.verb + 1 < b:
            if self._low(t.verb + 1) == "no" and self._low(t.verb + 2) not in (
                "less",
                "more",
                "later",
                "fewer",
            ):
                kind = "prohibition"
            elif verb == "receive" and t.modal in ("shall", "will"):
                kind = "right"
        happens = ("incurred", "suffered", "sustained", "arise", "occur", "result", "happen")
        if t.modal in ("may", "can") and verb in happens and not t.negative and not neg:
            return None  # "expenses that may be incurred by the Buyer"
        if verb == "operate" and self._low(t.verb + 1) in ("to", "as"):
            return None  # "delay shall operate to extend the Term"
        if t.passive:
            by = self._by_agent(t.verb, b) if verb not in ("received", "affected") else None
            if (
                verb in ("renewed", "deleted", "replaced", "amended", "extended", "terminated")
                and t.modal in ("shall", "will")
                and not t.negative
                and not neg
                and not by
            ):
                return None
            if verb in lx.EFFECT_PARTICIPLES or (verb in ("based", "located") and not by):
                return None
            if by:
                return kind, by, 0.85
            if s.person and s.promisor is None:
                if verb in (
                    "paid",
                    "reimbursed",
                    "compensated",
                    "given",
                    "provided",
                    "notified",
                    "informed",
                    "indemnified",
                    "invoiced",
                    "billed",
                    "charged",
                    "furnished",
                    "credited",
                    "issued",
                ):
                    if not d_counter:
                        d_counter.append((s.a, s.b))
                    return kind, None, 0.7
                return kind, None, 0.6
            if (
                t.modal in ("may", "can")
                and verb
                in ("required", "incurred", "used", "found", "caused", "made", "due", "needed")
                and not t.negative
                and not neg
            ):
                return None if verb not in {"used", "made"} else (kind, s.promisor, 0.6)
            return kind, s.promisor, 0.75
        if t.soft:  # "shall be X"
            if t.modal in ("may", "can", "cannot"):
                return None
            if t.modal == "is" and not any(
                self._low(q)
                in (
                    "payment",
                    "payments",
                    "fee",
                    "fees",
                    "invoice",
                    "invoices",
                    "amount",
                    "amounts",
                )
                for q in range(s.a, s.b)
            ):
                return None
            if s.person:
                if kind == "exemption" and self._low(t.verb + 1) in ("breach", "default"):
                    return kind, bearer, 0.8
                if verb in ("a", "an", "the", "in", "deemed", "subject", "considered") or (
                    t.verb < len(self.toks) and self.toks[t.verb].cap
                ):
                    return None
                return kind, bearer, 0.6
            if verb in ("in",) and self._low(t.verb + 1) not in (
                "writing",
                "english",
                "the",
                "compliance",
                "accordance",
                "form",
                "a",
            ):
                return None
            if verb in ("in",) and self._low(t.verb + 1) in ("full", "effect"):
                return None
            if verb == "subject" and t.modal in ("shall", "must") and not t.negative:
                near = {self._low(q) for q in range(t.verb + 2, min(b, t.verb + 14))}
                return (
                    (kind, None, 0.5)
                    if near & {"approval", "consent", "review", "acceptance", "management", "audit"}
                    else None
                )
            if verb == "subject" or verb not in lx.BE_RULE_WORDS:
                return None
            return kind, s.promisor, 0.6
        if s.person or (s.promisor and verb in lx.ACTION_VERBS - lx.EFFECT_VERBS):
            if verb in lx.STATIVE_VERBS:
                return None
            if t.modal == "should":
                return (kind, bearer, 0.5) if verb in lx.ACTION_VERBS else None
            if verb == "have" and t.modal == "must":
                return kind, bearer, 0.7
            if verb == "have" or (
                verb == "retain"
                and any(
                    self._low(q) in ("title", "ownership", "rights", "owner")
                    for q in range(t.verb, min(b, t.verb + 7))
                )
            ):
                return None
            if (
                verb in ("survive", "terminate", "expire")
                and t.modal in ("shall", "will")
                and not s.person
            ):
                return None
            return kind, bearer or s.promisor, score if t.modal != "will" else score - 0.05
        # a thing with an active verb
        if t.modal in ("may", "can", "should"):
            return None
        if verb == "include" and t.modal == "will":
            return None
        if verb in ("exceed", "extend") and (t.negative or neg):
            if any("liabilit" in self._low(q) for q in range(s.a, s.b)):
                return "exemption", None, 0.7
            return (kind, s.promisor, 0.5) if verb == "exceed" else None
        if verb in lx.COMPLIANCE_VERBS - lx.EFFECT_VERBS and (
            not (t.negative or neg) or verb in ("bear", "permit", "contain")
        ):
            return kind, s.promisor, 0.6
        if s.promisor and verb not in lx.EFFECT_VERBS:
            return kind, s.promisor, 0.6
        return None

    def _acts(self, s: Subject, verb: str) -> bool:
        """Return whether an unknown name does what only somebody can do: "HFEA will protect"."""
        if verb not in lx.ACTION_VERBS - lx.EFFECT_VERBS - lx.COMPLIANCE_VERBS - lx.STATIVE_VERBS:
            return False
        words = [t for t in self.toks[s.a : s.b] if t.word]
        last = self.toks[s.b - 1]
        if not last.cap or any(t.low in lx.THING_NOUNS | lx.PREPOSITIONS for t in words):
            return False
        return not all(t.text.isupper() for t in self.toks[s.b : s.b + 4] if t.word)

    def _trim(self, s: Subject) -> None:
        """Cut "each Party at its own expense" to "each Party"."""
        if (
            self._low(s.a) == "each"
            and self._low(s.a + 1) in ("month", "year", "quarter", "week", "day")
            and s.b - s.a > 2
        ):
            s.a += 2
        e = self.people.full_phrase(s.a, s.b)
        if (
            e is not None
            and e < s.b
            and self._low(e) in ("at", "in", "upon", "with", "during", "within", "on")
        ):
            s.b = e

    def _warranty(self, a: int, i: int) -> bool:
        """Return whether this is inside "represents and warrants that ...", which states facts."""
        for k in range(i - 1, max(-1, i - 160), -1):
            t = self.toks[k]
            if t.low in lx.WARRANT_VERBS and self._low(k + 1) not in ("to", "a", "the", "or"):
                return True
            if t.low in lx.WARRANT_VERBS and k < a:
                return True
            if t.text == "." and self.toks[k + 1].gap and self.toks[k + 1].cap:
                return False
        return False

    def _by_agent(self, k: int, b: int) -> tuple[int, int] | None:
        for j in range(k + 1, min(b, k + 40)):
            t = self.toks[j]
            if t.text in ".;:" or t.label or t.low in lx.MODALS | lx.RELATIVES | lx.SUBORDINATORS:
                return None
            if t.low == "by":
                e = self.people.full_phrase(j + 1, b)
                if (
                    e is None
                    and self._name_like(j + 1, j + 2)
                    and not self.toks[min(j + 2, b - 1)].cap
                ):
                    e = j + 2
                p = self._low(j - 1)
                if e is None or (
                    self._participle(j - 1)
                    and j - 1 != k
                    and self._low(j - 2) not in ("and", "or", ",", "otherwise")
                ):
                    continue
                if (
                    p
                    in (
                        "signed",
                        "executed",
                        "approved",
                        "required",
                        "requested",
                        "provided",
                        "owned",
                        "designated",
                    )
                    and j - 1 != k
                ):
                    continue
                if e < b and self._low(e).endswith("ing"):  # "the Party incurring such cost"
                    while e < b and self.toks[e].text not in ".;:," and not cue_at(self.toks, e, b):
                        e += 1
                return j + 1, e
        return None
