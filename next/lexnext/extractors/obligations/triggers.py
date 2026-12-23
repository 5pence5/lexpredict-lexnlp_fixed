# SPDX-License-Identifier: MIT
"""Find the words that carry the force of a rule, such as "shall not" or "is entitled to"."""

from __future__ import annotations

from . import lexicon as lx
from .base import TextReader
from .model import NormKind
from .people import is_adverb
from .phrases import cue_at
from .records import Trigger

NEG_FRONTS = (
    ("in", "no", "event"), ("under", "no", "circumstances"), ("at", "no", "time"),
    ("in", "no", "case"),
    ("on", "no", "account"), ("in", "no", "circumstances"), ("under", "no", "circumstance"),
    ("nor",),
)  # fmt: skip
FLIP: dict[NormKind, NormKind] = {
    "obligation": "prohibition", "right": "prohibition", "prohibition": "right",
    "exemption": "obligation",
}  # fmt: skip


class TriggerReader(TextReader):
    """Reads a trigger and the verb after it."""

    def _trigger(self, i: int, b: int) -> Trigger | None:
        low = self._low(i)
        if low in lx.MODALS:
            return self._modal(i, b)
        if low in ("is", "are"):
            return self._be(i, i + 1, b, "", False)
        if low in ("has", "have") and self._low(i - 1) not in lx.MODALS | {"not", "to"}:
            return self._have(i, i + 1, b, "", False)
        if low in lx.PROMISE_VERBS:
            return self._promise(i, b)
        if low in ("reserves", "reserve", "retains", "retain"):
            for j in range(i + 1, min(b, i + 5)):
                if self._low(j) in ("right", "rights"):
                    m: list[tuple[int, int]] = []
                    q = self._skip(j + 1, b, m)
                    if self._low(q) == "to":
                        return self._done(Trigger(i, q + 1, "right", q + 1, "reserve", mid=m), b)
        if low in ("assumes", "assume") and self._low(i - 1) not in lx.MODALS | {"to", "not"}:
            for j in range(i + 1, min(b, i + 6)):
                if self._low(j) in ("responsibility", "liability", "risk") and self._low(j + 1) in (
                    "for",
                    "of",
                ):
                    return self._noun_action(Trigger(i, j + 2, "obligation", j + 2, "assume"), b)
        if low in lx.GRANT_VERBS:
            return self._grant(i, b)
        if (
            low == "not"
            and self._low(i + 1) == "to"
            and self._low(i - 1) in ("and", "or", "but", ",")
        ):
            return self._done(Trigger(i, i + 2, "prohibition", i + 2, "promise-not"), b)
        if low == "need" and self._low(i + 1) == "not":
            return self._done(Trigger(i, i + 2, "exemption", i + 2, "need-not"), b)
        if low in ("do", "does") and self._low(i + 1) == "not":
            if self._low(i + 2) in ("have", "need") and self._low(i + 3) == "to":
                return self._done(Trigger(i, i + 4, "exemption", i + 4, "need-not"), b)
        elif (
            low in ("have", "has", "need", "needs")
            and self._low(i + 1) == "to"
            and self._low(i - 1) not in lx.MODALS | {"not", "to", "and", "or"}
        ):
            return self._done(Trigger(i, i + 2, "obligation", i + 2, "have-to"), b)
        return None

    def _done(self, t: Trigger, b: int) -> Trigger | None:
        """Move from the end of the trigger to the verb."""
        if self._loose:
            return t
        if self._low(t.verb) == "not" and t.kind in ("obligation", "right"):
            t.kind, t.b, t.verb = "prohibition", t.verb + 1, t.verb + 1
        k = self._skip(t.verb, b, t.mid)
        if self._low(k) == "to" and k > t.verb:
            k = self._skip(k + 1, b, t.mid)
        if k >= b:
            return None
        if self.toks[k].text == ":" or self.toks[k].label:
            t.list_next, t.verb = True, k
            return t
        if not self.toks[k].word:
            return None
        t.verb = k
        if self._low(k) == "be" and k + 1 < b:
            v = k + 1
            while v + 1 < b and is_adverb(self.toks[v]):
                v += 1
            t.passive = self._participle(v)
            t.act, t.verb = k, v
        return t

    def _modal(self, i: int, b: int) -> Trigger | None:
        toks, low = self.toks, self._low(i)
        if low == "may" and toks[i].cap and self._low(i + 1)[:1].isdigit():
            return None
        if low in ("will", "can", "must") and self._low(i - 1) in (
            "at",
            "good",
            "free",
            "the",
            "a",
            "own",
        ):
            return None
        kind: NormKind = "right" if low in ("may", "can") else "obligation"
        k, neg = i + 1, low == "cannot"
        end = i + 1
        if low in ("shall", "will", "may") and any(
            self._low(j) == "nothing" for j in range(max(0, i - 14), i)
        ):
            return self._nothing(i, i + 1, b)
        front = self._negative_front(i)
        if front is not None:
            inv = self._inverted(i + 1, b)
            if inv is not None:
                if i - front > 4:
                    front = i
                t = self._after_modal(front, i + 1, inv[1], b, kind, low, True)
                if t:
                    t.inverted = inv
                return t
        if self._low(k) == "not" or (is_adverb(toks[min(k, b - 1)]) and self._low(k + 1) == "not"):
            neg = True
            end = k = k + 1 if self._low(k) == "not" else k + 2
        elif self._low(k) == "never":
            neg, end, k = True, k + 1, k + 1
        elif self._low(k) == ",":
            mid: list[tuple[int, int]] = []
            j = self._skip(k, b, mid)
            if self._low(j) == "not":
                t = self._after_modal(i, j + 1, j + 1, b, kind, low, True)
                if t:
                    t.mid = mid + t.mid
                return t
        elif (
            self._low(k) == "in"
            and self._low(k + 1) == "no"
            and self._low(k + 2) in ("event", "way", "case")
        ):
            neg, end, k = True, k + 3, k + 3
        return self._after_modal(i, end, k, b, "prohibition" if low == "cannot" else kind, low, neg)

    def _negative_front(self, i: int) -> int | None:
        for gap in range(26):
            if gap and (
                i - gap < 0 or self.toks[i - gap].text in ".;" or self._low(i - gap) in lx.MODALS
            ):
                return None
            for f in NEG_FRONTS:
                s = i - len(f) - gap
                if (
                    s >= 0
                    and (not gap or len(f) > 1)
                    and all(self._low(s + q) == w for q, w in enumerate(f))
                ):
                    return s
        if self._low(i + 1) in ("either", "any") and self._low(i - 1) == ",":
            return i
        return None

    def _inverted(self, k: int, b: int) -> tuple[int, int] | None:
        """Find the subject in "in no event shall Licensor be liable"."""
        e = self.people.full_phrase(k, b)
        if e is not None and e < b:
            for q in range(k + 1, e):
                if (
                    not self.toks[q].cap
                    and self._base_verb(q)
                    and self._low(q) not in lx.PERSON_NOUNS
                ):
                    return k, q
            if self.toks[e].word and self._low(e) not in lx.PREPOSITIONS | lx.RELATIVES | lx.CONJ:
                return k, e
            while e < b and self._low(e) not in ("be", "have") and not self._base_verb(e):
                e += 1
                if e - k > 25:
                    return None
            return k, e
        for j in range(k + 1, min(b, k + 14)):
            if self._low(j) in ("be", "have"):
                return k, j
        return None

    def _after_modal(
        self, a: int, end: int, k: int, b: int, kind: NormKind, modal: str, neg: bool
    ) -> Trigger | None:
        mid: list[tuple[int, int]] = []
        k = self._skip(k, b, mid)
        if k >= b:
            return None
        w = self._low(k)
        if w in ("have", "need") and self._low(k + 1) == "to":  # "will have to", "may need to"
            if kind == "right":
                return None
            t = self._done(Trigger(a, k + 2, "exemption" if neg else kind, k + 2, "have-to"), b)
        elif w == "be" or (
            w == "remain" and any(self._low(q) in lx.BE_DUTY for q in (k + 1, k + 2))
        ):
            t = self._be(a, k + 1, b, modal, neg)
        elif w == "have":
            t = self._have(a, k + 1, b, modal, neg)
            if t is None and modal == "must" and not neg:
                t = Trigger(a, end, kind, k, "modal", modal=modal)
        elif self.toks[k].text == ":" or self.toks[k].label:
            t = Trigger(a, end, kind, k, "modal-list", modal=modal, list_next=True)
            t.kind = FLIP[kind] if neg and kind != "prohibition" else kind
        elif not self.toks[k].word or w in lx.PREPOSITIONS | lx.DETERMINERS | lx.MODALS:
            return None
        elif w in lx.PROMISE_VERBS and self._low(k + 1) == "to":
            t = Trigger(a, end, kind, k, "modal")
        else:
            t = Trigger(
                a,
                end,
                FLIP[kind] if neg and kind != "prohibition" else kind,
                k,
                "modal",
                modal=modal,
            )
        if t:
            t.modal = modal
            t.negative = neg
            t.mid = mid + t.mid
            t.b = max(t.b, end)
        return t

    def _nothing(self, a: int, k: int, b: int) -> Trigger | None:
        """Read "Nothing in this clause shall require X to ..." and its relatives."""
        kinds: dict[str, NormKind] = {
            "require": "exemption", "oblige": "exemption", "obligate": "exemption",
            "prevent": "right",
            "prohibit": "right", "restrict": "right", "preclude": "right", "limit": "right",
            "bar": "right",
            "give": "prohibition", "grant": "prohibition", "permit": "prohibition",
            "allow": "prohibition",
            "entitle": "prohibition", "authorize": "prohibition",
        }  # fmt: skip
        for j in range(k, min(b, k + 12)):
            stem = self._low(j).removesuffix("ing")
            kind = next((v for w, v in kinds.items() if stem in (w, w.rstrip("e"))), None)
            if kind is None:
                continue
            e = self.people.full_phrase(j + 1, b)
            if e is None:
                return None
            for q in range(e, min(b, e + 8)):
                if self._low(q) in ("to", "from"):
                    t = Trigger(a, j + 1, kind, q + 1, "nothing", grantee=(j + 1, e))
                    return self._done(t, b)
            return None
        return None

    def _be(self, a: int, k: int, b: int, modal: str, neg: bool) -> Trigger | None:  # noqa: PLR0915
        be = k - 1
        mid: list[tuple[int, int]] = []
        if self._low(k) == "not":
            neg = True
            k += 1
        k = self._skip(k, b, mid, plain=True)
        w = self._low(k)
        n = self._low(k + 1)
        t: Trigger | None = None
        if w == "under" and n in ("no", "any", "an") and self._low(k + 2) in lx.HAVE_DUTY:
            kind: NormKind = "exemption" if neg or n == "no" else "obligation"
            to = k + 3 + (self._low(k + 3) == "to")
            t = Trigger(a, to, kind, to, "be-under-duty")
            if self._low(k + 3) != "to" or self._low(k + 2).startswith("liab"):
                t.b, t.verb = k + 1, k + 2
                t.act = k + 1
                return t
            return self._done(t, b)
        if w == "in" and n == "charge" and self._low(k + 2) == "of":
            return self._noun_action(
                Trigger(a, k + 3, "exemption" if neg else "obligation", k + 3, "be-responsible"), b
            )
        if w in ("the", "a", "an") and (
            self._low(k + 1) in lx.HAVE_DUTY or self._low(k + 2) in lx.HAVE_DUTY
        ):
            return None
        for table, kind in (
            (lx.BE_RIGHT, "right"),
            (lx.BE_DUTY, "obligation"),
            (lx.BE_BAN, "prohibition"),
            (lx.BE_RELIEF, "exemption"),
        ):
            if w not in table:
                continue
            j = k + 1
            m: list[tuple[int, int]] = []
            if self._low(j) not in ("to", "for", "from", "in", "of"):
                j = self._skip(j, b, m)
            if (
                self._low(j) in ("and", "or")
                and self._low(j + 1) in lx.BE_RIGHT | lx.BE_DUTY | lx.BE_BAN
            ):
                j += 2
            if w in ("responsible", "liable") and self._low(j) in (
                "and",
                "or",
            ):  # "responsible and liable for"
                j = next((q for q in range(j, min(b, j + 5)) if self._low(q) in ("for", "to")), j)
            link = self._low(j)
            if link not in ("to", "for", "from", "of") and not (
                link in ("by", "with") and w == "bound"
            ):
                if w in ("liable", "responsible", "accountable") and modal:
                    kd: NormKind = "exemption" if neg else "obligation"
                    return Trigger(a, k, kd, k, "be-liable", modal=modal, mid=mid)
                if w in lx.BE_RELIEF or w == "permitted":
                    break
                return (
                    None
                    if not modal
                    else Trigger(
                        a, be, "obligation", k, "modal-be", act=be, passive=True, soft=True, mid=mid
                    )
                )
            if w == "bound" and link != "to":
                return None
            kd = kind
            if neg:
                kd = "exemption" if w in lx.BE_DUTY else FLIP[kd]
            t = Trigger(a, j + 1, kd, j + 1, f"be-{w}", mid=mid + m)
            if link == "of" and w == "free":
                t.kind = "exemption"
            if link == "from" and self._low(j + 1) in lx.DETERMINERS:
                return self._noun_action(t, b)
            if link == "to" and w in ("liable", "responsible", "accountable"):
                e = self.people.full_phrase(j + 1, b)
                if e and self._low(e) == "for":
                    t.b = t.verb = e + 1
            if link in ("for", "of") or (
                link == "to" and w in ("liable", "responsible", "accountable")
            ):
                return self._noun_action(t, b)
            return self._done(t, b)
        if w == "due" and not modal and n not in ("to", "for", "under", "hereunder", ",", "."):
            return Trigger(a, k, "obligation", k, "modal-be", act=k, soft=True, modal="is", mid=mid)
        if (
            w == "to"
            and not modal
            and self.toks[min(k + 1, b - 1)].word
            and (n in lx.ACTION_VERBS or n == "be")
        ):
            return self._done(
                Trigger(a, k + 1, "prohibition" if neg else "obligation", k + 1, "be-to"), b
            )
        if not modal:
            return None
        kd = "right" if modal in ("may", "can", "cannot") else "obligation"
        if neg:
            kd = "prohibition"
        if self.toks[min(k, b - 1)].text == ":" or (k < b and self.toks[k].label):
            return Trigger(a, be, kd, k, "modal-be-list", list_next=True, passive=True, mid=mid)
        end = be if not neg else max(be, a + 1)
        passive = self._participle(k)
        return Trigger(
            a,
            end,
            kd,
            k,
            "modal-passive" if passive else "modal-be",
            act=k - 1
            if passive and neg and self._low(k - 1).endswith("ly")
            else k
            if passive or w == "due"
            else be,
            passive=passive,
            soft=not passive,
            mid=mid,
        )

    def _noun_action(self, t: Trigger, b: int) -> Trigger | None:
        """Take the head noun as the verb when the action is a thing, as in "liable for costs"."""
        k = t.b
        if k >= b:
            return None
        t.act = k
        if self.toks[k].text == ":" or self.toks[k].label:
            t.list_next, t.verb, t.act = True, k, -1
            return t
        if self._low(k).endswith("ing"):
            t.verb = k
            return t
        head = k
        for j in range(k, min(b, k + 14)):
            tok = self.toks[j]
            if j > k and (tok.low in lx.SUBORDINATORS or cue_at(self.toks, j, b)):
                break
            if (
                tok.low
                in (
                    "of",
                    "to",
                    "in",
                    "that",
                    "which",
                    "incurred",
                    "associated",
                    "and",
                    "or",
                    "and/or",
                    "for",
                    "with",
                    "arising",
                )
                or not tok.word
            ) and j > k:
                break
            head = j
        t.verb = head
        return t

    def _have(self, a: int, k: int, b: int, modal: str, neg: bool) -> Trigger | None:
        have = k - 1
        mid: list[tuple[int, int]] = []
        if self._low(k) == "had":
            return None  # "has had the opportunity to", a fact
        k = self._skip(k, b, mid)
        no = False
        for j in range(k, min(b, k + 11)):
            w = self._low(j)
            if w in ("no", "not", "neither"):
                no = True
            if not self.toks[j].word and self.toks[j].text not in ",()/":
                break
            if w == "following" or (
                not modal and (w in lx.PREPOSITIONS - {"at"} or w.endswith("ed"))
            ):
                return None
            if (
                (w in ("been", "the") and self._low(j + 1) == "meaning")
                or w in lx.RELATIVES
                or (w == "of" and self._low(j - 1) not in ("period", "days"))
            ):
                break
            if w in lx.HAVE_RIGHT or w in lx.HAVE_DUTY:
                kind: NormKind = "right" if w in lx.HAVE_RIGHT else "obligation"
                n = self._low(j + 1)
                if (
                    w in lx.HAVE_RIGHT
                    and n in lx.HAVE_RIGHT | lx.HAVE_DUTY | {"or", "and", ","}
                    and n not in ("and", "or", ",")
                ):
                    continue
                if n in ("or", "and") and self._low(j + 2) in lx.HAVE_RIGHT | lx.HAVE_DUTY:
                    continue
                if neg or no:
                    kind = "prohibition" if kind == "right" else "exemption"
                m: list[tuple[int, int]] = []
                q = self._skip(j + 1, b, m) if n not in ("to", "for", "of") else j + 1
                link = self._low(q)
                if link in ("whatsoever", "whatever"):
                    q += 1
                    link = self._low(q)
                if link == "to" and q + 1 < b and self.toks[q + 1].low not in lx.DETERMINERS:
                    return self._done(Trigger(a, q + 1, kind, q + 1, f"have-{w}", mid=mid + m), b)
                if (
                    w
                    in (
                        "time",
                        "days",
                        "period",
                        "access",
                        "ability",
                        "rights",
                        "remedies",
                        "recourse",
                    )
                    and link not in ("for",)
                    and not modal
                ):
                    return None
                if w in ("days", "period", "time"):
                    for q2 in range(j + 1, min(b, j + 22)):
                        if self._low(q2) == "to" and self._low(q2 + 1) in lx.ACTION_VERBS | {
                            "accept",
                            "indicate",
                            "exercise",
                        }:
                            return self._done(
                                Trigger(a, have + 1, "right", q2 + 1, "have-time", times=[(k, q2)]),
                                b,
                            )
                        if self.toks[q2].text in ".;":
                            break
                    return None
                if link in ("for", "of") and w in lx.HAVE_DUTY:
                    return self._noun_action(
                        Trigger(a, q + 1, kind, q + 1, f"have-{w}", mid=mid + m), b
                    )
                if ((neg or no) and w in ("right", "rights", "remedies", "recourse")) or (
                    modal in ("may", "can") and w == "access"
                ):
                    return None
                if not modal and w not in ("control", "discretion"):
                    return None
                return Trigger(a, have + 1, kind, j, f"have-{w}", act=k, mid=mid)
        return None

    def _promise(self, i: int, b: int) -> Trigger | None:
        before = self._low(i - 1)
        if before in (lx.DETERMINERS | {"to", "not", "may", "in"}) - {"each", "both", "all"}:
            return None
        mid: list[tuple[int, int]] = []
        k = i + 1
        if self._low(k) in ("and", ",") and self._low(k + 1) in lx.PROMISE_VERBS | lx.WARRANT_VERBS:
            k += 2
        j = self._skip(k, b, mid)
        neg = self._low(j) == "not"
        if neg:
            j += 1
        g = j + (self.toks[min(j, b - 1)].text == ":")
        if g + 1 < b and self.toks[g].label and self._low(g + 1) in ("to", "not"):
            return Trigger(i, i + 1, "obligation", g, "promise", list_next=True, mid=mid)
        if self._low(j) != "to":
            return None
        t = Trigger(i, j + 1, "prohibition" if neg else "obligation", j + 1, "promise", mid=mid)
        if self._low(j + 1) in lx.DETERMINERS:
            k = j + 3
            if self._low(j + 2) != "following":
                return None
            while k < min(b, j + 14) and not self.toks[k].label:
                k += 1
            if k >= b or not self.toks[k].label:
                return None
            t.verb, t.list_next = k, True
            return t
        done = self._done(t, b)
        if done and self._low(done.verb) in ("refrain", "forbear", "forebear", "abstain", "desist"):
            done.kind = FLIP[done.kind]
        return done

    def _grant(self, i: int, b: int) -> Trigger | None:
        """Read "X grants Y a licence to use Z", which gives Y a right."""
        if self._low(i - 1) in lx.MODALS | {"to", "not", "of", "the", "a", "any", "or", "only"}:
            return None
        k = i + 1
        while self._low(k) in ("to", ",", "hereby"):
            k += 1
        e = self.people.full_phrase(k, b)
        if e is None and self.toks[min(k, b - 1)].cap and self._low(k) not in lx.THING_NOUNS:
            e = k + 1
            while e < b and (
                self.toks[e].cap
                or (self.toks[e].text == "." and not self.toks[e + 1 if e + 1 < b else e].gap)
            ):
                e += 1
        if e is None:
            return None
        thing = None
        for j in range(e, min(b, e + 45)):
            if self._low(j) in lx.GRANTED_THINGS and self._low(j - 1) not in ("all", "its"):
                thing = j
                break
            if self.toks[j].text in ".;":
                return None
        if thing is None:
            return None
        start = i - 1 if self._low(i - 1) == "hereby" else i
        t = Trigger(start, i + 1, "right", thing, "grant", grantee=(k, e))
        t.act = e
        for j in range(thing, min(b, thing + 40)):
            if self.toks[j].text in ".;":
                break
            if (
                self._low(j) == "to"
                and self.toks[j + 1 if j + 1 < b else j].word
                and self._low(j + 1) not in lx.DETERMINERS | lx.PREPOSITIONS
                and not self.toks[min(j + 1, b - 1)].cap
            ):
                m: list[tuple[int, int]] = []
                t.verb = t.act = self._skip(j + 1, b, m)
                if (t.verb < b and self.toks[t.verb].text in ":(") or (
                    t.verb < b and self.toks[t.verb].label
                ):
                    t.list_next, t.act = True, -1
                return t if t.verb < b else None
        while t.act < b and self.toks[t.act].text == ",":
            t.act += 1
        return t
