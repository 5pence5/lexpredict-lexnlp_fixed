# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Find the words that carry the force of a rule, such as "shall not" or "is entitled to"."""

from __future__ import annotations

from . import lexicon as lx
from . import quality
from .base import LIST_OPENERS, NEGATIVES, TextReader
from .model import NormKind
from .people import is_adverb
from .phrases import cue_at
from .records import Trigger

NEG_FRONTS = (*NEGATIVES, ("nor",), ("neither",))
FLIP: dict[NormKind, NormKind] = {
    "obligation": "prohibition", "right": "prohibition", "prohibition": "right",
    "exemption": "obligation",
}  # fmt: skip

NEGATED_ACTION: dict[NormKind, NormKind] = {
    "obligation": "prohibition", "right": "right", "prohibition": "obligation",
    "exemption": "right",
}  # fmt: skip
"""'Permitted not to pay' gives a right to refrain. Keep 'not' in the trigger."""


ENABLES = lx.word_set("authorises authorizes authorise authorize entitles entitle")
ENABLED_ELSEWHERE = lx.word_set("to not nor and or would could might that which")
CLAIM_VERBS = lx.ACTION_VERBS | lx.word_set(
    "accelerate claim demand raise refuse rescind revoke sue waive"
)
POINTERS = lx.word_set("""
    note see refer contact visit be read find consult consider remember call click
    specify confirm sign insert print indicate speak ask select tick describe list state
    handle so
""")
"""What "please" asks for when it only points somewhere."""
AT_LARGE = frozenset(("please", "there"))
"""The rules for duties whose sentence has no subject to name."""


_FRONT_WORDS = frozenset(front[0] for front in NEG_FRONTS)
_LONGEST_FRONT = max(map(len, NEG_FRONTS))


class TriggerReader(TextReader):
    """Reads a trigger and the verb after it."""

    def _trigger(self, i: int, b: int) -> Trigger | None:
        low = self._low(i)
        if low in quality.WARRANTIES and (free := quality.warranty(self.toks, i, b)):
            return Trigger(i, i + 1, "obligation", free, "defect-warranty", act=i)
        if low in lx.MODALS:
            return None if self.people.modal_in_company(i, b) else self._modal(i, b)
        if low in ("is", "be") and (t := self._task(i, b)):
            return t
        if low in ("is", "are") or (
            low == "being" and self._low(i + 1) in ("responsible", "liable", "obliged")
        ):  # "the Landlord being responsible for repairing the roof"
            return self._be(i, i + 1, b, "", False)
        if low == "would" and self._low(i + 2) in ("obligated", "obliged", "liable"):
            return self._be(i, i + 2, b, "", False) if self._low(i + 1) == "be" else None
        if low in ("has", "have") and self._low(i - 1) not in lx.MODALS | {"not", "to"}:
            return self._have(i, i + 1, b, "", False)
        if low in ("remains", "remain") and self._low(i + 1) in ("responsible", "liable"):
            return self._be(i, i + 1, b, "", False)
        if low == "please":
            return self._please(i, b)
        if low == "there":
            return self._there(i, b)
        if low in ENABLES:
            return self._enables(i, b)
        if low in lx.PROMISE_VERBS:
            return self._promise(i, b)
        if low in ("reserves", "reserve", "retains", "retain"):
            for j in range(i + 1, min(b, i + 5)):
                if self._low(j) in ("right", "rights"):
                    m: list[tuple[int, int]] = []
                    q = self._skip_link(j + 1, b, m)
                    q, reserve = self._infinitive(q, b, "right")
                    if self._low(q) == "to":
                        return self._done(Trigger(i, q + 1, reserve, q + 1, "reserve", mid=m), b)
        if low in ("assumes", "assume") and self._low(i - 1) not in lx.MODALS | {"to", "not"}:
            for j in range(i + 1, min(b, i + 6)):
                if self._low(j) in ("responsibility", "liability", "risk") and self._low(j + 1) in (
                    "for",
                    "of",
                ):
                    return self._noun_action(Trigger(i, j + 2, "obligation", j + 2, "assume"), b)
        if low in ("accepts", "accept") and self._low(i - 1) not in lx.MODALS | {"or", "to", "not"}:
            for j in range(i + 1, min(b, i + 5)):
                if self._low(j) in ("responsibility", "liability") and self._low(j + 1) in (
                    "for",
                    "in",
                ):
                    spared: NormKind = "exemption" if self._low(i + 1) == "no" else "obligation"
                    return self._noun_action(Trigger(i, j + 2, spared, j + 2, "assume"), b)
        if low in lx.GRANT_VERBS:
            return self._grant(i, b)
        if low == "indemnifies":  # "Licensor indemnifies Licensee against all claims"
            return Trigger(i, i + 1, "obligation", i, "indemnify")
        if low == "need" and self._low(i + 1) == "not":
            return self._done(Trigger(i, i + 2, "exemption", i + 2, "need-not"), b)
        if low == "need" and self._low(i + 1) == "be" and self._low(i + 2) == "given":
            # “No prior notice need be given.” The subject supplies the negative.
            t = Trigger(i, i + 1, "exemption", i + 1, "modal-passive", modal="need")
            return self._done(t, b)
        if low in ("do", "does") and self._low(i + 1) == "not":
            if self._low(i + 2) in ("accept", "assume"):  # "does not assume any liability for"
                for j in range(i + 3, min(b, i + 7)):
                    if self._low(j) in ("responsibility", "liability"):
                        if self._low(j + 1) not in ("for", "in") or self._low(j + 2) == "and":
                            return None
                        spared = "exemption"
                        return self._noun_action(Trigger(i, j + 2, spared, j + 2, "assume"), b)
            if self._low(i + 2) in ("have", "need") and self._low(i + 3) == "to":
                return self._done(Trigger(i, i + 4, "exemption", i + 4, "need-not"), b)
            if self._low(i + 2) == "have":
                return self._have(i, i + 3, b, "", True)
        elif (
            low in ("have", "has", "need", "needs")
            and self._low(i + 1) == "to"
            and self._low(i - 1) not in lx.MODALS | {"not", "to", "and", "or"}
        ):
            return self._done(Trigger(i, i + 2, "obligation", i + 2, "have-to"), b)
        return None

    def _task(self, i: int, b: int) -> Trigger | None:
        """Read "It is your responsibility to ..." and "it is the duty of the Agent to ..."."""
        it = i - 1 - (self._low(i - 1) in lx.MODALS)
        if self._low(it) != "it":
            return None
        for j in range(i + 2, min(b, i + 8)):
            if self._low(j) not in ("responsibility", "duty", "obligation"):
                continue
            who, to = (i + 1, j), j + 1
            if self._low(to) == "of" and (e := self.people.full_phrase(to + 1, b)):
                who, to = (to + 1, e), e
            elif self._low(i + 1) not in ("your", "our", "their") and "'" not in self._low(j - 1):
                return None
            to, kind = self._infinitive(to, b, "obligation")
            if self._low(to) != "to":
                return None
            t = self._done(Trigger(i, to + 1, kind, to + 1, "task"), b)
            if t:
                t.inverted = who
            return t
        return None

    def _skip_link(self, k: int, b: int, mid: list[tuple[int, int]]) -> int:
        """Leave 'to' in place in 'permitted without consent to: (a) sell ...'.

        An ordinary modal needs no link. Its reader can skip the whole
        insertion up to the list, which would swallow the infinitive here.
        """
        if self._low(k) in LIST_OPENERS:
            for j in range(k + 1, min(b - 1, k + 25)):
                tok = self.toks[j]
                if tok.label or tok.text in ".;:," or tok.low in lx.MODALS:
                    break
                if tok.low != "to":
                    continue
                item = j + 1 + (self._low(j + 1) in (":", "—"))
                if item + 1 < b and self.toks[item].label:
                    verb, _ = self._list_action(item + 1, b, [])
                    if verb < b and self._low(verb) in lx.ACTION_VERBS | {"be"}:
                        end = j - (self._low(j - 1) in ("not", "never"))
                        mid.append((k, end))
                        return end
                break
        return self._skip(k, b, mid)

    def _infinitive(self, k: int, b: int, kind: NormKind) -> tuple[int, NormKind]:
        """Keep 'required not to' separate from 'not required to'."""
        end = self._negative_end(k, b)
        if end and end < b and self.toks[end].low == "to":
            return end, NEGATED_ACTION[kind]
        return k, kind

    def _done(self, t: Trigger, b: int) -> Trigger | None:
        """Move from the end of the trigger to the verb."""
        if self._loose:
            return t
        k, neg = self._modifiers(t.verb, b, t.mid)
        if neg:
            t.kind = NEGATED_ACTION[t.kind]
            t.b = neg
        if self._low(k) == "to" and k > t.verb:
            k = self._skip(k + 1, b, t.mid)
        if k >= b:
            return None
        if (
            self.toks[k].text == ":"
            or self.toks[k].label
            or (self.toks[k].text == "—" and k + 1 < b and self.toks[k + 1].label)
        ):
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
        low = self._low(i)
        if low == "may" and self.toks[i].cap and self._month_of_may(i):
            return None
        # Neither half of “will or will not” imposes separate conduct.
        # In “discuss which assets will or will not transfer”, the whole
        # choice belongs to the object of “discuss”.
        if (self._low(i + 1) == "or" and self._low(i + 2) == low and self._low(i + 3) == "not") or (
            self._low(i - 1) == "or" and self._low(i - 2) == low and self._low(i + 1) == "not"
        ):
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
        k = i + 1
        # "If service should no longer be available" describes a possibility.
        if low == "should" and self._low(k) == "no" and self._low(k + 1) == "longer":
            return None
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
        return self._after_modal(
            i, k, k, b, "prohibition" if low == "cannot" else kind, low, low == "cannot"
        )

    def _negative_front(self, i: int) -> int | None:
        around = range(max(0, i - 25 - _LONGEST_FRONT), i)
        possible = any(self.toks[k].low in _FRONT_WORDS for k in around)
        for gap in range(26):
            if gap and (
                i - gap < 0 or self.toks[i - gap].text in ".;" or self._low(i - gap) in lx.MODALS
            ):
                return None
            for f in NEG_FRONTS if possible else ():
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
        for j in range(k + 2, min(b, k + 25)):
            if self._low(j) == "exceed" and any("liabilit" in self._low(q) for q in range(k, j)):
                return k, j
        for j in range(k + 1, min(b - 1, k + 6)):
            if self._low(j) == "liability" and self._low(j + 1) in lx.ACTION_VERBS | {"extend"}:
                return k, j + 1  # "under no circumstances shall the Host's liability extend to"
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
            if self._low(j) in ("be", "have", "entitle"):
                return k, j
        return None

    def _after_modal(
        self, a: int, end: int, k: int, b: int, kind: NormKind, modal: str, neg: bool
    ) -> Trigger | None:
        mid: list[tuple[int, int]] = []
        k, marker = self._modifiers(k, b, mid)
        if marker:
            end, neg = marker, True
        if k >= b:
            return None
        if self.toks[k].text in "—–" and k + 1 < b and self.toks[k + 1].label:
            k += 1
        w = self._low(k)
        if w == "become":  # "shall become immediately due and payable"
            for j in range(k + 1, min(b, k + 5)):
                if self._low(j) in ("due", "payable"):
                    return Trigger(a, end, kind, j, "modal-be", modal=modal, act=k, soft=True)
        if w == "entitle":
            t = self._entitle(a, k, b, neg) if modal in ("shall", "will") else None
        elif w in ("have", "need") and self._low(k + 1) == "to":  # "will have to", "may need to"
            if kind == "right":
                return None
            t = self._done(Trigger(a, k + 2, "exemption" if neg else kind, k + 2, "have-to"), b)
        elif w == "be" or (
            w == "remain" and any(self._low(q) in lx.BE_DUTY for q in (k + 1, k + 2))
        ):
            t = self._be(a, k + 1, b, modal, neg)
        elif w == "have":
            t = self._have(a, k + 1, b, modal, neg)
            if t is None and not neg and (modal == "must" or self._low(k + 1) == "regard"):
                t = Trigger(a, end, kind, k, "modal", modal=modal)
        elif self.toks[k].text == ":" or self.toks[k].label:
            t = Trigger(a, end, kind, k, "modal-list", modal=modal, list_next=True)
            t.kind = FLIP[kind] if neg and kind != "prohibition" else kind
        elif self.toks[k].text == "*":  # "may [***] any portion": the verb is blacked out
            t = Trigger(a, end, FLIP[kind] if neg and modal != "cannot" else kind, k, "modal")
        elif not self.toks[k].word or w in lx.PREPOSITIONS | lx.DETERMINERS | lx.MODALS:
            return None
        elif w in lx.PROMISE_VERBS and self._low(k + 1) == "to":
            t = Trigger(a, end, FLIP[kind] if neg and modal != "cannot" else kind, k, "modal")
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
        toks = self.toks
        be = k - 1
        mid: list[tuple[int, int]] = []
        k, marker = self._modifiers(k, b, mid, plain=True)
        neg = neg or bool(marker)
        w = self._low(k)
        n = self._low(k + 1)
        t: Trigger | None = None
        if w == "free" and quality.defect_free(self.toks, k, b):
            if neg or modal not in ("must", "shall"):
                return None
            return Trigger(a, be, "obligation", k, "defect-standard", act=be, modal=modal)
        if w == "under" and n in ("no", "any", "an", "a") and self._low(k + 2) in lx.HAVE_DUTY:
            kind: NormKind = "exemption" if neg or n == "no" else "obligation"
            to, kind = self._infinitive(k + 3, b, kind)
            if self._low(to) != "to" or self._low(k + 2).startswith("liab"):
                return Trigger(a, k + 1, kind, k + 2, "be-under-duty", act=k + 1)
            return self._done(Trigger(a, to + 1, kind, to + 1, "be-under-duty"), b)
        if w == "in" and n == "charge" and self._low(k + 2) == "of":
            return self._noun_action(
                Trigger(a, k + 3, "exemption" if neg else "obligation", k + 3, "be-responsible"), b
            )
        if w in ("the", "a", "an") and (
            self._low(k + 1) in lx.HAVE_DUTY or self._low(k + 2) in lx.HAVE_DUTY
        ):
            return None
        if w in ("granted", "given") and n in ("the", "an", "a"):  # "is granted the authority to"
            for j in range(k + 2, min(b, k + 7)):
                if self._low(j) in ("right", "authority", "option", "power"):
                    held: NormKind = "prohibition" if neg else "right"
                    to, held = self._infinitive(j + 1, b, held)
                    if self._low(to) == "to":
                        return self._done(Trigger(a, to + 1, held, to + 1, "be-granted"), b)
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
                j = self._skip_link(j, b, m)
            if w == "entitled" and self._low(j) in ("without", "at", "so", "upon"):
                for q in range(j + 1, min(b, j + 20)):
                    if self._low(q) == "to" and self._low(q + 1) in lx.ACTION_VERBS | {":"}:
                        m.append((j, q))
                        j = q
                        break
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
            kd = kind
            if neg:
                kd = "exemption" if w in lx.BE_DUTY else FLIP[kind]
            j, kd = self._infinitive(j, b, kd)
            link = self._low(j)
            if w == "exempt" and link in ("in", "within", "under", "throughout"):
                # "exempt in the Host Country from customs duties"
                stop = next((q for q in range(j, min(b, j + 12)) if toks[q].text in ".;:"), j + 12)
                at = next((q for q in range(j, min(b, stop)) if toks[q].low == "from"), None)
                if at:
                    m.append((j, at))
                    j, link = at, "from"
            if j + 1 < b and self.toks[j].label and self._low(j + 1) == "to":
                return Trigger(a, k + 1, kd, j, f"be-{w}", list_next=True, mid=mid + m)
            if link not in ("to", "for", "from", "of") and not (
                link in ("by", "with") and w == "bound"
            ):
                if w in ("liable", "responsible", "accountable") and (
                    modal or link in ("if", "unless")
                ):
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
            and (n in lx.ACTION_VERBS or n in ("be", "incur"))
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
        k, marker = self._modifiers(k, b, mid)
        neg = neg or bool(marker)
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
                or (w in ("has", "have") and self._low(j + 1) == "had")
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
                q = self._skip_link(j + 1, b, m) if n not in ("to", "for", "of") else j + 1
                if self._low(q) in ("whatsoever", "whatever"):
                    q += 1
                q, kind = self._infinitive(q, b, kind)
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
        if before in ("or", "and") and self._low(i) == "agree" and self._under_a_ban(i):
            return None  # "shall not receive or agree to receive"
        mid: list[tuple[int, int]] = []
        k = i + 1
        if self._low(k) in ("and", ",") and self._low(k + 1) in lx.PROMISE_VERBS | lx.WARRANT_VERBS:
            k += 2
        j, neg = self._modifiers(k, b, mid)
        g = j + (self.toks[min(j, b - 1)].text == ":")
        if g + 1 < b and self.toks[g].label and self._low(g + 1) in ("to", "not", "never"):
            return Trigger(i, i + 1, "obligation", g, "promise", list_next=True, mid=mid)
        if self._low(j) != "to":
            return None
        t = Trigger(i, j + 1, "prohibition" if neg else "obligation", j + 1, "promise", mid=mid)
        e = self.people.full_phrase(j + 1, b)
        if e and self._low(e) == "to" and self._low(e + 1) not in lx.DETERMINERS:
            t.b = t.verb = e + 1  # "undertakes to the Buyer to deliver"
            return self._done(t, b)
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

    def _under_a_ban(self, i: int) -> bool:
        """Return whether the verb at ``i`` goes on from "shall not ..." in the same clause."""
        for j in range(i - 1, max(0, i - 40), -1):
            if self.toks[j].text in ".;:":
                return False
            if self._low(j) in lx.MODALS:
                return self._low(j + 1) == "not"
        return False

    def _please(self, i: int, b: int) -> Trigger | None:
        """Read "please do not pin anything to the walls" and "please email the team"."""
        ban = self._low(i + 1) == "do" and self._low(i + 2) == "not"
        k = i + (3 if ban else 1)
        if k >= b or not self.toks[k].word:
            return None
        if self._low(k) in POINTERS | lx.PREPOSITIONS | lx.DETERMINERS | lx.PRONOUNS:
            return None
        return Trigger(i, k, "prohibition" if ban else "obligation", k, "please")

    def _there(self, i: int, b: int) -> Trigger | None:
        """Read "there is no obligation on X to" and "there will be a 20% charge"."""
        ahead = self._low(i + 1) in ("shall", "will")
        k = i + 1 + ahead
        if self._low(k) not in ("is", "be"):
            return None
        k += 1
        if self._low(k) == "no" and self._low(k + 1) in ("obligation", "duty", "requirement"):
            e = self.people.full_phrase(k + 3, b)
            if self._low(k + 2) in ("on", "upon", "for") and e and self._low(e) == "to":
                who = (k + 3, e)
                return self._done(Trigger(i, k + 2, "exemption", e + 1, "nothing", grantee=who), b)
            return None
        if not ahead or self._low(k) not in ("a", "an", "no"):
            return None
        for j in range(k + 1, min(b, k + 6)):
            if self._low(j) in ("charge", "fee", "refund"):
                kind: NormKind = "exemption" if self._low(k) == "no" else "obligation"
                return Trigger(i, k, kind, j, "there", act=k)
        return None

    def _enables(self, i: int, b: int) -> Trigger | None:
        """Read "authorises the agent to incur costs", which gives the agent a right."""
        if self.toks[i - 1].label or self._low(i - 1) in ENABLED_ELSEWHERE:
            return None
        if self._low(i) == "entitle":
            # Do not retry a question, a hypothetical or a rejected modal as
            # an unconditional grant, even with a few words in between.
            end = i
            if self._low(i - 1) in (",", ")"):
                opening = "," if self._low(i - 1) == "," else "("
                end = next(
                    (k for k in range(i - 2, max(-1, i - 24), -1) if self._low(k) == opening),
                    i,
                )
            for k in range(end - 1, max(-1, end - 15), -1):
                if self.toks[k].text in ",.;:":
                    break
                if self._low(k) in lx.MODALS | {"never", "not", "would", "could", "might"}:
                    return None
        e = self.people.full_phrase(i + 1, b)
        if e is None or self._low(e) != "to" or self._low(e + 1) in lx.DETERMINERS:
            return None
        t = self._done(Trigger(i, i + 1, "right", e + 1, "enable", grantee=(i + 1, e)), b)
        if t is None or t.list_next:
            return None
        t.act = t.verb if t.act < 0 else t.act
        return t

    def _entitle(self, a: int, k: int, b: int, neg: bool) -> Trigger | None:
        """Read 'will entitle the Buyer (at its option) to terminate' as the Buyer's right."""
        start = k + 1
        if start >= b or self._neg(start) or self._low(b - 1) == "?":
            return None
        end = self.people.full_phrase(start, b)
        if end is None:
            end = next(
                (
                    j
                    for j in range(start + 1, min(b, start + 9))
                    if self._low(j) in ("to", "(", ",")
                ),
                None,
            )
            if end is None or not self._name_like(start, end):
                return None
        mid: list[tuple[int, int]] = []
        to = end
        if self._low(end) == "(":
            close = self._paren_close(end, b)
            if close is None or any(
                self._low(q) in lx.MODALS | {"not", "never", "nor", ";"}
                for q in range(end + 1, close)
            ):
                return None
            mid.append((end + 1, close))
            to = close + 1
        elif self._low(end) == ",":
            to = self._skip(end, b, mid, plain=True)
        if self._low(to) != "to" or to + 1 >= b:
            return None
        kind: NormKind = "prohibition" if neg else "right"
        t = self._done(Trigger(a, k + 1, kind, to + 1, "entitle", grantee=(start, end), mid=mid), b)
        if t is None or t.list_next or t.b != k + 1 or self._low(t.verb) not in CLAIM_VERBS:
            return None
        if self._low(t.verb) in ("charge", "credit", "pay", "refund", "rent", "use") and (
            t.verb + 1 >= b or not self.toks[t.verb + 1].word or self._low(t.verb + 1) == "of"
        ):
            return None  # "to credit" or "to use of the hall" might name a thing.
        t.act = t.verb
        return t

    def _supposed(self, i: int) -> bool:
        """Return whether "grants" stands in a condition: "If the State grants to any person"."""
        for k in range(i - 1, max(-1, i - 12), -1):
            if self.toks[k].text in ",.;:" or self.toks[k].label:
                return False
            if self._low(k) in ("if", "unless", "where", "when", "whenever", "should"):
                return True
        return False

    def _grant(self, i: int, b: int) -> Trigger | None:
        """Read "X grants Y a licence to use Z", which gives Y a right."""
        if self._low(i - 1) in lx.MODALS | {"to", "not", "of", "the", "a", "any", "or", "only"}:
            return None
        if self._supposed(i):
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
