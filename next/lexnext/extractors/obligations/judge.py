# SPDX-License-Identifier: MIT
"""Decide whether a clause is a rule about conduct, and of which kind."""

from __future__ import annotations

from . import custody, quality, referrals
from . import lexicon as lx
from .base import TextReader
from .model import NormKind
from .phrases import cue_at, request_end
from .records import Subject, Trigger
from .tokens import Token

type Verdict = tuple[NormKind, tuple[int, int] | None, float]
"""The kind of a norm, who is bound, and how sure this is."""

RIGHTS = frozenset(("right", "rights", "title", "interest", "ownership", "remedies"))
MONEY = lx.word_set("""
    payment payments interest fee fees compensation refund refunds sum sums amount amounts damages
    charge charges commission bonus penalty benefits reimbursement indemnification
""")
_GIVEN = lx.word_set("""
    payment payments refund refunds rebate rebates compensation
    notice notices notification notifications
""")
_DELIVERY = lx.word_set("hand courier post mail fax email e-mail")
_BANK_METHOD = lx.word_set("transfer wire draft card cheque check")
_DOCUMENTS = lx.word_set("""
    application applications proposal proposals submission submissions report reports
    invoice invoices notice notices
""")
_WORK = lx.word_set("work works function functions service services task tasks")
_TAKE_ON = lx.word_set("bear assume accept undertake have")
_BLAME = lx.word_set("responsibility responsibilities liability liabilities")
_AUTHORSHIP = lx.word_set("prepared submitted issued made given sent filed")


def rest_of(toks: list[Token], verb: int) -> set[str]:
    """Return the few words after a verb."""
    return {t.low for t in toks[verb + 1 : verb + 4]}


class JudgeReader(TextReader):
    """Separates rules from definitions, facts and predictions."""

    def _judge(
        self, t: Trigger, s: Subject, b: int, d_counter: list[tuple[int, int]]
    ) -> Verdict | None:
        """Is this a rule about conduct? If so: its kind, who is bound, and how sure."""
        if t.rule == "defect-warranty":
            # Check only a direct undertaking, never a hypothetical or a denial.
            if (
                s.negative
                or s.relative
                or s.clause != s.a
                or self._low(s.a - 1) in ("that", "if", "whether", "unless", "when")
                or self._low(b - 1) == "?"
                or quality.speaker_end(self.toks, s.a, t.a) != s.b
                or not (s.person or self._name_like(s.a, s.b))
            ):
                return None
            return "obligation", (s.a, s.b), 0.95
        if t.rule == "defect-standard":
            return ("obligation", s.promisor, 0.75) if self._product(s) else None
        if self._low(s.a - 1) == "order" and self._low(s.a) == "that":
            return None  # "In order that members can attend" gives a purpose.
        if t.rule == "be-to" and self._low(s.a) in ("this", "these") and s.b == s.a + 1:
            return None  # "This is to confirm that the goods were sent."
        if t.rule == "promise" and self._within_a_form(t.a):
            return None
        found = self._first_look(t, s, b, d_counter)
        if found and found[0] == "prohibition":
            return self._ban(t, s, b, found)
        if (
            found
            and found[0] == "obligation"
            and found[1] is None
            and (actor := self._originator(t, s))
        ):
            return found[0], actor, found[2]
        return found

    def _within_a_form(self, i: int) -> bool:
        """Return whether a promise is in "a form in which the clerk undertakes to work"."""
        for k in range(i - 1, max(-1, i - 16), -1):
            if self.toks[k].text in ",.;:":
                return False
            if self._low(k) == "whereby" or (
                self._low(k) == "which" and self._low(k - 1) in ("in", "under", "by")
            ):
                return True
        return False

    def _blame(self, k: int, b: int) -> bool:
        """Return whether "any further responsibility" or the like is the object at ``k``."""
        for j in range(k, min(b, k + 4)):
            if self._low(j) in _BLAME:
                return True
            if self._low(j) in lx.PREPOSITIONS or not self.toks[j].word:
                return False
        return False

    def _by_choice(self, t: Trigger, b: int) -> bool:
        """Return whether taking on a liability is the act that is banned.

        "Shall not assume any liability" spares somebody. With "voluntarily", "without
        consent", "on behalf of" or another banned act after it, it stops them from doing so.
        """
        if self._low(t.verb) in ("bear", "have") or self._low(t.verb + 1) == "no":
            return False
        for k in range(t.a, min(b, t.verb + 30)):
            word, after = self._low(k), self._low(k + 1)
            if (
                word in ("voluntarily", "without", "behalf")
                or (word in ("except", "save") and after in ("at", "with"))
                or (k > t.verb and word in (",", "or") and after in lx.ACTION_VERBS)
            ):
                return True
        return False

    def _product(self, s: Subject) -> bool:
        """Keep the standard in a denied or reported warranty out of the duty list."""
        if s.negative or s.relative or (s.promisor and self._neg(s.promisor[0])):
            return False
        if not s.inherited and self._low(s.a - 1) == "that" and not s.promisor:
            return False
        return quality.product(self.toks, s.a, s.b)

    def _originator(self, t: Trigger, s: Subject) -> tuple[int, int] | None:
        """Find the author or performer when a standard governs their own work."""
        if t.modal not in ("shall", "must") or t.passive or t.negative or s.relative:
            return None
        verb, after = self._low(t.verb), self._low(t.verb + 1)
        if not (
            (verb == "consistent" and after == "with")
            or (verb == "in" and after in ("accordance", "compliance", "writing"))
            or verb in ("comply", "conform", "meet", "include", "contain")
        ):
            return None
        head = s.a + (self._low(s.a) in ("a", "an", "the", "all", "any", "each", "every"))
        noun, k = self._low(head), head + 1
        if noun in _DOCUMENTS:
            if self._low(k) in _AUTHORSHIP:
                k += 1
            elif noun in ("notice", "notices"):
                return None  # “notice by courier” specifies delivery.
        elif noun in _WORK and self._low(k) in ("performed", "provided", "undertaken"):
            k += 1
        else:
            return None
        if (
            k + 1 >= s.b
            or self._low(k) != "by"
            or self._low(k + 1) in lx.MONTHS | _DELIVERY
            or ((cue := cue_at(self.toks, k, s.b)) and cue[1] == "timing")
        ):
            return None
        end = self.people.full_phrase(k + 1, s.b)
        if not end or (end < s.b and self._low(end) not in ("to", "for", "under")):
            return None
        return k + 1, end

    def _ban(self, t: Trigger, s: Subject, b: int, found: Verdict) -> Verdict | None:
        """Turn away what only sounds like a ban, and spot who is spared something."""
        kind, bearer, score = found
        about = {self._low(q) for q in range(s.a, s.b)}
        verb = self._low(t.verb)
        rest = [self._low(q) for q in range(t.verb + 1, min(b, t.verb + 14))]
        near = set(rest[:7])
        who = (s.a, s.b) if s.person else bearer
        if (
            "interpretation" in near
            or (verb == "form" and "part" in near)
            or (verb in ("acquire", "gain", "obtain") and near & RIGHTS)
            or (verb == "contain" and about & {"representations", "warranties", "representation"})
            or (verb == "applied" and about & {"obligation", "obligations", "restrictions"})
            or (verb == "capped" and about & {"liability", "liabilities"})
            or (verb == "guarantee" and t.modal in ("can", "cannot"))
            or (
                (self._low(t.a - 1) == "and" and self._low(t.a - 2) == "not")
                and self._low(t.a - 3) in ("does", "do", "did")
                and verb in ("violate", "conflict", "contravene", "breach", "result", "constitute")
            )
        ):
            return None
        spared = (
            (verb == "incur" and near & {"liability", "liabilities"})
            or (verb in _TAKE_ON and self._blame(t.verb + 1, b) and not self._by_choice(t, b))
            or verb in ("penalized", "penalised")
            or (verb == "held" and near & {"liable", "responsible"})
            or (t.rule == "be-under-duty" and s.negative)
        )
        if spared:
            return "exemption", who, score
        if (
            (s.negative and verb in ("paid", "payable", "due", "owed", "owing", "required"))
            or (verb == "assessed" and t.passive)
        ) and about & MONEY:
            return "exemption", bearer, 0.7
        if t.rule in ("be-entitled", "be-eligible", "have-right", "have-rights") and (
            verb in ("receive", "any", "a", "an", "the", "further") or verb in MONEY
        ):
            return kind, bearer, 0.6  # people differ on whether this bans anything
        return found

    def _first_look(  # noqa: PLR0915
        self, t: Trigger, s: Subject, b: int, d_counter: list[tuple[int, int]]
    ) -> Verdict | None:
        if s.b <= s.a:
            return None
        if t.modal == "need" and not (s.negative and self._given_object(s.a, s.b)):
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
                ban = t.rule == "be-to" and kind == "prohibition"
                ban = ban and verb not in lx.EFFECT_PARTICIPLES
                if t.passive and (t.rule == "need-not" or ban) and self._low(s.a) != "it":
                    return kind, None, 0.6  # "the sample need not be removed"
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
        if (
            verb == "held"
            and t.passive
            and t.modal in ("shall", "must", "will")
            and self._low(t.verb + 1) == "by"
            and (custodian := self._by_agent(t.verb, b))
            and custodian[0] == t.verb + 2
            and custody.held(self.toks, s, custodian[1], b)
        ):
            return kind, custodian, 0.85
        if verb in ("held", "deemed") and self._low(t.verb + 1) in (
            "to",
            "invalid",
            "void",
            "unenforceable",
            "illegal",
            "by",
        ):
            return None
        only = any(self._low(q) == "only" for q in range(t.a, t.verb))
        if t.passive and t.modal == "can" and not t.negative and not only:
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
            elif verb == "enjoy" and t.modal in ("shall", "will"):
                spared = {"immunity", "immunities", "exemption", "exemptions"}
                kind = "exemption" if rest_of(self.toks, t.verb) & spared else "right"
        happens = ("incurred", "suffered", "sustained", "arise", "occur", "result", "happen")
        if t.modal in ("may", "can") and verb in happens and not t.negative and not neg:
            return None  # "expenses that may be incurred by the Buyer"
        if (
            t.modal in ("may", "can")
            and not t.negative
            and verb in ("increase", "decrease", "rise", "fall", "drop")
            and s.clause < s.a
            and s.b == s.a + 1
            and self._low(s.a) not in lx.PERSON_NOUNS | lx.PRONOUNS
            and (t.verb + 1 >= b or self._low(t.verb + 1) in ("by", "to", "from", ".", ";", ","))
        ):
            return None  # “After that date Demand may increase” describes a possibility.
        if verb == "operate" and self._low(t.verb + 1) in ("to", "as"):
            return None  # "delay shall operate to extend the Term"
        if t.passive:
            by = self._by_agent(t.verb, b) if verb not in ("received", "affected") else None
            if t.rule == "modal-referral":
                # “By arbitration” is a method, “appointed by X” names
                # the appointer. Only a direct agent can be the referrer.
                if by and self._low(by[0]) in _DELIVERY | {"arbitration", "mediation"}:
                    by = None
                before = by if by and by[0] == t.verb + 2 else None
                end = referrals.destination(self.toks, before[1] if before else t.verb + 1, b)
                if not end or self._low(b - 1) == "?":
                    return None
                after = (
                    by
                    if by
                    and by[0] == end + 1
                    and self._low(end - 1) not in ("arbitration", "mediation")
                    else None
                )
                if kind == "right" and not (
                    before or after or referrals.authority(self.toks, end, b)
                ):
                    return None
                return kind, before or after, 0.8
            if (
                verb in ("renewed", "deleted", "replaced", "amended", "extended", "terminated")
                and t.modal in ("shall", "will")
                and not t.negative
                and not neg
                and not by
            ):
                if verb == "deleted" and custody.disposal(self.toks, s, t, b):
                    return kind, s.promisor, 0.75
                return None
            near = {self._low(q) for q in range(t.verb + 1, min(b, t.verb + 6))}
            about = {self._low(q) for q in range(s.a, s.b)}
            if verb == "limited" and about & {"liability", "liabilities"}:
                return "exemption", None, 0.7
            if verb == "given" and self._given_object(s.a, s.b):
                k = t.verb + 1
                k += self._low(k) in ("full", "due", "legal", "proper")
                if self._low(k) in ("effect", "priority", "weight", "precedence", "up"):
                    return None
                return kind, by, 0.6
            if kind == "right" and (
                near & {"counterpart", "counterparts"} or (verb == "amended" and not s.person)
            ):
                return kind, by, 0.4  # label guides disagree on these
            if verb == "treated" and near & {"confidence", "confidential", "confidentially"}:
                return kind, by or s.promisor, 0.75
            hands_over = verb == "given" and s.person  # "the Licensor will be given notice"
            if (verb in lx.EFFECT_PARTICIPLES and not hands_over) or (
                verb in ("based", "located") and not by
            ):
                return None
            if by:
                # “The Tenant shall be given notice by the Agent.” The named
                # agent does not displace the recipient in subject position.
                if (
                    hands_over
                    and not d_counter
                    and not s.promisor
                    and self._given_object(t.verb + 1, by[0] - 1)
                ):
                    d_counter.append((s.a, s.b))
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
            if verb in lx.STATIVE_VERBS and not (verb == "exceed" and t.modal == "may"):
                return None
            if t.modal == "should":
                return (kind, bearer, 0.5) if verb in lx.ACTION_VERBS else None
            if verb == "have" and (
                t.modal == "must"
                or (t.modal in ("shall", "will") and "regard" in rest_of(self.toks, t.verb))
            ):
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
        if quality.standard(self.toks, t) and self._product(s):
            return kind, s.promisor, 0.75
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

    def _body(self, s: Subject) -> bool:
        """Return whether this names an organisation: "the Insolvency Service"."""
        return (
            self._low(s.b - 1) in ("service", "office", "gateway", "programme", "fund", "network")
            and s.b - s.a > 2
            and all(self.toks[q].cap for q in range(s.a + 1, s.b))
        )

    def _acts(self, s: Subject, verb: str) -> bool:
        """Return whether an unknown name does what only somebody can do: "HFEA will protect"."""
        if verb in ("ensure", "assess", "provide", "endeavour", "endeavor") and self._body(s):
            return True
        if verb not in lx.ACTION_VERBS - lx.EFFECT_VERBS - lx.COMPLIANCE_VERBS - lx.STATIVE_VERBS:
            return False
        if self._body(s):
            return True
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
        if (
            self._low(i) in ("do", "does")
            and self._low(a - 1) == "that"
            and self._low(a - 2) in lx.ACK_VERBS
        ):
            return True
        for k in range(i - 1, max(-1, i - 160), -1):
            t = self.toks[k]
            if t.low in lx.WARRANT_VERBS and self._low(k + 1) not in ("to", "a", "the", "or"):
                return True
            if t.low in lx.WARRANT_VERBS and k < a:
                return True
            if t.text == "." and self.toks[k + 1].gap and self.toks[k + 1].cap:
                return False
        return False

    def _given_object(self, a: int, b: int) -> bool:
        """Recognise the transfer of a rebate or notice, excluding legal effects."""
        for i in range(a, b):
            word = self._low(i)
            if word in lx.PREPOSITIONS | lx.RELATIVES:
                break  # “consideration of the notice” is not a notice
            if word in _GIVEN and (
                i + 1 == b
                or self._low(i + 1) in lx.PREPOSITIONS | lx.RELATIVES
                or self._participle(i + 1)
            ):
                return True
        return False

    def _by_agent(self, k: int, b: int) -> tuple[int, int] | None:
        recipient_end = 0
        for j in range(k + 1, min(b, k + 40)):
            if j < recipient_end:
                continue
            t = self.toks[j]
            if (
                t.low == "to"
                and (end := self.people.company_end(j + 1, b))
                and end < b
                and self.toks[end].low == "by"
            ):
                # “to Reed & May Inc. by …” contains no modal or sentence break.
                recipient_end = end
                continue
            if t.low == "may" and self._month_of_may(j):
                continue
            if t.text in ".;:" or t.label or t.low in lx.MODALS | lx.RELATIVES | lx.SUBORDINATORS:
                return None
            if t.low == "by":
                if (cue := cue_at(self.toks, j, b)) and cue[1] == "timing":
                    continue
                if self._low(j - 1) in ("request", "demand") and any(
                    request_end(self.toks, q, j) == j for q in range(max(k + 1, j - 4), j - 1)
                ):
                    continue  # “on demand by Pike” identifies the requester.
                e = self.people.full_phrase(j + 1, b)
                if (
                    e is None
                    and self._name_like(j + 1, j + 2)
                    and not self.toks[min(j + 2, b - 1)].cap
                ):
                    e = j + 2
                if e == j + 2:
                    name = self._low(j + 1)
                    if name in lx.MONTHS:
                        continue  # “by June” alone is not evidence of an actor.
                    if self._low(k) in ("given", "paid", "delivered", "sent") and (
                        name in _DELIVERY or (name == "bank" and self._low(j + 2) in _BANK_METHOD)
                    ):
                        continue  # “by bank transfer” describes the method.
                p = self._low(j - 1)
                if e is None or (
                    self._participle(j - 1)
                    and j != recipient_end  # “Limited” ends the name here.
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
