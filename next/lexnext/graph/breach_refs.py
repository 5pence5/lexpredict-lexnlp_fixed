# SPDX-License-Identifier: MIT
"""Tell a breach of a whole clause from a failure to perform one act named in it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Facts, Norm, Range, Term
from .words import FAILURE, IS_BROKEN, NO_DUTY, NO_FAILURE, NOT_AGREED, SUCH_BREACH, fold_literals

# "This clause 3" already says which clause. Leave numbered references alone.
LOCAL: Final = re.compile(r"\bthis\s+(?:clause|section|paragraph)\b(?!\s*(?:\d|\([a-z0-9]))", re.I)
# A singular restriction enforced against one named person is narrower
# than all the promises in the clause that contains it.
RESTRAINT: Final = re.compile(
    r"\b(?:restrain|prevent|enjoin)(?:ing)?\s+(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)\s+"
    r"from\s+(?:violating|breaching)\s+(?P<ref>this\s+(?:covenant|restriction|prohibition))\b",
    re.I,
)
INJUNCTION: Final = re.compile(
    r"\b(?:may|can|has\s+the\s+right\s+to|(?:is|shall\s+be|will\s+be)\s+entitled\s+to)\s+"
    r"(?:seek|obtain|apply\s+for)\s+(?:an?\s+injunction|injunctive\s+relief)"
    r"(?:\s+(?:to|for\s+the\s+purpose\s+of))?\s+$",
    re.I,
)
COLLECTIVE: Final = re.compile(
    r"\b(?:covenants|obligations|undertakings|duties|provisions|requirements)\b", re.I
)
# "Any breach of the foregoing warranties" is limited to those warranties.
EARLIER: Final = re.compile(
    r"\b(?:foregoing|preceding|above|aforesaid)\s+(?:representations?|warrant(?:y|ies)"
    r"|covenants?|obligations?|undertakings?|restrictions?|promises?|provisions?|requirements?)\b",
    re.I,
)
# A negated failure can be a trigger. A negated right to act on that
# failure cannot support a claim that the remedy is available.
# Every denial here has a space after "no", "not", "never",
# "neither" or a negative contraction. "Notice" alone is frequent.
_MAY_DENY: Final = re.compile(r"n(?:ot?|ever|either|['\u2019]t)\s")
_DENIED_REMEDY: Final = re.compile(
    r"\b(?:(?:(?:shall|will|may|must|can|is|are)\s+(?:not|never)|cannot"
    r"|(?:wo|ca|sha|is|are)n['\u2019]t"
    r"|(?:do|does)(?:\s+not|n['\u2019]t)(?=\s+(?:entitle|give|grant|have)\b))\s+"
    r"(?:(?:of|by)\s+itself\s+)?(?:(?:be\s+)?(?:entitled|permitted|allowed)\s+to\s+"
    r"|(?:have|give|grant)\s+(?:\w+\s+){0,4}?(?:the|any|a)\s+right\s+to\s+"
    r"|entitle\s+(?:\w+\s+){1,5}?to\s+)?"
    r"|no\s+(?:right|entitlement|authority|duty|obligation)\s+to\s+"
    r"|(?:no|neither)\s+party\s+(?:may|can|shall)\s+)"
    r"(?:immediately\s+)?(?:terminate|cancel|rescind|suspend|withhold|accelerate|enforce"
    r"|be\s+enforced\s+(?:by|through|with)\b"
    r"|recover|deduct|offset|set[\s-]off|re-?enter|repossess|sue|claim|charge|collect"
    r"|(?:impose|assess|levy)\s+(?:(?:any|a|late|payment)\s+){0,3}(?:penalt(?:y|ies)|surcharges?|fees?|charges?)"
    r"|damages|compensation|interest|indemnify|indemnification"
    r"|(?:seek|obtain|apply\s+for)\s+(?:(?:an?\s+)?injunction|injunctive\s+relief))\b",
    re.I,
)
_NO_LIABILITY: Final = re.compile(
    r"\b(?:(?:(?:(?:shall|will|may|can|must|is|are)\s+(?:not|never)|cannot"
    r"|(?:wo|ca|sha|is|are)n['\u2019]t)"
    r"|(?:under\s+no\s+circumstances|in\s+no\s+event)\s+(?:shall|will|can|may|is|are)"
    r"\s+(?:[\w-]+\s+){0,5}[\w-]+"
    r"|(?:no|neither)\s+party\s+(?:shall|will|may|can|is))\s+"
    r"(?:(?:be\s+)?(?:held\s+)?(?:personally\s+)?(?:liable|responsible)"
    r"|(?:incur|accept|have|bear)\s+(?:any\s+)?liability)"
    r"|(?:has|have|incurs?|bears?|accepts?|under)\s+no\s+liability"
    r"|no\s+liability\s+(?:shall|will|may|can)\s+(?:arise|attach|accrue|be\s+incurred))\b",
    re.I,
)
_CHARGE: Final = r"(?:(?:liquidated|delay|agreed)\s+damages|service\s+credits?)"
_NO_CHARGE: Final = re.compile(
    rf"\b(?:{_CHARGE}\s+(?:shall|may|will|must|is|are)\s+(?:not|never)\s+"
    r"(?:be\s+)?(?:payable|due|paid|applied|deducted|claimed|assessed|apply|accrue|exceed)"
    rf"|no\s+{_CHARGE}\s+(?:shall|may|will|is|are)\s+(?:be\s+)?(?:payable|due|paid|apply|accrue)"
    r"|(?:shall|will|may|must)\s+(?:not|never)\s+(?:pay|issue|grant|provide|award)\s+"
    rf"(?:(?:any|the|an?)\s+)?{_CHARGE})\b",
    re.I,
)
_SEPARATE_GRANT: Final = re.compile(
    r"\b(?:shall|must|will|may|can|(?:is|are)\s+entitled\s+to)\s+"
    r"(?:(?:still|also|nevertheless|immediately|promptly|then)\s+){0,2}"
    r"(?:pay|repay|refund|reimburse|indemnify|claim|recover|charge|sue|terminate|cancel|suspend"
    r"|deduct|seek|withhold|be\s+liable|be\s+entitled\s+to)\b",
    re.I,
)


def denies_remedy(said: str, at: int | None = None) -> bool:
    """Test a denial in the same limb as the failure, leaving other grants alone."""
    if at is not None and ";" in said:
        end = said.find(";", at)
        said = said[said.rfind(";", 0, at) + 1 : end if end >= 0 else None]
    lower = fold_literals(said)
    if not _MAY_DENY.search(lower):
        return False
    if _DENIED_REMEDY.search(said):
        return True
    liability = "liab" in lower or "responsible" in lower
    charge = "damages" in lower or "credit" in lower
    denial = (liability and _NO_LIABILITY.search(said)) or (charge and _NO_CHARGE.search(said))
    return bool(
        denial
        and not _SEPARATE_GRANT.search(said, 0, denial.start())
        and not _SEPARATE_GRANT.search(said, denial.end())
    )


# All the words between the failure and the reference must be generic.
# "Fail to perform the obligations arising under the terms of ..." qualifies.
# "Fail to perform the reporting obligations under ..." does not.
_WHOLE: Final = re.compile(
    r"\b(?:breach(?:es|ed|ing)?|breaks?|violat(?:e[sd]?|ion)|contraven(?:e[sd]?|tion)"
    r"|non-?(?:observance|compliance|performance)"
    r"|(?:fail(?:s|ed|ure|ing)?\s+to|(?:do|does|did|has|have)\s+not)\s+"
    r"(?:comply|complied|perform(?:ed)?|observ(?:e|ed)|meet|met|fulfil(?:l|led)?))"
    r"(?:\s+(?:the|all|any|each|every|of|in|to|its|their|a|an|and|or|with|this|arising|under"
    r"|non-?observance|obligations?|dut(?:y|ies)|covenants?|undertakings?|requirements?"
    r"|provisions?|terms?|conditions?|set|out|forth|contained|imposed|by)){0,16}\s*$",
    re.I,
)
_NARROW: Final = re.compile(
    r"\s*(?:relating\s+to|concerning|as\s+to|in\s+respect\s+of|regarding|to\s+the\s+extent)\b",
    re.I,
)


def target(norm: Norm) -> Range:
    """Locate a duty by its own act when the quotation includes a shared list opening."""
    if norm.action and norm.start <= norm.action[0] < norm.action[1] <= norm.end:
        return norm.action
    return norm.range


def whole(before: str, after: str) -> bool:
    """Return whether the failure names the clause without selecting a particular duty."""
    if _NARROW.match(after):
        return False
    return bool(_WHOLE.search(before) or IS_BROKEN.match(after))


_STANDARD: Final = r"(?:efforts?|endeavou?rs?|(?:reasonable|reasonably\s+practicable)\s+steps)"
_PAST: Final = r"(?:used|made|employed|exerted|exercised|(?:under)?taken)"
_EFFORT: Final = re.compile(rf"\b(?:{_STANDARD}|endeavou?r(?:ed|ing))\b", re.I)
_ATTEMPT: Final = re.compile(
    r"\W*(?:(?:[\w'\u2019-]+\s+){0,5}(?:shall|will|must|agrees?\s+to|undertakes?\s+to)\s+)?"
    r"(?:(?:also|have|hereby|continue\s+to|be\s+required\s+to)\s+){0,2}"
    rf"(?:(?:use|make|employ|exert|exercise|(?:under)?take|{_PAST})"
    rf"\s+(?:[\w-]+\s+){{0,6}}{_STANDARD}|endeavou?r(?:s|ed|ing)?\s+to)\b",
    re.I,
)
_TRIED: Final = re.compile(
    rf"\b(?:(?:ha(?:s|ve|d|ving)\s+{_PAST}|despite|in\s+spite\s+of)"
    rf"\s+(?:[\w'\u2019-]+\s+){{0,6}}{_STANDARD}|ha(?:s|ve|d)\s+endeavou?red)\b",
    re.I,
)
_UNTRIED: Final = re.compile(
    r"\b(?:fail(?:s|ed|ing|ure)?\s+to|not|never|without)\s+(?:yet\s+)?$", re.I
)


def unmet_goal(act: str, failure: str) -> bool:
    """Distinguish failing to complete a transfer from failing to try to complete it."""
    lower = act.lower()
    if "effort" not in lower and "endeavo" not in lower and "steps" not in lower:
        return False
    if not _ATTEMPT.match(act):
        return False
    if (tried := _TRIED.search(failure)) and not _UNTRIED.search(failure, 0, tried.start()):
        return True
    return not (_EFFORT.search(failure) or SUCH_BREACH.search(failure))


# "Fails to pay, perform or otherwise comply with any provision" does
# not say which payment was missed. All three verbs share the object.
ALL_PROVISIONS: Final = re.compile(
    r"\bfail(?:s|ed|ure|ing)?\s+to\s+pay(?:\s*,\s*perform)?(?:\s*,)?\s+"
    r"(?:and|or)\s+(?:otherwise\s+)?(?:comply\s+with|perform|observe)\s+"
    r"any\s+(?:provision|term|obligation|covenant)\s+of\s+"
    r"this\s+(?:agreement|contract|lease|licen[cs]e)\b"
    r"(?!\s+(?:relating\s+to|concerning|regarding|as\s+to)\b)",
    re.I,
)
OF_AGREEMENT: Final = re.compile(
    r"\bviolat(?:ion|es?)\s+(?:of\s+)?any\s+(?:provision|term|obligation)s?\s+"
    r"(?:of|in|under)\s+this\s+(?:agreement|contract|lease|licen[cs]e)\b"
    rf"|{ALL_PROVISIONS.pattern}",
    re.I,
)
_SECTION: Final = r"(?:article|(?:sub-?)?(?:clause|section|paragraph)|schedule|exhibit)s?"
_NUMBER: Final = r"(?:\d+(?:\.\d+)*[a-z]?(?:\([a-z0-9]+\))*|(?:\([a-z0-9]+\))+)"
# Only carve out entire clauses. "Except payments withheld under clause 3"
# also mentions clause 3, but does not exclude every payment in it.
_EXCLUDED: Final = re.compile(
    r"\b(?:other\s+than|except(?:ing)?|excluding|save|with\s+the\s+exception\s+of)\s+"
    r"(?:(?:for|any|the|its|a|those|of|in|under|contained|set|out|forth|arising|specified|imposed|by"
    r"|breach(?:es)?|defaults?|obligations?|duties|requirements?|terms?|provisions?|covenants?)\s+){0,8}"
    rf"(?P<cites>{_SECTION}\s+{_NUMBER}"
    rf"(?:\s*(?:,(?:\s*(?:and|or))?|\band\b|\bor\b)\s*(?:{_SECTION}\s+)?{_NUMBER})*)",
    re.I,
)
_THROUGH: Final = re.compile(
    rf"\s*(?:to|through|[-\u2013\u2014])\s*(?:{_SECTION}\s+)?{_NUMBER}", re.I
)


def can_fail(said: str) -> bool:
    """Keep an independent failure before "except for a breach of clause 3"."""
    denied = NO_DUTY.search(said)
    if denied is None:
        return True
    if not _EXCLUDED.match(said, denied.start()):
        return False
    rest = _EXCLUDED.sub(" ", said)
    return not NO_DUTY.search(rest) and bool(FAILURE.search(NO_FAILURE.sub(" ", rest)))


@dataclass(frozen=True, slots=True)
class Exclusions:
    """The words of a named exception and the clauses it excludes."""

    citations: tuple[Range, ...] = ()
    clauses: tuple[Range, ...] = ()

    def cites(self, place: Range) -> bool:
        """Whether the reference is part of an exception."""
        return any(a < place[1] and place[0] < b for a, b in self.citations)

    def excludes(self, place: Range) -> bool:
        """Whether the duty belongs to an excluded clause."""
        return any(a < place[1] and place[0] < b for a, b in self.clauses)

    def remaining(self, within: tuple[Range, ...], size: int) -> tuple[Range, ...] | None:
        """Subtract the exclusions. Empty means everywhere, None means nowhere."""
        if not self.clauses:
            return within
        kept: list[Range] = []
        for start, end in within or ((0, size),):
            at = start
            for a, b in self.clauses:
                if a >= end:
                    break
                if at < a:
                    kept.append((at, a))
                at = max(at, b)
            if at < end:
                kept.append((at, end))
        return tuple(kept) or None


def exclusions(facts: Facts, *places: Range) -> Exclusions | None:
    """Don't treat a clause mentioned only as an exception as the duty broken."""
    cited: list[Range] = []
    targets: set[str] = set()
    for start, end in places:
        for m in _EXCLUDED.finditer(facts.text, start, end):
            a, b = m.span("cites")
            if _THROUGH.match(facts.text, b, end):
                return None  # The two endpoints do not identify every clause in between.
            refs = [r for r in facts.references if a < r.end and r.start < b]
            named = {t for r in refs for t in r.targets}
            if len(named) < len(re.findall(_NUMBER, m["cites"], re.I)) or any(
                not r.targets for r in refs
            ):
                return None  # One or more excluded clauses are unknown.
            cited.append((a, b))
            targets.update(named)
    clauses = sorted(c.range for c in facts.clauses if c.id in targets) if targets else []
    return Exclusions(tuple(cited), tuple(clauses))


_MAIN: Final = re.compile(r"\b(?:shall|may|will|must)\b|;", re.I)


def nearby(facts: Facts, sentence: Range, trigger: Range) -> Exclusions | None:
    """Look beside the trigger, stopping at a new promise or list item."""
    start = max(sentence[0], trigger[0] - 140)
    end = min(sentence[1], trigger[1] + 140)
    if _MAIN.search(facts.text, start, trigger[0]):
        start = trigger[0]
    if stop := _MAIN.search(facts.text, trigger[0], end):
        end = stop.start()
    return exclusions(facts, (start, end))


# Only a defined failure can carry the cause of a remedy from another sentence.
# A notice period, interest rate or remedy whose name mentions default cannot.
_EVENT: Final = re.compile(r"\b(?:default|breach|failure|violation|event)\b\W*$", re.I)
_PROCEDURE: Final = re.compile(r"\b(?:notice|rate|period|interest|date|remed(?:y|ies))\b", re.I)
_NAMES_FAILURE: Final = re.compile(
    r"\b(?:fail(?:s|ed|ing|ure)?\s+to|does\s+not|did\s+not|do\s+not|"
    r"breach(?:es|ed)?\s+(?:of\s+)?(?:any|the|its|this|clause|section|paragraph|article)\b|"
    r"non-?(?:payment|compliance|performance)|violat(?:e[sd]?|ion)\s+of)\b",
    re.I,
)
# Some definitions start after a comma or a line break in the sentence
# that defines them. Keep the lead, stopping at a sentence or list boundary.
_END: Final = re.compile(r"(?<=[.;!?])\s+|\n\s*\n(?!\s*\(\d+\))")
_INVOKES: Final = re.compile(
    r"\b(?:upon|after|on|following|during|by\s+reason\s+of|in\s+(?:the\s+)?(?:event|case)\s+of"
    r"|if|when|where|once|while"
    r"|(?P<cure>(?:fail(?:s|ed|ing|ure)?\s+to|do(?:es)?\s+not)\s+(?:cure|remedy|rectify|correct))"
    r"|(?:give|deliver|send|provide|issue)\s+(?:an?\s+)?(?:written\s+)?notice\s+of)"
    r"\s+(?:(?:an?|the|such|any|each)\s+)?$",
    re.I,
)
_NEGATED: Final = re.compile(
    r"\b(?:unless|except|without|never|no|not)\s+(?:in\s+)?(?:the\s+)?"
    r"(?:event\s+of\s+|occurrence\s+of\s+)?(?:an?\s+|any\s+)?$",
    re.I,
)
_NOT_ACTIVE: Final = re.compile(
    r"\s+(?:by\s+(?:\w+\s+){1,4}?)?(?:(?:if|when)\s+it\s+)?"
    r"(?:notice|interest|rate|period|date|certificate|costs?|fees?|remed(?:y|ies)"
    r"|(?:has|have|is|was|does|shall|will)\s+(?:not|never)"
    r"(?!\s+(?:been\s+)?(?:cured|remedied|corrected))"
    r"|(?:(?:has|have)\s+been|is|was)\s+(?:cured|remedied|corrected|waived|found\s+not\s+to\s+exist)"
    r"|never\s+occurs?)\b",
    re.I,
)
_UNCURED: Final = re.compile(
    r"\s+(?:(?:has|have|is|was|are)\s+not\s+(?:been\s+)?(?:cured|remedied|corrected)"
    r"|remains?\s+(?:uncured|unremedied))\b",
    re.I,
)
_CURE_LEAD: Final = re.compile(
    r"\b(?:if|when|where|once|while|after|unless|except)\s+[^,.;:!?]{1,80}$", re.I
)
_BY: Final = re.compile(r"\s+by\s+[^,.;:!?]{1,80}", re.I)
_MAKE_PAYMENT: Final = re.compile(
    r"^\W*make\s+(?:(?:an?|the|any|all|each|its|their|such|one|initial|final|minimum|scheduled"
    r"|annual|monthly|quarterly|weekly|daily|timely|full|partial|advance|instalment|installment)"
    r"\s+){0,3}payments?\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Invocation:
    """A passage referring to a defined failure and the definitions it relies on."""

    trigger: Range
    path: tuple[Range, ...]


def definition(text: str, term: Term) -> Range | None:
    """Keep the failure a term names, with its original lead and exact offsets."""
    if not _EVENT.search(term.term) or _PROCEDURE.search(term.term) or term.end - term.start > 1200:
        return None
    start = max(0, term.start - 500)
    for boundary in _END.finditer(text, start, term.end):
        if boundary.end() > term.start:
            break
        start = boundary.end()
    end = term.end
    while end < min(term.end + 3, len(text)) and text[end] in "\u201d\u2019\"')":
        end += 1
    said = text[start:end]
    if NO_FAILURE.search(said) or NO_DUTY.search(said) or NOT_AGREED.search(said):
        return None
    if not (_NAMES_FAILURE.search(said) or _UNCURED.search(said)):
        return None
    return start, end


def invocation(text: str, place: Range, use: Range, *, cure_only: bool) -> Range | None:
    """Recognize an event being invoked or left uncured, not a casual mention."""
    before, after = text[place[0] : use[0]], text[use[1] : place[1]]
    match = _INVOKES.search(before)
    if not match or _NEGATED.search(before):
        return None
    if cure_only and not match["cure"] and not _UNCURED.match(after):
        return None
    if _NOT_ACTIVE.match(after) or _NEGATED.search(before[: match.start()]):
        return None
    # With no extracted condition, the invocation itself supplies the evidence.
    # Keep the party in "if A fails to cure ..." and "... Default by A".
    start, end = place[0] + match.start(), use[1]
    if match["cure"] and (lead := _CURE_LEAD.search(text, max(0, start - 100), start)):
        if re.match(r"(?:unless|except)\b", lead[0], re.I):
            return None
        start = max(place[0], lead.start())
    if tail := _BY.match(after) or _UNCURED.match(after):
        end += len(tail[0].rstrip())
    return start, end


def makes_payment(action: str) -> bool:
    """Recognize the active counterpart of 'a payment shall be made'."""
    return bool(_MAKE_PAYMENT.match(action))
