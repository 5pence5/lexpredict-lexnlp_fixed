# SPDX-License-Identifier: MIT
"""Read the clauses that say what follows when one particular duty is not performed.

"If the Supplier fails to submit a report on time, the Buyer may withhold payment" says
whose failure it is and what was not done. Each such failure is read from the sentence
it stands in, and matched to the duties it can be a failure of: by who has to act, by the
words that say what was not done, and by where the duty stands.

A passage is left out when no duty fits well enough, or when the sentence takes a remedy
away instead of giving one.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate
from math import log
from typing import Final

from . import (
    breach_refs,
    breach_reports,
    breach_reviews,
    breach_topics,
    duty_terms,
    late_payments,
    remittances,
    requirements,
    service_levels,
    signature_events,
    signature_failures,
    transfer_events,
    unmet,
)
from .any_breach import GIVES_REMEDY, can_fail, default_only, folded, foreign_terms, sentences
from .facts import Facts, Norm, Range
from .topics import NEAR
from .who import UNKNOWN, Parties, Who
from .words import FAILURE, NO_FAILURE, PAYS, content

_X: Final = re.I | re.X
# Before trying each pattern below, check for a stem required by every
# alternative. _MISSED is common to _SAME, _UNPAID and _NOT_DONE.
_MISSED: Final = re.compile(r"fail|refus|neglect|omit|omiss|not\b|n['\u2019]t")
_NO: Final = re.compile(r"no\s")
_MAY_REPEAT: Final = re.compile(
    r"attempt|otherwise|else|breach|violat|non|assignment|transfer|purported"
)
_MAY_OWE: Final = re.compile(r"due|late|delinquent|unpaid|arrear|delay|miss|underpa|non-?payment")
_MAY_BAN: Final = re.compile(
    r"authori|improper|prohibited|permitted|impermissible|allowed|violat|breach|provided|without"
)
_MAY_BREAK: Final = re.compile(r"breach|violat|contraven|non|default|disregard|deviat|contrary")
_MONEY: Final = (
    r"(?:payments?|amounts?|sums?|invoices?|balances?|fees?|charges?|royalt(?:y|ies)"
    r"|instal?lments?|rents?|mon(?:ies|ey|eys)|dues|premiums?|price|deposits?)"
)
# These also cover "delay in making ..." and "no consideration is received".
_PAYMENT: Final = re.compile(rf"pay|paid|remit|making|consideration|{_MONEY}")
# Not paid, or paid late. What is not paid may stand on either side.
_UNPAID: Final = re.compile(
    rf"""\b(?:
        (?:past[\s-]due|overdue|late(?!\s+(?:fees?|charges?)\b)|delinquent)\s+
              (?:\w+\s+){{0,3}}?{_MONEY}
      | {_MONEY}\b(?:(?!\b(?:will|shall|may|must|if)\b)[^.;:]){{0,140}}?\b(?:(?:not
      |n['\u2019]t)\s+(?:been\s+|be\s+)?(?:\w+\s+)?
              (?:paid|received|made|settled|remitted)
          | (?:is|are|becomes?|remains?|be)\s+(?:\w+\s+)?
              (?:past\s+due|overdue|late|unpaid|delinquent|in\s+arrears?)
          | overdue | past\s+due | in\s+arrears?)
      | (?:fail(?:s|ed|ure|ing)?|refus(?:es|ed|al)|neglect(?:s|ed)?|omits?)\s+to\s+(?:\w+\s+
      ){{0,2}}?
          (?:pay|make\s+(?:\w+\s+){{0,4}}?(?:payments?|instal?lments?)|remit)
      | (?:does|do|did|has|have|is|are)\s*(?:not|n['\u2019]t)\s+(?:\w+\s+)?
          (?:pay|paid|remit(?:ted)?|make\s+(?:\w+\s+){{0,3}}?payments?)
      | non-?payment | late\s+(?:\w+\s+)?payments?
      | (?:late|(?<!shall\s)(?<!may\s)(?<!will\s)delay)\s+(?:in\s+)?
          (?:making|paying)\s+(?:\w+\s+){{0,3}}?(?:payments?|instal?lments?)?
      | miss(?:es|ed)?\s+(?:\w+\s+){{0,2}}?payments?
      | (?:is|are|was|were|be)\s+late\s+(?:in\s+)?(?:making|paying|with)\s+[^.;,]{{0,30}}?{_MONEY}
      | no\s+(?:\w+\s+)?(?:{_MONEY}|consideration)\s+(?:is|are|has|have)\s+(?:been\s+)?
          (?:paid|received|made)
      | underpa(?:id|ys?)
      | punctual\s+payment\b[^.;]{{0,80}}?\bnot\b
    )\b""",
    _X,
)
# What somebody did not do, with the words that say what.
_NOT_DONE: Final = re.compile(
    r"""\b(?:
        (?:fail(?:s|ed|ure|ures|ing)?|refus(?:es?|ed|al)|neglect(?:s|ed)?|omi(?:ts?|tted|ssion))
           (?:\s*\([^)]*\)|\s*,[^,.;]{1,60},)?\s+
           (?:(?:by|of|on)\s+[^.;,]{1,60}?\s+(?:part\s+)?)?
           (?:for\s+any\s+reason\s+)?(?:timely\s+)?to\s+(?P<do>(?!or\s)\S[^;]*)
      | (?:does|do|did|has|have|is|are|was|were|be|been|shall|should)\s*(?:not|n['\u2019]t)?
           (?<=not|n['\u2019]t)\s+(?:yet\s+|so\s+|be\s+|been\s+|being\s+|timely\s+|duly\s+
             |then\s+)*(?P<not>[a-z][^;]*)
      | (?<!\w)no\s+(?P<none>\w[^.;,]{0,50}?\s(?:is|are|has|have)\s+(?:been\s+)?
           (?:received|given|made|sent|provided|submitted|delivered|served|filed))\b
      | no\s+longer\s+(?P<longer>(?:compl|me?et|maintain|perform|provid|satisf|conform)[^;]*)
      | falls?\s+below\s+(?P<below>[^;]*)
    )""",
    _X,
)
# "Breach of the confidentiality obligations": the thing broken is named.
_BROKEN: Final = re.compile(
    r"""\b(?:breach(?:es|ed|ing)?|violat(?:es?|ed|ing|ions?)|contraven(?:es?|ed|ing|tion)
          |non-?(?:compliance|performance|observance|delivery|conformity)|default(?:s|ed)?
          |disregard|deviat(?:es?|ed|ions?)(?=\s+from)|contrary(?=\s+to))
        \s*(?:of|with|in|under|from|to|by\s+[^.;,]{1,40}?\s+of)?\s+
        (?P<what>(?:the|this|any|its|their|his|her|your|our|such|that|a)?\s*[^;]*)""",
    _X,
)
_UNALLOWED: Final = re.compile(
    r"""\b(?:unauthori[sz]ed|improper|prohibited|unpermitted|impermissible)\s+
      (?!by\b|from\b|to\b|in\b|under\b|and\b|or\b|persons?\b|access\b)(?P<what>[^;]*)
      | \b(?P<use>(?:use|disclosure|assignment|transfer|copying|reproduction
      |sublicen\w+)\b[^.;]{0,90}?)
        \b(?:not\s+(?:\w+\s+)?(?:permitted|authori[sz]ed|allowed)|in\s+violation\s+of|in\s+
          breach\s+of
          |other\s+than\s+as\s+(?:permitted|provided|authori[sz]ed)
          |without\s+(?:\w+\s+){0,4}?(?:consent|approval|permission|authori[sz]ation))""",
    _X,
)
# "Any attempt to do so", "failure to do so": the duty just stated.
_SAME: Final = re.compile(
    r"""\b(?:fail(?:s|ed|ure|ing)?|refus(?:es?|ed|al)|omi(?:ts?|ssion)|neglect(?:s|ed)?)
          \s+(?:by\s+[^.;,]{1,60}?\s+)?to\s+(?:do\s+(?:so|this|that)|so\s+\w+)\b
      | \b(?:do(?:es)?|did|has|have)\s*(?:not|n['\u2019]t)\s+(?:do|done)\s+(?:so|this|that)\b
      | \battempts?\s+to\s+do\s+so\b
      | \bfailing\s+(?:which|this|that)\b
      | (?:(?<!would\s)(?<!unless\s)\botherwise|\bor\s+else|\bif\s+not)\b
          (?=,?\s+(?!be\b|than\b|\w+(?:able|ible|ed)\b)(?:\w+\s+){1,6}?(?:will|shall|may|must|can)\b)
      | \b(?:fail\w*\s+to|not)\s+(?:\w+\s+)?(?:meet|comply\s+with|satisfy|observe)\s+(?:any\s+
      of\s+)?
          (?:such|this|that|these|those)\b(?!\s+(?:agreement|contract|lease|licen[cs]e|terms
            |deed|note|clause|section|article|paragraph|schedule|part))
      | \b(?:breach\w*|violat\w+)\s+(?:of\s+)?(?:this|such)\s+(?:covenant|requirement|provision
      |restriction)\b
      | \bfailure\s+to\s+(?:comply|adhere|meet|observe|satisfy)\s+(?:\w+\s+)?(?:with\s+)?(?:to\s+)?
          (?:these|this|such|the\s+(?:above|foregoing))\b(?!\s+(?:agreement|contract|lease
            |licen[cs]e|terms))
      | ^\W*(?:any\s+)?(?:such\s+)?(?:breach|violation|failure|non-?compliance)\s+(?:may|will
      |shall|can)\b
      | \bany\s+(?:such\s+)?(?:assignment|transfer|attempt|purported\s+\w+)\s+(?:\w+\s+){0,3}?
          (?:in\s+(?:violation|breach|contravention)|without\s+such|contrary\s+to|not\s+in)\b
    """,
    _X,
)
_ENDS_WHAT: Final = re.compile(
    r"""[,;:]|\.\s|\b(?:shall|will|may|must|then|and\s+(?:such|the|if|fails?|does|has)
        |which|or\s+(?:if|fails?|otherwise|is|does|has)|as\s+(?:required|provided|set|specified
        |described)
        |in\s+accordance|pursuant|under\s+this|hereunder|within|by\s+(?:the\s+)?(?:due|date|year
        |\d)|for\s+(?:any|an?|two|three|more|\d)\s|in\s+an?\s+timely|at\s+the\s+time|during
        |called\s+for|required\s+by
        |on\s+or\s+before|(?:is|are)\s+(?:a|an|deemed)|constitutes?|results?)\b""",
    _X,
)
# What opens the clause that a "not" stands in. Only a condition can tell of a failure.
_OPENS: Final = re.compile(
    r"""(?P<when>\b(?:if|where|when|whenever|should|(?:event|case|extent)\s+(?:that\s+)?
      |determines?\s+that
          |reveals?\s+that|(?:or|and)\s+(?:if|where)|satisfied\s+that|opinion\s+that)\b)
      |[,;:]|\.\s|\b(?:that|which|who|whom|because|as|then|shall|will|may|must|and\s+(?:the|any
      |it))\b""",
    _X,
)
# What a sentence must say to give something for a failure.
_GIVES: Final = re.compile(
    r"""\b(?:shall|will|may|must|can|is|are|has|have|agrees?|entitled|reserves?|constitutes?
      |results?|deemed|liable|responsible|charged?|indemnif\w+|terminat\w+|cancel\w*|void)\b
      |\w['\u2019]ll\b""",
    _X,
)
# Words that take a remedy away, or only speak of one.
_DENIES: Final = re.compile(
    r"""\b(?:waive[rsd]?|waiver)\b
      |\bfailure\b[^.;]{0,90}?\bto\s+(?:\w+\s+){0,3}?(?:enforce|insist|exercise|object|require
      |assert)\b
      |\b(?:shall|will|is|are|may|be)\s+not\s+(?:be\s+)?(?:\w+\s+)?(?:liable|responsible|relieve
      |affect
          |entitled\s+to\s+assert|prejudice|excuse|invalidate|impair|constitute|deemed|considered|in\s+breach|in\s+default)
      |\bnot\b[^.;]{0,30}?\bconstrued\b|\bnot\s+(?:result|constitute)\b|\bmaterial\s+adverse\s+effect\b
      |\bneither\s+party\b|\bin\s+no\s+event\b|\bno\s+party\b|\bnot\s+exceed\b
      |\bforce\s+majeure\b|\bbeyond\s+(?:\w+\s+){0,5}?control\b|\bnotwithstanding\s+any\s+fail
      |\brepresents?\s+(?:and|that)\b|\bwarrants?\s+that\b|\bto\s+(?:the\s+)?(?:best\s+of\s+
      )?\w+\s+knowledge
      |\bnothing\s+(?:in|herein|contained)\b|\bsurviv\w+|\bfor\s+example\b|\blimitations?\s+
      (?:of|on)\s+liab\w+""",
    _X,
)
# "Has not been agreed", "is not enforceable": nobody has failed at anything.
_NO_FAILING: Final = re.compile(
    r"""^\W*(?:such\s+)?(?:(?:be\s+)?(?:enforce\w*|valid|limited|required|obligat\w+|obliged|applicable
      |apply|includ\w+
        |available|possible|practica\w+|contain|exceed|constitute|a|an|the|in\s+(?:default
        |breach|conflict)
        |otherwise|entitled|liable|exercis\w*|elect\w*|renew\w*|agree\w*|resol\w+|reach\w*
        |settl\w+|wish
        |want|intend|legally|permitted|covered|subject|due|less|more|waive\w*|insist|necessar\w+
        |owned
        |know\w*|become|cho(?:ose|sen)\w*|reject\w*|disapprov\w*|consider\w*|support\w*
        |result\w*|exist\w*|qualify|occur\w*|happen\w*|used?\s+(?:in|at)|need|been\s+used
        |request\w*|require[sd]?|elect\w*|accept\s+the\s+proposed|yet|relieve|affect|only|merely
        |have|prohibited|to\s+be|cure[ds]?|remed(?:y|ied)|correct(?:ed)?
        |satisfied|achieved|attained|all\s+(?:of\s+)?the|increas\w+|decreas\w+|rectif(?:y|ied)|unreasonabl\w+))\b""",
    _X,
)
_MEANS: Final = re.compile(
    r"\bas\s+if\s+[^.;,]{0,60}$|\brisks?\s+of\s+(?:\w+\s+)?$|"
    r"[\"\u201d\u2019']\s*(?:\w+\s+)?(?:means?|is\s+(?:the|deemed)|amount)\b|\bmeans\b|\bhas\s+"
    r"the\s+meaning"
    r"|\b(?:notice|notified|notif\w+)\s+(?:in\s+writing\s+)?of\s+(?:any\s+|such\s+|the\s+|a\s+"
    r")?$|\b(?:may|can|right\s+to|entitled\s+to)\s+(?:\w+\s+)?$|\b(?:except|excluding|other\s+"
    r"than|unless|whether|alleges?|provided\s+that\s+no)\b[^,;]{0,80}$",
    re.I,
)
# What shows that a condition is over: its main clause, a new sentence, or an "as if".
_MAIN: Final = re.compile(
    r"\b(?:shall|will|may|must|as\s+if)\b(?!\s*$|\s+(?:not\b|fail|refus|neglect|have\s+(?:not|fail)|occur|happen|exist))|\.\s",
    re.I,
)
_LATE: Final = re.compile(
    r"\b(?:late(?!\s+fees?)|overdue|past[\s-]due|delinquent|arrears?|when\s+due|due\s+date|by\s+the"
    r"|not\s+(?:been\s+)?(?:paid|received|made)|non-?payment|within)\b",
    re.I,
)
_WHEN: Final = re.compile(
    r"\b(?:(?<!\bas\s)(?<!\beven\s)if|where|when|whenever|should|(?:event|case|extent)\s+that|determines?"
    r"|reveals?|failing|(?P<noun>(?:event|case|consequence|a\s+result|reason)\s+of|upon|arising\s+from))\b"
    r"|\b(?:any|each|a|no)\s+(?:\w+\s+){1,3}(?:that|who|which)\s*$",
    re.I,
)
_ANY: Final = re.compile(
    r"\b(?:any|each|every|failures?|failing|refusal|omission|late|unpaid|non-?payment)\b", re.I
)
_RUNS_ON: Final = re.compile(
    r"\b(?:bears?|accrues?|subject\s+to|charged?|incur|pay|payable|assess\w*|carry|attract"
    r"|add(?:ed)?|impos\w+|lev(?:y|ied)|results?|claim|recover|demand)\b",
    re.I,
)
_ENDS_UP: Final = re.compile(
    r"\b(?:results?|lead|constitutes?|cease|reject\w*|refus\w*|invalid|void|cause|bear|charge[ds]?"
    r"|penalt\w+|cost|expense|deemed|considered|declin\w*|disqualif\w+|not\s+be)\b",
    re.I,
)
_RUNS: Final = re.compile(r"\b(?:finance|service\s+(?:fee|charge))\b", re.I)
_TO_BE_PAID: Final = re.compile(
    rf"\b(?:shall|must|will|agrees?\s+to|to)\s+(?:\w+\s+){{0,2}}?(?:pay|be\s+(?:\w+\s+)?(?:paid"
    rf"|payable|due))\b"
    rf"|\b{_MONEY}\b[^.;]{{0,60}}?\b(?:is|are|shall\s+be|will\s+be|must\s+be)\s+(?:\w+\s+)?"
    r"(?:made|due|payable|paid)\b",
    re.I,
)
_ONLY_WHEN: Final = re.compile(
    r"\b(?:if|where|when|whenever|unless|provided\s+that|in\s+the\s+event(?:\s+that)?)\b"
    r"[^,;.]*",
    re.I,
)
_UNDER: Final = re.compile(
    r"\b(?:compl(?:y|iance)\s+with|breach(?:es|ed)?(?:\s+of)?|violat\w+(?:\s+of)?|under"
    r"|pursuant\s+to|required\s+by"
    r"|accordance\s+with|contained\s+in|set\s+(?:out|forth)\s+in|obligations?\s+(?:in|of)|by"
    r"|with|of)\s+(?:the\s+)?"
    r"(?:\w+\s+){0,4}$(?<!other\sthan\s)",
    re.I,
)
_ACTIVE: Final = re.compile(
    r"\b(?:fail(?:s|ed)?|refus(?:es?|ed)|neglect(?:s|ed)?|omit(?:s|ted)?|(?:does|do|did|has"
    r"|have)\s+not)\b",
    re.I,
)
# "Cause it to fail to qualify", "omits to state a material fact": no duty of anyone's.
_NOT_FINITE: Final = re.compile(r"\b(?:to|would|could)\s+(?:so\s+)?$", re.I)
_MISSTATED: Final = re.compile(r"omi\w+\s+to\s+state\b", re.I)
_MADE_GOOD: Final = re.compile(
    r"\b(?:cure[ds]?|remed(?:y|ied)|acts?\s+or)\s+(?:(?:its|such|any|the)\s+)?$", re.I
)
_THIS_PART: Final = re.compile(
    r"\b(?:comply|compliance|breach|violat\w+|accordance)\s+(?:with|of)\s+(?:the\s+\w+\s+of\s+"
    r")?this\s+"
    r"(?:clause|section|article|paragraph|schedule)\b",
    re.I,
)
_CITED: Final = re.compile(
    r"\b(?:articles?|sections?|clauses?|paragraphs?|sub-?(?:section|clause|paragraph)s?"
    r"|schedules?)\s+\(?[\dA-Z]",
    re.I,
)
# Words so common in contracts that they do not tell one duty from another.
_LOOSE: Final = frozenset(
    content(
        "obligation duty provide provided perform comply compliance make made required require term"
        " provision condition covenant such any other including applicable set forth failure fail"
        " breach manner timely time respect accordance party its due hereof foregoing material"
        " event violation default requirement written prior notice receive given give use"
        " responsibility prompt promptly fashion submit fully proper properly obtain furnish "
        "time act threaten contain consent approval approve"
    )
)
_TOPIC: Final = re.compile(
    r"\W*(?:(?:any|all|each|the|its|their|his|her|your|our|\w+['\u2019]s?)\s+(?:of\s+(?:the"
    r"|its)\s+)?)?"
    r"(?:\w+[\s-]+){1,4}?(?:obligations?|covenants?|provisions?|requirements?|restrictions?"
    r"|undertakings?"
    r"|standards?|dut(?:y|ies)|instructions?|polic(?:y|ies)|rules?)\b"
    r"|\W*(?:the\s+|its\s+|any\s+)?(?:confidential\w*|exclusivity|non-?\w+)\b",
    re.I,
)
# A breach of a law, a licence or another contract, or of a warranty, breaks no duty here.
_NOT_HERE: Final = re.compile(
    r"\b(?:laws?|regulations?|statut\w+|act|warrant(?:y|ies)|representations?|data\s+protection)\b"
    r"|\b(?:any|the|its|all)\s+(?:of\s+(?:the|its)\s+)?(?:\w+\s+)?(?:provisions?|terms?"
    r"|obligations?|covenants?"
    r"|duties|requirements?)\s+(?:of|under|in|contained|set)\b|\bother\b",
    re.I,
)
_LONGEST: Final = 110  # characters that say what was not done


@dataclass(frozen=True, slots=True)
class Named:
    """A passage that says what follows when these duties are not performed."""

    start: int
    end: int
    trigger: Range
    duties: tuple[str, ...]
    how: str
    """How the failure was identified, including adverse events that still need review."""
    score: float

    def as_data(self) -> dict[str, object]:
        """Return plain data that can be kept on a node."""
        return {
            "place": (self.start, self.end),
            "trigger": self.trigger,
            "duties": self.duties,
            "how": self.how,
            "score": self.score,
        }


@dataclass(slots=True)
class _Duty:
    norm: Norm
    who: tuple[str, ...]
    words: set[str]
    said: str
    act: str
    home: tuple[str, ...]
    place: int = field(default=0)
    """Its number in the list of duties, which is in the order of the text."""


@dataclass(frozen=True, slots=True)
class _Failure:
    """A failure that a sentence speaks of. Offsets are into the sentence."""

    how: str
    start: int
    end: int
    what: str = ""
    """The words that say what was not done."""
    verb: str = ""
    """The stem of what was not done: "submit" in "failed to submit a report"."""


type _Found = tuple[Sequence[_Duty], float]
type _Fits = Callable[[_Duty], bool]


def _untagged_event(
    facts: Facts, parties: Parties, place: Range, event: unmet.Event | service_levels.Credit
) -> Named | None:
    """Keep a suggestion when the remedy itself has no norm to link to."""
    start, end = place
    a, b = event.trigger
    trigger = start + a, start + b
    if any(n.start <= trigger[0] < n.end for n in facts.norms):
        return None
    if breach_refs.denies_remedy(facts.text[start:end]):
        return None
    if not (holder := event.actor(facts.text, place, parties)):
        return None
    source = event.source(facts, start, parties, holder)
    return Named(start, end, trigger, (source.id,), "event", 0.8) if source else None


def _special_cases(said: str, lower: str) -> Iterator[Range]:
    """Set aside the phrases handled by a more specific failure rule."""
    if "violating" in lower or "breaching" in lower:
        yield from (m.span() for m in breach_refs.RESTRAINT.finditer(said))
    if "late" in lower or "overdue" in lower:
        yield from (m.span() for m in late_payments.SERVICE_CHARGE.finditer(said))
    if "remitted" in lower:
        yield from (m.span() for m in remittances.UNREMITTED.finditer(said))
    if "satisfied" in lower or "maintained" in lower:
        yield from breach_reviews.statements(said)


def _event(said: str, lower: str) -> unmet.Event | service_levels.Credit | None:
    """Try the detailed rules only when the sentence can contain the relevant event."""
    if "credit" in lower and (credit := service_levels.credit(said)):
        return credit
    # A missing notice, an uncured defect or a lapse of cover.
    if (
        "noti" in lower
        or "defect" in lower
        or "fault" in lower
        or "deficien" in lower
        or "lapse" in lower
    ) and (failure := unmet.read(said)):
        return failure
    if "pay" in lower or "damages" in lower:
        return unmet.charge(said)
    return None


def _uncovered(said: str, lower: str, taken: list[Range]) -> Iterator[_Failure]:
    """Skip overlaps, including any passage taken while handling an earlier match."""
    failures = _Reader.failures(said, lower)
    if not failures or default_only(said):
        return
    # A restraint names the person bound by "this covenant". Guessing
    # the previous duty would lose that constraint and the clause boundary.
    taken.extend(_special_cases(said, lower))
    for one in failures:
        if not any(a < one.end and one.start < b for a, b in taken) and not _Reader.turned_down(
            one, said
        ):
            yield one


def read_named(
    facts: Facts,
    parties: Parties,
    bound: Mapping[str, Iterable[str]],
    *,
    roles: Mapping[str, str] | None = None,
    parts: Sequence[Range] | None = None,
    terms: duty_terms.Index | None = None,
) -> list[Named]:
    """Return the passages that name a failure, with the duties it is a failure of.

    ``bound`` says which parties owe each duty. ``roles`` keeps their capacities distinct.
    """
    if not facts.norms:
        return []
    # The duty indexes can be expensive for long contracts. Only build them
    # once a sentence offers a remedy for a particular failure.
    reader = None
    standards = requirements.Index(facts, bound)
    out: list[Named] = []
    for start, end in sentences(facts.text) if parts is None else parts:
        if end - start > _TOO_LONG:
            continue
        said = facts.text[start:end]
        lower = folded(said)
        taken: list[Range] = []
        if cue := requirements.CAUSE.match(facts.text, start, end):
            stop = facts.text.find(";", cue.end(), end)
            stop = stop if stop >= 0 else end
            if claim := standards.read(cue, stop):
                out.append(Named(start, stop, claim.trigger, claim.duties, "same", 0.9))
            taken.append((0, cue.end() - start))
        if event := _event(said, lower):
            # Even where receipt is missing, sending the notice might have
            # discharged the duty. Do not retry this as an admitted failure.
            taken.append(event.trigger)
            if named := _untagged_event(facts, parties, (start, end), event):
                out.append(named)
        for one in _uncovered(said, lower, taken):
            if reader is None:
                reader = _Reader(facts, parties, bound, roles)
                if not reader.duties:
                    return []
            place = (start + one.start, start + one.end)
            actor = None
            if owner := parties.failure_owner(place):
                place, actor = owner
                if not actor.parties:
                    continue
            found = reader.match(one, (start, end), actor)
            if not found and one.how == "unpaid" and late_payments.debts(one.what):
                # Do not retry "fails to pay rent" as a generic failure of
                # the only payment, such as a deposit measured by the rent.
                taken.append((one.start, one.end))
            if found:
                terms = terms or duty_terms.Index(facts)
                if terms.due_by(place, end) or terms.invoked(place):
                    continue  # The definition supplies the clause to check.
                if terms.events.overlapping(*place) and not GIVES_REMEDY.search(said):
                    continue  # Naming the failure does not itself impose a remedy.
                omitted = breach_refs.nearby(facts, (start, end), place)
                if omitted is None:
                    continue
                ids = tuple(
                    d.norm.id
                    for d in found[0]
                    if not omitted.excludes(d.norm.action or d.norm.range)
                    and (
                        one.how != "not_done"
                        or breach_topics.consistent(said[one.start : one.end], d.act, d.norm.kind)
                    )
                )
                if not ids:
                    continue
                taken.append((one.start, one.end))
                out.append(Named(start, end, place, ids, one.how, found[1]))
    return out


class _Homes:
    """Tells which clauses hold a place, without a look at every clause."""

    def __init__(self, facts: Facts) -> None:
        self._cuts = sorted({at for c in facts.clauses for at in (c.start, c.end)})
        opened: defaultdict[int, list[tuple[int, int, str]]] = defaultdict(list)
        closed: defaultdict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for order, c in enumerate(facts.clauses):
            if c.start < c.end:
                clause = (c.start - c.end, order, c.id)
                opened[c.start].append(clause)
                closed[c.end].append(clause)
        self._held: list[tuple[str, ...]] = []
        holding: set[tuple[int, int, str]] = set()
        for cut in self._cuts:
            holding.difference_update(closed[cut])
            holding.update(opened[cut])
            self._held.append(tuple(name for _, _, name in sorted(holding)))

    def at(self, position: int) -> tuple[str, ...]:
        """Return the clauses that hold a position, the largest first."""
        k = bisect_right(self._cuts, position) - 1
        return self._held[k] if k >= 0 else ()


class _Reader:
    def __init__(
        self,
        facts: Facts,
        parties: Parties,
        bound: Mapping[str, Iterable[str]],
        roles: Mapping[str, str] | None = None,
    ) -> None:
        self.facts, self.parties, self.text = facts, parties, facts.text
        self.recipients = transfer_events.Recipients(self.text, parties)
        self.roles = (
            roles
            if roles is not None
            else {n.id: parties.subject(n.bearer).role for n in facts.norms if n.bearer}
        )
        self.names = {w for name in parties.names for w in content(name)}
        self.homes = _Homes(facts)
        self.duties = [
            _Duty(
                norm,
                tuple(bound.get(norm.id, ())),
                content(self.unconditional(norm), self.names),
                self.says(norm.range),
                self.says(norm.action or norm.range),
                self.home(norm.start),
            )
            for norm in sorted(facts.norms, key=lambda n: (n.start, n.end))
            if can_fail(norm.kind, self.says(norm.range), self.says(norm.action or norm.range))
            and not self.follows(norm)
        ]
        for place, d in enumerate(self.duties):
            d.place = place
        self.starts = [d.norm.start for d in self.duties]
        self.reach = [*accumulate((d.norm.end for d in self.duties), max)]
        """How far the duties up to each one reach."""
        self.inside: defaultdict[str, list[_Duty]] = defaultdict(list)
        """The duties in each clause."""
        for d in self.duties:
            start, end = breach_refs.target(d.norm)
            covers_end = set(self.home(end - 1))
            for home in self.home(start):
                if home in covers_end:
                    self.inside[home].append(d)
        self.bearers = {
            w for d in self.duties if d.norm.bearer for w in content(self.says(d.norm.bearer))
        }
        self.counts: Counter[str] = Counter(w for d in self.duties for w in d.words)
        self.weights = {w: self.weight(w) for w in self.counts}
        self.sizes = [sum(self.weights[w] for w in d.words) for d in self.duties]
        self.using: defaultdict[str, set[int]] = defaultdict(set)
        """The places of the duties that use each word."""
        for d in self.duties:
            for w in d.words:
                self.using[w].add(d.place)

    def says(self, where: Range) -> str:
        return self.text[where[0] : where[1]]

    def follows(self, norm: Norm) -> bool:
        """Whether a duty is itself what follows from a failure."""
        said = [self.says(c) for c in norm.conditions]
        if any(FAILURE.search(NO_FAILURE.sub(" ", c)) for c in said):
            return True
        return bool(_NO_DUTY.search(self.says(norm.range)))

    def unconditional(self, norm: Norm) -> str:
        """Return the words of a duty without those that only say when it applies."""
        said = self.says(norm.range)
        for start, end in norm.conditions:
            a, b = max(start, norm.start) - norm.start, min(end, norm.end) - norm.start
            if a < b and not (norm.action and norm.action[0] - norm.start < b):
                said = said[:a] + " " * (b - a) + said[b:]
        return _ONLY_WHEN.sub(lambda m: " " * len(m[0]), said)

    def home(self, position: int) -> tuple[str, ...]:
        """Return the clauses that hold a position, the largest first."""
        return self.homes.at(position)

    def weight(self, word: str) -> float:
        """How much a word tells one duty of this contract from another."""
        seen = max(1, *(self.counts.get(w, 0) for w in (word, *NEAR.get(word, ()))))
        rare = log(1 + len(self.duties) / (seen + 0.5))
        return rare * (0.2 if word in _LOOSE else 1.0)

    # -- what went wrong ------------------------------------------------------

    @staticmethod
    def turned_down(one: _Failure, said: str) -> bool:
        """Whether a sentence gives no remedy for a failure it speaks of."""
        if breach_refs.ALL_PROVISIONS.match(said, one.start):
            return True
        if one.how == "unpaid" and (
            late_payments.denied(said) or late_payments.LATE_ITEM.search(one.what)
        ):
            return True
        rest = said[: one.start] + " " + said[one.end :]
        near = said[max(0, one.start - 200) : one.end + 260]
        if _DENIES.search(near) or not _GIVES.search(rest) or _MEANS.search(said[: one.start]):
            return True
        if breach_refs.denies_remedy(near, min(one.start, 200)) or foreign_terms(
            said, (one.start, one.end)
        ):
            return True
        if one.how == "same":
            return False
        lead = said[max(0, one.start - 260) : one.start + 12]
        end = min(one.start, 260)
        opened = list(_WHEN.finditer(lead))
        if opened:
            gap = lead[opened[-1].end() : max(opened[-1].end(), end)]
            loose = opened[-1]["noun"] and ("," in gap or len(gap) > _NEAR)
            if not loose and not _MAIN.search(gap):
                return False
        if one.how == "unpaid":
            late = _LATE.search(said, one.start, one.end + 40)
            charge = _RUNS.search(rest) or late_payments.INTEREST_DUE.search(rest)
            return not (late and charge and _RUNS_ON.search(rest))
        if one.how == "not_done" and not _ANY.match(said, one.start):
            return True
        return not GIVES_REMEDY.search(rest) and not (_ANY.search(lead) and _ENDS_UP.search(rest))

    @classmethod
    def failures(cls, said: str, lower: str | None = None) -> list[_Failure]:
        """Return each failure that a sentence speaks of."""
        if lower is None:
            lower = folded(said)
        missed = _MISSED.search(lower)
        same = missed or _MAY_REPEAT.search(lower)
        out = [
            _Failure("same", *m.span())
            for m in (_SAME.finditer(said) if same else ())
            if not _NOT_FINITE.search(said, 0, m.start())
        ]
        negative = missed or _NO.search(lower)
        unpaid = (negative or _MAY_OWE.search(lower)) and _PAYMENT.search(lower)
        place = (0, len(said))
        if (
            unpaid
            and ("interest" in lower or "penalt" in lower or "charge" in lower or "fee" in lower)
            and late_payments.INTEREST_DUE.search(said)
        ):
            place = late_payments.trigger(said, place)
        words = late_payments.without_fee_label(said) if unpaid and "late" in lower else said
        for m in _UNPAID.finditer(words, *place) if unpaid else ():
            sum_ = m[0]
            if _SUM_FOLLOWS.search(sum_):  # "fails to pay" is followed by what
                sum_ += cls.cut(said[m.end() : min(place[1], m.end() + 60)])
            out.append(_Failure("unpaid", *m.span(), sum_))
        if negative or "fall" in lower:
            out += cls.not_done(said)
        for m in _UNALLOWED.finditer(said) if _MAY_BAN.search(lower) else ():
            end = m.start() + min(len(m[0]), _LONGEST)
            out.append(_Failure("banned", m.start(), end, cls.cut(m["what"] or m["use"])))
        for m in _BROKEN.finditer(said) if _MAY_BREAK.search(lower) else ():
            what = cls.cut(m["what"])
            if (_TOPIC.match(what) and not _NOT_HERE.search(what)) or _CITED.search(what):
                out.append(_Failure("broken", m.start(), m.start("what") + len(what), what))
        return out

    @classmethod
    def not_done(cls, said: str) -> list[_Failure]:
        """Return what a sentence says somebody did not do, or was not done."""
        out: list[_Failure] = []
        at = 0
        while (m := _NOT_DONE.search(said, at)) is not None:
            at = m.start() + 4
            key = next(k for k in ("do", "not", "none", "longer", "below") if m[k] is not None)
            what = cls.cut(m[key])
            if key in {"not", "do", "none"} and _NO_FAILING.search(what):
                continue
            if _MADE_GOOD.search(said, 0, m.start()) or _MISSTATED.match(said, m.start()):
                continue
            if key == "do" and _NOT_FINITE.search(said, 0, m.start()):
                continue
            begin, end = m.start(), m.start(key) + len(what)
            named = _VERB.match(what)
            verb = next(iter(content(named[1]) - _MEETING), "") if named else ""
            if key in {"not", "longer", "below"}:  # who or what it is said of stands before
                opened = list(_OPENS.finditer(said, max(0, begin - 200), begin))
                if not opened or not opened[-1]["when"]:
                    continue
                what = said[opened[-1].end() : begin] + " " + what
                begin = opened[-1].end()
            if key in {"none", "not"} and unmet.nonreceipt(said[begin:end]):
                continue  # Handled as an event, not proof of a failure to send.
            out.append(_Failure("not_done", begin, end, what, verb))
        return out

    @staticmethod
    def cut(what: str) -> str:
        end = _ENDS_WHAT.search(what, 3)
        return what[: min(end.start() if end else len(what), _LONGEST)]

    # -- whose duty it was ----------------------------------------------------

    def match(self, one: _Failure, sentence: Range, owner: Who | None = None) -> _Found | None:
        """Find the duties a failure is a failure of, or nothing when none fits well."""
        a, b = sentence[0] + one.start, sentence[0] + one.end
        if one.how in {"not_done", "unpaid"} and breach_reports.reported_invoice(
            self.text, sentence, (a, b)
        ):
            return None
        who = owner or self.failing(sentence, a, b)
        blamed = set(who.parties) if not who.generic else set()
        # In "Pike shall pay Orla a penalty", the nearest party is
        # the recipient. Use the payer when the clause singles one out.
        if (
            one.how == "unpaid"
            and not owner
            and (not blamed or late_payments.PAYS_CHARGE.search(self.text, sentence[0], a))
            and (payer := late_payments.payer(self.text, sentence, (a, b), self.parties))
        ):
            blamed = set(payer)
        if one.how == "same":
            return self.just_stated(blamed, a, b, who.role)
        failure = self.text[a:b] if one.how == "not_done" else ""
        signing = None
        if failure and signature_events.failed(failure):
            signing = signature_failures.read(
                self.text, (sentence[0], b), self.parties, self.recipients.known
            )
            if signing.combined:
                return None
        missed = breach_topics.missed_act(failure)
        operation = breach_topics.invoice_operation(failure)
        recipient = self.recipients.missed(failure, missed, a)
        # A generic retry can describe the same payment. In "if Ash
        # does not pay Elm", its normalized wording loses the negation.
        payment = one.what if one.how == "unpaid" else failure
        creditor = late_payments.creditor(payment, self.recipients, a, failed=True)
        if (
            creditor
            and not blamed
            and who == UNKNOWN
            and (debtor := late_payments.debtor(self.text, sentence, (a, b), self.parties))
        ):
            blamed.add(debtor)

        def fits(d: _Duty) -> bool:
            """Whether this can be a failure of a duty, going by who and where."""
            if who.role and self.roles.get(d.norm.id) != who.role:
                return False
            if d.norm.start <= a < d.norm.end:
                return False
            if failure and breach_refs.unmet_goal(d.act, failure):
                return False
            if signing and not signing.matches(self.text, d.norm, d.who):
                return False
            if operation and not breach_topics.compatible_invoice(operation, d.act, d.norm.kind):
                return False
            if missed and d.norm.kind == "prohibition" and breach_topics.forbids(missed, d.act):
                return False
            if creditor and self.creditors.get(d.norm.id) not in {None, creditor}:
                return False
            if recipient and self.recipients.command(d.norm) not in {None, recipient}:
                return False
            if blamed and not (
                self.unnamed(d, blamed, a, b) if not d.who else not blamed.isdisjoint(d.who)
            ):
                return False
            if one.how == "not_done" and not blamed:
                return self.may_be(d, sentence, a, b)
            if one.how == "banned":
                return d.norm.kind == "prohibition" or _ONLY.search(d.act) is not None
            return True

        if one.how == "unpaid":
            return self.unpaid(fits, a, one.what, bool(blamed))
        among: list[_Duty] | None = None  # the duties of a clause that is named
        if one.how == "banned":
            if any(d.norm.kind == "prohibition" for d in self.around(a)):
                return None  # it says what is banned, not what follows
        else:
            named = self.in_named_clause(fits, a, b, sentence[1])
            if named is not None:
                among, plain = named
                if plain:
                    return (among, 0.85) if 0 < len(among) <= _MOST_NAMED else None
            elif one.how == "broken" and _CITED.search(one.what):
                return None
        if signing and signing.document:
            # A closer lexical match cannot decide which of two commands
            # to sign the same document was missed.
            candidates = self.duties if among is None else among
            if sum(1 for duty in candidates if fits(duty)) != 1:
                return None
        return self.by_words(fits, among, bool(blamed), a, one)

    def around(self, at: int) -> Iterator[_Duty]:
        """Yield the duties whose words hold a place, the last first."""
        for place in range(bisect_right(self.starts, at) - 1, -1, -1):
            if self.reach[place] <= at:
                return
            if self.duties[place].norm.end > at:
                yield self.duties[place]

    def last_before(self, at: int, fits: _Fits) -> _Duty | None:
        """Return the last duty that fits and ends shortly before a place."""
        for place in range(bisect_right(self.starts, at) - 1, -1, -1):
            if at - self.reach[place] >= _SHORTLY:
                return None
            duty = self.duties[place]
            if 0 <= at - duty.norm.end < _SHORTLY and fits(duty):
                return duty
        return None

    def just_stated(self, blamed: set[str], a: int, b: int, role: str) -> _Found | None:
        """Return the duty that "failure to do so" is about: the last one before it."""
        before = range(bisect_left(self.starts, a - 20) - 1, -1, -1)
        last = next((d for k in before if not self.fails(d := self.duties[k], a)), None)
        if last is None or (role and self.roles.get(last.norm.id) != role):
            return None
        gap = self.text[min(last.norm.end, a) : a]  # a duty may run on past the failure
        stops = len(re.findall(r"[.;](?=\s)", gap))
        if _OR_ELSE.match(self.text, a, b):
            stops += 1  # it has to stand in the same sentence
            if _CHOICE.search(self.text, last.norm.start, a):
                return None  # "if it wins, X, otherwise Y" offers two cases
        if len(gap) >= _NEXT or stops > 1 or (blamed and last.who and not blamed & set(last.who)):
            return None
        return [last], 0.9

    def fails(self, duty: _Duty, at: int) -> bool:
        """Whether a duty comes only after a failure has been told of."""
        told = FAILURE.search(self.text, duty.norm.start, min(at, duty.norm.end))
        return told is not None and duty.norm.end > at

    def in_named_clause(
        self, fits: _Fits, a: int, b: int, end: int
    ) -> tuple[list[_Duty], bool] | None:
        """Return the duties of a clause that is named, and whether nothing else is said."""
        cited = _CITED.search(self.text, a, min(end, b + 60))
        if cited is None:
            home = self.home(a)
            if not home or not _THIS_PART.search(self.text, a, min(end, b + 20)):
                return None
            inner = {home[-1], home[-2]} if len(home) > 2 else {home[-1]}
            return self.of_clauses(inner, fits), True
        lead = self.text[a : cited.start()]
        if not _UNDER.search(lead):
            return None
        first, last = cited.start() - 2, cited.end() + 6
        places = {t for r in self.facts.references if first <= r.start < last for t in r.targets}
        named = self.of_clauses(places, fits)
        if not named:
            return None
        plain = not content(lead, self.names) - _LOOSE and len(named) <= _MOST_NAMED
        return named, plain

    def of_clauses(self, clauses: Iterable[str], fits: _Fits) -> list[_Duty]:
        """Return the duties in some clauses that fit, in the order of the text."""
        found = {d.place for c in clauses for d in self.inside.get(c, ())}
        return [d for k in sorted(found) if fits(d := self.duties[k])]

    def unnamed(self, duty: _Duty, blamed: set[str], a: int, b: int) -> bool:
        """Whether nothing shows that a duty with no known party is another's than who failed."""
        if duty.norm.bearer is None:
            return True
        near = {name[2] for name in self.parties.named_in(max(0, a - 60), b + 60)}
        owner = self.parties.named_in(*duty.norm.bearer)
        if owner:
            return bool(blamed & {name[2] for name in owner})
        bearer = content(self.says(duty.norm.bearer))
        return not bearer or not near or bool(bearer & content(self.text[max(0, a - 60) : b + 60]))

    def may_be(self, duty: _Duty, sentence: Range, a: int, b: int) -> bool:
        """Whether who must act can be who failed, going by the words when no party is known."""
        verb = _ACTIVE.search(self.text, a, b)
        bearer = content(self.says(duty.norm.bearer)) if duty.norm.bearer else set()
        if not verb or not bearer:
            return True
        said = self.text[max(sentence[0], verb.start() - 60) : verb.start()]
        subject = content(re.split(r"[,;:]|\b(?:if|where|when|that)\b", said, flags=re.I)[-1])
        if subject & self.bearers and not subject & bearer:
            return False  # it is said of somebody else who has duties
        return not subject or bool(subject & (bearer | duty.words))

    def by_words(
        self, fits: _Fits, among: list[_Duty] | None, blames: bool, at: int, one: _Failure
    ) -> _Found | None:
        """Find the duties that share the words for what was not done.

        ``among`` holds the only duties to look at, or ``None`` for all.
        """
        words = content(one.what, self.names)
        firm = words - _LOOSE
        if not firm:
            return None
        weights = {w: self.weights.get(w) or self.weight(w) for w in words}
        total = sum(weights.values())
        home = self.home(at)
        likely = self.sharing(weights, _SHARE * total)
        if among is None:
            last = self.last_before(at, fits)
        else:
            last = next((d for d in reversed(among) if 0 <= at - d.norm.end < _SHORTLY), None)
            likely &= {d.place for d in among}
        if last is not None:
            likely.add(last.place)
        scored: list[tuple[float, _Duty]] = []
        for duty in map(self.duties.__getitem__, sorted(likely)):
            if firm.isdisjoint(duty.words) or (among is None and not fits(duty)):
                continue
            got = sum(weights[w] for w in words & duty.words) + sum(
                0.6 * weights[w] for w in words - duty.words if duty.words & NEAR.get(w, _NONE)
            )
            if one.verb and not self.same_act(one.verb, duty) and got < 0.8 * total:
                continue
            size = self.sizes[duty.place] or 1.0
            score = got / total + 0.25 * min(1.0, got / size)
            score += 0.2 if duty is last and got > 0.3 * total else 0.0
            if self.together(duty.home, home):
                near = 0.1 if 0 < at - duty.norm.end < 500 else 0.0
                score += 0.2 + (0.25 if duty is last else near)
            score += 0.1 if blames and duty.who else 0.0
            scored.append((score, duty))
        if one.verb and len(scored) > 1:
            # Proximity can break a tie, but cannot turn a related task
            # into the named act when another duty requires that very act.
            direct = [(s, d) for s, d in scored if breach_topics.same_act(one.verb, firm, d.act)]
            scored = direct or scored
        best = max((s for s, _ in scored), default=0.0)
        if best < _ENOUGH:
            return None
        chosen = [d for s, d in scored if s >= best - 0.05]
        return chosen[:4], round(min(best, 1.5) / 1.5, 3)

    def sharing(self, weights: Mapping[str, float], least: float) -> set[int]:
        """Return the places of all duties whose shared words can weigh ``least``, and maybe others.

        Words that most duties use weigh little. A duty that shares only the lightest words, up
        to that weight, is out, so a long contract needs no look at every duty for every failure.
        """
        passed, out = 0.0, set[int]()
        for word in sorted(weights, key=lambda w: (weights[w], w)):
            passed += weights[word]
            if passed >= least:
                out.update(*(self.using.get(w, ()) for w in (word, *NEAR.get(word, ()))))
        return out

    @staticmethod
    def same_act(verb: str, duty: _Duty) -> bool:
        if verb in duty.words or NEAR.get(verb, _NONE) & duty.words:
            return True
        return verb in _GIVING and bool(_GIVING & duty.words)

    @cached_property
    def creditors(self) -> dict[str, str]:
        """Record explicit payees once, including for generic failure descriptions."""
        return {
            d.norm.id: party
            for d in self.duties
            if (party := late_payments.owed_to(d.norm, self.recipients))
        }

    @cached_property
    def payments(self) -> list[_Duty]:
        """The duties to pay that "any late payment" can mean."""
        return [
            d
            for d in self.duties
            if d.norm.kind == "obligation"
            and (PAYS.search(d.act) or _TO_BE_PAID.search(d.said))
            and not _OTHER_SUM.search(d.said)
            and not _UNPAID.search(self.text, max(0, d.norm.start - 120), d.norm.end)
        ]

    def unpaid(self, fits: _Fits, at: int, what: str, named_payer: bool) -> _Found | None:
        """Find the payments that a failure to pay is about."""
        pays = [d for d in self.payments if fits(d)]
        if debts := late_payments.debts(what):
            pays = [d for d in pays if late_payments.owed(self.text, d.norm.range, d.act) & debts]
            if len(debts) == 1 and named_payer:
                pays = [d for d in pays if d.who] or pays
        home = self.home(at)
        goods = _GOODS.search(what)
        firm = content(goods[0], self.names) - _LOOSE - _PAY_WORDS if goods else set()
        same = [d for d in pays if firm & d.words]
        if not pays or (firm and not same):
            return None
        if _THESE.search(what):
            before = [d for d in pays if d.norm.end <= at]
            near = bool(before) and self.together(before[-1].home, home)
            return ([before[-1]], 0.8) if near else None
        if same:
            near_by = [d for d in same if self.together(d.home, home)]
            return (near_by or same)[:8], 0.8
        return pays, 0.7  # it covers whatever has to be paid

    @staticmethod
    def together(one: tuple[str, ...], two: tuple[str, ...]) -> bool:
        """Whether two places stand in the same part, one step below the largest if they can."""
        depth = 2 if min(len(one), len(two)) > 2 else 1
        return bool(one and two) and one[:depth] == two[:depth]

    def failing(self, sentence: Range, a: int, b: int) -> Who:
        """Who did not do it: the party named just before, or after "by"."""
        text, parties = self.text, self.parties
        inside = parties.named_in(a, min(a + 60, b))
        if inside and inside[0][0] - a < 5:
            return Who((inside[0][2],), "named", 0.9)
        before = parties.named_in(max(sentence[0], a - 60), a + 1)
        if before and not _APART.search(text[before[-1][1] : a]):
            return Who((before[-1][2],), "named", 0.9)
        by = _BY.search(text, a, min(b + 50, sentence[1]))
        after = parties.named_in(by.start(), min(by.end() + 60, sentence[1])) if by else []
        if by and after and after[0][0] - by.end() < 3:
            return Who((after[0][2],), "named", 0.9)
        return UNKNOWN


_NONE: Final[frozenset[str]] = frozenset()
# "Any assignment in violation of this shall be void", "this shall not apply to": read as
# duties, but nobody can fail at them.
_NO_DUTY: Final = re.compile(
    r"^\W*(?:any|all)\b[^.;]{0,80}?\b(?:in\s+(?:violation|breach)|without\s+such)\b"
    r"|\b(?:shall|will)\s+not\s+apply\b|\b(?:fails|defaults?)\s+(?:to|in)\b"
    r"|\bshall\s+be\s+(?:forfeited|void|null)\b",
    re.I,
)
_TOO_LONG: Final = 6000  # characters; what is longer is a table or a list, not a sentence
_MOST_NAMED: Final = 30  # duties; a longer clause is a whole contract, not a set of duties
_NEXT: Final = 250
_NEAR: Final = 80
_SHORTLY: Final = 300
_ONLY: Final = re.compile(r"\bonly\b")
_VERB: Final = re.compile(r"\W*(?:\w+ly\s+)?([a-z]+)", re.I)
_SUM_FOLLOWS: Final = re.compile(r"\b(?:pay|remit|make|payments?|paid)$", re.I)
_CHOICE: Final = re.compile(r"\b(?:if|when|where|unless)\b", re.I)
_OR_ELSE: Final = re.compile(r"\W*(?:otherwise|or\s+else|if\s+not)", re.I)
_BY: Final = re.compile(r"\b(?:by|of|on\s+the\s+part\s+of)\s+(?:the\s+)?", re.I)
_APART: Final = re.compile(
    r"[,.;:]|\b(?:may|shall|will|to|by|from|that|which|if|when|where)\b", re.I
)
# The sum by its name: "the licence fees", "payment of the premium".
_GOODS: Final = re.compile(
    rf"(?:\b(?!(?:any|all|such|the|each|every|to|a|an|make|pay|of|its|these|said|not|is|are|or"
    rf"|and|due|past|late|overdue|unpaid|underpaid|no|required|other|agreed|remit|timely"
    rf"|punctual|when|which|remain|if|delinquent|outstanding|full|make|makes|made|making|first"
    rf"|more|one|on|for|fail|fails|failed|failure|make|hereunder|does|has|have)\b)"
    rf"\w+\s+){{1,3}}{_MONEY}|\b(?:grant|premium|refund|tax(?:es)?)\b",
    re.I,
)
# Sums that "any late payment" seldom means, or that are a remedy themselves.
_OTHER_SUM: Final = re.compile(
    r"\binterest\b|\brefund|\breimburs|\btax|\binsurance\b|\bproceedings\b|\blegal\b|\battorney"
    r"|\bin\s+the\s+event\b|\bdamages\b|\bin\s+default\b|\bshall\s+be\s+borne\b",
    re.I,
)
_THESE: Final = re.compile(rf"\b(?:such|these|this|those|said)\s+(?:\w+\s+)?{_MONEY}", re.I)
_MEETING: Final = content("meet comply perform maintain achieve satisfy observe complete carry")
_GIVING: Final = content(
    "submit provide deliver furnish send file give supply make present issue return notify report"
)
_PAY_WORDS: Final = content(
    "payment amount sum invoice balance fee charge royalty instalment installment rent money price"
    " pay paid unpaid overdue late past delinquent outstanding arrears remit settle full whole part"
    " portion interest agreement"
)
# The share of the weight of the words that a duty other than the last one must have to be
# chosen: everything else adds at most 0.65, and a choice is at most 0.05 below _ENOUGH.
_SHARE: Final = 0.34
_ENOUGH: Final = 1.05
