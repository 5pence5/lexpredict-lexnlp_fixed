# SPDX-License-Identifier: MIT
"""Read the clauses that say what follows from any breach of the contract.

"Either party may terminate if the other materially breaches this Agreement" names no
duty, but it follows from a breach of every duty that party has. Most remedies in real
contracts are of this kind. So each is read once, for who has to be in breach and how
much of the contract it covers, and then applies to the duties that fit.

The module leaves a passage out when it is not sure that a breach leads to a remedy
there: caps on liability, waivers, breaches of other contracts, and clauses that only
say what counts as a breach.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Final

from . import breach_refs, breach_reports, duty_terms, indemnities, late_payments
from .facts import Facts, Range
from .who import UNKNOWN, Parties, Who
from .words import PAYS

_CONTRACT: Final = (
    r"(?:agreement|contract|lease|licen[cs]e|sub-?contract|deed|note|guarant(?:y|ee)|mortgage"
    r"|undertaking|terms(?:\s+(?:and|&)\s+conditions)?|conditions|memorandum|order|engagement"
    r"|addendum|arrangement|warrant|bond|indenture)"
)
_THIS: Final = (
    rf"(?:this\s+(?:\w+\s+){{0,3}}?{_CONTRACT}\b"
    r"|the\s+(?:agreement|contract|lease|licen[cs]e|deed|terms(?:\s+(?:and|&)\s+conditions)?"
    r"|conditions)\b(?!\s+(?:between|dated|with))"
    r"|these\s+(?:\w+\s+)?(?:terms|conditions)|hereof|hereunder|herein|hereto"
    r"|this\s+(?:article|section|clause|paragraph|sub-?section|sub-?clause)\b)"
)
_PART: Final = (
    r"(?:obligations?|dut(?:y|ies)|terms?|provisions?|covenants?|conditions?|agreements?"
    r"|undertakings?|promises?|requirements?|responsibilities|commitments?|stipulations?)"
)
_NAME: Final = r"[\w'\u2019-]+(?:\s+[\w'\u2019-]+){0,5}?"
_IF: Final = (
    r"\b(?:if|where|when|in\s+the\s+event\s+that)\s+"
    rf"(?:(?:{_NAME}\s+(?:determines?|finds?|considers?|decides?)"
    r"|it\s+(?:appears|is\s+(?:established|determined|clear))"
    r"|there\s+is\s+(?:reasonable\s+)?evidence)\s+that\s+)?"
)
_OF_THIS: Final = rf"\s+(?:of|in|under|contained\s+in)\s+this\s+{_CONTRACT}"
_ALL_TERMS: Final = (
    r"(?:any\s+(?:of\s+)?(?:(?:the|its|their)\s+)?|(?:its|their|the|an?|every|each|all)\s+)"
    rf"(?:(?:material|substantial)\s+)?{_PART}(?:\s+(?:or|and)\s+{_PART})?{_OF_THIS}"
)
# These named parties can come before or after the default. Require a complete
# condition to avoid reading 'the terms ... relating to X' as every obligation.
_TERMS: Final = re.compile(
    rf"{_IF}(?:(?P<actor>{_NAME})\s+(?:(?:has|have)\s+)?"
    r"(?:(?:fail(?:s|ed)?\s+to|(?:does|do)\s+not)\s+"
    r"(?:perform|fulfill?|observe|comply\s+with|carry\s+out)"
    r"|not\s+(?:performed|fulfilled|complied\s+with|observed)|breach(?:es|ed)?"
    r"|(?:is|are)\s+(?:materially\s+)?in\s+(?:material\s+)?breach\s+of)"
    rf"\s+{_ALL_TERMS}"
    rf"|{_ALL_TERMS}\s+(?:is|are)\s+not\s+(?:being\s+)?"
    rf"(?:performed|fulfilled|observed|complied\s+with)\s+by\s+(?P<by>{_NAME})"
    r"|default\s+(?:(?:shall|will)\s+(?:at\s+any\s+time\s+)?be|is)\s+made\s+by\s+"
    rf"(?P<debtor>{_NAME})\s+in\s+the\s+(?:performance|observance)\s+of\s+{_ALL_TERMS})"
    r"(?=\s*[,.;]|\s+or\s+if\b|\s*$)",
    re.I,
)
_RELATIVE_ACTOR: Final = re.compile(
    r"(?:(?:the\s+)?(?:other|either|any|each|a)\s+party|it|we|you|they|he|she|I)", re.I
)
OTHER_PARTY: Final = re.compile(r"the\s+other(?:\s+part(?:y|ies))?", re.I)
_THIRD_PARTY: Final = re.compile(
    r"(?:[\w-]+['\u2019]s?|its|their|your|our|an?)\s+(?:authori[sz]ed\s+)?"
    r"(?:employees?|agents?|representatives?|staff|personnel|customers?|affiliates?"
    r"|(?:sub-?)?contractors?)",
    re.I,
)
_AFTER_DEFAULT: Final = re.compile(
    rf"(?:\s+of\s+{_THIS})?\s*,\s*(?:then\s+)?(?P<holder>{_NAME})\s+"
    r"(?:may|shall|will|can|is\s+entitled\s+to)\b",
    re.I,
)
_SPEAKER: Final = re.compile(
    rf"\b(?P<actor>you|we|your|our|{OTHER_PARTY.pattern}|{_THIRD_PARTY.pattern})(?:['\u2019]s?)?\s+"
    r"(?:commit(?:s|ted)?\s+(?:(?:a|any)\s+)?)?"
    r"(?:(?:have|has|had|is|are|was|were|in|any|material(?:ly)?|serious(?:ly)?|substantial(?:ly)?"
    r"|still|also|otherwise)\s+){0,4}"
    r"(?P<fault>breach(?:es|ed|ing)?|default(?:s|ed)?|violat(?:es?|ed|ion)|fail(?:s|ed|ure)?"
    r"|refus(?:es?|ed|al)|(?:has|have|does|do|did)\s+not)\b",
    re.I,
)
_BY_SPEAKER: Final = re.compile(
    r"\b(?P<fault>breach(?:ed)?|default|violation)"
    rf"(?:\s+of\s+(?:this|the)\s+{_CONTRACT})?\s+by\s+"
    rf"(?P<actor>us|you|{_THIRD_PARTY.pattern}|{OTHER_PARTY.pattern})\b",
    re.I,
)
_ELSEWHERE: Final = re.compile(
    rf"\b(?:{_PART}|breach(?:es)?|default)\s+(?:of|under|in|contained\s+in)\s+"
    rf"(?:(?:an?|another|(?:the|any)\s+(?:other|previous|prior|separate))"
    rf"\s+(?:(?!(?:this|of|under|and|or)\b)[\w-]+\s+){{0,3}}?{_CONTRACT}"
    rf"|the\s+{_CONTRACT}\s+(?:dated|between|with)"
    r"|the\s+(?:subcontract|sublease))\b",
    re.I,
)
_LOCAL_CONTRACT: Final = re.compile(rf"\bthis\s+{_CONTRACT}\b", re.I)
_ADJECTIVE: Final = (
    rf"(?!(?:{_PART}|the|an?|any|every|some|other|all|each|of|to|under|and|or|its|their|our|your"
    r"|his|her|that|such|this|own|material|substantial|serious|fundamental|contractual|remaining"
    r"|respective|applicable)\b)"
    r"[\w-]+"
)
_QUALIFIED: Final = re.compile(
    r"\b(?:an?|the|any|each|all|every|its|their|our|your|his|her|other|material)\s+"
    rf"(?:{_ADJECTIVE}\s+){{1,3}}{_PART}\b"
    rf"|\b{_PART}(?:{_OF_THIS})?\s+"
    r"(?:relat(?:ed|ing)\s+to|(?:in|with)\s+respect\s+(?:of|to)|regarding|concerning|governing)\b"
    rf"|\b(?:{_PART}|breach(?:es)?|default)\s+(?:of|under|in)\s+"
    r"(?:(?!(?:this|of|under|and|or)\b)\w+\s+){0,5}?"
    r"(?:act|statute|law|legislation|regulation)s?\b",
    re.I,
)
_OF_IT: Final = (
    r"(?:(?:in|of|under|with|to|by|contained\s+in|set\s+(?:forth|out)\s+in|imposed\s+by"
    rf"|pursuant\s+to)\s+)?{_THIS}"
)
_ANY: Final = (
    r"(?:any|all|each|every|its|their|his|her|your|our|one|either|a|an|the|other|material"
    r"|such\s+party['\u2019]s)"
)
# What is broken: the contract, or any of the obligations in it.
_WHOLE: Final = (
    rf"(?:{_THIS}|(?:\w+\s+){{0,4}}?(?:clause|section|article|paragraph)s?\s+\(?\d[\w.()]*|(?:{_ANY}\s+(?:one\s+)?(?:or\s+more\s+)?(?:of\s+)?"
    rf"(?:(?:the|its|their|his|your|our|\w+['\u2019]s?)\s+)?"
    rf"(?:(?:\w+\s+){{0,3}}?{_PART}|(?:\w+\s+){{0,2}}?(?:representations?|warrant(?:y|ies))"
    rf"\s*(?:,|or|and|,\s*or|,\s*and)\s*(?:(?:\w+\s+){{0,2}}?\w+\s*,\s*)?"
    rf"(?:(?:or|and)\s+)?(?:\w+\s+){{0,2}}?{_PART})"
    rf"(?:\s*(?:,|or|and|,\s*or|,\s*and)\s*(?:\w+\s+){{0,2}}?"
    rf"(?:{_PART}|representations?|warrant(?:y|ies)))*)"
    rf"(?:\s+(?:to\s+be\s+performed\s+)?{_OF_IT}"
    r"|(?=\s*(?:,|and|or|which|that|within|for|after|if|required|except|excluding|other\s+than|save"
    r"|\(|[.;]|$))))"
)
_X: Final = re.I | re.X
_BREACH: Final = re.compile(
    rf"""\b(?:
        (?:breach(?:es|ed|ing)?|violat(?:es?|ed|ing|ions?)|breaks?|broken
          |contraven(?:es?|ed|ing|tion)|non-?(?:compliance|performance|observance|fulfil?lment))
          \s+(?:\w+\s+)?(?:of|with|in|under)?\s*(?:or\s+\w+\s+(?:of|with|under|in)\s+)?{_WHOLE}
      | default(?:s|ed|ing)?\s+(?:in|under|of|on|with)\s+
          (?:the\s+(?:due\s+)?(?:performance|observance|compliance)\s+(?:of|with)\s+)?{_WHOLE}
      | (?:fail(?:s|ed|ing|ure)?|refus(?:es?|ed|al)|neglect(?:s|ed)?)\s+(?:\w+\s+){{0,3}}?to\s+
          (?:\w+\s+)?(?:perform|comply|observe|fulfil?l?|carry\s+out|meet|keep|abide|discharge|satisfy
          |follow|adhere)
          \s*(?:,|or|and)?\s*(?:\w+\s+)?(?:perform|comply|observe|fulfil?l?|keep)?\s*(?:with|by|to)?[\s:]*
          (?:in\s+any\s+(?:material\s+)?respect\s+(?:with\s+)?)?(?:the\s+performance\s+of\s+)?{_WHOLE}
      | (?:do|does|did|has|have)\s+not\s+(?:\w+\s+)?
          (?:perform\w*|compl(?:y|ied)|observ\w+|fulfil\w*|m[ee]t|abided?|ke(?:ep|pt)|follow(?:ed)?)
          \s+(?:with|by)?[\s:]*{_WHOLE}
      | not\s+(?:conforming|complying|(?:in\s+)?complian(?:t|ce))\s+(?:to|with)\s+{_WHOLE}
      | {_PART}\s+(?:{_OF_IT}\s+)?(?:is|are|has|have)\s+not\s+(?:been\s+|being\s+)?
          (?:fulfilled|performed|complied|met|observed|satisfied)
      | (?:is|are)\s+(?:still\s+)?in\s+(?:\w+\s+)?(?:breach|default)\b
      | if\s+there\s+is\s+an?\s+(?:\w+\s+)?(?:breach|default)
      | non-?(?:breaching|defaulting)\s+part(?:y|ies)
      | party\s+not\s+in\s+(?:breach|default)
      | (?:breaching|defaulting)\s+party(?=\s+(?:shall|will|must|fails|does|has|is))
      | breach(?:es|ed)\s+it\b
      | (?:commits?|committed)\s+(?:an?|any)\s+(?:\w+\s+)?(?:breach|violation|default)\s+of\s+it\b
      | act\s+in\s+violation\s+of\s+{_THIS}
      | breach(?:es)?\s+(?:of|by)\s+(?:the\s+)?\w+\s+of\s+{_WHOLE}
      | (?:in|material|substantial|serious|persistent|fundamental|irremediable|any|a|the|uncured)\s+
          (?:\w+\s+)?(?:breach|default)
          (?=\s+(?:by|of\s+(?:the|either|any)\s+(?:\w+\s+)?part|which|that
             |and\s+(?:fails|such|does|has)|hereunder|hereof|thereunder|remains|is\s+not|has\s+not
             |not\s+(?:cured|remedied)|\(|,|;|\.|continu|upon|on|after|within|if|for|where|shall
             |then|or))
      | {_THIS}[^.;]{{0,60}}?\b(?:is|has\s+been|have\s+been|are)\s+(?:\w+\s+)?
          (?:breached|violated|broken)
      | events?\s+of\s+default
      | {breach_refs.ALL_PROVISIONS.pattern}
    )""",
    _X,
)
GIVES_REMEDY: Final = re.compile(
    r"""\b(?:terminat(?:e|ed|ion)|(?:end|determine)\s+th(?:is|e)|cancel(?:led|ed|lation)?|rescind(?:ed)?
      |suspend(?:ed)?|withh[eo]ld
      |revoked?|forfeit(?:ed|s)?|indemnif(?:y|ies|ied|ication)|indemnity|keep\s+\w+\s+indemnified
      |hold\s+(?:\w+\s+){0,6}?harmless|damages|compensat(?:e|ion)|reimburse|refund|repay|liable
      |liability|penalt(?:y|ies)|injuncti(?:on|ons|ve)|specific(?:ally)?\s+(?:performance|enforce\w*)
      |equitable\s+(?:relief|remed\w+)|remed(?:y|ies)\s+(?:available|at\s+law|provided)|remedies
      |accelerat(?:e|ed|ion)|set[\s-]?off|step\s+in|recover|re-?enter|repossess|take\s+possession
      |due\s+and\s+payable|irreparabl[ey]|entitled\s+to|attorneys?['\u2019]?s?['\u2019]?\s+fees
      |bring\s+(?:an?\s+)?(?:action|proceedings)|law-?suit|civil\s+action|deduct
      |assume\s+the\s+liabilit(?:y|ies)|shall\s+promptly\s+pay
      |default\s+interest|permitted\s+to|responsible\s+for)\b""",
    _X,
)
_DEFINES: Final = re.compile(
    r"\b(?:is|are|(?:will|shall)\s+be)\s+(?:in\s+default|an?\s+event\s+of\s+default)"
    r"(?:\s+under\s+(?:this|the)\s+(?:\w+\s+){0,2}\w+)?\s+(?:if|when)\b",
    re.I,
)
_CRITERIA: Final = re.compile(r"\s+(?:if|when)\b", re.I)
_ADDITIONAL_GRANT: Final = re.compile(
    r"\b(?:shall|must|will|may|can)\s+(?:(?:then|immediately|also|promptly)\s+){0,2}"
    r"(?:pay|charge|claim|collect|notify|provide|return|deliver|assemble|cure)\b",
    re.I,
)
# What stands before a breach that has not happened, or that is only told of.
_NOT_ONE: Final = re.compile(
    r"""(?:\bnot\s+(?:be\s+)?(?:\w+\s+){0,3}?(?:constitute|deemed|considered|construed|a|in|to\s+be)
      |\bconstitutes?|\bdeemed(?:\s+to\s+be)?|\bconsidered|\battributable\s+to
      |\bextent\s+(?:\w+\s+){0,3}?not|\bexcept\b|\bexcluding|\bother\s+than|\bunless|\bwaive[rs]?\b
      |\bwithout\b(?!\s+(?:prejudice|giving|further|notice))|\bno\b|(?<!actual\sor\s)\balleged|\bclaims?\s+that|\bnor\b|\bdispute\w*|\babsence|\b(?:would|could)\b(?!\s+(?:\w+\s+){0,2}?(?:irreparabl|harm|suffer|damage|cause))
      |\bnotif(?:y|ied)|\bsurviv\w+|\bnot\b)[^.;,]{0,45}$""",
    _X,
)
# Clauses that take a remedy away, or limit it, or say what is a breach.
_DENIES: Final = re.compile(
    r"""\b(?:shall|will|is|are|may|be)\s+not\s+(?:be\s+)?(?:\w+\s+)?
          (?:liable|responsible|entitled|terminate|limit|extend|relieve|affect|prejudice|result|in\s+breach)
      |\bin\s+no\s+event|\bneither\s+party|\bno\s+party|\bnot\s+exceed|\baggregate\s+liability
      |\blimitations?\s+of\s+liab|\bnot\s+award
      |\bprecluded\b|\bdata\s+(?:breach|protection)|\bwaiver\s+(?:of|by)\b|\bwaives?\b|\brelieve|\brelease[sd]?\s+from
      |\bnothing\s+(?:in|herein|contained)(?![^.;]{0,60}?\b(?:preclud|prevent|prohibit|limit))|\bsubcontractors?\s+(?:shall|will)
      |\bconstitutes?\s+(?:a|an)\s+(?:\w+\s+)?(?:breach|default|event)
      |\bliab\w*\s+(?:\w+\s+){0,9}?(?:be\s+)?limited|\bthis\s+agreement\s+shall\s+survive
      |\bcumulative\b|\bnot\s+apply\b|\bas\s+if\b|\bcontinue\s+to\s+be\s+enforceable
      |\breasonable\s+(?:pre-?)?estimate|\bthat\s+gives\s+(?:the|any)\b
      |\bwill\s+not\s+(?:allege|claim|assert)|\bnon-material\s+breach""",
    _X,
)
# "Neither party is liable for indirect loss, whether from breach of this Agreement or ..."
_LIMITS: Final = re.compile(
    r"""\b(?:neither\s+(?:of\s+the\s+)?part|no\s+party|in\s+no\s+event|under\s+no\s+circumstances
          |(?:shall|will)\s+(?:not|neither)\s+(?:be\s+)?(?:liable|responsible)
          |not\s+be\s+(?:liable|responsible))\b
      |\b(?:indirect|incidental|consequential|exemplary|punitive)\b[^.]{0,60}?\bdamages
      |\b(?:right|option)\s+to\s+terminate\b[^.;]{0,60}?\b(?:is|shall\s+be|are)\s+(?:in\s+addition|without)
      |\bnot\s+be\s+affected\s+by\b|\bwithout\s+prejudice\b[^.;]{0,60}?\b(?:antecedent|prior|accrued)\b
      |\bneither\s+the\s+execution|\bforce\s+majeure|\bliability\s+for\b[^.]{0,200}?\blimited
      |\bexcept\s+(?:where|for|to\s+the\s+extent)\b|\bsurviv|\bindex\b|\btable\s+of\s+contents""",
    _X,
)
# A clause about these covers only what its own article says, whatever words it uses.
_ONE_SUBJECT: Final = re.compile(
    r"\b(?:confidential\w*|proprietary|trade\s+secrets?|technical\s+information|recipient|receiving"
    r"\s+party|disclos\w+|non-?compet\w+|non-?solicit\w+|restrictive\s+covenants?|unauthori[sz]ed\s+use)\b",
    re.I,
)
_SUCH: Final = re.compile(r"\b(?:such|foregoing|said|these|aforesaid)\b", re.I)
_SAME_GOES: Final = re.compile(
    r"""\b(?:(?:fails?|failed|failure|(?:has|have|does|did|do|is|are)\s+not|unable|refuses?|unless
          |without|cannot\s+be|not\s+been)\b[^.;]{0,60}?
          \b(?:cure[ds]?|remed(?:y|ied)|correct(?:ed)?|rectif(?:y|ied))
      |(?:cure[ds]?|remed(?:y|ied)|correct(?:ed)?)\b[^.;]{0,40}?\bnot\b)\b""",
    _X,
)
_THEN: Final = re.compile(
    r"""^\W*(?:\(?\w{1,3}[.)]\s+)?(?:in\s+(?:any\s+)?(?:such|that|this)\s+(?:an?\s+)?(?:event|case|circumstances?)
      |(?:up)?on\s+(?:any\s+)?such\s+(?:breach|default|event|failure|occurrence|notice)|thereupon
      |under\s+these\s+(?:\w+\s+)?(?:conditions|circumstances)
      |if\s+(?:such|the|that|any\s+such)\s+(?:breach|default|failure)
      |any\s+such\s+(?:breach|default|failure))\b""",
    _X,
)
# What opens a list of events: "may end this Agreement if any of the following happens".
_ANY_OF: Final = re.compile(
    r"\b(?:any|one|either)\s+(?:or\s+more\s+)?of\s+the\s+(?:following|events?|below)"
    r"|\bthe\s+following\s+(?:\w+\s+)?(?:events?|circumstances|conditions|reasons|cases|grounds)"
    r"|\b(?:if|when|where|by|circumstances|follows)\s*:\s*",
    re.I,
)
_ENDS_IT: Final = re.compile(
    r"\b(?:terminat|cancel|end|revoke|suspend|withh[eo]ld|recover)\w*", re.I
)
_LATE: Final = re.compile(
    r"""\b(?:past[\s-]due|overdue|late|unpaid|delinquent)\s+(?:\w+\s+){0,3}?
          (?:payments?|amounts?|sums?|invoices?|balances?|fees?|charges?|royalt(?:y|ies)|instal?lments?|rent)\b
      |\b(?:payments?|amounts?|sums?|invoices?|balances?|fees?|charges?|royalt(?:y|ies)|rent|mon(?:ies|eys))
          \b[^.;]{0,120}?\b(?:not\s+(?:be(?:en)?\s+)?(?:\w+\s+)?(?:paid|received|made|settled)
          |(?:is|are|becomes?|remains?)\s+(?:\w+\s+)?
             (?:past\s+due|overdue|late|unpaid|delinquent|outstanding|in\s+arrears)
          |unpaid|overdue|past\s+due|late|delinquent)\b
      |\b(?:fail(?:s|ed|ure)?|refus(?:es|ed|al)|neglect(?:s|ed)?)\s+to\s+(?:\w+\s+){0,2}?
          (?:pay|make\s+(?:\w+\s+){0,3}?payments?|remit)\b
      |\bnon-?payment\b|\blate\s+payment\b
      |\bdoes\s+not\s+(?:pay|receive\s+(?:\w+\s+){0,3}?payment)\b""",
    _X,
)
_ANY_SUM: Final = re.compile(
    rf"""\b(?:any|all|each|every|such)\s+(?:\w+\s+){{0,5}}?
          (?:payments?|amounts?|sums?|invoices?|fees?|charges?|monies)\b
      |\b(?:payments?|amounts?|sums?)\b[^.;]{{0,60}}?\b(?:{_THIS}|due|payable|owed|owing)
      |\b(?:late|overdue|past[\s-]due|delinquent|unpaid)\s+
          (?:payments?|amounts?|sums?|balances?|invoices?)""",
    _X,
)
_EACH_INVOICE: Final = re.compile(
    r"\b(?:any|all|each|every)\s+(?P<late>late|overdue|unpaid|past[\s-]due|delinquent)\s+"
    r"invoices?\b"
    r"(?=\s*[,.;)]|\s*$|\s+(?:at|under|pursuant\s+to)\b)",
    re.I,
)
_INTEREST: Final = re.compile(
    r"""\b(?:(?:bears?|accrues?|charge[ds]?|claim|collect|recover|demand|pay|paid|payable|incur|subject\s+to|together\s+with|add|plus
          |assess(?:ed)?|entitled\s+to|with|carry|attract)\s+(?:\w+\s+){0,4}?interest
      |interest\s+(?:\w+\s+){0,5}?(?:at|equal|of|on|from|will|shall)
      |(?:late|finance|service)\s+(?:payment\s+)?(?:charge|fee)s?|surcharge)\b""",
    _X,
)
_NO_INTEREST: Final = re.compile(
    r"\bnot\s+(?:be\s+)?(?:bear|accrue|payable)|\bapplied\s+(?:first\s+)?to|\bprincipal\b", re.I
)
_TO_PAY: Final = re.compile(
    r"\b(?:shall|must|will|agrees?\s+to|to)\s+(?:\w+\s+){0,2}?(?:pay|be\s+paid|reimburse|refund)\b",
    re.I,
)
# A norm that nobody can fail to perform, or that is a remedy itself.
_NO_DUTY: Final = re.compile(
    r"""^\W*(?:(?:shall|will|must|may|hereby|also|only|agrees?\s+(?:that|to)|to|is|are|not
           |automatically|thereafter)\s+)*(?:
        (?:be\s+)?(?:governed|construed|interpreted|deemed|entitled|subject\s+to|binding|effective
          |owned|the\s+(?:sole\s+)?(?:property|owner)|considered|enforced|resolved|liable
          |responsible\s+for\s+(?:any|all)\s+(?:loss|damage|claim)|solely\s+liable|excused|suspended
          |mutually|determined|calculated|computed|divided|allocated|enjoined|null|void|in\s+addition
          |in\s+full\s+force|required\s+to\s+pay\s+interest|guarantees?)
      | have\s+(?:the\s+)?(?:meaning|right|no\s+(?:right|obligation|liability)|sole
          |exclusive|option|any)
      | own\b|remains?|survives?|inures?|constitutes?|means?|includes?|appl(?:y|ies)|terminates?\s*$
      | expires?|defend|indemnif|hold\s+harmless|mutually\s+(?:agree|determine)|recover|waive|binds?
      | ceases?|becomes?|supersedes?|prevails?|bears?\s+interest|accrues?|commences?
    )""",
    _X,
)
_ENDS: Final = re.compile(
    r"(?<=[.])[\"\u201d\u2019)]?\s+(?=[\"\u201c\u2018(\[]?[A-Z(\[\d])"
    r"|\n[ \t\xa0]*\n(?=\s*(?:\d+(?:\.\d+)+|\d+\.|[A-Z][A-Z ]{6,}|Section|SECTION|Article|ARTICLE))"
)
_SHORTENED: Final = re.compile(
    r"(?:\b(?:Inc|Ltd|Co|Corp|No|Nos|Sec|Art|e\.g|i\.e|Mr|Ms|Dr|St|v|vs|[A-Za-z])"
    r"|^\W*(?:\d+(?:\.\d+)*|\w{1,3}))\.$"
)
# What form something takes, not what a party has to do.
_A_FORM: Final = re.compile(
    r"""^\W*(?:(?:shall|will|must|may|not)\s+)*be\s+(?:
          (?:made\s+|given\s+|delivered\s+)?in\s+writing|required\b|valid|deemed|in\s+perpetuity
        | (?:an?\s+)?(?:employee|agent|partner)|sufficient|updated|valid|made\s+a\s+part)""",
    _X,
)
# When it is not known who must act, words like these mean that perhaps nobody has to.
_NO_ACT: Final = re.compile(
    r"\b(?:notices?|amendments?|waivers?|consents?|communications?|counterparts?|binding|no\s+such"
    r"|provided\s+for\s+herein|equal|deemed|entire\s+agreement|headings?)\b"
    r"|^\W*(?:(?:shall|will|must)\s+)?be\s+(?:the|an?|at|for|as)\b",
    re.I,
)
# Said of a duty as a whole, these mean that it only states how things are.
_STATES: Final = re.compile(
    r"\bindependent\s+contractors?\b|\bfinal\s+and\s+binding\b|\bmutually\s+agreed\b"
    r"|\backnowledges?\b|\bnot\s+entitled\b|\bentire\s+agreement\b|\bmeans\b|\bin\s+perpetuity\b"
    r"|\b(?:is|are|will\s+be|shall\s+be)\s+(?:only\s+)?(?:the\s+property|binding|governed|deemed)\b"
    r"|\bas\s+follows\W*$|^\W*(?:any\s+|all\s+|no\s+)?(?:notices?|amendments?|modifications?|waivers?)\b",
    re.I,
)
_NARROW: Final = re.compile(
    r"\bthis\s+(article|section|clause|paragraph|sub-?section|sub-?clause|schedule|exhibit)\b"
    r"|\b(?:article|(?:sub-?)?(?:section|clause)|paragraph|schedule|exhibit)s?\s+\(?\d",
    re.I,
)
# "Any breach of the warranties made by it in this Agreement" is no failure to do anything.
_WARRANTY_ONLY: Final = re.compile(
    r"[^.;]{0,50}?\bof\s+(?:\w+\s+){0,3}?(?:representations?|warrant(?:y|ies))"
    r"(?:\s*(?:,|and|or|/|and/or)\s*(?:\w+\s+)?(?:representations?|warrant(?:y|ies)))*\b"
    r"(?!\s*(?:,|and|or|/))",
    re.I,
)
_OTHER: Final = re.compile(
    r"\b(?:the\s+|such\s+)?other(?:\s+(?:\w+\s+)?part(?:y|ies))?(?:['\u2019]s?)?\s*(?:\w+\s+){0,6}$",
    re.I,
)
_EITHER: Final = re.compile(
    r"\b(?:breaching|defaulting|either|any|each|a|one|both|such)\s+part(?:y|ies)(?:['\u2019]s?)?"
    r"\s*(?:\w+\s+){0,6}$",
    re.I,
)
_BY: Final = re.compile(r"\b(?:by|on\s+the\s+part\s+of|of)\s+", re.I)
_BY_OTHER: Final = re.compile(r"(?:the\s+|such\s+)?other\b", re.I)
_BY_EITHER: Final = re.compile(
    r"(?:either|any|a|each|one|both|the\s+(?:breaching|defaulting))\s+(?:\w+\s+)?part", re.I
)
_APART: Final = re.compile(
    r"[.;:]|\b(?:may|shall|will|terminat\w*|against|from)\b|\bto\b(?!\s+(?:perform|comply))", re.I
)
_SIDES: Final = re.compile(
    r"\b(?:non-?breaching|non-?defaulting|breaching|defaulting|aggrieved|injured|prevailing)"
    r"\s+part",
    re.I,
)
_PAYS_FOR_IT: Final = re.compile(r"\bindemnif|\bliable|\bhold\b|\bcompensat|\bresponsible", re.I)
_NEAR: Final = 700
_AFTER: Final = 130
_LIST: Final = 2500
_FOLLOWS: Final = 400


@dataclass(frozen=True, slots=True)
class Remedy:
    """A passage that says what follows from any breach, or from any late payment."""

    start: int
    end: int
    trigger: Range
    """The words that say what has to go wrong."""
    who: tuple[str, ...]
    """Who has to be in breach. Empty when that is not clear."""
    everyone: bool = False
    """Whether it covers a breach by any party, so it need not be known who must act."""
    late: bool = False
    within: tuple[Range, ...] = ()
    """The parts of the contract it covers, when that is not all of it."""
    invoices: bool = False
    """Whether the clause covers only invoiced sums."""
    role: str = ""
    """The role in which a party must act for this remedy to apply."""

    def covers(
        self, duty: Range, kind: str, bearers: Iterable[str], text: str, act: str, *, role: str = ""
    ) -> bool | None:
        """Return whether it follows when a duty at this place is not performed.

        ``None`` means that it may, but that it is not clear who has to be in breach.
        """
        said = text[slice(*duty)]
        if not can_fail(kind, said, act):
            return False
        if duty[0] < self.end and self.start < duty[1]:
            return False  # its own words are not what it is a remedy for
        if self.within and not any(a <= duty[0] and duty[1] <= b for a, b in self.within):
            return False
        bound = set(bearers)
        if self.role and (not bound or (role and self.role != role)):
            return False
        if self.late:
            if late_payments.INTEREST_DUE.search(said) or late_payments.other_act(act):
                return False
            if self.invoices and "invoice" not in late_payments.owed(text, duty, act):
                return False
            if kind != "obligation" or not (
                PAYS.search(act) or _TO_PAY.search(act) or breach_refs.makes_payment(act)
            ):
                return False
            if not self.who:
                return True
            # A late-payment answer is shown as stated. An unknown bearer
            # cannot establish that it is this named payer's debt.
            if not bound:
                return False
        if bound:
            if self.role and not role and not bound.isdisjoint(self.who):
                return None
            return bool(bound & set(self.who))
        if _NO_ACT.search(act):
            return False
        return self.everyone or (None if not self.who else False)


def agreement_actor(said: str) -> str | None:
    """Return the party expressly failing to perform this contract's terms."""
    match = _TERMS.fullmatch(said.strip(" \t\r\n,.;"))
    if not match:
        return None
    return match["actor"] or match["by"] or match["debtor"]


def _holder(text: str, parties: Parties, sentence: Range, default: Range) -> Who:
    """Find the holder on either side of a condition about 'the other party'."""
    if after := _AFTER_DEFAULT.match(text, default[1], sentence[1]):
        if actor := parties.lookup(after["holder"]):
            return Who((actor,), "named", 0.9)
        who = parties.subject(after.span("holder"))
        if who.alternatives or _RELATIVE_ACTOR.fullmatch(after["holder"]):
            return who
        return UNKNOWN
    return parties.subject((sentence[0], min(default[0], sentence[0] + 200)))


def relative_actor(
    text: str,
    trigger: Range,
    parties: Parties,
    *,
    sentence: Range | None = None,
    holder: Who = UNKNOWN,
) -> tuple[Range, Who] | None:
    """Read a pronoun or a possessive together with the default.

    An unassigned pronoun is still an explicit subject. It cannot be replaced
    by a nearby name or by every party other than the holder of the right.
    """
    start, end = trigger
    for form in (_SPEAKER, _BY_SPEAKER):
        for match in form.finditer(text, max(0, start - 70), end + 60):
            if start < match.end("fault") and match.start("fault") < end:
                pronoun = match["actor"].lower()
                span = min(start, match.start()), max(end, match.end())
                if OTHER_PARTY.fullmatch(pronoun):
                    if sentence:
                        holder = _holder(text, parties, sentence, span)
                    return span, parties.other_than([holder], singular=not pronoun.endswith("s"))
                if _THIRD_PARTY.fullmatch(pronoun):
                    return span, UNKNOWN
                name = "you" if pronoun in {"you", "your"} else "we"
                actor = parties.lookup(name)
                who = Who((actor,), "named", 0.9) if actor else UNKNOWN
                return span, who
    return parties.failure_owner(trigger)


def foreign_terms(text: str, trigger: Range) -> bool:
    """Leave the duties of another agreement to that agreement."""
    start, end = trigger
    other = _ELSEWHERE.search(text, start, end + 120)
    return bool(
        other and other.start() < end and not _LOCAL_CONTRACT.search(text, start, other.start())
    )


def limited_terms(text: str, trigger: Range) -> bool:
    """Keep a subject like 'the payment terms' out of blanket coverage."""
    start, end = trigger
    found = _QUALIFIED.search(text, start, end + 120)
    return bool(found and found.start() < end)


def default_only(said: str) -> bool:
    """Identify a default without an independent remedy, even inside a list."""
    lower = said.lower()
    return bool(
        (
            ("default" in lower and _DEFINES.search(said))
            or ("pay" in lower and breach_refs.ALL_PROVISIONS.search(said))
        )
        and not GIVES_REMEDY.search(said)
        and not _ADDITIONAL_GRANT.search(said)
    )


def can_fail(kind: str, said: str, act: str) -> bool:
    """Whether somebody can fail to perform a norm, or it only states how things are."""
    return kind in {"obligation", "prohibition"} and not (
        _NO_DUTY.search(act) or _A_FORM.search(act) or _STATES.search(said)
    )


def read_remedies(
    facts: Facts,
    parties: Parties | None = None,
    *,
    parts: Sequence[Range] | None = None,
    terms: duty_terms.Index | None = None,
) -> list[Remedy]:
    """Return the passages of a contract that say what follows from any breach of it."""
    return _Reader(facts, parties or Parties(facts), terms or duty_terms.Index(facts)).read(parts)


def folded(text: str) -> str:
    """For quick substring tests only. Keep using original text for all positions.

    The case-insensitive patterns also accept the dotted and dotless forms
    of i, long s and Kelvin sign. Case folding handles the last two.
    """
    if not text.isascii():
        text = text.replace("\u0130", "i").replace("\u0131", "i")
    return text.casefold()


# Each branch of _BREACH and GENERAL_BREACH needs one of these stems.
MAY_BREACH: Final = re.compile(
    r"breach|violat|break|broken|contraven|non|default|fail|refus|neglect|not\b"
)


def sentences(text: str) -> list[Range]:
    """Return where the sentences are. A numbered clause starts a new one."""
    cuts = [0]
    for match in _ENDS.finditer(text):
        at = match.start()
        if text[at - 1 : at] == "." and _SHORTENED.search(text[max(cuts[-1], at - 14) : at]):
            continue
        cuts.append(match.end())
    out = []
    for start, end in pairwise([*cuts, len(text)]):
        said = text[start:end]
        if said.strip():
            out.append((start + len(said) - len(said.lstrip()), start + len(said.rstrip())))
    return out


def as_data(remedy: Remedy) -> dict[str, object]:
    """Return plain data that can be kept on a node."""
    return {
        "place": (remedy.start, remedy.end),
        "trigger": remedy.trigger,
        "who": remedy.who,
        "everyone": remedy.everyone,
        "late": remedy.late,
        "within": remedy.within,
        **({"invoices": True} if remedy.invoices else {}),
        **({"role": remedy.role} if remedy.role else {}),
    }


def from_data(data: Mapping[str, object]) -> Remedy:
    """Read back what ``as_data`` made."""
    values: dict[str, Any] = dict(data)
    place: Range = values.pop("place")
    return Remedy(*place, **values)


class _Reader:
    def __init__(self, facts: Facts, parties: Parties, terms: duty_terms.Index) -> None:
        self.facts = facts
        self.text = facts.text
        self.parties = parties
        self.terms = terms

    def read(self, parts: Sequence[Range] | None = None) -> list[Remedy]:
        out: list[Remedy] = []
        before: tuple[Who, int, tuple[Range, ...]] | None = None
        opened: Range | None = None  # the last sentence that opens a list of events
        for start, end in sentences(self.text) if parts is None else parts:
            said = self.text[start:end]
            lower = folded(said)
            found = False
            spoken: tuple[Who, int, tuple[Range, ...]] | None = None
            for match in _BREACH.finditer(said) if MAY_BREACH.search(lower) else ():
                if "default" in match[0].lower() and _CRITERIA.match(said, match.end()):
                    continue  # "is in default if" introduces the actual failure.
                if _NOT_ONE.search(said[max(0, match.start() - 70) : match.start()]) or (
                    "indemnif" in lower and indemnities.local(match)
                ):
                    continue
                report = breach_reports.read(match, self.parties)
                if report and not report.breaker:
                    continue
                trigger = (start + match.start(), start + match.end())
                if self.terms.invoked((trigger[0], min(end, trigger[1] + 80))):
                    continue
                if _WARRANTY_ONLY.match(self.text, trigger[0], end):
                    continue
                within = self.coverage((start, end), trigger)
                if within is None:
                    continue
                # The decision maker in 'if Orla determines that ... was not
                # performed by Pike' may be closer to the verb than the defaulter.
                trigger, who = (
                    self.terms_actor((start, end), trigger)
                    or relative_actor(self.text, trigger, self.parties, sentence=(start, end))
                    or (trigger, (report and report.breaker) or self.breaker((start, end), trigger))
                )
                spoken = (who, end, within)
                near = said[max(0, match.start() - _NEAR) : match.end() + _NEAR]
                listed = opened is not None and start < opened[1] + _LIST
                if not (listed or GIVES_REMEDY.search(near) or GIVES_REMEDY.search(said[:260])):
                    continue
                if breach_refs.denies_remedy(near, min(match.start(), _NEAR)):
                    continue
                if _LIMITS.search(said[: match.start()]) or _DENIES.search(
                    said[max(0, match.start() - 160) : match.end() + _AFTER]
                ):
                    continue
                out.append(self.remedy((start, end), trigger, who, within))
                found = True
            if not found and before and start - before[1] < _FOLLOWS:
                # "If it is not cured in that time, ..." is about the breach just spoken of.
                same = _SAME_GOES.search(said) or _THEN.search(said)
                if (
                    same
                    and GIVES_REMEDY.search(said)
                    and not _DENIES.search(said)
                    and not breach_refs.denies_remedy(said)
                ):
                    trigger = (start + same.start(), start + same.end())
                    who = before[0]
                    out.append(self.remedy((start, end), trigger, who, before[2]))
                    before = (who, end, before[2])
            if spoken:
                before = spoken
            opening = ":" in said or "following" in lower or "event" in lower or "below" in lower
            if not found and opening and _ANY_OF.search(said) and _ENDS_IT.search(said):
                opened = (start, end) if self.home(start) is not None else None
            elif opened and self.home(start) != self.home(opened[0]):
                opened = None
            if ("interest" in lower or "charge" in lower or "fee" in lower) and (
                interest := self.interest((start, end), said)
            ):
                out.append(interest)
        return out

    def interest(self, sentence: Range, said: str) -> Remedy | None:
        """Read the unpaid sum and any restriction on its payer or its source."""
        if late_payments.SERVICE_CHARGE.search(said):
            charge = late_payments.service_charge(self.facts, sentence, self.parties)
            if not charge:
                return None
            trigger, debtor, debts = charge
            return Remedy(
                *self.trimmed(sentence, trigger),
                trigger,
                (debtor,),
                late=True,
                within=tuple(n.range for n in debts),
            )
        if (
            not _INTEREST.search(said)
            or _NO_INTEREST.search(said)
            or late_payments.denied(said)
            or breach_refs.denies_remedy(said)
        ):
            return None
        place = late_payments.trigger(self.text, sentence)
        payment = late_payments.without_fee_label(self.text[slice(*place)])
        late = _LATE.search(payment)
        if not late or not _ANY_SUM.search(payment) or self.terms.deadlines(place):
            return None
        if late_payments.LATE_ITEM.search(late[0]):
            return None
        # "Any overdue invoice" covers invoiced sums only. A qualified
        # invoice, such as a repair invoice, needs the named-duty reader.
        invoices = False
        if names := late_payments.debts(payment):
            each = _EACH_INVOICE.search(payment)
            if names != {"invoice"} or not each or each.start("late") != late.start():
                return None
            late = each
            invoices = True
        trigger = place[0] + late.start(), place[0] + late.end()
        within = self.coverage(place, trigger)
        if within is None:
            return None
        if not within and (group := late_payments.local_group(self.facts, place)):
            within = (group,)
        if owner := self.parties.failure_owner(trigger):
            trigger, who = owner
            payer = who.parties
            if not payer:
                return None
        else:
            payer = late_payments.payer(self.text, sentence, trigger, self.parties)
        if invoices and len(payer) > 1:
            return None
        return Remedy(
            *self.trimmed(sentence, trigger),
            trigger,
            payer,
            late=True,
            within=within,
            invoices=invoices,
            role=who.role if owner else "",
        )

    def remedy(self, place: Range, trigger: Range, who: Who, within: tuple[Range, ...]) -> Remedy:
        return Remedy(
            *self.trimmed(place, trigger),
            trigger,
            who.parties,
            who.generic and not who.role,
            within=within,
            role=who.role,
        )

    def trimmed(self, place: Range, trigger: Range) -> Range:
        """Leave out a heading that the sentence split took along: "3. Term 3.1 Either ..."."""
        starts = [c.start for c in self.facts.clauses if place[0] < c.start <= trigger[0]]
        lead = min((s for s in starts if s - place[0] < 80), default=place[0])
        return (lead, place[1])

    def coverage(self, place: Range, trigger: Range) -> tuple[Range, ...] | None:
        """Keep the included clauses after any stated exclusions."""
        if foreign_terms(self.text, trigger):
            return None
        omitted = breach_refs.nearby(self.facts, place, trigger)
        if omitted is None:
            return None
        within = self.part_covered(place[0], trigger, place[1], omitted)
        return omitted.remaining(within, len(self.text)) if within is not None else None

    def part_covered(
        self, start: int, trigger: Range, end: int, omitted: breach_refs.Exclusions
    ) -> tuple[Range, ...] | None:
        """Which parts of the contract are meant: none for all of it, ``None`` if not clear."""
        tail = self.text[trigger[0] : min(end, trigger[1] + 60)]
        named = next(
            (
                m
                for m in _NARROW.finditer(tail)
                if not omitted.cites((trigger[0] + m.start(), trigger[0] + m.end()))
            ),
            None,
        )
        if named is None or re.search(r"[;.]\s", tail[: named.start()]):
            if limited_terms(self.text, trigger):
                return None
            around = self.text[max(start, trigger[0] - 250) : min(end, trigger[1] + 150)]
            return self.article(trigger[0]) if _ONE_SUBJECT.search(around) else ()
        if re.search(_THIS + r"(?!\s+agreement)", tail[: named.start()], re.I):
            return ()  # "breach of this Agreement (see Section 5)"
        if named[1]:
            return self.article(trigger[0])
        first, last = trigger[0] + named.start() - 2, trigger[0] + named.end() + 6
        cited = {t for r in self.facts.references if first <= r.start < last for t in r.targets}
        return tuple(c.range for c in self.facts.clauses if c.id in cited) or None

    def home(self, position: int) -> Range | None:
        """Return the numbered part, one step below the largest, that holds a position."""
        homes = [c.range for c in self.facts.clauses if c.start <= position < c.end]
        homes.sort(key=lambda c: c[0] - c[1])
        return homes[min(1, len(homes) - 1)] if homes else None

    def article(self, position: int) -> tuple[Range, ...] | None:
        """Return the largest numbered part that holds a position."""
        homes = [c.range for c in self.facts.clauses if c.start <= position < c.end]
        return (min(homes, key=lambda c: c[0] - c[1]),) if homes else None

    def terms_actor(self, sentence: Range, trigger: Range) -> tuple[Range, Who] | None:
        """Keep the full condition when it explicitly names the party in default."""
        start, end = sentence
        a, b = trigger
        match = _TERMS.search(self.text, max(start, a - 180), min(end, b + 150))
        if not match or match.start() > a or b > match.end():
            return None
        name = match["actor"] or match["by"] or match["debtor"]
        if actor := self.parties.lookup(name):
            return match.span(), Who((actor,), "named", 0.9)
        if _RELATIVE_ACTOR.fullmatch(name):
            return None
        return match.span(), UNKNOWN

    def breaker(self, sentence: Range, trigger: Range) -> Who:
        """Who has to be in breach."""
        text, parties = self.text, self.parties
        start, end = sentence
        a, b = trigger
        holder = parties.subject((start, min(a, start + 200)))
        every = Who(parties.ids, "every_party", 0.8)
        lead = text[max(start, a - 70) : a]
        if _OTHER.search(lead):
            return parties.other_than([holder])
        if _EITHER.search(lead):
            return every
        named = parties.named_in(max(start, a - 160), a)
        if named:
            gap = text[named[-1][1] : a]
            if len(gap) < 60 and not _APART.search(gap):
                return Who((named[-1][2],), "named", 0.9)
        for match in _BY.finditer(text, a, min(end, b + 110)):
            at = match.end()
            if _BY_OTHER.match(text, at):
                return parties.other_than([holder])
            if _BY_EITHER.match(text, at):
                return every
            by = parties.named_in(at, min(end, at + 80))
            if by and by[0][0] - at <= 5:
                return Who((by[0][2],), "named", 0.9)
        if re.search(r"\b(?:its|their|his|her)\b", text[a:b]) or re.search(
            r"\bit\s+(?:\w+\s+){0,2}$", lead
        ):
            owner = parties.subject((max(start, a - 250), a))
            if owner.parties:
                return owner
        if _SIDES.search(text, start, end):
            return every
        if len(holder.parties) == 1 and _PAYS_FOR_IT.search(text, start, a):
            return holder
        if len(holder.parties) == 1:
            other = parties.other_than([holder])
            return other if len(parties.ids) > 1 else UNKNOWN
        return Who(parties.ids, "every_party", 0.6) if holder.generic else UNKNOWN
