# SPDX-License-Identifier: MIT
"""What an ordinary question is after, and how a passage shows that it holds it.

Each :class:`Want` is one thing that people often ask about a contract. ``asked`` reads
the question; the other fields read a sentence of the contract. The lists were written
for this package.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final


def _pattern(text: str) -> re.Pattern[str]:
    return re.compile(text, re.IGNORECASE | re.VERBOSE)


_NEVER: Final = re.compile(r"(?!)")


@dataclass(frozen=True, slots=True)
class Want:
    """One thing a question can be after."""

    name: str
    asked: re.Pattern[str]
    signs: re.Pattern[str]
    """Words without which a sentence cannot be the answer."""
    unless: re.Pattern[str] = _NEVER
    """Words in the question that show that something else is meant."""
    kinds: tuple[str, ...] = ()
    """Kinds of fact that support the words."""
    titles: re.Pattern[str] = _NEVER
    """Headings under which the answer often stands."""
    wrong: re.Pattern[str] = _NEVER
    """Words of a neighbouring fact that is often taken for the answer."""
    sure: re.Pattern[str] = _NEVER
    """Words that all but settle it. Without them more support is needed."""


_MONEY_IN: Final = r"(?:pay|repay|paid|payable|payments?|invoic\w+|instal\w+|remit\w*)"
_AGREEMENT: Final = (
    r"(?:agreement|contract|lease|licen[cs]e|warrant|deed|appointment|employment|engagement"
    r"|arrangement|tenancy|term|period|study|work|services|project|grant|funding)"
)

WANTS: Final = (
    Want(
        "parties",
        _pattern(
            r"""\bparties\s+to\b|^\W*(?:the\s+)?parties\b|\bwho\b.{0,30}\bparties\b|\bsignator(?:y|ies)\b
            |\bwho(?:'s|\s+is|\s+are|\s+was|\s+were)?\s+(?:\w+\s+){0,5}(?:between|with|involved)\b(?!\s+the\s+\w+\s+and\s+the)
            |\bon\s+(?:each|either)\s+side\s+of\b
            |\bwho\s+(?:signed|issued|are\s+we\s+dealing)\b|\bwho(?:'s|\s+is|\s+are)\s+signing\b
            |\b(?:which|what)\s+(?:\w+\s+){0,3}(?:compan(?:y|ies)|organi[sz]ations?|bod(?:y|ies)|sides|people|parties)\b.{0,40}\b(?:signed|in\s+this|between|with|called|part\s+of)\b
            |\b(?:who|which)\b.{0,90}\b(?:called|abbreviations?|nicknames?|names\s+(?:are|do|does|is))\b
            |\bnames?\s+of\s+(?:both|the|each|all|everyone|\w+er\b)|\b(?:short|defined)\s+names?\b
            |\bwho(?:'s|\s+is)\s+\w+ing\b.{0,60}\band\s+who(?:'s|\s+is)?\b
            |\bwho(?:'s|\s+is)\s+the\s+\w+\s+and\s+who(?:'s|\s+is)\s+the\b|\bwho\s+are\s+they\b|\btwo\s+sides\b|\bnames?\s+(?:of|\+)\s+(?:everyone|defined)
            |\bwho\b.{0,80}\bwhat\s+(?:\w+\s+){0,3}(?:called|call|names?|referred)\b"""
        ),
        _pattern(
            r"""\([^()]{0,60}["“']?\[?(?:the\s+)?["“'\[]{0,2}[A-Z][^"”)]{1,60}\)|\bbetween\b|\bmeans\s+(?:the|[A-Z])"""
        ),
        sure=_pattern(
            r"""\b(?:agreement|lease|contract|deed)\s+is\s+(?:made|signed|entered)\b.{0,60}\b(?:between|by)\b
            |\bby\s+and\s+(?:among|between)\b|\bwhose\s+(?:\w+\s+)?(?:office|address|premises|details)\b
            |\b(?:corporation|company|partnership|limited|ltd|inc|council|plc|body)\b.{0,80}\((?:the\s+|hereinafter\s+)?["“\[]"""
        ),
        kinds=("party", "clause.recitals"),
        titles=_pattern(r"\bpart(?:y|ies)\b"),
    ),
    Want(
        "date",
        _pattern(
            r"""\bdates?\b.{0,20}\b(?:of|on|for)\s+(?:the\s+|this\s+)?(?:\w+\s+){0,2}(?:contract|agreement|lease|deed|document|warrant|licen[cs]e|deal)\b
            |\b(?:start|effective|commencement|signing|signature|contract|agreement|issue)\s+dates?\b|\beffective\s+(?:from|when|as\s+of)\b
            |\bwhen\s+(?:was|were|is)\s+(?:this|the|it)\b.{0,40}\b(?:signed|dated|made|entered|agreed|issued|drawn)\b
            |\bwhen\s+(?:does|did|do|is|will)\s+(?:this|the|it|our|my)\b.{0,40}\b(?:start|begin|kick|take\s+effect|come\s+into|commence|effective|in\s+force|date\s+from)\b
            |\b(?:what|which)(?:'s|\s+is)?\s+(?:the\s+)?(?:date|day)\s+(?:is\s+)?(?:on|was|did|does|should)\b
            |\bwhat(?:'s|\s+is)\s+(?:it|this)\s+dated|\bdated\?"""
        ),
        _pattern(
            r"""\bdated?\b|\bday\s+of\b|\b(?:effective|commencement|start|issue|exercise)\s+date\b|\b(?:takes?|comes?)\s+(?:effect|into\s+(?:force|effect))\b
            |\bAGREEMENT\s+\d{1,2}[./]\d{1,2}[./]\d{2}|\bmade\s+(?:on|as\s+of|this)\b"""
        ),
        sure=_pattern(
            r"""\b(?:made|dated|entered\s+into|executed)\s+(?:and\s+\w+\s+(?:into\s+)?)?(?:on|as\s+of|this|the|effective|\[|\d|_)
            |\b(?:shall|will|does)\s+(?:take\s+effect|come\s+into\s+(?:force|effect))\b
            |["“](?:the\s+)?(?:effective|commencement|start)\s+date["”]\s*(?:\)|(?:shall\s+)?means?|is\b)|\b(?:effective|commencement|start|issue|exercise)\s+date\s*:
            |^\W*date\s*:|\bdated\b.{0,40}\bas\s+of\b|\bAGREEMENT\s+\d{1,2}[./]\d{1,2}[./]\d{2}|\bwith\s+effect\s+from\b|\bis\s+dated\b"""
        ),
        unless=_pattern(
            r"""\b(?:pay|paid|payment|rent|premium|notice\s+(?:given|served)|what\s+must|do\s+within|within\s+\w+\s+(?:days|months?|weeks?)\s+of|after\s+the\s+date)\b"""
        ),
        kinds=(
            "date.agreement",
            "date.effective",
            "date",
            "clause.recitals",
            "clause.effectiveness",
        ),
        titles=_pattern(r"\b(?:date|commencement|effective)\b"),
        wrong=_pattern(
            r"""\b(?:master|framework|merger|original|prior|previous|facility|loan|stockholders|certain)\s+(?:\w+\s+)?(?:agreement|contract)
            |\bamended\b|\bAct\s+\d{4}|\bRegulations\s+\d{4}|\bpursuant\s+to\b|\bnotice\b|\bin\s+writing\b|\bmay\s+be\b|\bfails?\b"""
        ),
    ),
    Want(
        "law",
        _pattern(
            r"""\b(?:govern(?:s|ed|ing)?\b.{0,30}\blaws?|laws?\s+govern\w*|(?:which|what|whose)\b.{0,30}\blaws?\b(?!\s*suit)
            |under\s+(?:what|which|whose)\s+law|courts?|tribunal|arbitration|jurisdiction|venue|country's\s+rules
            |(?:sort|settle|resolve|decide|handle|deal\s+with)\w*\b.{0,30}\b(?:disputes?|disagreements?|arguments?|falling\s+out)
            |(?:disputes?|disagreements?|arguments?|falling\s+out|fall\s+out)\b.{0,60}\b(?:sort|settle|resolve|decide|handle|go|where|deal)\w*
            |law\s*suit\b.{0,30}\b(?:where|filed|court)|where\b.{0,60}\b(?:sue|law\s*suit|be\s+heard))\b"""
        ),
        _pattern(
            r"""\bgoverned\s+by\b|\bgoverning\s+law\b|\bjurisdiction\b|\barbitrat(?:ion|ors?|ed)\b|\bmediation\b
            |\bconstrued\b.{0,40}\blaws?\b|\bcourts?\s+of\b|\btribunal\b.{0,60}\b(?:for|deals?|dispute)|\bdisputes?\b.{0,120}\b(?:resol\w+|refer\w*|settl\w+|escalat\w+|submit\w*|determin\w+)\b|\bvenue\b"""
        ),
        sure=_pattern(
            r"""\bgoverned\s+(?:by|in|under)\b.{0,160}\blaws?\b|\bgoverning\s+law\b|\b(?:exclusive|submits?\b.{0,40}|courts?\b.{0,60})\s*\bjurisdiction\b
            |\b(?:referred|submitted|settled|resolved|determined)\b.{0,60}\barbitrat\w+|\bdeals?\s+with\b.{0,30}\bdisputes?\b|^\W*the\s+tribunal\s*:|\blaws?\s+of\s+(?:the\s+)?(?:State|England|Scotland)\b.{0,60}\b(?:govern|apply)|\b(?:construed|interpreted)\b.{0,40}\b(?:under|by|with)\s+the\s+laws?\s+of\b"""
        ),
        unless=_pattern(
            r"\b(?:break|breaks|comply|complies|obey|legal\s+fees|court\s+order|settle\s+a|how\s+long|up\s+to\s+what|without\s+asking|enforce|make\s+them)\b"
        ),
        kinds=(
            "clause.governing_law",
            "clause.jurisdiction",
            "clause.arbitration",
            "clause.dispute_resolution",
        ),
        titles=_pattern(r"\b(?:law|jurisdiction|disputes?|arbitration|venue)\b"),
        wrong=_pattern(
            r"\b(?:regulatory\s+body|having\s+jurisdiction|required\s+by\s+law|laws?\s+and\s+regulations|(?:organi[sz]ed|incorporated|existing)\s+under|compliance\s+with|affect\s+the\s+continuing)\b"
        ),
    ),
    Want(
        "late",
        _pattern(
            r"""\binterest\b(?!\s+in\b).{0,60}\b(?:late|overdue|charged?|rate|due|bill|pa(?:y|id|yment)|money|unpaid|owe\w*|claim)\b
            |\b(?:late|overdue|unpaid|behind|delay\w*)\b.{0,60}\b(?:interest|penalt\w+|charge\w*|extra|fees?)\b
            |\b(?:charge\w*|penalt\w+|extra|owe)\b.{0,60}\b(?:late|overdue|slow\s+to\s+pay|after\s+it(?:'s|\s+is)\s+due)\b
            |\b(?:pay|pays|paid|paying|payments?)\s+(?:\w+\s+){0,3}late\b|\blate\s+(?:\w+\s+){0,2}(?:payment|payer|fee)s?\b
            |\b(?:rate\s+of\s+interest|interest\s+rate)\b"""
        ),
        _pattern(
            r"""\binterest\b.{0,200}\b(?:rate|per\s*cent|accrue\w*|overdue|late|unpaid|due|payable|annum|compounded|charged?|base)\b
            |\b(?:rate|per\s*cent|late|overdue)\b.{0,120}\binterest\b|\binterest\b.{0,80}%|\b(?:late|overdue|unpaid)\b.{0,100}\b(?:charges?|fees?|penalt\w+)\b
            |\bLate\s+Payment\s+of\s+Commercial\s+Debts|\bfails?\s+to\s+(?:pay|make)\b.{0,260}\b(?:daily\s+rate|base\s+rate|per\s*cent)"""
        ),
        sure=_pattern(
            r"""\b(?:pay|charge|claim|bear|accrue|payable|entitled\s+to)\b.{0,60}\binterest\b|\binterest\s+(?:rate|shall|will|at|on|accru\w+|payable|is)\b|\blate\s+(?:payment\s+)?(?:charges?|fees?)\b|\bLate\s+Payment\s+of\s+Commercial\s+Debts"""
        ),
        kinds=("clause.interest", "percent"),
        titles=_pattern(r"\b(?:interest|late|payment)\b"),
        wrong=_pattern(
            r"\b(?:right,?\s+title|title\s+(?:and|or)\s+interest|security\s+interest|interests?\s+(?:in|of)\b|best\s+interests?|conflicts?\s+of|no\s+interest|swap|currency)\b"
        ),
    ),
    Want(
        "cap",
        _pattern(
            r"""\b(?:cap|limit|ceiling|maximum|upper|most|max|worst-case)\w*\b.{0,90}\b(?:liab\w+|damages|owe|pay(?:s|ing)?\s*out
            |(?:have|made|forced|required|ordered)\s+to\s+pay|claim|compensation|on\s+the\s+hook|lose|exposure|responsib\w+|sued|get\s+back)\b
            |\b(?:cap|(?:upper\s+)?limit|ceiling)\s+on\s+what\b.{0,90}\b(?:pays?|owes?)\b
            |\bmost\s+(?:[\w.'-]+\s+){1,8}(?:must|shall)\s+pay\b
            |\b(?:liab\w+|damages|exposure|compensation)\b.{0,40}\b(?:cap(?:ped)?|limit\w*|ceiling|maximum|at\s+most)\b"""
        ),
        _pattern(
            r"""\b(?:liab\w+|damages|claims?|losses|indemni\w+)\b.{0,200}?\b(?:exceed|(?<!not\s)(?<!without\s)limited\s+to|capped|maximum|in\s+excess\s+of)\b
            |\b(?:exceed|maximum)\b.{0,100}\bliab\w+"""
        ),
        sure=_pattern(
            r"""\b(?:aggregate|total|maximum|entire|cumulative|overall|limit\s+(?:of|on))\s+(?:\w+\s+){0,3}(?:liab\w+|damages)\b
            |\bliab\w+\b.{0,160}\b(?:not|no\s+event|never)\b.{0,20}\bexceed\b|\bliab\w+\b.{0,60}(?<!not\s)(?<!without\s)\b(?:limited\s+to|capped)\b|\bliability\b.{0,120}\bstrictly\s+limited\b"""
        ),
        kinds=("payment.cap", "clause.limitation_of_liability"),
        titles=_pattern(r"\b(?:liabilit\w+|limitation)\b"),
        unless=_pattern(
            r"\b(?:insurance|coverage|premium|interest\s+rate|price\s+increase|late\s+(?:payment|invoice|fee))\b"
        ),
        wrong=_pattern(
            r"\b(?:insurance|insured|insure|policy|coverage|limited\s+liability|unlimited|assets|(?:not|without)\s+limit\w+\s+to)\b"
        ),
    ),
    Want(
        "notice",
        _pattern(
            r"""\b(?:end|cancel|terminat\w+|leave|quit|move\s+out|let\s+(?:me|us|him|her|them)\s+go|walk\s+away|pull\s+(?:out|the\s+plug)|back\s+out|get\s+out|drop|stop|exit|give\s+up|bring\b.{0,20}\bend|change\s+(?:his|her|my|our|their)\s+mind)\b
              .{0,90}\b(?:without|no\s+(?:reason|fault|cause)|nobody|no\s+one|nothing\s+wrong|done\s+(?:any|some)thing\s+wrong|convenience|any\s*time|whenever|notice|warning|weeks'|months'|early|just|reason|fault|how\s+long)\b
            |\b(?:without|no)[\s-](?:cause|fault)\b|\b(?:no-fault|convenience)\b|\b(?:nobody|no\s+one|neither)\b.{0,30}\b(?:wrong|fault)\b.{0,60}\b(?:out|end|leave|cancel|stop)\b|\b(?:way\s+out|out)\b.{0,60}\b(?:nobody|no\s+one|nothing\s+wrong)\b|\bbreak\s+(?:clause|right|option)\b|\bwalk-?\s?away\s+right
            |\bhow\s+much\s+(?:notice|warning)\b.{0,60}\b(?:end|cancel|leave|move\s+out|terminat\w+|quit|drop|stop)\b
            |\bnotice\b.{0,30}\b(?:to\s+|for\s+)?(?:end|ending|cancel|leave|terminat\w+|quit)\b
            |\bwho\s+can\s+(?:end|cancel|terminate|stop)\b|\bcan\s+(?:we|i|he|she|they|either|you|the\s+\w+)\s+(?:\w+\s+){0,2}(?:end|cancel|terminate|walk)\b"""
        ),
        _pattern(
            r"""\b(?:terminat\w+|cancel\w*|withdraw\w*|determine|resign\w*|revoke\w*|end)\b.{0,240}\b(?:notice|without\s+cause|at\s+any\s+time|convenience|for\s+any\s+reason|discretion|election)\b
            |\b(?:notice|at\s+any\s+time|without\s+cause|convenience)\b.{0,160}\b(?:terminat\w+|cancel\w*|withdraw\w*|resign\w*|end)\b"""
        ),
        sure=_pattern(
            r"""\b(?:may|entitled\s+to|right\s+to|can|be)\b.{0,40}\b(?:terminate[ds]?|cancel(?:led)?|withdraw|revoke|end)\b.{0,200}\b(?:notice|without\s+cause|any\s+time|convenience|any\s+reason)\b
            |\b(?:notice|any\s+time)\b.{0,60}\b(?:terminate|cancel)\b|\b(?:expiry|termination)\b.{0,60}\bnotice\s+(?:given\s+)?(?:by|to)\b|\bfor\s+convenience\b|\bunless\s+(?:sooner\s+)?cancell?ed\b|\bat\s+any\s+time\s+upon\s+notice\b|\bbreak\s+notice\b|\bnotice\b.{0,40}\bto\s+(?:terminate|end|leave)\b|\bat[\s-]will\b"""
        ),
        kinds=("clause.termination", "permission", "deadline"),
        titles=_pattern(r"\b(?:terminat\w+|cancel\w*|break|withdraw\w*|expiry)\b"),
        wrong=_pattern(
            r"""\b(?:breach|default|insolven\w*|bankrupt\w*|fails?|failure|winding|for\s+cause|liquidat\w*|misconduct|material\s+adverse)\b
            |\bautomatically\b|\b(?:following|upon|on|after)\s+(?:the\s+)?(?:expiry|termination)\s+(?:or|of|for)\b|\bexercise\s+of\s+the\s+purchase|\bif\s+(?:the\s+other|either|any|such|a)\s+party\b|\bin\s+the\s+event\s+(?:that|of)\b|\bforce\s+majeure\b|\bdissol\w*|\bgrounds\b|\bincrease\b|\bcaptions\b|\bheadings\b|\bseverance\b"""
        ),
    ),
    Want(
        "term",
        _pattern(
            r"""\bhow\s+(?:long|many\s+(?:years|months|weeks))\b.{0,50}\b(?:last|run|runs|for|tied|locked|bound|in\s+force|valid|stay|good|going|use\s+(?:it|the\s+data))\b
            |\bhow\s+long\s+(?:is|does|do|are|will|have)\b.{0,30}\b(?:agreement|contract|lease|licen[cs]e|deal|use\s+it)\b
            |\b(?:end|expiry|expiration|finish)\s+date\b|\bdoes\b.{0,30}\b(?:expire|run\s+out|lapse)\b
            |\bwhen\s+(?:does|do|is|will|did)\b.{0,50}\b(?:end|ends|expire|run\s+out|finish(?:ed)?|stop|lapse|over)\b
            |\b(?:length|duration|term)\s+(?:of|\?)|\buntil\s+when\b|\bhow\s+many\s+(?:years|months)\s+(?:does|do|is|will)\b|\bjust\s+keep\s+(?:going|running)\b|\bcontract\s+(?:length|term|duration)\b|^\W*(?:term|duration)\W*$|\bset\s+number\s+of\s+years\b|\bfor\s+\d+\s+months\b.{0,20}\bor\b"""
        ),
        _pattern(
            rf"""\b{_AGREEMENT}\b.{{0,100}}?\b(?:expires?|expiry|terminates?|continues?|remains?\s+in|in\s+(?:full\s+)?force|commences?|commencing|ends?|ending|for\s+a\s+(?:term|period)|be\s+(?:from|for))\b
            |\b(?:until|earlier\s+(?:of|to\s+occur)|period\s+from|duration|fixed\s+length|set\s+date|specific\s+term|at\s+will)\b"""
        ),
        sure=_pattern(
            rf"""\b(?:this|the)\s+(?:\w+\s+){{0,2}}{_AGREEMENT}\s+(?:\w+\s+){{0,3}}(?:shall|will|is|are)\s+(?:\w+\s+){{0,3}}(?:commenced?|expire|continue|remain(?!\s+the\s+property)|terminate|end|be\s+(?:from|for)|last|deemed\s+to\s+have\s+commenced)\b(?!.{{0,30}}\bnotice\b)
            |["“](?:the\s+)?(?:\w+\s+)?(?:term|licen[cs]e\s+period|contract\s+period|initial\s+period|expiry\s+date|termination\s+date|end\s+date)["”]\s*(?:\)|:|(?:shall\s+)?means?|is\b)
            |\b(?:contractual\s+term|term|duration|expiry\s+date|termination\s+date|completion\s+date|end\s+date|period)\s*:|\bfor\s+the\s+period\s+commencing\b|\bfor\s+a\s+(?:fixed\s+|initial\s+)?term\s+of\b
            |\bterm\s+of\s+(?:the|this)\s+\w+\s+(?:will|shall|is)\b|\binitial\s+(?:period|term)\s+of\b|\bopen-ended\b|\bduration\s+(?:is|will|shall)\b|\bfor\s+up\s+to\b.{{0,20}}\b(?:months?|years?)\s+from\b|\bemployment\b.{{0,40}}\bat\s+will\b|\bperiod\s+from\s+(?:and\s+including\s+)?(?:the\s+)?(?:date|commencement|effective)\b"""
        ),
        unless=_pattern(
            r"\b(?:confidential\w*|records?|insurance|warrant(?:y|ies)|keep\s+(?!going|running)|after|survive|restrict\w*|to\s+(?:pay|fix|tell|respond)|window|grace)\b"
        ),
        kinds=("clause.term", "clause.effectiveness", "duration", "date.expiry"),
        titles=_pattern(r"\b(?:term|duration|period|commencement|expiry)\b"),
        wrong=_pattern(
            r"\b(?:breach|default|confidential\w*|records?|insurance|surviv\w+|consequences|invoice|following\s+(?:the\s+)?(?:termination|expiry)|pay|as\s+such\s+term|stock\s+exchange)\b"
        ),
    ),
    Want(
        "pay",
        _pattern(
            rf"""\b(?:when|how\s+(?:soon|often|quickly|long|many\s+days)|by\s+when|what\s+date|deadline)\b.{{0,90}}\b(?:{_MONEY_IN}|money|funding|rent|salary|premium|bill|cash|wages|fee|settle\s+up)\b
            |\b(?:payment|invoice)\s+(?:terms|dates?|deadlines?|due|schedule|timing)\b|\b(?:rent|salary|premium|fee|price)\s+due\b|\bis\s+pay\s+monthly\b"""
        ),
        _pattern(
            rf"""\b(?:{_MONEY_IN}|purchase\s+price|fee|rent|salary|premium)\b.{{0,200}}\b(?:within|days?|months?|monthly|quarterly|annually|weekly|advance|arrears|on\s+or\s+before|dates?|upon|receipt|closing|completion|no\s+later|forthwith|instal\w+|time\s+of|concurrently)\b
            |\b(?:within|on\s+or\s+before|no\s+later\s+than|monthly|quarterly|in\s+advance|in\s+arrears|upon|dates?)\b.{{0,160}}\b(?:{_MONEY_IN}|rent|salary|premium)\b"""
        ),
        sure=_pattern(
            rf"""\b(?:shall|will|must|agrees?\s+to|is|be|are)\s+(?:\w+\s+){{0,3}}{_MONEY_IN}\b.{{0,260}}\b(?:within|monthly|quarterly|annually|in\s+advance|arrears|on\s+or\s+before|no\s+later|forthwith|instal\w+|upon|lump\s+sum|day)\b
            |\bpayment\s+dates?\s*:|\b(?:payments?|invoices?|fees?|royalt(?:y|ies))\b.{{0,100}}\b(?:due|made|payable)\s+(?:and\s+payable\s+)?(?:no\s+later|within|on\s+or\s+before|by|upon|on\s+the)\b|\bpayment\s+date\s+means\b|\bintervals\s+of\b|\b(?:payable|paid)\s+(?:in\s+)?(?:semi-?\s?|bi-?)?(?:monthly|quarterly|weekly|annually|in|on|within|upon|by|no\s+later)\b|\bwithin\b.{{0,60}}\b(?:invoice|receipt)\b
            |\b(?:deliver|pay|received\s+payment)\b.{{0,120}}\b(?:purchase\s+price|exercise\s+price)\b"""
        ),
        unless=_pattern(r"\b(?:late|interest|overdue|how\s+much|decides?)\b"),
        kinds=(
            "deadline",
            "payment.schedule",
            "recurrence",
            "clause.payment",
            "clause.fees",
            "obligation",
        ),
        titles=_pattern(
            r"\b(?:pay\w*|price|fees?|rent|invoic\w+|charges|salary|premium|compensation|consideration|purchase|closing|funding)\b"
        ),
        wrong=_pattern(
            r"\b(?:terminat\w+|interest|overdue|refund|tax(?:es)?|indemni\w+|reimburs\w+|expenses|disput\w+|insurance|sub-?contractors?|suspend|fails?)\b"
        ),
    ),
)

DEFINED: Final = _pattern(
    r"""\bmean(?:s|t|ing)?\b|\bdefin\w+|\bcount(?:s|ed)?\s+as\b|\bwhat\s+(?:is|are|'s)\s+(?:an?\s+|the\s+)?["“'‘]
    |"[^"]{2,40}".{0,30}\bwhat\b|\bfalls?\s+under\b|\bis\s+covered\s+by\s+["“']|\bincluded\s+in\b|\bworked\s+out\b|\bwhat\s+counts\b
    |\bwould\b.{0,80}\bcount\b|\bqualif(?:y|ies)\s+as\b|\bclassed\s+as\b"""  # noqa: RUF001
)
WHERE: Final = _pattern(
    r"""\b(?:which|what|where)\b.{0,50}\b(?:clause|section|article|paragraph|provision|part|bit)s?\b
    |\b(?:clause|section)\s+(?:number|no\.?|ref\w*)|\bwhere(?:'s|\s+(?:in|does|is|are|do|can\s+i\s+find))\b.{0,60}\b(?:say|says|talk|language|deal|find|cover|clause|section|written|bit|part|mention|terms?|rules?)\b"""
)
BREACH: Final = _pattern(
    r"""\bwhat\s+(?:happens|if|are\s+the\s+consequences|can\b)|\bconsequences?\b|\bif\s+(?:we|they|he|she|i|the|a|an|either|someone|one)\b.{0,80}\b(?:n't|not|fail\w*|break\w*|breach\w*|miss\w*|ignore\w*|late|without|refus\w*)\b"""
)
BARRED: Final = _pattern(
    r"""\b(?:must|may|can|could)\b.{0,50}\bnot\b|\b(?:barred|banned|forbidden|prohibited|restrict\w*|off\s+limits|not\s+allowed|can't|cannot|mustn't)\b
    |^\W*(?:can|may|could|are|is|am)\s+(?:i|we|he|she|they|you|the|either|our|my)\b|\bwithout\s+(?:asking|permission|consent)|\bsign-?off\b|\bpermission\b|\bconsent\b"""
)


@dataclass(frozen=True, slots=True)
class Subject:
    """A subject that contracts treat, in the words people use and the words contracts use."""

    asked: re.Pattern[str]
    signs: re.Pattern[str]
    types: tuple[str, ...]
    """Types of clause, without "clause."."""


# types | words of the question | words of the contract
_SUBJECTS: Final = r"""
assignment,successors,transfer_restrictions,change_of_control | assign\w*|transfers?\W*$|(?:transfer\w*|pass(?:ing|ed)?|hand(?:ing|ed)?|sell(?:ing)?|give|transfers)\b.{0,60}\b(?:contract|agreement|lease|warrant|rights|side|part|deal|shares?|stock|licen[cs]e|someone|somebody|anyone|organi[sz]ation|company|another|else|on|over)|take\s+over | assign\w*|transfer\w*|novat\w*|dispose\s+of|successors?
subcontracting,assignment,consents_approvals | sub-?contract\w*|outsourc\w*|(?:someone|somebody|another|other)\b.{0,30}\bdo\s+(?:the|some|our)\s+work|bring\s+in | sub-?contract\w*|delegat\w*|sub-?licen[cs]\w*
confidentiality,data_protection | confiden\w*|NDA\S*|secret\w*|private|\bNDA\b|(?:share|tell|disclos\w*|reveal|leak|talk\s+about)\b.{0,40}\b(?:information|details|terms|deal|public|anyone|outside) | confidential\w*|disclos\w*|secre(?:t|cy)|proprietary
data_protection | (?:personal|patient|customer|private|sensitive)\s+(?:data|details|information)|data\s+(?:protection|breach|leak\w*|loss|security|incident)|GDPR|privacy|hacked|NHS\s+numbers? | personal\s+data|data\s+(?:protection|controller|processor|subject)|security\s+(?:incident|breach)|GDPR|privacy
ip_ownership,license_grant,publicity | \bIPR?\b|intellectual\s+property|copyright|patents?|inven\w*|trade\s*marks?|logos?|brand\w*|who\s+owns?\b.{0,50}\b(?:work|results|materials?|design\w*|software|code|ideas?|data) | intellectual\s+property|\bIPR\b|copyright|patents?|inventions?|trade\s*marks?|logos?|title\s+to|vest\w*
insurance | insur\w*|\bcover\b.{0,20}\b(?:policy|insurance)|polic(?:y|ies)\b.{0,30}\b(?:cover|insurance) | insur\w*|polic(?:y|ies)|underwrit\w*
indemnification,limitation_of_liability | indemni\w*|hold\s+harmless|(?:cover|pay\s+for|pick\s+up|responsib\w*|liab\w*|blame|on\s+the\s+hook)\b.{0,50}\b(?:loss\w*|claims?|damage\w*|lawyers?|legal|hurt|injur\w*|sued|third)|gets?\s+(?:hurt|injured)|(?:sue[sd]?|claims?)\b.{0,40}\b(?:who\s+(?:pays|covers)|protected) | indemni\w*|hold\s+harmless|liab\w*|loss(?:es)?\b|claims?
force_majeure | force\s+majeure|act\s+of\s+god|beyond\s+(?:our|their|anyone's|\w+)\s+control|(?:strike|flood|storm|war|disaster|pandemic|covid|earthquake|weather)s? | force\s+majeure|beyond\s+(?:\w+\s+){0,4}control|acts?\s+of\s+god
notices | (?:formal|written|official|legal)\s+(?:notices?|letters?|communications?)|(?:giv\w+|send\w*|serv\w+)\s+(?:\w+\s+){0,3}(?:notices?|letters?)|\bnotices\b|(?:address|contact)\b.{0,40}\b(?:notices?|letters?|write|details)|by\s+e-?mail|deals?\s+with\s+notice | notices?\b.{0,160}\b(?:writing|address\w*|deliver\w*|deemed|post|e-?mail|sent|served|given)|deemed\b.{0,60}\b(?:received|served|given|delivered)
amendments | (?:chang\w+|amend\w*|vary|varied|variation|modif\w+|alter\w*|updat\w+)\b.{0,40}\b(?:contract|agreement|terms?|lease|deal|licen[cs]e|this|rules?|document) | (?:amend\w*|var(?:y|ied|iations?)|modif\w+|chang\w+|alter\w*)\b
entire_agreement,order_of_precedence | (?:which|what)\s+(?:one\s+)?wins|conflict\b.{0,30}\b(?:between|terms)|whole\s+(?:deal|agreement)|earlier\s+(?:deals?|agreements?|promises)|take\s+priority|trumps? | entire\s+agreement|supersed\w*|prevail\w*|precedence|inconsisten\w*|in\s+the\s+event\s+of\s+(?:any\s+)?conflict
audit_records,financial_reporting | audit\w*|inspect\w*|check(?:ing)?\s+(?:up\s+)?(?:on\s+)?(?:us|our|the|them|how)|look\s+at\s+(?:our|the|their)\s+(?:books|records|accounts)|(?:keep|hold|kept)\b.{0,50}\b(?:records?|books|data|receipts|paperwork)|turn\s+up\s+at | audit\w*|inspect\w*|records?|books|access\s+to|retain\w*
expenses,fees | (?:cover|pay)\b.{0,50}\b(?:costs|lawyers'?|legal\s+(?:costs|fees|bill))|who(?:\s+must)?\s+(?:pays?|covers?|foots?|bears?|picks?\s+up)\b.{0,60}\b(?:cost|bill|expens\w*|fees?|lawyers?)|(?:cost|expense|bill)s?\b.{0,40}\b(?:who|paid|cover\w*|refund\w*|back)|expenses | (?:costs?|expenses?|fees)\b.{0,120}\b(?:bear|borne|paid|pay|payable|reimburs\w*|responsib\w*|share\w*|equally)|(?:bear|pay|reimburse|responsible|meeting)\b.{0,120}\b(?:costs?|expenses?|fees)
taxes | \btax\w*|\bVAT\b|withh\w+ | \btax\w*|\bVAT\b|value\s+added|withh\w+|deduct\w*
non_compete,exclusivity | compet\w*|rivals?|exclusiv\w*|work\s+for\s+(?:another|other|someone|anyone) | compet\w*|exclusiv\w*|other\s+business|engag\w+\s+in
non_solicit | poach\w*|(?:hire|hiring|recruit\w*|sign\s+up)\b.{0,50}\b(?:staff|people|team|employees?|away|other|their) | solicit\w*|entice|induce|hir(?:e|ing)|recruit\w*|employ\s+any
staff_transfer,duties | TUPE|(?:staff|employees|people|workers)\b.{0,50}\b(?:transfer\w*|move|come\s+over|sack\w*|dismiss\w*) | TUPE|transferring\s+employees?|transfer\s+of\s+undertakings|employees?|staff|personnel
repairs_alterations,premises | repair\w*|decorat\w*|repaint\w*|maint(?:ain|enance)\w*|alter\w*|fix(?:ing)?\b.{0,30}\b(?:up|building|roof|premises)|clean\w* | repair\w*|decorat\w*|maintain\w*|maintenance|alterations?|clean\w*|make\s+good
premises,effect_of_termination,closing | hand\s+over|(?:move|moving|moved)\s+out|leave\s+the\s+(?:building|premises|place|property)|hand\b.{0,30}\bback|give\s+back|return\w*\b.{0,40}\b(?:end|over|leave|finish\w*|property|equipment|data) | vacat\w*|yield\w*\s+up|remov\w+|return\w*|hand(?:\s+\w+){0,3}\s+(?:back|over)|deliver\s+up
effect_of_termination,survival,exit_management | (?:after|once|when)\b.{0,50}\b(?:contract|agreement|deal|it|this|licen[cs]e|lease|arrangement|job|sale)\s+(?:is\s+)?(?:over|ends?|ended|finish\w*|done|expires?|stops)|surviv\w*|still\s+(?:count|apply|bound|binding) | surviv\w*|(?:upon|on|after|following|at\s+the\s+end)\b.{0,60}\b(?:termination|expiry|expiration|end)|continue\s+(?:in\s+force|to\s+(?:apply|bind))
dispute_resolution,arbitration,jurisdiction,governing_law | disputes?|disagree\w*|arbitrat\w*|law\s*suits?|courts? | disputes?|arbitrat\w*|jurisdiction|courts?|mediat\w*
renewal,term,options | renew\w*|extend\w*|extension|roll\w*\s+over|another\s+(?:term|year) | renew\w*|exten(?:d|ds|ded|sion)\w*|further\s+(?:term|period)
termination,events_of_default | terminat\w*|wind\w*\s+up|wound\s+up|clos\w+\s+down|shut\w*\s+down|kick\w*\s+out|(?:end|cancel)\w*\b.{0,30}\b(?:contract|agreement|early|deal|lease|licen[cs]e)|sack\w*|fir(?:e|ed|ing)\b | terminat\w*|wound\s+up|winding\s+up|cancel\w*|determin(?:e|ation)
solvency,events_of_default,termination | bankrupt\w*|bust|insolv\w*|administration|liquidat\w*|goes?\s+under | insolv\w*|bankrupt\w*|liquidat\w*|administrat(?:or|ion)|receiver\w*|winding[\s-]up
freedom_of_information,publicity | \bFOI\w*|freedom\s+of\s+information|information\s+request | \bFOIA?\b|freedom\s+of\s+information|requests?\s+for\s+information|information\s+(?:regulations|requests?)
publicity,confidentiality | press|journalists?|publicity|announc\w*|publish\w*|media|social\s+media|advertis\w*|embarrass\w*|bad\s+(?:press|name)|reputation | publici\w*|media|disclosure|announc\w*|publish\w*|publication|press|disrepute|reputation|advertis\w*
anti_corruption,compliance_with_laws | brib\w*|corrupt\w*|fraud\w*|gifts?|backhanders? | brib\w*|corrupt\w*|fraud\w*|gifts?|inducement
warranty,warranty_disclaimer,representations | warrant(?:y|ies)|guarantee\w*|promises?\b|faulty|defect\w*|broken|damaged\s+goods|quality | warrant(?:s|y|ies|ed)|represent(?:s|ations?)|guarantee\w*|defect\w*|fit\s+for|satisfactory\s+quality|merchantab\w*
acceptance_testing,delivery | accept\w*\s+or\s+reject|reject\w*|deliver(?:y|ies|ed)\b|arriv\w*|shipping | reject\w*|accept(?:ance|ed)|deliver\w*
setoff | take\s+(?:it|money|that)\s+out\s+of|set[\s-]?off|deduct\w*|dock\w*|offset\w* | set[\s-]?off|deduct\w*|recover\s+(?:\w+\s+){0,4}from|withhold
third_party_beneficiaries | (?:outsider|third[\s-]part\w*|investor|someone\s+who\s+isn't)\b.{0,60}\b(?:enforce|stick|rights?|sue|rely) | third[\s-]part(?:y|ies)|enforceable\s+(?:solely\s+)?by|Rights\s+of\s+Third\s+Parties
vacation,benefits | holidays?|vacation|time\s+off|days\s+off|annual\s+leave|sick\b|pension|perks?|benefits? | holidays?|vacation|leave|sick\w*|pension|benefits?
death_disability,termination | die[sd]?\b|death|dead|disab\w*|too\s+ill | death|die[sd]?\b|disab\w*|incapacit\w*
severance,termination | severance|payout|pay-?off|golden\s+handshake|compensation\s+for\s+(?:losing|leaving) | severance|termination\s+payment|lump\s+sum|in\s+lieu
vesting,equity_exercise | stock\s+options?|options?\b.{0,30}\b(?:vest|lose|exercise)|vest\w*|exercise\w*\b.{0,30}\b(?:warrant|option|right) | vest\w*|exercis\w*|options?
salary,bonus,fees | salary|wages?|bonus\w*|how\s+much\b.{0,40}\b(?:paid|earn|get) | salary|bonus\w*|compensation|remunerat\w*
deposit | deposit | deposit
rent,fees,payment | how\s+much\b.{0,40}\b(?:rent|cost|pay|fee|charge|price)|(?:rent|fee|price|charges?)\s+(?:go\s+up|increase|rise|review)|put\b.{0,20}\b(?:up|fee|rent|price) | rent\b|fees?\b|price|charges?|increase\w*
purchase_price,adjustments | adjust\w*|(?:stock|share)\s+split|dilut\w* | adjust\w*|split|subdivi\w*|dilut\w*
grant_funding,payment | (?:unused|unspent|leftover|left\s+over|haven't\s+used|not\s+used|claw\w*|pay\w*\s+back|repay\w*)\b | unspent|unused|repa(?:y|id|yment)\w*|recover\w*|clawback|return\w*\b.{0,60}\b(?:grant|funds?|money)
access,premises | (?:enter|come\s+(?:in|into)|coming\s+(?:in|into)|access|let\s+(?:them|the\s+\w+)\s+in)\b | enter\b|entry|access
waiver,remedies | waiv\w*|let\b.{0,20}\bslide|overlook\w*|don't\s+enforce | waiv\w*|forbear\w*|no\s+(?:failure|delay)
relationship | (?:employee|contractor|partner|agent)s?\s+or\s+(?:an?\s+)?(?:employee|contractor|partner|agent)|self-?employed|partnership|on\s+(?:our|their|your)\s+behalf|speak\s+for | partnership|joint\s+venture|agent\b|agency|independent\s+contractor|employment\s+relationship
security_interest,liens,guaranty | collateral|security\s+(?:for|over)|mortgag\w*|guarantor|charge\s+over | security\s+interest|liens?|encumbranc\w*|mortgag\w*|guarant\w*|charge
"""  # noqa: E501


def _subjects() -> tuple[Subject, ...]:
    out = []
    for line in _SUBJECTS.strip().splitlines():
        # The middle bar of each line has a space on both sides; bars in patterns have none.
        types, asked, signs = line.split(" | ")
        out.append(
            Subject(
                re.compile(rf"\b(?:{asked.strip()})(?!\w)", re.IGNORECASE),
                re.compile(rf"\b(?:{signs.strip()})(?!\w)", re.IGNORECASE),
                tuple(f"clause.{t.strip()}" for t in types.split(",")),
            )
        )
    return tuple(out)


SUBJECTS: Final = _subjects()

FAILS: Final = _pattern(
    r"""\b(?:fail(?:s|ed|ure|ing)?|breach\w*|default\w*|non-?compliance|contraven\w*|(?:does|do|is|has|have|are)\s+not|refus\w*|unable|late|without)\b"""
)
REMEDY: Final = _pattern(
    r"""\b(?:terminat\w*|liable|liabilit\w+|indemnif\w+|entitled|withh\w+|suspend\w*|damages|forfeit\w*|reserves?\s+the\s+right|may|void|interest|rescind|cease\w*|lose|repay\w*|recover\w*|remed\w+|injunct\w+)\b"""
)
FORBIDS: Final = _pattern(
    r"""\b(?:not|neither|nor|no|never|without\s+(?:the\s+)?(?:\w+\s+){0,4}(?:consent|approval|permission|agreement)|prohibit\w*|refrain|subject\s+to\s+(?:\w+\s+){0,3}(?:consent|approval)|(?:consent|approval)\s+of)\b"""
)

FREE_EXIT: Final = _pattern(
    r"""\bwithout\s+(?:cause|reason|fault)\b|\bconvenience\b|\b(?:any|no|whatever)\s+reason\b|\bwith\s+or\s+without\b|\bat\s+any\s+time\s+(?:by|on|upon)\b"""
)
