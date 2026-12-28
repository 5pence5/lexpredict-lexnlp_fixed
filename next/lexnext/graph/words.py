# SPDX-License-Identifier: MIT
"""Small word tools: rough stems, and the wording of failure and of payment."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache
from typing import Final

_WORD: Final = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_ASCII_WORD: Final = re.compile(r"[a-z]+(?:-[a-z]+)*")
_LETTERS: Final = re.compile(r"[^\W\d_]+")
# Lowercase and separate ASCII letter runs in one pass. The hyphen and
# Unicode paths still need the original word boundaries.
_ASCII_LETTERS: Final = str.maketrans(
    {n: chr(n).lower() if chr(n).isalpha() else " " for n in range(128)}
)
# "Isn't", "we'll", "the Supplier's": what is left over is no word.
_SHORT_FORM: Final = re.compile(
    r"\b(?:wo|ca|sha)n['\u2019]t\b|(?<=\w)(?:n['\u2019]t|['\u2019](?:s|re|ve|ll|d|m))\b", re.I
)
# Without a negative contraction, start at the apostrophe. Test the preceding
# character only there, so a single possessive costs little on a long page.
_APOSTROPHE: Final = re.compile(r"['\u2019](?<=\w.)(?:s|re|ve|ll|d|m)\b", re.I)
# What a cap on liability can bite on. Withholding a price is not a liability.
OWING: Final = re.compile(
    r"\b(?:pay|repay|reimburse|refund(?:ed)?|credit(?:ed)?|indemnify|make\s+good|compensate|recover)\b",
    re.I,
)
_ENDINGS: Final = (
    "abilities",
    "ability",
    "able",
    "ications", "ication", "ations", "ation", "ments", "ment", "ings", "ing", "ions", "ion",
    "ies", "ied", "ers", "er", "ery", "eries", "als", "al", "ed", "es", "s", "e", "y", "ly",
)  # fmt: skip
_IRREGULAR: Final = {
    "paid": "pay", "sent": "send", "gave": "give", "given": "give", "kept": "keep",
    "told": "tell", "made": "make", "held": "hold", "taken": "take", "broken": "break",
    "sold": "sell", "built": "build", "bought": "buy", "left": "leave", "leaves": "leave",
    "written": "write", "begun": "begin", "met": "meet", "lost": "lose", "loss": "lose",
    "losses": "lose",
    "repaid": "repay", "paying": "pay", "pays": "pay",
    "notice": "notify",
    "notices": "notify",
}  # fmt: skip
STOP: Final = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "may",
        "me",
        "might",
        "more",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "of",
        "on",
        "one",
        "or",
        "our",
        "out",
        "over",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "under",
        "until",
        "up",
        "upon",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "you",
        "your",
        "each",
        "every",
        "either",
        "neither",
        "all",
        "other",
        "others",
        "another",
        "same",
        "own",
        "per",
        "also",
        "only",
        "after",
        "before",
        "during",
        "between",
        "about",
        "against",
        "through",
        "because",
        "while",
        "once",
        "agreement",
        "contract",
        "party",
        "parties",
        "clause",
        "section",
        "article",
        "paragraph",
        "herein",
        "hereof",
        "hereunder",
        "thereof",
        "thereto",
        "pursuant",
        "accordance",
        "relation",
        "respect",
        "way",
        "hour",
        "hours",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "business",
        "working",
        "calendar",
        "date",
        "time",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twelve",
        "fifteen",
        "twenty",
        "thirty",
        "forty",
        "sixty",
        "ninety",
        "hundred",
        "more",
        "less",
        "still",
        "than",
        "least",
        "most",
    ]
)


@lru_cache(maxsize=4096)
def stem(word: str) -> str:
    """Return a rough stem: enough to join "delivers", "delivery" and "delivered"."""
    word = word.lower()
    word = _IRREGULAR.get(word, word)
    for ending in _ENDINGS:
        if ending == "y" and len(word) > 1 and word[-2] in "aeiou":
            continue  # "repay" and "delay" keep it, as "repaying" and "delaying" do
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            word = word[: -len(ending)]
            break
    else:
        if len(word) == 4 and word[-1] == "s" and word[-2] not in "siu":
            word = word[:-1]  # "pays", "ends"
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word


_ALTERNATES: Final = {
    root: tuple(word for word in _IRREGULAR if root not in word and stem(word) == root)
    for root in map(stem, _IRREGULAR)
}


def find_stem(text: str, root: str) -> bool | None:
    """Check a stem in a lowercased contract with spaces between words.

    Stemming only strips suffixes except for the irregular forms, e.g. "kept"
    can supply "keep" even when those four letters never occur together. Check
    the entire space-delimited fragment so apostrophes, hyphens and stop words
    work as they do in content(). Defer to the full index for a common prefix
    or very long fragments.
    """
    if not root:
        return False
    remaining = 24
    for spelling in (root, *_ALTERNATES.get(root, ())):
        pos = 0
        while (i := text.find(spelling, pos)) >= 0:
            left = text.rfind(" ", 0, i) + 1
            right = text.find(" ", i + len(spelling))
            if right < 0:
                right = len(text)
            if not remaining or right - left > 2048:
                return None
            if root in content(text[left:right]):
                return True
            pos = right + 1
            remaining -= 1
    return False


def fold_literals(text: str) -> str:
    """Match the ASCII literals accepted by re.I without changing word boundaries."""
    if not text.isascii():
        # Python also matches the Kelvin sign, which lower() already handles.
        text = text.replace("\u0130", "i").replace("\u0131", "i").replace("\u017f", "s")
    return text.lower()


def content(text: str, drop: Iterable[str] = ()) -> set[str]:
    """Return the stems of the words that carry meaning."""
    if "'" in text or "\u2019" in text:
        negative = "'t" in text or "\u2019t" in text or "'T" in text or "\u2019T" in text
        text = (_SHORT_FORM if negative else _APOSTROPHE).sub(" ", text)
    # Only ASCII can be lowercased before splitting without changing word
    # boundaries. For example, lowercasing İ introduces a combining mark.
    compound = "-" in text
    if text.isascii():
        if compound:
            words = set(_ASCII_WORD.findall(text.lower()))
        else:
            words = set(text.translate(_ASCII_LETTERS).split())
    else:
        pattern = _WORD if compound else _LETTERS
        words = {word.lower() for word in pattern.findall(text)}
    if compound:
        words.update([part for word in words if "-" in word for part in word.split("-")])
    words.difference_update(STOP)
    out = {stem(word) for word in words if len(word) > 1}
    out.difference_update(drop)
    return out


FAILURE: Final = re.compile(
    r"""\b(?:
        fail(?:s|ed|ure|ing)? | (?<!would\s)(?<!\bno\s)breach(?:es|ed|ing)?
      | default(?:s|ed|ing)?(?!\s+(?:rate|interest))
      | non-?(?:payment|compliance|performance|delivery) | unpaid | overdue | outstanding
      | in\s+arrears | past[\s-]due
      | late(?:ness)? | out\s+of\s+date | delay(?:s|ed)? | miss(?:es|ed)? | neglects?
      | refus(?:es|ed|al) | broken | violat\w+ | contraven\w+
      | breaks?\s+(?:its|any|a|this|the|clauses?|sections?|paragraphs?|articles?)
      | infring(?:es|ed)\s+(?:this|clause|section) | falls?\s+(?:below|short)
      | (?:do|does|did|has|have|is|are|was|were)\s+(?:still\s+)?not\b
      | (?:do|does|did|has|have|had|is|are|was|were|wo)n['\u2019]t | not\s+to\s+(?:have|be)
      | no\s+\w+\s+(?:is|was|has\s+been|have\s+been)\s+(?:given|received|made|sent|served|paid)
      | without\s+(?:the|a|an|any)\s+(?:\w+\s+){1,4}?required
      | (?:less|fewer)\s*(?=,|$) | too\s+(?:little|few)
      | later\s+than\s+(?:that|this|its|their) | after\s+(?:its|their|the)\s+due\s+date
      | (?:still|remain(?:s|ed|ing)?|left)\b
            (?=[^.;,]{0,60}?\bafter\s+(?:that|this)\s+(?:time|date|day|period))
      | cannot\s*(?=,|$) | none\s+(?:is|are|has|have)
      | does\s+neither | no\s+longer\s+(?:being\s+)?(?:\w+ed|meets?|compl(?:y|ies))
      | not\s+(?:\w+\s+){0,3}?(?:when|within|by|on\s+(?:time|its|their|the\s+due)|before)
      | unless\s+(?:\w+\s+){1,4}(?:is|are|has|have|does)
      | until\s+(?:\w+\s+){1,3}(?:has\s+done|have\s+done|does|do)\s+so
      | without\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?(?:consent|approval|permission)
      | (?:other|otherwise)\s+than\s+(?:in\s+accordance\s+with|as\s+(?:permitted|provided))
      | without\s+its | otherwise\s*(?=,|$) | in\s+default\s+of
    )\b""",
    re.I | re.X,
)
# "Is not in default", "has not breached clause 2", "without delay": no failure at all.
NO_FAILURE: Final = re.compile(
    r"(?:\b(?:not|no|never|neither|without)|n['\u2019]t)\s+"
    r"(?:(?:yet|been|in|a|an|any|having|itself|then|materially|otherwise|committed|commit|be|is|has"
    r"|have|undue|unreasonable|further|such|material)\s+){0,4}"
    r"(?:default(?:s|ed|ing)?|breach\w*|fail(?:s|ed|ure|ures|ing)?|miss(?:es|ed|ing)?|late|delay\w*"
    r"|arrears|violat\w*|contraven\w*|overdue|unpaid|outstanding)\b(?!\s+(?:rate|interest))",
    re.I,
)
# Parties who have not agreed something have not broken anything.
NOT_AGREED: Final = re.compile(
    r"\bnot\s+(?:yet\s+)?(?:been\s+)?(?:agree|reach\w*\s+agree)"
    r"|\b(?:agreement|settlement|consensus|resolution)\s+(?:is|has|was|can|could)\s*(?:not|n['\u2019]t)"
    r"(?!\s+(?:been\s+)?(?:paid|made\s+when\s+due)\b)"
    r"|\bfail\w*\s+(?:to\s+(?:agree|settle)|(?:such|an?|any)\s+(?:\w+\s+)?(?:agreement|settlement))\b",
    re.I,
)
# What an outsider has not done, insolvency, and a rule that turns out void: nobody broke a duty.
NO_DUTY: Final = re.compile(
    r"\bthird\s+part(?:y|ies)\s+(?:\([^)]*\)\s*)?(?:has|have|is|are|does|do|did|fails?)\b"
    r"|\bpay\s+(?:its|their|his|her)\s+debts\b"
    r"|\bnot\s+(?:be\s+)?(?:enforceable|valid|permitted\s+by\s+law)\b"
    r"|\b(?:other\s+than|except)\s+(?:for\s+|by\s+reason\s+of\s+)?(?:a\s+|any\s+)?"
    r"(?:default|breach)\b",
    re.I,
)
# What a right does when somebody falls short, with no "if": "may refuse any goods that do not".
REFUSES: Final = re.compile(
    r"\b(?:refuse|reject|delete|remove|return|suspend|terminate|cancel|withhold|decline"
    r"|injuncti\w+|specific\s+performance|equitable\s+relief|remed(?:y|ies))\b",
    re.I,
)
# "Not liable for a failure caused by a storm": an excuse for any breach.
EXCUSED: Final = re.compile(
    r"\b(?:not|neither\b[^.;]{0,80}?\b(?:is|shall|will))\s+(?:be\s+)?(?:held\s+)?(?:liable|responsible|in\s+(?:default|breach))\b"
    r".{0,160}?\b(?:fail\w*|delay\w*|breach|non-?performance)\b"
    r"|\bnot\s+(?:be\s+)?(?:deemed\s+)?(?:a|in)\s+(?:default|breach)\b",
    re.I | re.S,
)
# "For any such breach": the breach just spoken of, and not any breach at all.
SUCH_BREACH: Final = re.compile(
    r"\bsuch\s+(?:an?\s+)?(?:unauthori[sz]ed\s+)?(?:breach|violation|failure|default|use|disclosure)\b"
    r"(?!\s+of\s+this\s+(?:agreement|contract))"
    r"|\bdo(?:es|ing)?\s+so\b",
    re.I,
)
NO_CONSENT: Final = re.compile(
    r"\bwithout\s+(?:\w+(?:['\u2019]s)?\s+){0,5}?(?:consent|approval|permission)\b", re.I
)
# A second chance is not what a breach costs.
SECOND_CHANCE: Final = re.compile(
    r"\b(?:opportunity|chance|right|period)\b[^.;]{0,60}?\b(?:cure|remedy|correct|rectify)\b", re.I
)
WARRANTY: Final = re.compile(
    r"\bwarrant\w*\b[^.;]{0,120}?\bdefects?\b|\bfree\s+(?:of|from)\s+(?:\w+\s+){0,2}?defects?\b",
    re.I,
)
DEFECTS: Final = re.compile(r"\bdefect(?:s|ive)?\b", re.I)
BEYOND_CONTROL: Final = re.compile(
    r"\bforce\s+majeure\b|\bbeyond\s+(?:\w+\s+){0,5}?control\b|\bacts?\s+of\s+god\b", re.I
)
# "Each time that happens" and "for every day after that": a price per breach, not named as one.
EACH_TIME: Final = re.compile(
    r"^\W*(?:(?:on\s+)?(?:each|every|any)\s+(?:time|occasion)|for\s+(?:each|every))\b", re.I
)
# A second remedy that leans on the first: "and the Tenant shall repay the cost".
LEANS: Final = re.compile(
    r"\b(?:the|such|those|these|its|any\s+such)\s+(?:\w+\s+)?(?:costs?|expenses?|sums?|amounts?)\b",
    re.I,
)
THAT_CASE: Final = re.compile(r"\bin\s+(?:that|such|which|either)\s+(?:case|event)\b", re.I)
TAKE_FROM: Final = re.compile(
    r"\b(?:deduct|set\s+off|withhold|retain|recover)\s+(?:those|such|these|that|the|any\s+such)\s+"
    r"(?:sums?|amounts?|damages|credits?)\b",
    re.I,
)
# A right that is taken away or never given. Nobody can break it.
DENIAL: Final = re.compile(r"\b(?:not|no\s+longer)\s+(?:be\s+)?entitled\b|\bno\s+right\b", re.I)
INTEREST: Final = re.compile(r"\b(?:interest|charge|surcharge|accrues?)\b", re.I)
PAYS: Final = re.compile(
    r"^\W*(?:(?:shall|must|will|is|are|to|be|been|being|promptly|also|then|instead|become|becomes|due)"
    r"\W+){0,5}(?:pay|paid|payable|repay|repaid|reimburse[ds]?|refund(?:s|ed)?|settled?|discharged?)\b"
    # Topping up what was drawn on, grossing up for tax, and interest that runs by itself.
    r"|\b(?:restore|replenish|top\s+up|increase)\s+(?:the|that|its|any|each)\s+(?:\w+\s+){0,2}?"
    r"(?:deposit|payment|sum|amount|retention|account)\b"
    r"|\binterest\b.*\b(?:accrues?|runs?|payable)\b|\b(?:bears?|carr(?:y|ies)|accrues?)\s+interest\b",
    re.I,
)
# Where the time limit begins in "has not started within a month of the notice".
LIMIT_START: Final = re.compile(r"\b(?:within|by\s+the|before|for\s+more\s+than)\b", re.I)
BARE_BREACH: Final = re.compile(
    r"\b(?:breach\w*|broken|breaks|requirement|compl(?:y|ied|iance)|default|violat\w+"
    r"|contraven\w+)\b",
    re.I,
)
GENERAL_BREACH: Final = re.compile(
    r"""\b(?:
        (?:material|serious|substantial|persistent|fundamental|other|any|its)\s+
            (?:\w+\s+){0,2}?(?:breach(?:es)?|default)
      | (?:breach(?:es|ed)?|breaks?|broken|violat(?:es?|ed))\s+(?:of\s+)?
            (?:any\s+(?:\w+\s+){0,3}(?:of|in|under)\s+)?
            (?:this|the)\s+(?:\w+\s+)?(?:agreement|contract|lease|licen[cs]e|subcontract|deed)
      | (?:fail\w*\s+to\s+(?:perform|comply\s+with|observe)|breach\w*(?:\s+of)?
          |default\s+(?:in|under))
            \s+(?:any\s+of\s+)?(?:its|their|any)\s+(?:other\s+)?(?:\w+\s+)?(?:obligation|duties|duty|term|provision|covenant)
      | (?:do|does|has|have|did)\s+not\s+(?:compl\w+\s+with|perform\w*|observ\w+|me?et)\s+
            (?:any|its|their|all)\s+(?:of\s+(?:its|the)\s+)?(?:other\s+)?(?:\w+\s+)?
            (?:obligation|dut(?:y|ies)|term|promise|provision|requirement|covenant)
      | (?:event|act)s?\s+of\s+default
      | (?:any|material|serious)\s+(?:\w+\s+){0,2}?violations?\s+of\s+(?:this|the)\s+
            (?:agreement|contract|lease|licen[cs]e)
      | this\s+(?:agreement|contract|lease|licen[cs]e)\b[^.;,]{0,60}?
            \b(?:has|have|is|are|was|were)\s+(?:been\s+)?(?:violated|breached|broken)
      | (?:each|every)\s+(?:and\s+(?:any|every)\s+)?breach\b[^.;]{0,60}?\b(?:of|under)\s+this\s+
            (?:agreement|contract|lease|licen[cs]e)
      | default\s+(?:under|of)\s+(?:this|the)\s+(?:agreement|contract|lease|licen[cs]e)
      | in\s+default\s+(?:hereunder|under\s+(?:this|the)\s+
            (?:agreement|contract|lease|licen[cs]e))
      | fail\w*\s+to\s+(?:perform|comply\s+with|observe|meet)\s+any\s+of\s+the\s+
            (?:\w+\s+)?(?:obligations|duties|terms|provisions|covenants)
      | breach\s+of\s+(?:agreement|contract|lease)
    )""",
    re.I | re.X,
)
SAME_THING: Final = re.compile(
    r"""\b(?:do|does|did|doing)\s+(?:so|neither|this|that)\b
      | \b(?:in|within|by|before)\s+(?:that|this|such|the\s+said)\s+(?:time|date|period|deadline)\b
      | \bfailing\s+(?:which|that|this)\b | \botherwise\b | \bin\s+default\s+of\s+which\b
      | \b(?:does|do|did|is|are|has|have|was|can|will)(?:\s*not|n['\u2019]t)\s*,?\s*$
      | \b(?:by|since)\s+then\b | \blater\s+than\s+(?:that|this)\b | \bthe\s+delay\b
      | \b(?:that|this|those)\s+(?:standard|level|requirement|promise|limit|day)s?\b
      | \b(?:each|every|per|an?)\s+(?:\w+\s+)?\w+\s+of\s+delay\b
      | \b(?:miss|breach|break|fail)(?:s|es)?\s+(?:one|any|it|them|either)
            \s*(?:of\s+(?:them|these)\s*)?$
      | \bnone\s+(?:is|are|has|have)\b
      | \bdone\s+so\b | \bafter\s+that\b | \bon\s+time\b | \bif\s+not\b
      | \bthis\s+(?:clause|section|paragraph)\b
      | ^\W*for\s+(?:any\s+)?such\s+(?:an?\s+)?(?:breach|violation|failure|default)\b
      | \bevent\s+of\s+(?:any\s+)?such\s+(?:an?\s+)?(?:breach|violation|failure|default)\b
      | \bfail\w*\s+to\s+\w+\s+(?:it|them)\b | \b(?:the|a|any)\s+failure\s+to\b""",
    re.I | re.X,
)
LATENESS: Final = re.compile(
    r"\b(?:late|later\s+than|delay\w*|deadline|by\s+then|after\s+(?:its|their|the)\s+due\s+date|overdue|on\s+time|in\s+time|by\s+(?:that|the|its)\s+\w*\s*date"
    r"|when\s+due|(?:within|in|by)\s+(?:that|the)\s+(?:time|date|period))\b",
    re.I,
)
UNPAID: Final = re.compile(
    r"""\b(?:un-?paid|overdue|non-?payment
      | (?:not|n['\u2019]t)\s+(?:been\s+)?(?:pay|paid|settled)
      | (?:not|n['\u2019]t)\s+make\s+(?:\w+\s+){0,3}payments?
      | (?:late|outstanding)\s+(?:sum|amount|payment|invoice|fee|rent|instal?lment|charge)s?
      | (?:sum|amount|payment|invoice|fee|rent|instal?lment|charge)s?\s[^.;]{0,60}?
            \b(?:after|later\s+than)\s+(?:its|their|the)\s+due\s+date
      | (?:fail\w*|neglect\w*|refus\w*)\s+to\s+(?:make\s+(?:\w+\s+){0,3}payment|pay)\b
      | past[\s-]due
      | (?:sum|amount|payment|invoice|fee|rent|instal?lment|charge)s?\s[^.;]{0,40}?
            \b(?:late|outstanding|in\s+arrears)
      | (?:pays?|paid|paying)\s+(?:\w+\s+){0,3}?late
      | payments?\s+(?:\w+\s+){0,3}?(?:late\b|not\s+(?:made|received))
      | payments?\s+(?:(?:due|payable)\s+)?(?:under|pursuant\s+to)\s+(?:this|the)\s+
            (?:agreement|contract|lease|licen[cs]e|mortgage|settlement)\s+
            (?:is|are|has|have)\s+not\s+(?:been\s+)?(?:made|received)
    )""",
    re.I | re.X,
)
PAYING: Final = re.compile(
    r"\b(?:pay(?:s|able|ments?)?|paid|repay|repaid|reimburse[ds]?|refund(?:s|ed)?|settled?"
    r"|discharged?)\b",
    re.I,
)
MONEY_BACK: Final = re.compile(
    r"\b(?:pay|paid|payable|repay|reimburse[ds]?|refund(?:ed)?|credit(?:ed)?|indemnif(?:y|ies)"
    r"|make\s+good|compensate[ds]?|recover|withhold|deduct|damages)\b",
    re.I,
)
# "Any charge is overdue" means any money at all, not only what the contract calls a charge.
ANY_MONEY: Final = re.compile(
    r"\b(?:any|all|each|every|an?|late|overdue|unpaid|outstanding)\s+(?:charge|fee)s?\b", re.I
)
# "Provided that the changes do not alter the pace" limits a right. It foresees no breach.
PROVISO: Final = re.compile(
    r"^\W*(?:provid(?:ed|ing)|as\s+long\s+as|so\s+long\s+as)\b.*(?:\b(?:not|no|never)\b|n['\u2019]t\b)",
    re.I | re.S,
)
PAYMENT_MADE: Final = re.compile(
    r"\bpayments?\s+(?:shall|must|will|is|are)\s+(?:to\s+)?(?:\w+\s+)?be\s+made\b", re.I
)
CAUSED_BY: Final = re.compile(
    r"\b(?:arising\s+(?:from|out\s+of)|caused\s+by|result\w*\s+from|because\s+of)\s+"
    r"(?:his|her|its|their|your|our|any|the)\s+(?:\w+\s+)?fail(?:ure|ing)\b",
    re.I,
)
# Words that point back at the promise just before, whatever else the passage says.
POINTS_BACK: Final = re.compile(
    r"\b(?:that|this|those)\s+(?:standard|level|requirement|promise|limit)s?\b|\bthe\s+delay\b"
    r"|\bstill\b.*\bafter\s+that\W*$",
    re.I,
)
RUNS: Final = re.compile(
    r"\b(?:bears?|carr(?:y|ies)|accrues?|charge[ds]?|adds?|pays?|payable|owes?)\s+(?:\w+\s+){0,3}?"
    r"interest\b|\b(?:accrues?|incurs?|attracts?)\s+(?:an?\s+)?(?:\w+\s+)?charge\b"
    r"|\binterest\b[^.;]{0,60}?\b(?:accrues?|runs?|payable|due)\b|\b(?:late|sur)-?\s?charge\b",
    re.I,
)
UNTIL_PAID: Final = re.compile(r"\buntil\b[^.;]{0,50}\b(?:paid|pays?|payment)\b", re.I)
# A remedy that leans on the one before it: "It must then be refunded".
THEN: Final = re.compile(
    r"\b(?:must|shall|will|may|can|is|are)\s+(?:(?:also|instead)\s+)?then\b"
    r"|\bby\s+the\s+(?:length|period|duration)\s+of\s+(?:the|that|such)\s+"
    r"(?:suspension|delay|stoppage)\b",
    re.I,
)
# Things going wrong without anybody being said to fail, and what a remedy for them does.
GONE_WRONG: Final = re.compile(
    r"\b(?:defect\w*|faulty|wrong(?:ly)?|damaged?|lost|stolen|inaccura\w+|incorrect|incomplete"
    r"|falls?|shortfall|below|short\s+of)\b",
    re.I,
)
PUTS_RIGHT: Final = re.compile(
    r"\b(?:pay|repay|reimburse|refund|credit|indemnify|make\s+good|compensate|recover|replace|redo"
    r"|repair|deduct|withhold|reduc\w+|terminate|cancel|suspend)\b",
    re.I,
)
MISSED: Final = re.compile(r"\b(?:miss(?:es|ed)?|below|short|not\s+(?:met|meet|achieved?))\b", re.I)
AUTOMATIC: Final = re.compile(r"\b(?:deemed|treated\s+as|lapses?|is\s+lost|ceases?)\b", re.I)
LIABILITY: Final = re.compile(r"\b(?:liab(?:le|ility|ilities)|exceed|responsib\w+)\b", re.I)
# "Has to pay no more than": a cap that does not speak of liability.
PAY_AT_MOST: Final = re.compile(r"\bto\s+pay\b[^.;]{0,60}?\bmore\s+than\b", re.I)
# What a breach can cost besides a plain payment. The payer is not always the one who acts.
COSTS: Final = re.compile(
    r"\b(?:reduction|knock|bill|(?<!without\s)(?<!of\s)charge|recover"
    r"|(?:take|taking)\b[^.;]{0,30}?\boff)\b|^\W*[$\u00a3\u20ac]?\d",
    re.I,
)
LIABLE_FOR: Final = re.compile(
    r"\bliab(?:le|ility)\s+for\s+([^.;,]{3,80}?)\s+(?:shall|will|is|are|must|cannot|under|in)\b",
    re.I,
)
ANY_LOSS: Final = frozenset(
    content(
        "loss losses damage damages claim claims cost costs breach breaches total sum liability"
    )
)
SUMS_AT_MOST: Final = re.compile(
    r"^\W*+(?:(?:the|all|any)\s+)?(?:\w+\s+){0,3}?(credits|damages|deductions|penalties|reductions)\b"
    r"[^.;]{0,60}?\b(?:exceed|more\s+than|limited|capped)\b",
    re.I,
)
PAY_GOODS: Final = re.compile(
    r"\b(invoice|fee|charge|price|rent|instal?ment|premium|royalt|deposit\b|interest|principal)",
    re.I,
)

# "Accrued but unpaid salary" and "the unpaid balance" name a sum. Nobody has failed to pay it.
ONLY_OWED: Final = re.compile(
    r"\b(?:accrued\s*,?\s*(?:and|but|or)\s+unpaid|unpaid\s+and\s+accrued"
    r"|(?:remaining\s+|then\s+)?(?:unpaid|outstanding)(?:\s+and\s+(?:unpaid|outstanding))?\s+"
    r"(?:(?:aggregate|principal|accrued)\s+)*"
    r"(?:principal|interest|balance|portion|obligations?|compensation|advances?|loans?|notes?"
    r"|indebtedness|salary|wages|bonus|shares|stock)"
    r"|risks?\s+of\s+(?:non-?payment|default)|unpaid\s+debt"
    r"|(?:sum|amounts?|principal|interest|balance)\s+(?:then\s+)?(?:unpaid|outstanding))\b",
    re.I,
)
# "In default under the Master Lease": another contract. "The Agreement" alone is this one.
ELSEWHERE: Final = re.compile(
    r"\b(?i:default(?:s|ed)?|breach(?:es|ed)?|violat\w+|fail\w*|obligations?)\b[^.;]{0,60}?"
    r"\b(?:under|of|in|by)\s+(?:the|that|any|such|its|a)\s+"
    r"((?:[A-Z][\w'\u2019-]*\s+){1,4}(?:Agreement|Contract|Lease|Loan|Indenture|Note|Notes|Deed|Plan)"
    r"|[A-Z]{3,5}\b)"
)
# What a passage about a breach says without giving anybody a remedy.
NO_REMEDY: Final = re.compile(
    r"\b(?:waives?|waiver|waiving|surviv\w+|regardless\s+of\s+any|be\s+in\s+writing|(?:may|to)\s+disclose"
    r"|authority\s+(?:will|shall|is|to)|responsible\s+for\s+any\s+breach|jurisdiction|venue|impossible\s+to\s+measure"
    r"|adequate(?:ly)?\s+(?:remedy|compensated?)|irreparabl[ey]|cumulative"
    r"|not\s+(?:excuse|relieve|affect(?:ed)?|impair|be\s+(?:construed|deemed|affected)))\b",
    re.I,
)
# A trigger in a list of events, read as if it were a duty: "the Tenant shall default in ...".
IS_A_BREACH: Final = re.compile(
    r"^\W*(?:(?:materially|have|has|be|not\s+have|otherwise)\s+)*"
    r"(?:breach\w*|default\w*|fail\w*|violat\w*|in\s+(?:default|breach))\b",
    re.I,
)
# Effects and meanings, which nobody can break: "shall be governed by", "shall not include".
STATES_FACT: Final = re.compile(
    r"^\W*(?:(?:shall|will|must|may|not|also|only|hereby|automatically|thereafter)\s+)*(?:"
    r"(?:be|is|are)\s+(?:deemed|governed|binding|construed|interpreted|entitled|effective|null|void"
    r"|divided|allocated|agreed|harmed|enjoined|excused|considered|subject|determined|computed|calculated|in\s+(?:full\s+force|addition))"
    r"|includes?|means?|constitutes?|survives?|remains?|inures?|binds?|ceases?|becomes?|supersedes?"
    r"|have\s+(?:the\s+(?:meaning|right)|no|any|full)|terminates?\s*$|expires?|prevails?"
    r"|bears?\s+interest|accrues?|commences?|applies|apply\s+to)\b",
    re.I,
)
# What stands before the number of a clause that has been broken: "fails to comply with clause 5".
BROKE_CLAUSE: Final = re.compile(
    r"\b(?:breach\w*|violat\w*|contraven\w*|default\w*|compl\w+|perform\w*|observ\w*|fail\w*|miss\w*"
    r"|obligations?|covenants?|restrictions?|requirements?|dut(?:y|ies)|required|requires|due|payable"
    r"|agreed|unpaid|late|(?:not|n['\u2019]t)\s+(?!conflict|exceed|limit|apply)\w+)\b[^.;]{0,80}$",
    re.I,
)
ONLY_NAMED: Final = re.compile(
    r"\bpursuant\s+to\s+(?:the\s+)?(?:\w+\s+)?$|\b(?:described|listed|defined|specified|referred\s+to|identified|mentioned|contemplated)\s+"
    r"(?:in|by|under)\s+(?:the\s+)?(?:\w+\s+)?$",
    re.I,
)
IS_BROKEN: Final = re.compile(
    r"\s*(?:is|are|was|were|has\s+been|have\s+been)\s+"
    r"(?:broken|breached|violated|contravened|not\s+(?:met|complied|observed|performed))\b",
    re.I,
)
# "Any amount not paid when due" means every payment in the contract.
ANY_SUM: Final = re.compile(
    r"\b(?:any|each|every|all|an?)\s+(?:\w+\s+){0,2}?"
    r"(?:amounts?|sums?|invoices?|payments?|money|monies|charges?|fees?)\b",
    re.I,
)
# "Any Guarantor shall fail to pay its debts", one of the events a clause lists.
IS_AN_EVENT: Final = re.compile(
    r"\s*(?!(?i:if|when|where|upon|should|in\s+the\s+event|to\s+the\s+extent)\b)(?:\S+\s+){1,8}?"
    r"shall\s+(?:have\s+)?(?:materially\s+)?(?:fail|default|breach)(?:ed)?\b"
)
WHEN_LATE: Final = re.compile(
    r"\b(?:not|n['\u2019]t)\s+(?:\w+\s+){0,2}?(?:paid|received|made|settled)\s+"
    r"(?:\w+\s+){0,2}?(?:when|within|by|on|before|in\s+full)\b"
    r"|\b(?:overdue|past[\s-]due|late|in\s+arrears|after\s+(?:its|their|the)\s+due\s+date)\b",
    re.I,
)

# A breach of some promises only: "any of said covenants", "its obligations in respect of".
SOME_DUTIES: Final = re.compile(
    r"\b(?:said|such|foregoing|these|those|following|above|aforesaid)\s+(?:\w+\s+)?"
    r"(?:covenants?|obligations?|provisions?|restrictions?|undertakings?|promises?)\b"
    r"|\bobligations?\s+(?:in\s+respect\s+of|relating\s+to|to\s+(?:pay|make))\b"
    r"|\bsubsequent\s+(?:default|breach)\b",
    re.I,
)
# What a party gets or loses after a breach. A general rule without any of these is only a lead.
ACTS_ON_BREACH: Final = re.compile(
    r"\b(?:terminat\w*|cancel\w*|rescind\w*|end\s+th(?:is|e)|suspend\w*|withh[eo]ld\w*|revoke\w*"
    r"|forfeit\w*|indemnif\w*|damages|compensat\w*|reimburs\w*|refund\w*|repay\w*|liable|interest"
    r"|penalt\w*|injuncti\w*|specific\w*|relief|remed\w*|laps\w*|lose[sd]?|accelerat\w*|deduct\w*"
    r"|set[\s-]off|offset|step\s+in|enforce\w*|cease|stop|decline|refuse|due\s+and\s+payable|recover\w*"
    r"|evict\w*|re-?enter\w*|repossess\w*|sue|leave|credits?|pay\w*|charge\w*|costs?|cure\w*|remov\w*"
    r"|replace\w*|collect\w*|take\s+over|sell)\b",
    re.I,
)
