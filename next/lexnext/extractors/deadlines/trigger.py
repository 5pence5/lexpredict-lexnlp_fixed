"""Reading how far an event goes: "receipt of written notice from the Licensor"."""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .events import OR_IF, choice_end

_AFTER_CHARS: Final = 700
_BRACKET_CHARS: Final = 200
_TOKEN: Final = re.compile(
    r"[A-Za-z][\w'’&/-]*(?:\.(?=[^\W²³¹⁰⁴-⁹]))?|\d(?:[\d.,:/-]*\d)?\w*|\s+|.", re.DOTALL
)
_SENTENCE_NEXT: Final = re.compile(
    r"[\"”’)]?\s+[\"“(]?(?:[A-Z\d“\"(\[]|[a-z][.)]\s|$)|[\"”’)]?\s*$"
)
ABBREVIATIONS: Final = frozenset(
    [
        "inc",
        "corp",
        "ltd",
        "co",
        "no",
        "nos",
        "mr",
        "mrs",
        "ms",
        "dr",
        "sec",
        "secs",
        "art",
        "arts",
        "st",
        "u.s",
        "u.s.a",
        "u.k",
        "llc",
        "l.l.c",
        "n.a",
        "s.a",
        "e.g",
        "i.e",
        "vs",
        "v",
        "p.m",
        "a.m",
        "approx",
        "par",
        "para",
        "cl",
        "cf",
        "dept",
        "bros",
        "jr",
        "sr",
    ]
)
_PRONOUNS: Final = frozenset(["it", "they", "he", "she", "such-party", "we", "you"])
_STOPS: Final = frozenset(
    [
        "unless",
        "provided",
        "except",
        "if",
        "whether",
        "then",
        "but",
        "until",
        "whichever",
        "whereupon",
        "and/or",
        "otherwise",
        "either",
        "notwithstanding",
        "subject",
        "without",
        "within",
        "upon",
        "via",
    ]
)
_MODALS: Final = frozenset(
    ["shall", "will", "may", "must", "agrees", "agree", "should", "would", "can", "cannot"]
)
_STARTS_SUBJECT: Final = frozenset(["the", "each", "either", "both", "such", "this"])
_NEW_SUBJECT: Final = re.compile(
    r"\w+\s+(?:(?!(?:the|each|either|both|such|this|an?|that|which|who|shall|will|must|may)\b)"
    r"[\w'’&-]+\s+){1,4}?(?:shall|will|must|may)\b(?!\s+(?:not\s+)?have\b)",
    re.IGNORECASE,
)
# After these a noun is still part of the same event: "by the Bank", "the day the Bank".
_LEADS_TO_NOUN: Final = frozenset(
    [
        *("of", "to", "by", "from", "in", "on", "at", "for", "with", "under", "between", "into"),
        *("against", "over", "upon", "after", "before", "until", "within", "during", "through"),
        *("and", "or", "that", "which", "whom", "when", "where", "whether", "if", "as", "than"),
        *("date", "day", "time", "moment", "because", "about", "regarding", "concerning"),
        *("both", "either", "neither", "nor", "all", "unless", "while", "period", "amount"),
    ]
)
_CLAUSE_MARKERS: Final = frozenset(
    [
        "which",
        "that",
        "who",
        "whom",
        "when",
        "where",
        "whose",
        "as",
        "such-that",
        "party",
        "it",
        "they",
        "he",
        "she",
    ]
)
ACTIONS: Final = (
    r"(?:cure|remedy|correct|rectify|respond|object|accept|reject|pay|review|notify|resolve|repair|"
    r"be|replace|deliver|provide|submit|determine|elect|exercise|dispute|agree|appoint|complete|give|make|"
    r"match|approve|return|remove|file|sell|reach|negotiate|evaluate|decide|test|inspect|raise|comment|"
    r"do\s+so|the\s+(?:address|addressee)|reply|request|demand)"
)
_AIMS: Final = r"(?:enable|allow|permit|ensure|adjust|reflect|account|facilitate|avoid)"
_INFINITIVE: Final = re.compile(rf"to\s+(?:either\s+)?(?:{ACTIONS}|{_AIMS})\b", re.IGNORECASE)
_ACTION: Final = re.compile(rf"\s*{ACTIONS}\b(?!\s+of\b)")
_AT_THE_RATE: Final = re.compile(r"at\s+(?:the|a)\s+rate\b", re.IGNORECASE)
_TAKES_INFINITIVE: Final = re.compile(
    r"(?:fail(?:s|ed|ure|ures)?|right|rights|refus\w*|ability|inability|obligat\w*|option|intent\w*|"
    r"elect\w*|desire\w*|decision|decid\w*|request\w*|agree\w*|demand\w*|required|due|begin|begins|offer|"
    r"entitled|unable|able|permission|approval|taken|is|are|be|ha[sd]|have|used|made|authori[sz]ed|need|"
    r"consent|ceases?|continues?|expected|scheduled|proposal|wish\w*|opportunity|plans?|commitment)\s*$",
    re.IGNORECASE,
)
_PURPOSE: Final = re.compile(
    r"of\s+(?:its|their|his|such\s+\w+['’]s|the\s+\w+['’]s)\s+(?:intent|intention|desire|election|decision|"
    r"wish|intent\s+not)\b",
    re.IGNORECASE,
)
_JOINED: Final = re.compile(
    r"(?:and|or)\s+(?:not?\s+(?:less|more|later|earlier|fewer|sooner)\s+than|shall|will|may(?!\s+\d{1,2}(?:st|nd|rd|th)?\b)|must|within|thereafter|upon|by|at\s+(?:least|such|the)|in\s+(?:the|any)\s+"
    r"(?:event|case|event)|if|unless|until|for\s+(?:a|such|so)|to\s+\w+|for|as\s+(?:soon|otherwise)|(?:such|any)\s+(?:other|longer|shorter|later|earlier|lesser|greater|additional|extended)\s+"
    r"(?:time|period|date)|(?:promptly|immediately|no\s+later|not\s+later|after|before|on|during|every|each|be|(?:earlier|sooner)(?!\s+(?:terminat|expir|cancel|completion|of))|such\s+\w+\s+(?:shall|will|must)|"
    r"later|when|conclud\w+|continu\w+|ends?|ending|expires?)|\(?(?:\d+|one|two|three|five|six|ten|fifteen|twenty|thirty|sixty|ninety)\)?\s+(?:\(\d+\)\s+)?(?:\w+\s+)?(?:hour|day|week|month|year)s?\b)"
    r"(?![\w-])",
    re.IGNORECASE,
)
_NEW_VERB: Final = re.compile(
    r"and\s+(?:(?:pay|provide|deliver|submit|determine|elect|exercise|agree|appoint|give|make|remove|file|sell|negotiate|"
    r"decide|inform|ensure|obtain|keep|maintain|cease|destroy|cooperate|certify|remit|furnish|send)\b(?!\s+(?:of|or)\b))",
    re.IGNORECASE,
)
_LIST_AFTER_COMMA: Final = re.compile(
    r",\s*(?!(?:the|a|an|it|he|she|they|each|all|such|if|then|provided|this|that|either|both|neither|no|"
    r"which|who|whom|whose|where|when|unless|except|including|include|but|and|or|at|in|on|by|to|for|"
    r"with|as|upon|within|not|any|one|so|shall|will|return|postage|certified|first|registered|properly|"
    r"addressed|during|unless|while|whether|written|subject|without|thereafter)\b)"
    r"[a-z][a-z-]*\b(?:\s+(?!(?:to|of|by|that|its|their|any|all)\b)[\w-]+){0,3}?(?:,\s*[a-z][\w-]*(?:\s+(?!(?:to|of|by|that|its|their)\b)[\w-]+){0,3}?){0,4},?\s+(?:or|and)\s+(?!shall|will|may|must)"
)
_DATE_COMMA: Final = re.compile(r",\s*(?:(?:19|20)\d\d|of\s+(?:each|every|any|that|such))\b")
_DAY_OF_MONTH: Final = re.compile(r"\bday\s+of\s+[A-Z][a-z]+$")
_COMPANY_COMMA: Final = re.compile(r",\s*(?:Inc|LLC|L\.L\.C|Ltd|L\.P|LP|Corp|N\.A|S\.A)\b")
_CHOICE: Final = re.compile(
    r"\s*(?:the\s+)?(?:date\s+(?:that|which)\s+is\s+)?(?:the\s+)?(?:earlier|earliest|later|latest|latter|first|last|sooner|soonest)"
    r"(?:\s+to\s+occur)?\s+(?:of|between)\b",
    re.IGNORECASE,
)
_CHOICE_COMMA: Final = re.compile(
    r",\s*(?:(?:and|or)\b|\(?(?:[a-z]|[ivx]{1,4}|\d)\))", re.IGNORECASE
)
_GROUP_CONTINUES: Final = re.compile(
    r"\s+(?:of|from|by|to|and|or|in|that|which|under|for|with|on|between|during|after|thereof)\b"
)
_HAVING: Final = re.compile(
    r"\s+have\s+(?:been\s+|duly\s+|not\s+)*"
    r"(?:\w{2,}ed|\w+en|paid|sent|made|sold|bought|met|begun|left|lost|held|had)\b"
)
# "after end of quarter 3.2 Payment terms", "receipt of invoice 4 EXCLUSIVITY COPYRIGHT"
_NEXT_NUMBERED: Final = re.compile(
    r"\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Z][a-z]|\d{1,2}\.?\s+[A-Z]{4,}\s"
)
_FINITE: Final = frozenset(["is", "are", "was", "were", "has"])
_AFTER_HEREOF: Final = frozenset(
    ["and", "or", "by", "in", "under", "from", "to", "until", "through"]
)
_BESIDE_MAY: Final = re.compile(r"(?:\d|\d\s?(?:st|nd|rd|th)|\bof)\s+$", re.IGNORECASE)
_DAY_IN_MAY: Final = re.compile(r"\s+\d{1,2}(?:st|nd|rd|th)?\b", re.IGNORECASE)
_LETTERED_CLAUSE: Final = re.compile(r"\s[a-z]\.\s+[A-Z][a-z]")  # "the day sent d. Severability"
# What follows is a new statement and no part of the event: "receipt of a notice and Seller shall
# reply", "its release and that the contents are true", "such change such Party shall pay".
_NEXT_STATEMENT: Final = re.compile(
    r"and\s+that\b"
    r"|(?:and\s+)?such\s+[A-Z]\w+\s+(?:shall|will|must)\b(?!\s+have\b)"
    r"|and\s+(?:(?:the|such|each|either|neither)\s+)?(?:[A-Z][\w.&'’-]*\s+){1,4}"
    r"(?:shall|will|must|agrees|may)\b(?!\s+have\b)"
    r"|(?:is|are)\s+(?:considered|deemed)\b"
    r"|(?:but\s+)?(?:no|not)\s+later\s+than\b|not\s+to\b"
    r"|(?:it|they)\s+(?:shall|will|must|may)\b(?!\s+have\b)"
)
_ITEM: Final = re.compile(r"\s+\((?:[b-h]|ii|iii|iv|v|vi|[2-9])\)")
_LABEL: Final = re.compile(r"\(\s*(?:[a-z]|[ivx]{1,4}|\d{1,2})\s*\)", re.IGNORECASE)
_BEFORE_AMOUNT: Final = frozenset(
    [
        "of",
        "to",
        "than",
        "the",
        "least",
        "over",
        "additional",
        "first",
        "by",
        "for",
        "or",
        "and",
        "equals",
        "equaled",
        "exceed",
        "exceeds",
        "exceeded",
        "reach",
        "reaches",
        "is",
        "us",
    ]
)
_TABLE_AMOUNT: Final = re.compile(r"\s*\$")
_FINAL_NOUNS: Final = frozenset(
    ["Date", "Term", "Closing", "Agreement", "hereof", "thereof", "hereunder"]
)
_DATED: Final = frozenset(
    ["date", "day", "time", "receipt", "giving", "delivery", "exercise", "result"]
)
_RELATIVE: Final = re.compile(r"\s*whi?(?:ch|om)\b", re.IGNORECASE)
_PARTY_DOING: Final = re.compile(
    r"(?:(?:one|either|a|the|such|any)\s+)?(?:other\s+)?party\s+\w+ing\b", re.IGNORECASE
)
_PASSIVE: Final = re.compile(
    r"\s+(?:due|received|given|made|sent|delivered|deposited|mailed|payable|posted|served)\b(?!\s+on\b)"
)
_MAX_WORDS: Final = 70
_REDACTED: Final = re.compile(r"\[[\s*●•_]{1,12}\]")
_LETTERED: Final = frozenset(
    ["exhibit", "schedule", "annex", "appendix", "attachment", "section", "part"]
)
_PAGE_NUMBER: Final = re.compile(r"-\s*\d{1,4}\s*-(?!\w)")
_GLUED_CLAUSE: Final = re.compile(r"\s*[a-z\d]{1,2}\.\s?[A-Z][a-z]+")  # ". e.Equity Award"
_NUMBERED_CLAUSE: Final = re.compile(r"\s+\d+(?:\.\d+)+\.?\s+[A-Z]")
_DANGLING: Final = re.compile(
    r"(?:\s+(?:(?i:and|or|of|the|by|to|in|for|as|at|on|with|from|that|which|not)|a))+$"
)
_QUOTED_NAME: Final = re.compile(r'["“][A-Z][^"”\n]{1,60}["”]')
_UNIT_NEXT: Final = re.compile(r"\s+(?:day|month|year|week|hour|business)", re.IGNORECASE)
_IN_THE_EVENT: Final = re.compile(r"in\s+(?:the|any)\s+(?:event|case)\b", re.IGNORECASE)
_AND_VERB: Final = re.compile(r"and\s+(?!(?:the|any|each|such|its)\b)[a-z]")
_SHARED: Final = re.compile(
    r"(?:or|and)\s+[^,.;]{1,50}?\s(?:after|following)\s+(?=\w)", re.IGNORECASE
)
_CITED: Final = frozenset(["section", "sections", "clause", "paragraph", "subsection", "article"])
_VERBS: Final = frozenset(["is", "are", "was", "were", "has", "falls", "occurs"])
_BEFORE_PROVIDED: Final = frozenset(
    ["is", "are", "was", "were", "services", "be", "been", "has", "have", "notice", "as"]
)


@dataclass(slots=True)
class _Reader:
    """Walks over the words of one event."""

    text: str
    start: int
    stop: int
    subject: bool
    choice: bool
    end: int
    """Where the event would end if it ended now."""
    words: list[str]
    clause: bool = False
    """Whether the event is a clause with its own verb: "it receives the invoice"."""

    def read(self) -> int:
        position: int | None = self.start
        while position is not None and position < self.stop and len(self.words) < _MAX_WORDS:
            match = _TOKEN.match(self.text, position)
            if match is None:
                break
            token = match[0]
            if token[0].isspace():
                position = self._space(token, match.end())
            elif token[0].isalnum():
                if self._ends_before(token.lower(), position, match.end()):
                    break
                self.words.append(token)
                position = self.end = match.end()
            else:
                position = self._mark(token[0], position)
        if tail := _DANGLING.search(self.text[self.start : self.end]):
            self.end = self.start + tail.start()
        return max(self.end, self.start)

    def _space(self, token: str, after: int) -> int | None:
        text = self.text
        lettered = text[after + 1 : after + 2] == "."
        if (lettered and _LETTERED_CLAUSE.match(text, after - 1)) or (
            self.words
            and text[after : after + 1] in "abinst"
            and _NEXT_STATEMENT.match(text, after)
        ):
            return None
        if (
            text[after : after + 1].isdigit()
            and self.words
            and self.words[-1].lower() not in _CITED
            and _NEXT_NUMBERED.match(text, after)
        ):
            return None
        # A heading or a new paragraph ends the event. A wrapped line does not.
        lines = token.count("\n")
        if lines < 2 or (lines == 2 and text[self.end - 1 : self.end].isalnum()):
            return after
        return None if re.match(r"[A-Z(\d]", text[after : after + 1] or "A") else after

    def _mark(self, mark: str, position: int) -> int | None:
        """Return where to read on after a punctuation mark, or ``None`` to stop."""
        after = position + 1
        if mark in '"“”' and _inside_quotes(self.text, self.start, position):
            return after
        if mark in '"“':
            quoted = _QUOTED_NAME.match(self.text, position)
            if quoted is None:
                return None
            self.end = quoted.end()
            return self.end
        if mark == "[" and (redacted := _REDACTED.match(self.text, position)):
            self.words.append("[]")
            self.end = redacted.end()
            return self.end
        if mark == "-" and _PAGE_NUMBER.match(self.text, position):
            return None
        if mark in ";:”)]?!" or self.text.startswith("***", position):
            return None
        if mark == "$" and not (self.words and self.words[-1].lower() in _BEFORE_AMOUNT):
            return None  # the next cell of a table: "the Effective Date $5,000"
        if mark == ".":
            if self.text.startswith("....", position):
                return None  # the dots of a table of contents
            return self._full_stop(position)
        if mark == "(":
            return self._bracket(position)
        if mark == ",":
            return after if self._goes_on_after_comma(position) else None
        return after

    def _full_stop(self, position: int) -> int | None:
        if self.text[position + 1 : position + 2] in tuple("¹²³⁴⁵⁶⁷⁸⁹"):
            return None  # the mark of a footnote ends the sentence
        if _GLUED_CLAUSE.match(self.text, position + 1):
            return None
        word = self.words[-1].lower() if self.words else ""
        lettered = len(self.words) > 1 and self.words[-2].lower() in _LETTERED
        initial = len(word) == 1 and word.isalpha() and not lettered
        short = word in ABBREVIATIONS or initial
        if _NUMBERED_CLAUSE.match(self.text, position + 1) or (
            not short and _SENTENCE_NEXT.match(self.text, position + 1)
        ):
            return None
        dotted = self.text[position - 2 : position - 1] == "."  # "a.m."
        if position == self.end and (word in ABBREVIATIONS or (initial and dotted)):
            self.end = position + 1
        return position + 1

    def _bracket(self, position: int) -> int | None:
        text = self.text
        label = _LABEL.match(text, position)
        if self.choice and label:
            return label.end()
        close = _closing(text, position, min(self.stop, position + _BRACKET_CHARS))
        if close is None:
            return None
        inside = text[position:close]
        if (
            _GROUP_CONTINUES.match(text, close) and not re.search(r'["“]', inside)
        ) or _UNIT_NEXT.match(text, close):
            return close
        cited = self.words and self.words[-1].lower() in _CITED
        if (label and cited) or (
            text[self.end - 1 : self.end].isdigit() and re.fullmatch(r"\([a-z\d]{1,3}\)", inside)
        ):
            self.end = close  # "Section 5(a)"
            return close
        return None

    def _goes_on_after_comma(self, position: int) -> bool:
        text = self.text
        if not self.words:
            return False
        before_digit = text[position - 1].isdigit()
        return bool(
            (before_digit and re.match(r"\d{3}", text[position + 1 : position + 4]))
            or (before_digit and self.end == position and _DATE_COMMA.match(text, position))
            or (
                _DAY_OF_MONTH.search(text, self.start, position)
                and _DATE_COMMA.match(text, position)
            )
            or _COMPANY_COMMA.match(text, position)
            or (self.choice and _CHOICE_COMMA.match(text, position))
            or (
                not self.clause
                and self.words[-1] not in _FINAL_NOUNS
                and not _ACTION.match(text, position + 1)
                and _LIST_AFTER_COMMA.match(text, position)
            )
        )

    def _ends_before(self, word: str, position: int, after: int) -> bool:
        """Return whether the event ends before this word. Notes when a clause begins."""
        if not self.words:
            self.clause = word in _PRONOUNS
            return False
        text, last = self.text, self.words[-1]
        previous = last.lower()
        if (
            word in _STARTS_SUBJECT
            and previous not in _LEADS_TO_NOUN
            and _NEW_SUBJECT.match(text, position)
        ):
            return True  # "receiving the notice | the Bank shall reply"
        if word in _STOPS and not self._harmless(word, previous, after):
            return True
        if text[position:after] in ("May", "MAY") and (
            _BESIDE_MAY.search(text, max(self.start, position - 8), position)
            or (previous in ("or", "and") and _DAY_IN_MAY.match(text, after))
        ):
            return False  # the month: "1 May 2026", "the 1st day of May"
        if word in _MODALS and _PARTY_DOING.match(" ".join(self.words)):
            return True  # "one Party notifying the other of a dispute shall be settled"
        if word in _MODALS and last != "Date" and _HAVING.match(text, after):
            self.clause = True  # "after Buyer shall have paid the price"
            return False
        if word in _MODALS:
            if self.clause and _FINITE.intersection(self.words):
                return True  # "the time the issue is raised by a Party shall be settled"
            if self.subject or not (self.clause or _short_subject(self.words)):
                return True
            self.clause = True
        if previous in ("hereof", "thereof") and word not in _AFTER_HEREOF:
            return True  # "30 days from the date hereof Buyer shall pay"
        ends = (
            (
                word == "to"
                and _INFINITIVE.match(text, position)
                and not _TAKES_INFINITIVE.search(text, self.start, self.end)
            )
            or (word == "for" and previous in ("month", "quarter", "year", "week"))
            or (word == "in" and _IN_THE_EVENT.match(text, position))
            or (
                word in ("us", "usd")
                and previous not in _BEFORE_AMOUNT
                and _TABLE_AMOUNT.match(text, after)
            )
            or (last in _FINAL_NOUNS and word in ("the", "each", "either", "such"))
            or (last in _FINAL_NOUNS and word.isdigit())  # a page number
            or (
                previous in ("month", "quarter", "year")
                and re.fullmatch(r"[A-Z]{2,}", text[position:after]) is not None
            )
            or (word in ("less", "minus", "plus") and previous not in ("no", "not", "or", "and"))
            or (word == "and" and re.match(r"and\s+notify\b", text[position : position + 20]))
            or (word == "and" and re.match(r"and\s+if\b", text[position : position + 20]))
            or (
                last == "Date" and text[position].isupper() and text[position + 1 : after].islower()
            )
            or (word == "of" and previous not in _DATED and _PURPOSE.match(text, position))
            or (word == "at" and _AT_THE_RATE.match(text, position))
            or (last == "Date" and _ACTION.match(text, position))
            or (word in ("and", "or") and not self.choice and self._next_item(after))
            or (word == "and" and _NEW_VERB.match(text, position))
            or (word == "and" and last in _FINAL_NOUNS and _AND_VERB.match(text, position))
            or (word in ("and", "or") and not self.choice and _JOINED.match(text, position))
            or (
                self.subject
                and not self.clause
                and word in _VERBS
                and not (len(self.words) > 1 and _PASSIVE.match(text, after))
            )
        )
        if word in _CLAUSE_MARKERS:
            self.clause = True
        return bool(ends)

    def _next_item(self, after: int) -> bool:
        """Return whether a list goes on: "prior to the date hereof and (ii) in accordance"."""
        label = _ITEM.match(self.text, after)
        return label is not None and "(" not in self.text[self.start : self.end]

    def _harmless(self, word: str, previous: str, after: int) -> bool:
        """Return whether a word that usually ends an event is part of it here."""
        following = self.text[after : after + 8].lower()
        return (
            (self.choice and word in ("upon", "if"))
            or (word == "then" and previous in ("the", "its", "any", "such", "each", "their"))
            or (word == "either" and previous in ("that", "which", "by", "of", "from", "on"))
            or (word == "upon" and re.match(r"\s+(?:which|whom)", following) is not None)
            or (word == "subject" and previous in ("the", "such", "a"))
            or (word == "provided" and previous in _BEFORE_PROVIDED)
            or (word == "either" and re.match(r"\s+part", following) is not None)
        )


def event_end(text: str, start: int, *, subject: bool = False) -> int:
    """Return where the event that begins at ``start`` ends.

    ``subject`` says that the event is part of the subject of a sentence, as in
    "the date 30 days after the Closing is a holiday", so a verb ends it.
    """
    stop = min(len(text), start + _AFTER_CHARS)
    choice = _CHOICE.match(text, start) is not None
    end = _Reader(text, start, stop, subject, choice, start, []).read()
    if end > start and (other := OR_IF.match(text, end, stop)):
        end = _Reader(text, other.end(), stop, subject, False, other.end(), []).read()
    return choice_end(text, start, end, stop)


def trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Drop spaces and loose marks at both ends. Return ``None`` if nothing is left."""
    while start < end and (text[start].isspace() or text[start] in ",'’"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",'’-("):
        end -= 1
    return (start, end) if end > start else None


def event_at(text: str, start: int, *, subject: bool = False) -> tuple[int, int] | None:
    """Return the position of the event that begins at ``start``."""
    if shared := _SHARED.match(text, start):
        start = shared.end()  # "no more than 5 days before or 5 days after the delivery date"
    if _RELATIVE.match(text, start):
        return None  # "within 5 days, after which the goods are deemed accepted"
    found = trim(text, start, event_end(text, start, subject=subject))
    if found and text[slice(*found)].lower() in ("the", "a", "an", "such", "or", "and"):
        return None
    return found


def _short_subject(words: list[str]) -> bool:
    """Return whether the words so far can only be the subject: "it", "the Buyer"."""
    lowered = [w.lower() for w in words]
    if lowered[0] in _PRONOUNS:
        return len(words) <= 1
    return lowered[0] in ("either", "such", "the", "a") and lowered[-1] == "party"


def _inside_quotes(text: str, start: int, position: int) -> bool:
    return text.count("“", start, position) > text.count("”", start, position) or (
        text.count('"', start, position) % 2 == 1
    )


def _closing(text: str, start: int, stop: int) -> int | None:
    depth = 0
    for position in range(start, stop):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return position + 1
    return None
