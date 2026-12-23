# SPDX-License-Identifier: MIT
"""Word search (BM25), and the words contracts use for everyday ones."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Final

_WORD: Final = re.compile(r"[^\W_]+")
_COMMON: Final = frozenset(
    (  # noqa: SIM905 - a sentence is easier to read than fifty strings
        "a an and any are as at be by can do does for from has have how if in is it its may of "
        "on or shall that the there this to under what when where which who will with"
    ).split()
)
_ENDINGS: Final = (
    "ations",
    "ation",
    "ingly",
    "ments",
    "ment",
    "ings",
    "ing",
    "ies",
    "ed",
    "es",
    "s",
)

# Everyday words | the words a contract uses for the same thing.
_SAME: Final = """
end ending finish stop leave quit out exit walk cancel early drop | terminate termination expire expiry cancel cancellation withdraw rescind cease notice
long last lasts duration start begin begins | term period commence commencement effective continue initial expire expiry renewal
renew extend rollover | renew renewal extend extension successive automatically
pay pays paid paying payment cost costs money price charge charges bill fee fees | pay payable payment fee fees price charge charges cost costs expense expenses invoice reimburse compensation consideration amount sum
late overdue behind | late overdue interest due unpaid default arrears rate annum
refund return | refund repay repayment reimburse credit return
sue sues sued court lawsuit claim claims case | claim action suit proceeding litigation indemnify indemnity defend liability third party
responsible blame fault liable covers cover bear bears picks | liable liability responsible indemnify indemnity hold harmless bear expense risk loss
damage damages harm loss losses injured hurt broken breaks | damage damages loss losses liability injury indemnify consequential incidental
most maximum limit cap capped much | exceed maximum aggregate limit limited limitation liability cap total
break breaks breaking breach fails fail failure wrong goes stick sticks ignore ignores miss misses | breach default fail fails failure terminate remedy remedies cure entitled damages material
fix sort repair | cure remedy repair correct replace rectify
secret secrets private confidential share tell disclose reveal | confidential confidentiality disclose disclosure proprietary
sell sold transfer pass hand buy buys bought takeover merge merger owner owned acquired | assign assignment transfer successor control merger acquisition consent sale assigns
someone else other another outsource subcontract subcontractor | assign subcontract subcontractor delegate third party consent
own owns owner ownership rights copy logo name brand invention inventions | title ownership intellectual property license licence trademark copyright patent rights
use using allowed permitted okay | may permitted right license licence authorized authorised use entitled
not cannot banned forbidden stop stops | not no neither prohibited restrict without consent refrain
permission approval sign agree agreed approve ok | consent approval approve written prior authorization authorisation
law country state rules | governed governing law laws jurisdiction construed
argue disagree disagreement dispute disputes fight complain complaint | dispute disputes arbitration mediation arbitrator court courts jurisdiction resolve
insurance insured policy | insurance insured coverage policy
tell notify know warn inform contact send | notice notify written inform notification address
check inspect audit look visit see records books | inspect inspection audit records books access examine
parties between | party parties between among hereinafter
date signed deadline | date dated day days effective within later no
change changes changed alter amend update | amend amendment modify modification vary variation written change
compete competitor competitors rival rivals exclusive only | exclusive exclusivity compete competing competitor competitive
quality standard good defective faulty bad | warrant warranty warranties specifications defect defective conform
hire staff employees workers people poach | employee employees personnel solicit employment hire
deliver delivery shipped arrives shipment order | deliver delivery shipment ship order orders risk title
strike flood storm war disaster beyond control | force majeure control delay act god
bankrupt bust insolvent closes | bankruptcy insolvent insolvency receiver liquidation creditors assignment
after ends ended over leaves afterwards | survive survival termination expiration following return upon
mean means count counts counted | means defined definition include includes meaning
tax taxes vat | tax taxes withholding
personal data customer details | personal data information privacy processing
report reports reporting accounts | report reports statement records annual
build work works job project | work works services perform performance completion
trust guarantee promise promises | guarantee warrant warrants represents undertakes covenant
rent landlord tenant | rent premises lease landlord tenant
"""  # noqa: E501


def stem(word: str) -> str:
    """Take off a common ending, if at least four letters stay."""
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def terms(text: str) -> list[str]:
    """Return the words of a text that carry meaning, without their endings."""
    return [stem(w) for w in _WORD.findall(text.casefold()) if w not in _COMMON]


def _table() -> tuple[tuple[frozenset[str], tuple[str, ...]], ...]:
    rows = (line.split("|") for line in _SAME.strip().splitlines())
    return tuple((frozenset(terms(a)), tuple(sorted(set(terms(b))))) for a, b in rows)


_TABLE: Final = _table()


def legal_words(question: str) -> list[str]:
    """Return words that a contract may use where the question uses everyday ones."""
    asked = set(terms(question))
    found = {word for everyday, legal in _TABLE if asked & everyday for word in legal}
    return sorted(found - asked)


class WordIndex:
    """BM25 over a fixed list of texts."""

    def __init__(self, texts: Sequence[str]) -> None:
        self._counts: Final = [Counter(terms(text)) for text in texts]
        self._sizes: Final = [sum(count.values()) for count in self._counts]
        self._average: Final = (sum(self._sizes) / len(texts) if texts else 0) or 1.0
        self._present: Final = Counter(word for count in self._counts for word in count)

    def scores(self, words: Sequence[str]) -> list[float]:
        """Return one score per text, 0 where no word is shared."""
        total = len(self._counts)
        # Sorted, because adding in the order of a set changes the last digits between runs.
        rarity = {
            word: math.log(1 + (total - self._present[word] + 0.5) / (self._present[word] + 0.5))
            for word in sorted(set(words))
            if word in self._present
        }
        out = []
        for count, size in zip(self._counts, self._sizes, strict=True):
            score = 0.0
            for word, weight in rarity.items():
                if often := count.get(word):
                    norm = 1.2 * (0.25 + 0.75 * size / self._average)
                    score += weight * often * 2.2 / (often + norm)
            out.append(score)
        return out
