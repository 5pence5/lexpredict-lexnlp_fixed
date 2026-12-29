# SPDX-License-Identifier: MIT
"""Decide which noun phrases name somebody who can hold a duty or a right."""

from __future__ import annotations

import re
from collections import Counter

from . import lexicon as lx
from .tokens import Token

# The tokenizer keeps a dotted abbreviation and its optional final stop together.
# Both "Alder, L.L.C" and "Alder, L.L.C." need to pass the comma in one noun phrase.
_DOTTED = ("l.l.c", "l.l.p", "l.p", "p.l.c", "n.v", "b.v", "s.a")
_COMPANY = frozenset(
    [
        "inc",
        "inc.",
        "ltd",
        "ltd.",
        "llc",
        "corp",
        "corp.",
        "plc",
        "gmbh",
        "limited",
        "incorporated",
        "co.",
        "lp",
        "llp",
        "ag",
        *(form + stop for form in _DOTTED for stop in ("", ".")),
    ]
)
# A lower-case abbreviation may end a proper name. The words "limited"
# and "incorporated" can also modify an ordinary noun.
_ABBREVIATIONS = _COMPANY - {"limited", "incorporated"}
# These can also be place abbreviations or initials. Require capitals and
# direct contact with a name, never a comma as in “Reno, NV”.
_UPPER_ENDINGS = frozenset(("SA", "BV", "NV", "AB", "SARL", "SAS"))
_LONG_ENDINGS = frozenset(("limited", "incorporated", "company", "corporation"))
_QUOTED = re.compile(
    r"[(,]\s*(?:the|each|a|an|hereinafter|collectively|together|individually|or|,|\s)*[\"“]([^\"”]{2,40})[\"”]",
    re.I,
)


def is_adverb(t: Token) -> bool:
    """Return whether the word can stand between a modal and its verb."""
    return t.low in lx.ADVERBS or (t.low.endswith("ly") and t.low not in lx.NOT_ADVERBS)


_STOP = (
    lx.PREPOSITIONS | lx.SUBORDINATORS | lx.RELATIVES | lx.MODALS | lx.CONJ | lx.BE_FORMS
    | {"has", "have", "had", "agrees", "agree", "hereby", "do", "does", "did", "so", "there", "not"}
)  # fmt: skip


BODIES = lx.word_set("commission service fund network office programme program register")
_ACTIVE = lx.ACTION_VERBS - {"provide", "require", "set", "act", "commence", "terminate"}
_ROLE = re.compile(r"(?:[^aeiou]or|er|ee|ant|ist)s?$")


class People:
    """Knows the parties of one text by lexicon and by how the text uses names."""

    def __init__(self, toks: list[Token]) -> None:
        self.toks = toks
        self.names: set[str] = set()
        seen: Counter[str] = Counter()
        for i, t in enumerate(toks[:-1]):
            if (
                not (t.word and t.cap)
                or t.low in lx.THING_NOUNS
                or t.low in lx.DETERMINERS
                or t.low in _STOP
            ):
                continue
            n = toks[i + 1]
            if t.low in lx.PERSON_NOUNS or t.low in lx.PRONOUNS or len(t.text) < 2:
                continue
            j = i + 1
            if n.low in lx.MODALS or n.low in (
                "agrees",
                "acknowledges",
                "represents",
                "hereby",
                "undertakes",
                "covenants",
            ):
                j += n.low in lx.MODALS
                while j < len(toks) - 1 and (is_adverb(toks[j]) or toks[j].low == "hereby"):
                    j += 1
                j = min(j, len(toks) - 1)
                if (
                    n.low not in lx.MODALS
                    or toks[j].low in _ACTIVE
                    or (
                        toks[j].word
                        and toks[j].low not in lx.EFFECT_VERBS | lx.COMPLIANCE_VERBS | lx.BE_FORMS
                        and not self._modifier(i)
                    )
                ):
                    seen[t.low] += 1
            elif (
                toks[i - 1].low == "by"
                and i > 1
                and (toks[i - 2].low.endswith("ed") or toks[i - 2].low in lx.IRREGULAR_PARTICIPLES)
                and not (n.word and n.cap)
                and not self._modifier(i)
            ):
                seen[t.low] += 1
            elif t.low.endswith(("'s", "s'")):
                base = t.low.removesuffix("'s")
                if toks[i + 1].low in (
                    "prior",
                    "written",
                    "consent",
                    "request",
                    "approval",
                    "option",
                    "expense",
                    "obligations",
                ):
                    seen[base] += 1
            elif n.text.lower() in _COMPANY or (
                n.text == "," and toks[min(i + 2, len(toks) - 1)].low in _COMPANY
            ):
                seen[t.low] += 1
        self.names = set(seen)
        self.roles = self._roles()
        self.bodies = self._bodies()
        self.agents = self._agents()

    def _roles(self) -> set[str]:
        """Return small-letter roles this text gives duties to, such as "the crofter"."""
        toks = self.toks
        seen: Counter[str] = Counter()
        acts: set[str] = set()
        for i in range(1, len(toks) - 3):
            t = toks[i]
            if (
                toks[i - 1].low in ("the", "a", "any", "every", "each")
                and t.low not in lx.THING_NOUNS
                and _ROLE.search(t.low)
            ):
                # “The Bidder agrees to …” corroborates the same role
                # written in lower case in a later rule.
                if t.cap and toks[i + 1].low in lx.PROMISE_VERBS and toks[i + 2].low == "to":
                    seen[t.low] += 1
                    acts.add(t.low)
                    continue
                if toks[i + 1].low not in ("shall", "must", "may"):
                    continue
                verb = toks[i + 2 + (toks[i + 2].low == "not")].low
                seen[t.low] += verb not in lx.BE_FORMS
                acts |= {t.low} if verb in _ACTIVE else set()
        return {w for w, n in seen.items() if n > 1 and w in acts}

    def _bodies(self) -> set[str]:
        """Return words for things that this text uses for a body: "the Commission will issue"."""
        toks = self.toks
        found: set[str] = set()
        for i in range(1, len(toks) - 3):
            if (
                toks[i].low in BODIES
                and toks[i].cap
                and toks[i - 1].low == "the"
                and toks[i + 1].low in ("shall", "must", "may", "will", "agrees", "undertakes")
            ):
                k = i + 2 + (toks[i + 2].low == "not")
                while k < len(toks) - 1 and is_adverb(toks[k]):
                    k += 1
                if toks[i + 1].low not in lx.MODALS or toks[k].low in _ACTIVE | {"close", "issue"}:
                    found.add(toks[i].low)
        return found

    def _agents(self) -> set[tuple[str, ...]]:
        """Find complete office names explicitly acting on behalf of someone."""
        names = set()
        toks = self.toks
        for i in range(3, len(toks) - 4):
            if (
                toks[i].low != "acting"
                or toks[i + 1].low != "on"
                or toks[i + 2].low != "behalf"
                or toks[i + 3].low != "of"
                or not toks[i + 4].word
            ):
                continue
            end = i - (toks[i - 1].text in ("(", ","))
            if toks[end - 1].low not in BODIES:
                continue
            start = end
            while (
                start > 0
                and end - start < 5
                and toks[start - 1].cap
                and toks[start - 1].word
                and toks[start - 1].low != "the"
            ):
                start -= 1
            if end - start >= 2 and start and toks[start - 1].low == "the":
                names.add(tuple(w.text for w in toks[start:end]))
        return names

    def _modifier(self, i: int) -> bool:
        """Return whether the name follows an article, as in "the Closing"."""
        return i > 0 and self.toks[i - 1].low in lx.DETERMINERS

    def is_name(self, i: int) -> bool:
        """Return whether the text uses this word as the name of somebody."""
        t = self.toks[i]
        return (t.cap and (t.low.rstrip("'") in self.names or t.low in self.names)) or (
            t.low in _COMPANY and t.cap
        )

    def noun(self, i: int) -> bool:
        """Return whether the token can head a noun phrase that names a person."""
        t = self.toks[i]
        if not t.word:
            return False
        if t.low.endswith("'s"):
            return t.low in self.names
        low = t.low.rstrip("'")
        if low in lx.PERSON_NOUNS or low in self.roles or self.is_name(i):
            return True
        if low in self.bodies and t.cap:
            return True
        if i and (self.toks[i - 1].low, low) in (("this", "office"), ("air", "force")):
            return True  # "this office may reevaluate its decision"
        if low in lx.THING_NOUNS or low in _STOP:
            return False
        return t.cap and _ROLE.search(low) is not None and len(low) > 4

    def _blank(self, i: int, b: int) -> int | None:
        """Return the end of a template's blank for a name, as in "[Local authority's name]"."""
        if "[" not in self.toks[i].gap:
            return None
        for k in range(i, min(b, i + 8)):
            if k + 1 < len(self.toks) and "]" in self.toks[k + 1].gap:
                return k + 1 if self.toks[k].low == "name" else None
        return None

    def company_end(self, i: int, b: int) -> int | None:
        """Keep a legal ending attached to names such as “Alder & Reed Services, plc”."""
        toks = self.toks
        joined = i > 0 and toks[i - 1].text == "&"
        recipient = i > 0 and toks[i - 1].low == "to"
        for k in range(i, min(b - 1, i + 7)):
            part = toks[k]
            if part.text == "&" and i < k and toks[k - 1].word and toks[k + 1].cap:
                # “Alder & Reed Ltd” still needs an ending after the next word.
                joined = True
                continue
            if not part.word or not part.cap:
                break
            # Next to an ampersand, “A” can be an initial and “May” a surname.
            beside_join = toks[k + 1].text == "&" or (k > 0 and toks[k - 1].text == "&")
            if (part.low in _STOP or part.low in lx.DETERMINERS) and not (
                beside_join and (part.text == "A" or part.low in lx.MODALS)
            ):
                break
            end = k + 1 + (toks[k + 1].text == ",")
            if end >= b:
                break
            suffix = toks[end]
            if not (
                suffix.low in _ABBREVIATIONS
                or (end == k + 1 and suffix.text in _UPPER_ENDINGS)
                or ((joined or recipient) and suffix.cap and suffix.low in _LONG_ENDINGS)
            ):
                continue
            end += 1
            if end < b and toks[end].text == ".":
                end += 1
            if end == b or toks[end].low in (",", "and", "or", "nor", "&", "trading"):
                return end
            if (
                i
                and toks[i - 1].low in ("by", "to")
                and toks[end].low in ("to", "within", "before", "after", "on", "by")
            ):
                return end  # “by North Transfer Ltd within seven days”
        return None

    def modal_in_company(self, i: int, b: int) -> bool:
        """In “Alder & May Ltd shall …” the later modal governs the company."""
        if not self.toks[i].cap:
            return False
        if i >= 2 and self.toks[i - 1].text == "&":
            start = i - 2
        elif i + 1 < b and self.toks[i + 1].text == "&":
            start = i
        else:
            return False
        if self.company_end(start, b) is not None:
            return True  # “to May & Alder Ltd by the Tenant”
        for end in range(i + 2, min(i + 8, b)):
            if self.toks[end].low in lx.MODALS:
                return self.company_end(start, end) == end
        return False

    def phrase(self, i: int, b: int) -> int | None:
        """If a noun phrase naming a person starts at ``i``, return the index after it."""
        if i >= len(self.toks):
            return None
        t = self.toks[i]
        if t.low in lx.PRONOUNS:
            return i + 1
        if len(t.text) > 1 and set(t.text) <= set("IVX") and self.toks[i - 1].cap:
            return None  # "the fees on Annex IV shall"
        if blank := self._blank(i, b):
            return blank
        if not t.word:
            return None
        if t.cap:
            # “The Agent trading as Willow Services SA” has one subject. Block
            # the fallback below as well, or “SA” could stand alone as a name.
            start = i
            while start > max(0, i - 7):
                prev = self.toks[start - 1]
                if prev.text != "&" and not (prev.cap and prev.word and prev.low != "as"):
                    break
                start -= 1
            if start and self.toks[start - 1].low == "as":
                if start > 1 and self.toks[start - 2].low == "trading":
                    return None
            elif company := self.company_end(i, b):
                return company
        if t.low in _STOP - lx.RELATIVES and t.low != "both":
            return None
        return self._noun_phrase(i, b)

    def _noun_phrase(self, i: int, b: int) -> int | None:
        """Read a role, name or body with its articles and modifiers."""
        t = self.toks[i]
        j, last = i, None
        det = t.low in lx.DETERMINERS
        if (
            self.agents
            and t.low == "the"
            and 3 <= b - i <= 6
            and tuple(w.text for w in self.toks[i + 1 : b]) in self.agents
        ):
            return b
        if (
            t.low in ("either", "both", "neither")
            and i + 3 < b
            and self.toks[i + 1].low in lx.PRONOUNS
            and self.toks[i + 2].low in ("or", "and", "nor")
            and self.toks[i + 3].low in lx.PRONOUNS
        ):
            return i + 4  # "either you or we"
        if det:
            j += 1
            if (
                t.low == "that"
                and j < b
                and (self.toks[j].cap or self.toks[j].low in lx.DETERMINERS | lx.PRONOUNS)
            ):
                return None
            if j < b and self.toks[j].low == "of":
                inner = self.phrase(j + 1, b)
                return self._join(inner, b) if inner else None
            if t.low in ("either", "each", "neither", "both") and (j >= b or not self.toks[j].word):
                return j
            if j < b and self.toks[j].low in ("other", "others"):
                n = j + 1
                if (
                    n >= b
                    or not self.toks[n].word
                    or self.toks[n].low in _STOP | lx.DETERMINERS
                    or self.toks[n].low in lx.ACTION_VERBS
                ):
                    return n
        elif not t.cap and not self.noun(i):
            return None
        for k in range(j, min(b, j + 8)):
            w = self.toks[k]
            if (
                w.cap
                and w.low in lx.PUBLIC_BODIES
                and k + 2 < b
                and self.toks[k + 1].low == "of"
                and (self.toks[k + 2].cap or self.toks[k + 2].low == "the")
            ):  # "the State of New York", "the Government of the Republic of Chad"
                e = k + 2 + (self.toks[k + 2].low == "the")
                first = e
                while e < b and self.toks[e].word and self.toks[e].cap:
                    e += 1
                    if e + 1 < b and self.toks[e].low == "of" and self.toks[e + 1].cap:
                        e += 1
                if e > first:
                    return e
            if not w.word:
                if (
                    w.text == "."
                    and k > j
                    and self.toks[k - 1].low in _COMPANY | {"inc", "ltd", "corp", "co"}
                ):
                    last = k + 1
                    continue
                if w.text == "," and k + 1 < b and self.toks[k + 1].low in _COMPANY and last == k:
                    continue
                break
            if w.low in _STOP or (w.low in lx.DETERMINERS and k > j):
                break
            if last is not None and not w.cap and not self.noun(k):
                break
            if self.noun(k) or (
                w.cap
                and w.low.endswith("s")
                and w.low[:-1] in lx.PERSON_NOUNS
                and w.low not in lx.THING_NOUNS
                and k + 1 < b
                and self.toks[k + 1].low == "and"
            ):
                before = self.toks[k - 1]
                if (
                    last is None
                    and k > j
                    and before.low in lx.THING_NOUNS
                    and w.low not in lx.PERSON_NOUNS
                    and self.is_name(k)
                    and w.low not in _COMPANY
                ):
                    return None  # "in carrying out the Services Acme undertakes"
                if last is None and w.cap and not before.cap and before.low in lx.THING_NOUNS:
                    return None  # "all information Licensor may request"
                last = k + 1
            elif last is not None:
                if w.cap:
                    return None  # "Company Products"
                if not w.low.endswith("'s"):
                    break
        if last is not None and last < b and self.toks[last - 1].low.endswith("'"):
            return None
        return last

    def _join(self, end: int, b: int) -> int:
        """Extend over "A, B and C"."""
        k = end
        count = 1
        while k < b and self.toks[k].text in (",", "and", "or", "and/or", "&", "nor"):
            n = k + 1
            while n < b and self.toks[n].low in ("and", "or"):
                n += 1
            nxt = self.phrase(n, b) if n < b else None
            if (
                nxt is None
                and n + 1 < b
                and self.toks[n].low == "participating"
                and self.toks[n + 1].low in lx.PERSON_NOUNS
            ):
                nxt = self.phrase(n + 1, b)
            if nxt is None or self.toks[n].low == self.toks[k - 1].low:
                break
            if self.toks[k].text == ",":  # a comma only joins inside a list that ends in and/or
                m = nxt
                while (
                    m < b
                    and self.toks[m].text == ","
                    and m + 1 < b
                    and (p := self.phrase(m + 1, b))
                ):
                    m = p
                if self.toks[n - 1].low in ("and", "or") and count == 1:
                    break
                if self.toks[n - 1].low not in ("and", "or") and not (
                    m < b and self.toks[m].low in ("and", "or", ",")
                ):
                    break
            end = k = nxt
            count += 1
        return end

    def full_phrase(self, i: int, b: int) -> int | None:
        """Like ``phrase``, but read "A, B and C" as one."""
        end = self.phrase(i, b)
        return self._join(end, b) if end is not None else None
