# SPDX-License-Identifier: MIT
"""Read product warranties without turning “free from defects” into a permission."""

from __future__ import annotations

from . import lexicon as lx
from .people import is_adverb
from .records import Trigger
from .tokens import Token

WARRANTIES = lx.word_set("warrant warrants guarantee guarantees")
_PRODUCTS = lx.word_set("""
    goods product products part parts component components material materials equipment
    software hardware item items device devices deliverable deliverables work works
""")
_MODIFIERS = lx.word_set("all any material manufacturing design latent hidden known")
_PRODUCT_MODIFIERS = lx.word_set("new replacement finished installed supplied delivered repaired")
_DENIAL = lx.NEG_DETERMINERS | lx.word_set("does do not never cannot disclaims disclaim whether")
_EXCLUDED = _DENIAL | lx.MODALS | lx.BE_FORMS | lx.SUBORDINATORS
_NON_PRODUCT = lx.DETERMINERS | WARRANTIES | _EXCLUDED
_EMBEDDED = _EXCLUDED | lx.PRONOUNS | lx.RELATIVES | lx.ACK_VERBS | lx.WARRANT_VERBS


def standard(toks: list[Token], t: Trigger) -> bool:
    """Require a product condition or an express standard of performance."""
    if t.rule == "defect-standard":
        return True
    if (
        t.modal not in ("shall", "must")
        or t.negative
        or not 0 <= t.verb < len(toks)
        or toks[t.verb].low != "perform"
    ):
        return False
    k = t.verb + 1
    k += k < len(toks) and is_adverb(toks[k])
    return [tok.low for tok in toks[k : k + 3]] == ["in", "accordance", "with"]


def speaker_end(toks: list[Token], start: int, verb: int) -> int | None:
    """Keep just the name before “hereby warrants” or “represent and warrant”."""
    end = verb
    if end > start and toks[end - 1].low in ("hereby", "expressly"):
        end -= 1
    if (
        end >= start + 2
        and toks[end - 1].low == "and"
        and toks[end - 2].low in ("represent", "represents")
    ):
        end -= 2
        if end > start and toks[end - 1].low == "hereby":
            end -= 1
    if end <= start or any(t.low in _EXCLUDED for t in toks[start:end]):
        return None
    return end


def product(toks: list[Token], start: int, end: int) -> bool:
    """Check the whole subject so “X does not warrant the goods” cannot pass as “the goods”."""
    if not 0 < end - start <= 6 or toks[end - 1].low not in _PRODUCTS:
        return False
    start += toks[start].low in lx.DETERMINERS
    return all(
        t.word and (t.cap or t.low in _PRODUCT_MODIFIERS) and t.low not in _NON_PRODUCT
        for t in toks[start : end - 1]
    )


def defect_free(toks: list[Token], i: int, b: int) -> bool:
    """Require “free of defects”, excluding “free of liability for defects”."""
    if i + 2 >= b or toks[i].low != "free" or toks[i + 1].low not in ("of", "from"):
        return False
    for j in range(i + 2, min(b, i + 5)):
        word = toks[j].low
        if word not in _MODIFIERS:
            if word not in ("defect", "defects"):
                return False
            # An absence of defect claims is not a warranty of quality.
            return (
                j + 1 >= b
                or not toks[j + 1].word
                or toks[j + 1].low in lx.PREPOSITIONS | lx.RELATIVES | lx.CONJ | lx.SUBORDINATORS
            )
    return False


def warranty(toks: list[Token], i: int, b: int) -> int | None:
    """Find a direct assurance about a product, e.g. “warrants the parts to be free…”."""
    first = i + 1 + (i + 1 < b and toks[i + 1].low == "that")
    for j in range(first, min(first + 8, b)):
        word = toks[j].low
        if word in ("is", "are", "shall", "will", "must", "to"):
            if j == first or toks[j - 1].low in lx.DETERMINERS:
                return None
            k = j + 1
            if word not in ("is", "are"):
                if k >= b or toks[k].low != "be":
                    return None
                k += 1
            return k if defect_free(toks, k, b) else None
        if not toks[j].word or word in _EMBEDDED:
            break
        # A second noun phrase can be the object of a reported belief.
        if (
            j > first
            and word in lx.DETERMINERS
            and toks[j - 1].low not in lx.CONJ | {"all", "both", "of"}
        ):
            break
    return None
