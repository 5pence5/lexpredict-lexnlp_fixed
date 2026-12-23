# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""The words the formula reader knows. All lists were written for this package."""

from __future__ import annotations

from .words import word_set

MAX_WORDS = word_set("greater higher larger greatest highest largest maximum")
MIN_WORDS = word_set("lesser lower smaller least lowest smallest minimum less")
SIDES = MAX_WORDS | MIN_WORDS
FIGURE_WORDS = word_set("rate amount figure sum value")

ARTICLES = frozenset({"the", "a", "an"})
OWNERS = word_set("such each its their your our")
LEADING = ARTICLES | word_set(
    "any all each such every its their your our his her said that those these this of total "
    "then-current"
)
POINTERS = word_set("such that said those these this foregoing thereof aforesaid")
CLAUSE_WORDS = word_set(
    "shall will is are was were be been being must may should can could would has have had does "
    "exceed exceeds exceeded provided but if unless whichever until whereas notwithstanding then "
    "where when once plus minus multiplied divided times including excluding subject except payable"
)
NAME_ENDS = word_set(
    "for during in that which who whom whose by from to as at on with under pursuant prior "
    "preceding immediately attributable over below above between upon after before within through "
    "accrued without based calculated determined generated actually indicated incurred published "
    "available outstanding allowed permitted relating associated"
)
NAME_KEEPS = word_set("allowed permitted outstanding available payable")
PARTICIPLES = word_set(
    "paid payable due received receivable owed owing collected charged billed invoiced accrued "
    "incurred earned allowed permitted"
)
VERBS_BEFORE_CHANGE = word_set("shall will may be is are automatically")
CHANGES = word_set("increased reduced decreased")

RATE_NAMES = word_set(
    "libor sofr euribor sonia tibor hibor cdor rate rates prime estr bbsw stibor nibor saron"
)
PERCENTAGE_NAMES = word_set("cpi rpi cpih hicp inflation percentage yield")
RISES = word_set("increase change rise decrease fall movement")
LEGAL_LIMITS = word_set("maximum lawful legal allowable")
TAX_NAMES = word_set("vat gst hst pst tax taxes")

TIME_UNITS = {
    "annum": "year",
    "year": "year",
    "yearly": "year",
    "annually": "year",
    "annual": "year",
    "p.a.": "year",
    "month": "month",
    "monthly": "month",
    "pcm": "month",
    "quarter": "quarter",
    "quarterly": "quarter",
    "week": "week",
    "weekly": "week",
    "day": "day",
    "daily": "day",
    "hour": "hour",
    "hourly": "hour",
}
PERIODS = frozenset(TIME_UNITS.values())
ADVERBS = word_set("annually monthly quarterly weekly daily yearly pcm p.a.")
PERIOD_ADJECTIVES = word_set("annual yearly monthly quarterly weekly daily")
PERIOD_FILLERS = word_set(
    "calendar contract fiscal financial lease full each business working complete whole additional"
)
UNIT_ENDINGS = word_set("sold delivered shipped purchased used supplied produced")
LATENESS = word_set("delay late lateness default breach overrun delinquency non")
AFTER_PERIOD = word_set("of that by in during or beyond late after past")
TIME_STOPS = CLAUSE_WORDS | word_set("up not capped with and to")

BACK_STOPS = CLAUSE_WORDS | word_set(
    "of at to equal equals from by for in on with and or as pay pays paid charge bear bears means "
    "mean than exceeding over under increase reduce"
)
JOINING = word_set("in for as of")
JOINING_AFTER_PARTICIPLE = word_set("by to from on at")
COMPOUND_HEADS = word_set(
    "price amount average number cost value rate sum total product rent balance"
)
INNER_MARKS = frozenset({"-", "‑", "/", "&", "'", "’", "%"})
NOUN_MARKS = INNER_MARKS | frozenset({'"', "“", "”", "."})
QUOTES = frozenset({'"', "“", "”", "‘", "’", "'"})

MONEY_WORDS = word_set(
    "amount amounts price prices cost costs revenue revenues fee fees sales value rate payment "
    "payments proceeds profit profits charges charge income liabilities assets gross net balance "
    "royalty royalties expenses credits refunds loss losses damages salary rent commission "
    "commissions deposit sum sums total budget premium principal discounts deductions minimum "
    "maximum capital debt earnings ebitda billings receipts purchases turnover"
)

LIMIT_LEADS = word_set("but and provided that in any event case always however or")
CAP_LEADS: tuple[tuple[str, ...], ...] = (
    ("not", "to", "exceed"),
    ("not", "exceeding"),
    ("not", "more", "than"),
    ("no", "more", "than"),
    ("nor", "more", "than"),
    ("not", "greater", "than"),
    ("nor", "greater", "than"),
    ("nor", "exceed"),
    ("capped", "at"),
)
FLOOR_LEADS: tuple[tuple[str, ...], ...] = (
    ("not", "less", "than"),
    ("no", "less", "than"),
    ("nor", "less", "than"),
)
LIMIT_OPENERS: tuple[tuple[str, ...], ...] = (
    ("up", "to"),
    ("subject", "to"),
    ("subject", "always", "to"),
    ("with",),
    ("to",),
    ("and",),
)
CAP_NOUNS = word_set("maximum cap ceiling limit")
FLOOR_NOUNS = word_set("minimum floor")
LIMIT_FILLERS = word_set("aggregate total overall amount cumulative")

THRESHOLD_FILLERS = word_set("and including to the first an additional a total of")
CONDITIONS = word_set("if when where unless provided once")
ORDINALS = word_set("next second third fourth fifth")
