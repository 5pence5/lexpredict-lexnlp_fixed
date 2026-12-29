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
    "available outstanding allowed permitted relating associated together into"
)
NAME_KEEPS = word_set("allowed permitted outstanding available payable")
# May begin a noun phrase although they end one elsewhere: "the outstanding principal amount".
NAME_OPENERS = word_set(
    "net accrued outstanding available allowed permitted after before published"
)
PARTICIPLES = word_set(
    "paid payable due received receivable owed owing collected charged billed invoiced accrued "
    "incurred earned allowed permitted"
)
VERBS_BEFORE_CHANGE = word_set("shall will may be is are automatically")
CHANGES = word_set("increased reduced decreased")

RATE_NAMES = word_set(
    "libor sofr euribor sonia tibor hibor cdor rate rates prime estr bbsw stibor nibor saron"
)
PERCENTAGE_NAMES = word_set("cpi rpi cpih hicp inflation percentage proportion yield")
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
    "hr": "hour",
    "yr": "year",
}
PERIODS = frozenset(TIME_UNITS.values())
ADVERBS = word_set("annually monthly quarterly weekly daily hourly yearly pcm p.a.")
PERIOD_ADJECTIVES = word_set("annual yearly monthly quarterly weekly daily")
PERIOD_FILLERS = word_set(
    "calendar contract contractual fiscal financial lease full each business working complete "
    "whole additional school academic"
)
# Before the thing that is counted: "per arriving passenger".
UNIT_ADJECTIVES = word_set(
    "arriving departing embarking disembarking travelling traveling registered enrolled eligible "
    "participating attending covered billable chargeable rentable leasable insured insurable dry "
    "wet gross net adult completed qualifying active new single individual delivered started "
    "commenced sold supplied"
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

# What a share is taken of. Joined by "and" or "or", these make one base: "assets or earnings".
SHARED_WORDS = MONEY_WORDS | word_set(
    "stock shares share securities interest interests equity ownership power business property "
    "balances units participations membership rights obligations notes loans commitments bonus"
)
JOINED_ADJECTIVES = word_set(
    "issued authorized authorised voting unpaid direct legal gross net opening closing"
)
# A name made of one of these alone says nothing: "the amount", "a rate".
# "The Applicable Percentage of the Loan" is a share of the Loan, although no figure is given.
SHARE_NAMES = word_set("proportion percentage")
BARE_WORDS = word_set(
    "amount amounts rate price sum value payment payments number portion cost other"
)
# What "plus fees, costs and interest" adds one by one.
EXTRAS = word_set("fees costs expenses charges interest penalties taxes premium premiums")
# What "less returns, discounts and freight" takes off one by one.
DEDUCTIONS = word_set(
    "returns freight discounts allowances taxes shipping refunds credits rebates chargebacks "
    "duties commissions insurance expenses costs charges deductions withholdings transportation"
)
THEN_AFTER = ("'s", "’s")  # "the Executive's then salary"
# On their own, these stand for something worked out elsewhere.
BACK_WORDS = word_set(
    "result amount product sum figure number same it that this resulting quotient total"
)
# No noun phrase begins with these.
NOT_NOUNS = word_set("equals solely only pay pays provided no not except otherwise respectively")
# Before the left side of a sum, these show that the noun belongs to something longer.
DANGLING = word_set(
    "of in into under for on with from by preceding following after before during within"
)
PAID_TO = word_set(
    "paid payable due owed owing granted issued made provided delivered sold shipped supplied"
)
PAYING = word_set("payment payments receipt refund rate amount sum")
NOT_VALUES = word_set("date day time term period anniversary point")
VALUE_WORDS = SHARED_WORDS | word_set(
    "tax taxes compensation wage wages bonus index margin threshold cap floor allowance credit "
    "settlement award benefit benefits advance advances savings surplus shortfall deficit"
)
RELATIVE_VERBS = word_set("is are was were should would could has have had been be may shall")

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

# "$200 per apple tree": the second word of a unit is none of these.
NOT_UNITS = word_set(
    "late thereafter only plus extra net gross each every total maximum minimum basis rate shall "
    "not up due if when unless until subject less more then thereof there here daily monthly "
    "yearly annually weekly while so too but nor its his her their such all any than therefore "
    "whichever"
)
REFERENCES = word_set(
    "article articles section sections clause clauses paragraph paragraphs schedule schedules "
    "annex annexes appendix table rule rules item items"
)
