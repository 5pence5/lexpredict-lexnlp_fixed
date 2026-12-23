"""Word lists for deciding whether a wording change alters meaning.

Written for this project from general knowledge of contract drafting. No list
was copied from another source.
"""

# ruff: noqa: SIM905 - word lists read better as text

from __future__ import annotations

# Wording that lawyers treat as interchangeable. Each group shares one meaning.
SYNONYMS: tuple[tuple[str, ...], ...] = (
    ("before", "prior to", "in advance of"),
    ("after", "following", "subsequent to"),
    ("if", "in the event that", "in the event of", "in the event", "in case",
     "should there be", "should"),
    ("under", "pursuant to", "in accordance with", "according to", "in terms of"),
    ("about", "regarding", "concerning", "with respect to", "in respect of", "with regard to",
     "relating to", "in relation to", "in connection with", "related to"),
    ("because of", "due to", "as a result of", "by reason of", "on account of"),
    ("arising from", "arising out of", "resulting from"),
    ("shall", "will", "must", "is required to", "are required to", "is obliged to",
     "is obligated to", "agrees to", "agree to", "undertakes to", "covenants to",
     "is to", "are to", "hereby agrees to", "hereby agree to"),
    ("may", "is entitled to", "are entitled to", "has the right to", "have the right to",
     "is permitted to", "are permitted to", "shall be entitled to", "shall have the right to",
     "will have the right to", "is authorised to", "is authorized to", "can"),
    ("use", "utilise", "utilize", "make use of"),
    ("start", "commence", "begin", "commencement"),
    ("end", "expire", "expiry", "expiration", "conclusion"),
    ("terminate", "cancel"),
    ("give", "provide", "furnish", "supply", "deliver"),
    ("buy", "purchase"),
    ("get", "obtain", "procure"),
    ("help", "assist", "assistance"),
    ("need", "require"),
    ("show", "demonstrate"),
    ("send", "transmit"),
    ("tell", "notify", "inform"),
    ("make sure", "ensure"),
    ("during", "throughout", "in the course of"),
    ("while", "whilst", "for so long as", "so long as", "as long as"),
    ("when", "where", "at the time"),
    ("although", "notwithstanding", "despite", "regardless of", "irrespective of"),
    ("also", "in addition", "additionally", "further", "furthermore", "moreover"),
    ("such", "that", "those", "these", "this", "said", "the said", "the aforesaid"),
    ("including", "including without limitation", "including but not limited to",
     "including, without limitation,", "including, but not limited to,", "such as", "includes",
     "include", "for example"),
    ("each", "every"),
    ("except", "save", "save that", "except that", "other than", "excluding", "save as",
     "except as", "with the exception of", "save for", "except for"),
    ("this agreement", "hereof", "herein", "hereunder", "hereto", "hereby", "under this agreement",
     "of this agreement", "to this agreement", "in this agreement", "the agreement"),
    ("written", "in writing"),
    ("without undue delay", "without delay"),
    ("as soon as reasonably practicable", "as soon as practicable",
     "as soon as is reasonably practicable"),
    ("yearly", "annual", "annually", "per annum", "per year", "each year",
     "a year"),
    ("monthly", "per month", "each month"),
    ("best efforts", "best endeavours", "best endeavors"),
    ("reasonable efforts", "reasonable endeavours", "reasonable endeavors"),
    ("commercially reasonable efforts", "commercially reasonable endeavours",
     "commercially reasonable endeavors", "reasonable commercial efforts",
     "reasonable commercial endeavours"),
    ("all reasonable efforts", "all reasonable endeavours", "all reasonable endeavors",
     "reasonable best efforts"),
    ("null and void", "void"),
    ("two", "both"),
    ("within", "no later than", "not later than"),
    ("own", "respective"),
    ("cure", "remedy", "rectify"),
    ("may not", "cannot", "can not", "shall not", "will not", "must not", "is not permitted to",
     "are not permitted to", "is prohibited from", "agrees not to", "agree not to",
     "undertakes not to"),
    ("law", "applicable law", "laws"),
    ("lawyer", "attorney", "counsel"),
    ("nothing", "none"),
    ("other", "remaining"),
    ("govern", "is subject to", "are subject to", "governed by"),
    ("comply with", "observe", "adhere to", "abide by"),
    ("perform", "carry out", "fulfil", "discharge"),
    ("breach", "violation", "contravention"),
    ("consider", "regard", "treat"),
    ("prevent", "preclude", "stop"),
    ("supersede", "replace"),
    ("explain", "describe", "set out", "set forth", "specify", "state", "detail"),
    ("inspect", "examine"),
    ("disclose", "reveal", "divulge"),
    ("same", "identical"),
    ("available", "accessible"),
    ("exceeding", "more than", "in excess of", "greater than", "over"),
    ("take effect", "be effective", "become effective", "is effective", "takes effect"),
    ("whenever", "each time", "every time"),
    ("less than", "fewer than", "under the amount of"),
    ("from the outset", "ab initio", "from the beginning"),
    ("found", "held", "determined", "adjudged"),
    ("wrong", "incorrect"),
    ("part", "portion"),
    ("allow", "permit"),
    ("entire", "whole"),
    ("immediately", "forthwith", "at once"),
    ("keep", "retain", "maintain"),
    ("happen", "occur", "take place", "arise"),
    ("enough", "sufficient"),
    ("ask", "request"),
    ("change", "amend", "modify", "vary", "alter", "amendment", "modification", "variation",
     "alteration"),
)  # fmt: skip

# Words that carry no meaning of their own. A change made only of these is neutral.
FUNCTION_WORDS = frozenset(
    """a an the of to in on at by for from with as is are was were be been being it its
    there their they them he she his her him who whom whose which that this these those such
    said do does did has have had having into onto upon hereby herein thereof therein thereto
    thereunder hereof hereto hereunder thereby then than so also s thus therefore accordingly
    respectively follows following set forth out above below we our us you your i
    shall about when where here own please per via between among
    agreement contract""".split()
) | {"this agreement"}

# Light words that say who gives and who gets. Swapping one for another is not harmless.
DIRECTIONS = frozenset({"to", "from", "by", "for", "with", "against"})
PRONOUNS = {
    "we": "we", "us": "we", "our": "we", "i": "we", "my": "we",
    "you": "you", "your": "you",
}  # fmt: skip

# Words that change meaning even when they are the only difference.
OPERATORS = frozenset(
    """not no nor never neither either and or if unless except only any all each some may
    other but without until shall""".split()
)

NEGATIONS = frozenset({"not", "no", "never", "neither", "nor", "without"})

# Two sentences built from these say the same if both forbid something without a stated step:
# "no change is effective unless in writing", "may only be changed in writing".
GATE_FRAME = frozenset(
    """not no neither nor may shall unless except only without any all either be is are made make
    effective valid binding writing written instrument document change it but and or by with if
    require any every consent approval permission prior
    party under this agreement oral orally provision term have effect give""".split()
) | {"may not", "take effect"}
ACKNOWLEDGING = frozenset(
    "acknowledge agree understand understood confirm avoidance doubt example".split()
)
COUNTERPARTS = frozenset(
    """counterpart original instrument document same one single two together constitute number
    separate execute any each all or and which this agreement party deem duly part when
    effect entire form copy signature sign""".split()
)
# Openers that add nothing: "the parties expressly acknowledge and agree that".
PREAMBLE = frozenset(
    """party parties hereto expressly understand understood acknowledge acknowledges agree agrees
    agreed and that hereby hereto it confirm confirms each for
    avoidance doubt example the of""".split()
)

# Rungs of how hard a party must try, from weakest to strongest.
EFFORTS = {
    "commercially reasonable efforts": 1,
    "reasonable efforts": 1,
    "all reasonable efforts": 2,
    "best efforts": 3,
}
EFFORT_WORDS = frozenset({"effort", "endeavour", "endeavor"})

STANDARD_WORDS = frozenset(
    """reasonable reasonably unreasonably material materially materiality substantial substantially
    gross grossly wilful willful negligence negligent reckless knowledge knowingly aware belief
    discretion absolute sole solely satisfaction efforts endeavours best diligence diligent
    commercially good faith workmanlike professional satisfactory""".split()
)
# Adding these to a duty makes it easier to keep.
SOFTENERS = frozenset(
    """reasonable reasonably material materially substantial substantially gross grossly knowledge
    commercially belief""".split()
)

CONDITION_WORDS = frozenset(
    """if upon provided subject conditional unless until once consent approval
    approved only notice written triggered trigger whether when evidenced request requested
    prior before after""".split()
)
EXCEPTION_WORDS = frozenset({"except", "unless", "excluded", "exclude", "exempt", "exclusion"})
LAW_WORDS = frozenset(
    """jurisdiction court courts arbitration arbitrator arbitral venue tribunal mediation icc lcia
    aaa jams seat governed""".split()
)
LIABILITY_WORDS = frozenset(
    "liability liable indemnify indemnity indemnification damages warranty".split()
)

# What a number is for, by words near it, most specific first.
ROLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("liability cap", ("aggregate liability", "total liability", "liability", "liable")),
    ("cure period", ("cure", "remedy", "remedied", "cured", "rectify")),
    ("notice period", ("notice", "notify", "notification")),
    ("survival period", ("survive", "surviving", "survival")),
    ("non-compete period", ("compete", "competition", "competing", "solicit")),
    ("interest rate", ("interest",)),
    ("insurance cover", ("insurance", "insured", "coverage")),
    ("royalty", ("royalty", "royalties")),
    ("commission", ("commission",)),
    ("discount", ("discount",)),
    ("payment period", ("invoice", "pay", "paid", "payable", "payment", "due")),
    ("renewal term", ("renew", "renewal", "extend", "extension")),
    ("fee", ("fee", "fees", "price", "charge", "charges", "compensation", "salary", "rent")),
    ("term", ("term", "duration", "continue", "expire")),
)

PARTY_ROLES = frozenset(
    """supplier customer client vendor buyer seller purchaser licensor licensee landlord tenant
    lessor lessee lender borrower employer employee contractor subcontractor consultant company
    provider distributor reseller agent principal guarantor developer manufacturer sponsor
    franchisor franchisee recipient discloser processor controller partner publisher author
    owner operator carrier shipper bank trustee executive merchant user subscriber""".split()
)

BRITISH = {
    "favour": "favor", "honour": "honor", "labour": "labor", "colour": "color",
    "behaviour": "behavior", "endeavour": "endeavor", "neighbour": "neighbor",
    "licence": "license", "defence": "defense", "offence": "offense", "practise": "practice",
    "cheque": "check", "programme": "program", "centre": "center", "judgement": "judgment",
    "fulfil": "fulfill", "wilful": "willful", "instalment": "installment",
    "cancelled": "canceled", "labelled": "labeled", "enrol": "enroll",
}  # fmt: skip
