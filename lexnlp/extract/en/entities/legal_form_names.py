"""Find company names by the legal form that ends them, in the source text itself.

``CompanyDetector`` looks for names inside the noun phrases of a part of speech tagger. The tagger was trained on news
text, so it loses names in headings, in capitals, with accents or with dots ("LECLANCHÉ S.A.", "About.com, Inc."). A
legal form such as "Inc." or "GmbH" is stronger evidence than a tag: this module starts from the form and reads the
name backwards, word by word, until something that cannot belong to a name.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator, Iterable
from dataclasses import dataclass

import regex as re
import us


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: Undotted forms which are also ordinary words, initials or US states. They count only in the given spelling.
CASE_SENSITIVE_FORMS = {
    **{
        form: (form.upper(),)
        for form in _words(
            "ab ag asa bv ca gk gp ka kg kk na nt&sa nv pc sa sab sad sapa sas sc sca scp se sl sll slne yk"
        )
    },
    "aps": ("ApS", "APS"),
    "co": ("Co", "CO"),
    "komag": ("KomAG", "KOMAG"),
    "oy": ("Oy", "OY"),
    "oyj": ("Oyj", "OYJ"),
    "spa": ("SpA", "SPA"),
    "sro": ("SRO",),
}

#: Forms which are accepted in lower case. "limited" is not: "the Acme limited warranty".
LOWER_CASE_FORMS = _words("corp corporation gmbh inc incorporated llc llp ltd plc s.a s.r.l s.r.o")

#: Undotted forms which are written with a final dot.
ABBREVIATED_FORMS = _words("bhd co corp inc ltd ltda")

#: Words that may stand inside a name although they are not capitalised.
CONNECTORS = _words("of and & the for de del la las los y e et und der des du di da do dos van von zu")

#: Words that end the search: whatever stands to the left of them belongs to the sentence, not to the name.
STOP_WORDS = _words("""
    a an this that these those each any all such every no if when where whereas wherein upon under in on at as to from
    with by between among amongst dated witnesseth hereinafter is are was were be been has have shall will may or nor
    but not agreement amendment addendum exhibit schedule annex appendix contract lease attn attention
    title name its signature signed signatory president chairman chairwoman secretary treasurer
    director directors officer officers manager mr mrs ms effective parties party buyer seller borrower lender landlord tenant licensor
    licensee lessor lessee issuer guarantor customer supplier vendor employer employee executive contractor
    administrative collateral subsidiary subsidiaries affiliate affiliates successor successors administrator
    trustee trustees board representative representatives telephone facsimile email section article behalf called entered made our your their his her
    """)

#: Stop words that are common in names when another capitalised word stands before them ("Party City", "Title Source").
WEAK_STOP_WORDS = _words("""
    title name signature party buyer executive contractor manager lease licensee licensor lessee lessor tenant contract all effective
    customer vendor administrative borrower lender supplier will may board
    """)

#: Words that describe any company. A "name" with nothing else in it is a reference such as "Delaware Limited Company".
GENERIC_WORDS = _words("""
    company corporation limited liability partnership general professional public private national association bank
    trust holding holdings group new successor surviving parent operating domestic foreign business joint venture
    management services finance investment stock exempted exempt statutory registered nonprofit non profit designated
    partner of and the & delaware's
    """) | frozenset(word for state in us.states.STATES_AND_TERRITORIES for word in state.name.lower().split())

STATE_CODES = frozenset(state.abbr for state in us.states.STATES_AND_TERRITORIES) | {"DC"}

_WORD_RE = re.compile(
    r"""
    \([\p{Lu}\p{N}][\p{L}\p{N}\ .,&'’\-]{0,40}\)     # (Hong Kong)
    | [\p{L}\p{N}][\p{L}\p{M}\p{N}'’`´\-./*@+!_]*(?:&[\p{L}\p{N}]+)*
    | &
    """,
    re.VERBOSE,
)
_CAPITALISED_RE = re.compile(r"^\(?(?:\p{Lu}|\p{N}|\p{Ll}{1,2}\p{Lu}|\p{L}[\p{L}\-]*\.(?:com|net|org|io)\b)")
_ABBREVIATION_RE = re.compile(
    r"^(?:(?:\p{L}\.)+|(?:st|dr|mt|ft|bros|intl|int'l|mfg|assoc|jr|sr|no|u\.s|co|corp|inc|ltd)\.)$", re.IGNORECASE
)
_INITIALED_PERSON_RE = re.compile(r"\p{Lu}\p{L}+\s+\p{Lu}\.\s+\p{Lu}[\p{L}'’\-]+$")
_ABBR_NAME_RE = re.compile(r"\s*\((?P<abbr>[A-Z0-9&]{2,})\)")
#: A shorter line is a line of its own (a heading or a signature block), not a wrapped paragraph.
MIN_WRAPPED_LINE_LENGTH = 45
MAX_NAME_WORDS = 14
#: How far to look at the text after a legal form.
LOOKAHEAD = 100


@dataclass(frozen=True, slots=True)
class LegalFormName:
    """A company name in the source text. ``text[start:end]`` is the name with its legal form."""

    start: int
    end: int
    name: str
    legal_form: str
    name_abbr: str | None = None


def compile_legal_forms(forms: Iterable[str]) -> re.Pattern:
    """Compile a pattern of the legal forms, which prefers the longest one: "S.A. de C.V." over "S.A."."""
    unique = sorted({form.strip().rstrip(".").lower() for form in forms} - {""}, key=len, reverse=True)
    pipe = "|".join(re.sub(r"(?:\\?\ )+", r"\\s+", re.escape(form)) for form in unique)
    return re.compile(
        rf"(?<![\p{{L}}\p{{N}}.&/\-'’@])(?:{pipe})(?![\p{{L}}\p{{N}}&/@\-'’])(?!\.\p{{L}})\.?", re.IGNORECASE
    )


def _is_real_form(text: str, start: int, end: int, legal_forms: re.Pattern) -> bool:
    form = text[start:end].rstrip(".")
    spellings = CASE_SENSITIVE_FORMS.get(form.lower())
    if spellings and form not in spellings:
        return False
    if not form[0].isupper() and form.lower() not in LOWER_CASE_FORMS:
        return False
    rest = text[end : end + LOOKAHEAD]
    # "Apollo Capital Management GP, LLC": the last form ends the name
    if legal_forms.match(text, end + len(rest) - len(rest.lstrip(" \t\r\n\xa0,"))):
        return False
    # "Forty Niners SC Stadium Company LLC"
    if (
        spellings
        and form.lower() != "co"
        and re.match(r"[ \t]+(?:\p{Lu}|&)", rest)
        and text[max(0, start - 2) : start] not in (", ", ". ")
    ):
        return False
    # "Boulder, CO 80301"
    return not (form in STATE_CODES and re.match(r"[\s,]*\d{5}\b", rest))


def _is_separate_line(text: str, position: int) -> bool:
    """True if the line which ends at ``position`` is too short to be a wrapped line of a paragraph."""
    line_start = text.rfind("\n", 0, position) + 1
    return len(text[line_start:position].strip()) < MIN_WRAPPED_LINE_LENGTH


def _read_name_start(text: str, form_start: int, floor: int) -> int | None:
    """Return where the name before ``form_start`` starts, or None if there is no name."""
    words = list(_WORD_RE.finditer(text, floor, form_start))[-MAX_NAME_WORDS:]
    accepted: list[re.Match] = []
    right = form_start
    crossed_comma = False
    for word in reversed(words):
        gap = text[word.end() : right]
        value = word.group()
        if gap.strip(" \t\r\n\xa0,"):
            break
        if gap.count("\n") > 1:
            break
        if "\n" in gap and accepted and _is_separate_line(text, word.end() + gap.index("\n")):
            break
        if accepted and "," in gap:
            # "Smith, Barney & Co." and "Bank One, Texas, N.A.", but not "Alpha, Beta Inc."
            following = [item.group().lower() for item in accepted]
            is_state = all(item in GENERIC_WORDS for item in following)
            is_place = following[-1].startswith("(")
            if crossed_comma or not (is_state or is_place or "&" in following):
                break
            crossed_comma = True
        lowered = value.lower().strip("().")
        # a postcode, a list number, a date, or "TX 75069 and the American Diabetes Association"
        if re.fullmatch(r"\d{5,}(?:-\d+)?|\d+\.\D.*|\d+/\d+/\d+", value):
            break
        if lowered == "and" and accepted and accepted[-1].group().lower() == "the":
            break
        if accepted and value.endswith(".") and not _ABBREVIATION_RE.match(value):
            break
        if value.startswith("(") or value == "&" or re.fullmatch(r"\p{Lu}\.", value):
            pass
        elif lowered in CONNECTORS:
            if not accepted:
                return None
        elif lowered in STOP_WORDS:
            is_name_word = lowered in WEAK_STOP_WORDS and value[0].isupper() and not (accepted and value.isupper())
            # "Finance Manager MERCK SERONO SA"
            is_job = lowered == "manager" and accepted and accepted[-1].group().isupper()
            if not is_name_word or is_job or "\n" in gap:
                break
        elif not _CAPITALISED_RE.match(value):
            break
        accepted.append(word)
        right = word.start()

    accepted.reverse()
    accepted = _drop_first_party(text, accepted, form_start)
    while accepted and (
        (accepted[0].group().lower() in CONNECTORS and accepted[0].group() not in ("The", "THE"))
        or accepted[0].group().startswith("(")
    ):
        accepted.pop(0)
    if not accepted or [word.group().lower() for word in accepted] == ["the"]:
        return None
    return accepted[0].start()


def _drop_first_party(text: str, words: list[re.Match], form_start: int) -> list[re.Match]:
    """Keep "Acme Holdings" of "John A. Smith and Acme Holdings, Inc."."""
    for index, word in enumerate(words):
        if index and word.group().lower() == "and" and index + 1 < len(words):
            before = text[words[0].start() : word.start()].rstrip()
            lead = text[max(0, words[0].start() - 12) : words[0].start()].lower().split()
            is_pair = (
                bool(lead)
                and lead[-1] == "between"
                and not re.match(r"\S*[\s,]+and\b", text[form_start : form_start + LOOKAHEAD])
            )
            # "Singapore, Singapore and Ability Industries Ltd"
            is_list_end = (
                index == 1
                and len(words) > 3
                and text[max(0, words[0].start() - 12) : words[0].start()].rstrip().endswith(",")
            )
            # "Fox and Vodafone Group Services Limited", where "Fox" is a defined term
            is_defined = re.search(rf"[\"“]\s*(?:the\s+)?{re.escape(before)}\s*,?[\"”]", text, re.IGNORECASE)
            if is_pair or is_list_end or is_defined or _INITIALED_PERSON_RE.search(before):
                return words[index + 1 :]
    return words


def find_legal_form_names(text: str, legal_forms: re.Pattern) -> Generator[LegalFormName]:
    """Find the company names which end with one of ``legal_forms`` (see :func:`compile_legal_forms`)."""
    floor = 0
    for match in legal_forms.finditer(text):
        start, end = match.span()
        if not _is_real_form(text, start, end, legal_forms):
            continue
        name_start = _read_name_start(text, start, max(floor, start - 300))
        if name_start is None:
            continue
        if re.search(r"(?:^|[\s(])an?\s+$", text[max(0, name_start - 4) : name_start], re.IGNORECASE):
            # "a Delaware Corporation"
            floor = end
            continue
        name = " ".join(text[name_start:start].split()).strip(" ,")
        # "Trust Company of New York" is a name, "Delaware Limited Company" is not
        if " of " not in name.lower() and all(
            word in GENERIC_WORDS for word in re.findall(r"[\p{L}&'’]+", name.lower())
        ):
            floor = end
            continue
        legal_form = " ".join(match.group().split()).rstrip(".")
        # undotted "NA" also means "not applicable"
        if legal_form == "NA" and not re.search(r"\b(?:bank|trust|national|savings)", name, re.I):
            continue
        abbr = _ABBR_NAME_RE.match(text, end)
        if match.group().endswith(".") and "." not in legal_form and legal_form.lower() not in ABBREVIATED_FORMS:
            # the end of the sentence, not of an abbreviation
            end -= 1
        yield LegalFormName(
            start=name_start,
            end=end,
            name=name,
            legal_form=legal_form,
            name_abbr=abbr["abbr"] if abbr else None,
        )
        floor = end
