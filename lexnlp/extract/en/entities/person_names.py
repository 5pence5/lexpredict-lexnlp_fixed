"""
Names of people, found with name lists and the marks that contracts put around a name.

A signature line ("/s/", "Name:"), a title ("Mr."), "Attention:" or a role behind
the name ('Jane Doe (the "Executive")') marks a name whatever it is. Elsewhere a
name must begin with a known given name, or with initials, and must not end in an
ordinary word. Companies and addresses are left out, and a person who is named
once in full is also found by surname and in capitals.

The lists come with the package, so nothing is downloaded.
"""

import re
from bisect import bisect_right
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass

from lexnlp.config.en.company_types import COMPANY_TYPES
from lexnlp.extract.common import gazetteer
from lexnlp.extract.common.gazetteer import fold
from lexnlp.extract.en.addresses.postal_addresses import find_postal_addresses
from lexnlp.extract.en.entities.legal_form_names import compile_legal_forms, find_legal_form_names


@dataclass(frozen=True, slots=True)
class PersonName:
    """A person's name and its position. ``title`` holds "Mr." and the like, which are not part of the name."""

    start: int
    end: int
    text: str
    title: str = ""


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


UPPER = "A-ZÀ-ÖØ-ÞŁŚŠŽČĆŘĎŤŇŐŰİĞŞĄĘŻŹŮĚ"
LETTER = UPPER + "a-zß-öø-ÿłśšžčćřďťňőűığşąężźůě"
PARTICLES = _words(
    "van von der den de la del della di da do dos du le el al bin ibn ben ten ter te zu zum y e i 't vander af av a und"
)
SUFFIX = r"(?:,?[ ]*\b(?:Jr|JR|Sr|SR)\b\.?|,?[ ]+(?:II|III|IV)\b)"
NICKNAME = r"(?:\([\"“]?(?:[%s][%s]+)[\"”]?\)|[\"“'‘][%s][%s]+[\"”'’])" % (UPPER, LETTER, UPPER, LETTER)
WORD = rf"(?<![\w@])(?<![a-z][.@])[{UPPER}](?:[{LETTER}]|['’](?=[{LETTER}])(?![sS](?![{LETTER}]))|[-–](?=[{LETTER}]))+(?![{LETTER}@]|\.[a-z])"
INITIAL = rf"(?:[{UPPER}]\.-?[ ]?)+(?![{LETTER}]\.)|[{UPPER}](?![\w'’.&-])"
TOKEN = re.compile(rf"(?P<word>{WORD})|(?P<initial>{INITIAL})|(?P<nick>{NICKNAME})", re.UNICODE)
PARTICLE = re.compile(r"(?:(?:%s)\b[ ]+|(?:[dD]['’]))+" % "|".join(sorted(PARTICLES, key=len, reverse=True)))
SUFFIX_RE = re.compile(SUFFIX)
NAME_LINK = re.compile(r"(?:[ ]and|[ ]&|[ ]or|/|,)[ \n]?$")
GAP = re.compile(r"[ \t\xa0]+|(?<=\.)(?=\w)")

TITLE = re.compile(
    r"(?<![\w.])(?P<title>(?:Mr|MR|Mrs|MRS|Ms|MS|Miss|MISS|Dr|DR|Prof|PROF|Professor|Sir|Dame|Messrs|MESSRS|Mme|Herr|Herrn|Frau|"
    r"Monsieur|Madame|Señor|Señora|Hon|Honorable|Notary|Dott|Avv|Ing)\b\.?(?:[ ]?(?:Dr|Prof|Ing)\b\.?)*)\s+$"
)
LEFT_MARK = re.compile(
    r"(?:/s/|/S/|\bs/|\b(?:Name|NAME|Attention|ATTENTION|Attn|ATTN|Dear|DEAR|Signed|SIGNED|Print\s+Name|Printed\s+Name|"
    r"Contact|Contact\s+Person|Witness|WITNESS|Executive|EXECUTIVE|Employee|EMPLOYEE|Consultant|Signatory|By|BY|by)\b"
    r"(?:[ ]+(?:Name|of))?[ ]*[.:]?[.:]?|represented[ ]+(?:herein[ ]+)?by|pay[ ]+to|appeared|[Ff]irmado:?)"
    r"[\s_\-–—*:]*$"
)
# "By" and the rest are only a mark with a colon or at the start of a line
WEAK_LEFT = re.compile(r"\b(?:By|BY|by|Executive|Employee|Consultant|Witness|appeared|pay[ ]+to)[\s_-]*$")
RIGHT_MARK = re.compile(
    r"\s*(?:,?[ ]*(?:Esq|ESQ|Esquire|M\.?D\.|Ph\.?[ ]?D|CPA|CFA|J\.D\.)|"
    r",?\s*\(?(?:the|as|hereinafter|\(|“|\")[^)]{0,30}(?:Executive|Employee|Consultant|Director|Officer|Indemnitee|Holder|Grantee|"
    r"Participant|Optionee|Individual|Guarantor|Shareholder|Stockholder|Seller|Purchaser|Buyer|Borrower|Lender|Investor|"
    r"Landlord|Tenant|Lessor|Lessee|Contractor|Subscriber)|"
    r",?\s*(?:an[ ]individual|a[ ]resident|residing|resident|born|whose[ ]address|individually|a[ ](?:married|single)|"
    r"his[ ]wife|her[ ]husband)|"
    r"[\s,_-]*(?:Its:|Title:|TITLE:|Date:)|"
    r"[ ]*[,\n]\s*(?:[A-Z][\w.&-]*[ ]){0,4}?(?:President|PRESIDENT|Chief|CHIEF|CEO|CFO|COO|Director|DIRECTOR|Secretary|"
    r"SECRETARY|Treasurer|TREASURER|Chairman|CHAIRMAN|Vice|VICE|Partner|Manager|MANAGER|Officer|Counsel|Attorney|Trustee|Notary|NOTARY)\b)"
)
# words which make a run of capitalised words something other than a person
NOT_A_PERSON = _words(
    "act agency agreement airport alliance and associates association attorney authority avenue bancorp bank bay beach "
    "board boulevard branch brothers building bureau business capital center central centre certificate charter church city claim clinic "
    "code college commission committee communications companies company consulting corp corporation council county court "
    "credit creek department design development district division drive east edition energy enterprise enterprises "
    "entertainment equipment equities equity estate exchange exhibit facility farm federal fifth filing finance "
    "financial first floor form foundation fourth fund funding fund's funds global gas general government group health healthcare "
    "highway holding holdings hospital hotel house inc income industries institute insurance international internet invest "
    "investment investments investors island islands job journal kingdom laboratories lake land law laboratory lender lenders license life "
    "limited llc llp loan logistics ltd management market markets media medical medicine mortgage mount mutual national new "
    "network networks north note oil option order pacific park partners partnership party patent payment pharma "
    "pharmaceutical pharmaceuticals plan plaza plc power press principal products program project properties property "
    "public real realty registry report republic research reserve resources restaurants river road route sales schedule "
    "school science sciences second section securities security series service services society software solutions south "
    "square state states stock store street studios supply support systems technologies technology telecom test third tower "
    "trade trading trust trustee united university venture ventures vessel warrant west works world zone "
    "laws ulc rider crossings apartments exhibits standards rules "
    "leasing engine engineering auto motors motion exploration manufacturing receivables aviation airlines pipeline drilling "
    "contractor franchising brands foods "
    "january february march april june july august september october november december monday tuesday wednesday thursday "
    "friday saturday sunday english french german spanish italian american european asian african british canadian chinese "
    "japanese facsimile telephone fax phone email tel gmbh srl spa oy ab as asa bv nv sa ag kg se pty pte lp"
)
# jobs and labels, which stand next to a name but do not rule one out
BESIDE_A_NAME = _words(
    "president vice chief executive officer director secretary treasurer chairman chairperson chairwoman chair manager "
    "senior junior managing general counsel esq esquire attorney notary public name title by attn attention date dated dear its "
    "signature signed print witness mr mrs ms dr sir prof professor messrs address email telephone fax tel facsimile "
    "partner authorized signatory representative employee employer consultant assistant associate deputy head controller "
    "accountant ceo cfo coo cto cpa cfa phd md per for and or the of to from with re cc if in at on as is this that "
    "between among whereas now therefore hereby seller buyer purchaser borrower lender landlord tenant guarantor "
    "grantee holder investor investors shareholder stockholder company corporation agent trustee member sincerely regards "
    "printed party "
    "yours very truly accepted agreed acknowledged approved exhibit schedule page copy signor herr frau monsieur madame "
    "mme signing chairman's officer's individually residence phone mobile cell contact person judge justice honorable "
    "hon both each all any such no not said upon when where while after before under over section article you he she they "
    "evp svp avp vp supervisor specialist analyst administrator coordinator engineer owner founder co-founder "
    "principal banking operations finance marketing human legal corporate capacity executor administrative optionee "
    "area participant recipient indemnitee director's directors officers managers executive's employee's"
)
ORGANISATIONS = [
    "Morgan Stanley", "Merrill Lynch", "Goldman Sachs", "Wells Fargo", "Price Waterhouse", "Pricewaterhouse Coopers",
    "Ernst Young", "Deutsche Bank", "Credit Suisse", "Lehman Brothers", "Bear Stearns", "Charles Schwab", "Arthur Andersen",
    "Smith Barney", "Dean Witter", "Fannie Mae", "Freddie Mac", "Ginnie Mae", "Sarbanes Oxley", "Dodd Frank", "Black Scholes",
    "Hart Scott Rodino", "Hart Scott", "Scott Rodino", "Dow Jones", "Johns Hopkins", "Standard Poor", "Grant Thornton", "Baker Hughes",
    "Baker McKenzie", "Eli Lilly", "Estee Lauder", "Calvin Klein", "Ralph Lauren", "Tommy Hilfiger", "Philip Morris", "John Deere", "Gramm Leach",
    "Leach Bliley", "Herbert Smith", "Norton Rose", "Arthur Cox", "Allen Overy", "Slaughter May", "Simpson Thacher", "Davis Polk",
    "Sidley Austin", "Baker Botts", "Shearman Sterling", "Kirkland Ellis", "Ropes Gray", "Brooks Brothers", "Ashurst Morris", "Taft Hartley", "Davis Bacon", "Chapter Seven", "Silver Spring", "Uncle Sam", "Lloyds London", "Jones Day", "Rolls Royce",
]  # fmt: skip
_ORGANISATIONS = frozenset(fold(name) for name in ORGANISATIONS)
AFTER_COMPANY = re.compile(
    r"(?:['’]s)?[ ]*(?:&[ ]?[A-Z]|(?:,[ ][A-Z]\w+){1,4},?[ ]&|,?[ ]+(?:LLP|LLC|Inc|L\.L|P\.C|Ltd|LTD|Corp|Co\b|GmbH|AG|S\.A|N\.A|PLC|plc)|[ ]+(?:"
    + "|".join(
        sorted(
            {
                word.capitalize()
                for word in NOT_A_PERSON
                - {
                    "first",
                    "and",
                    "as",
                    "tel",
                    "fax",
                    "phone",
                    "email",
                    "telephone",
                    "facsimile",
                    "trustee",
                    "new",
                    "se",
                    "sa",
                    "principal",
                    "attorney",
                    "general",
                    "party",
                }
            },
            key=len,
            reverse=True,
        )
    )
    + r")\b)"
)
VERB = re.compile(
    r"[ ](?:went|said|told|asked|engages|engaged|resigned|resigns|retired|joined|died|works|worked|serves|served|lives|lived|resides|resided)\b"
)
BEFORE_COMPANY = re.compile(
    r"(?:&|\bof[ ]the|\bBank[ ]of|\bUniversity[ ]of|\bSt\.|\bCounty[ ]of|\bCity[ ]of|\bState[ ]of|\btown[ ]of|\b(?:Via|Viale|Piazza|Rue|rue|Calle|calle))[ ]*$"
)

_COMPANY_FORMS = None


@dataclass(slots=True)
class _Token:
    start: int
    end: int
    text: str
    kind: str  # word, initial, nick

    @property
    def key(self) -> str:
        return fold(self.text).strip(".")


def _read_runs(text: str) -> Generator[list[_Token]]:
    """Yield runs of capitalised words and initials on one line."""
    position, run = 0, []
    while match := TOKEN.search(text, position):
        kind = match.lastgroup or "word"
        start, end = match.span()
        if kind == "initial":
            end = start + len(match.group().rstrip())
        joined = False
        if run:
            between = text[run[-1].end : start]
            if GAP.fullmatch(between) and len(between) <= 2:
                joined = True
            elif between[:1] == " " and PARTICLE.fullmatch(between.lstrip()):
                joined, start = True, run[-1].end + 1
            elif (between == "\n" and _is_wrapped(text, run[-1].end)) or (
                between.strip() == "" and between.count("\n") == 0 and len(between) <= 1
            ):
                joined = True
        if not joined:
            if run:
                yield run
            run = []
            if kind == "nick":
                position = start + 1  # a defined term: (“Smith”)
                continue
        run.append(_Token(start, end, text[start:end], kind))
        position = end
    if run:
        yield run


def _drop_last_nicknames(run: list[_Token]) -> list[_Token]:
    """Keep "William (“Bill”) Gates" together, but not "Jane Doe (“Buyer”)"."""
    while run and run[-1].kind == "nick":
        run = run[:-1]
    return run


def _is_wrapped(text: str, end: int) -> bool:
    """Tell whether the line that ends here is running text which was wrapped, not a line of a signature block."""
    line = text[text.rfind("\n", 0, end) + 1 : end]
    return len(line) >= 45


def _is_name_word(key: str) -> bool:
    return key in gazetteer.given_names() or key in gazetteer.family_names()


def _is_ordinary(token: _Token) -> bool:
    return token.kind == "word" and token.key in gazetteer.common_words() and not _is_name_word(token.key)


def _split(run: list[_Token], is_break: Callable[[_Token], bool]) -> Generator[list[_Token]]:
    """Cut a run at words like "President" or "Attention"."""
    part: list[_Token] = []
    for token in run:
        if is_break(token) and not (part and token.key in PARTICLES):
            if part:
                yield part
            part = []
        else:
            part.append(token)
    if part:
        yield part


def _parts_of(token: _Token) -> list[str]:
    """Split "Jean-Bernard" and "van der Linde" into the words to look up."""
    return [word for word in re.split(r"[-\s]+", token.key) if word and word not in PARTICLES] or [token.key]


def _split_columns(part: list[_Token]) -> list[list[_Token]]:
    """Cut "Jane Doe Jane Doe" and "S. E. Hayden S. R. Curtis", two names from two columns of a signature block."""
    half = len(part) // 2
    if (
        len(part) >= 4
        and len(part) % 2 == 0
        and [token.key for token in part[:half]] == [token.key for token in part[half:]]
    ):
        return [part[:half], part[half:]]
    if part[0].kind == "initial":
        for index in range(2, len(part) - 1):
            if part[index].kind == "initial" and part[index - 1].kind == "word":
                return [part[:index], part[index:]]
    return [part]


def _is_label(token: _Token) -> bool:
    return token.kind == "word" and token.key in BESIDE_A_NAME


class _Finder:
    def __init__(self, text: str) -> None:
        global _COMPANY_FORMS
        self.text = text
        if _COMPANY_FORMS is None:
            _COMPANY_FORMS = compile_legal_forms(COMPANY_TYPES)
        taken = [(name.start, name.end) for name in find_legal_form_names(text, _COMPANY_FORMS)]
        taken += [(address.start, address.end) for address in find_postal_addresses(text)]
        self.taken = sorted(taken)

    def is_taken(self, start: int, end: int) -> bool:
        index = bisect_right(self.taken, (start, len(self.text)))
        return any(a < end and start < b for a, b in self.taken[max(0, index - 3) : index + 2])

    def judge(self, part: list[_Token]) -> tuple[bool, bool]:
        """Decide whether a part of a run is a person. Returns the verdict and whether a mark supports it."""
        text = self.text
        start, end = part[0].start, part[-1].end
        words = [token for token in part if token.kind == "word"]
        if not words or (part[-1].kind == "initial" and len(part) < 3 and len(words) < 1):
            return False, False
        keys = [token.key for token in words]
        ruled_out = [token for token in words if set(_parts_of(token)) & NOT_A_PERSON]
        if any(token is not words[-1] or not _is_name_word(token.key) for token in ruled_out):
            return False, False
        given = _parts_of(words[0])[0] in gazetteer.given_names()
        name = " ".join(keys)
        if len(words) > 1 and (
            keys[-1] in gazetteer.countries()
            or (all(len(key) < 4 for key in keys) and not (given and _is_name_word(keys[-1])))
        ):
            return False, False
        if any(fold(re.sub(r"[-&\s]+", " ", name)).startswith(org) for org in _ORGANISATIONS):
            return False, False
        if (
            self.is_taken(start, end)
            or AFTER_COMPANY.match(text, end)
            or BEFORE_COMPANY.search(text, max(0, start - 16), start)
        ):
            return False, False
        before = text[max(0, start - 60) : start]
        titled = bool(TITLE.search(before))
        left = LEFT_MARK.search(before)
        marked = titled or bool(
            left
            and (
                not WEAK_LEFT.search(before)
                or before[: left.start()].endswith(("\n", "  "))
                or not before[: left.start()].strip()
            )
        )
        right = bool(RIGHT_MARK.match(text, end))
        initials = sum(token.kind == "initial" for token in part)
        if ruled_out and not (marked or right or initials):
            return False, False  # "Virginia Law", but "/s/ Virginia Law" is a person
        surname = _parts_of(part[-1])[-1] if part[-1].kind == "word" else ""
        family = surname in gazetteer.family_names()
        common = [key for key in keys if key in gazetteer.common_words()]
        place = not initials and self._is_place(name)
        if len(words) == 1 and not initials:
            if titled:
                return True, True
            # "Dear Sandy:"
            dear = re.search(r"(?i)\bdear\s+$", before)
            if dear and given:
                return True, True
            # "Renee engages in ..."
            alone = (
                given
                and words[0].text.istitle()
                and VERB.match(text, end)
                and not re.search(r"\b[A-Z][\w.]*[ ]$", before)
            )
            return bool(alone and not common and not place), False
        if len(words) + initials > 6:
            return False, False
        if marked:
            return (not place or titled) and (len(common) < len(words) or given), True
        if place:
            return False, False
        if right and (given or initials or family) and len(common) < len(words):
            return True, True
        if part[0].kind == "initial" and len(words) == 1:
            return family and surname not in gazetteer.common_words() and not self._is_place(surname), False
        all_caps = all(token.text.isupper() for token in words)
        if not given or common:
            # "D. Craig Mense", "Will Price"
            if all_caps:
                return False, False
            if given and initials:
                return True, False  # "Don E. Marsh"
            if given and family and part[0].key not in gazetteer.common_words() and len(common) == 1:
                return not re.match(r"[ -][A-Z]", text[end : end + 2]), False  # "Michael Lee"
            ok = initials and (given or family) and len(common) < len(words) and surname not in gazetteer.common_words()
            return bool(ok), False
        if all_caps:
            return bool(family or initials), False
        return bool(family or initials or surname not in gazetteer.cities()), False

    def is_plausible(self, part: list[_Token]) -> bool:
        """Tell whether a part may be a name, given that it stands next to one."""
        keys = [token.key for token in part if token.kind == "word"]
        return (
            len(keys) > 1
            and not any(key in NOT_A_PERSON or key in gazetteer.common_words() for key in keys)
            and any(_is_name_word(key) for key in keys)
            and not self._is_place(" ".join(keys))
            and not self.is_taken(part[0].start, part[-1].end)
            and not AFTER_COMPANY.match(self.text, part[-1].end)
        )

    def _is_place(self, name: str) -> bool:
        return name in gazetteer.cities() or name in gazetteer.countries() or name in gazetteer.regions()

    def finish(self, part: list[_Token]) -> PersonName:
        text = self.text
        start, end = part[0].start, part[-1].end
        suffix = SUFFIX_RE.match(text, end)
        if suffix:
            end = suffix.end()
        title = TITLE.search(text[max(0, start - 30) : start])
        return PersonName(start, end, text[start:end], title["title"] if title else "")


def find_person_names(text: str) -> Generator[PersonName]:
    """
    Find people in a text.

    :param text: the text to search
    :return: names in the order of the text, without overlaps; ``text[p.start:p.end] == p.text``
    """
    finder = _Finder(text)
    found: dict[int, PersonName] = {}
    rest: list[tuple[list[_Token], bool]] = []
    long: list[tuple[PersonName, list[_Token]]] = []
    for run in map(_drop_last_nicknames, _read_runs(text)):
        for whole in _split(run, _is_label):
            parts = _split_columns(whole)
            if any(_is_ordinary(token) for token in whole):
                # "Leonard Tow" needs a mark, as "Tow" is an ordinary word
                verdict, marked = finder.judge(whole)
                if not (verdict and marked and not _is_ordinary(whole[0]) and len(whole) <= 3):
                    parts = [piece for part in parts for piece in _split(part, _is_ordinary)]
                    rest.append((whole, False))
            for part in parts:
                verdict, _marked = finder.judge(part)
                if verdict:
                    person = finder.finish(part)
                    found[person.start] = person
                    if len(part) >= 4:
                        long.append((person, part))
                else:
                    rest.append((part, len(run) == 1))
    ends = {person.end: person for person in found.values()}
    for part, _alone in rest:
        # "Lior Aviram and Vica Schreiber": the second name is a person if the first one is
        joined = NAME_LINK.search(text, max(0, part[0].start - 6), part[0].start)
        if joined and joined.start() in ends and 2 <= len(part) <= 4 and finder.is_plausible(part):
            person = finder.finish(part)
            found[person.start] = person
            ends[person.end] = person
    known, surnames = _known_names(found.values())
    for person, part in long:
        # two columns of a signature block: "George F. Colony Robert Davidson"
        for index in range(2, len(part) - 1):
            keys = [_name_key(" ".join(token.text for token in piece)) for piece in (part[:index], part[index:])]
            if any(key in known for key in keys):
                del found[person.start]
                for piece in (part[:index], part[index:]):
                    found[piece[0].start] = finder.finish(piece)
                break
    for part, alone in rest:
        if part[0].start in found:
            continue
        for person in _repeat(finder, part, known, surnames if alone else set()):
            found[person.start] = person
    for start in sorted(found):
        yield found[start]


def _name_key(name: str) -> str:
    return " ".join(fold(name).replace(".", " ").replace(",", " ").split())


def _known_names(people: Iterable[PersonName]) -> tuple[set[str], set[str]]:
    known, surnames = set(), set()
    for person in people:
        key = _name_key(SUFFIX_RE.sub("", person.text))
        words = key.split()
        known.add(key)
        surname = words[-1]
        if len(surname) < 3 or surname in NOT_A_PERSON or surname in gazetteer.common_words():
            continue
        if person.title or (len(words) > 1 and surname not in gazetteer.cities()):
            surnames.add(surname)
    return known, surnames


def _is_surname(token: _Token, key: str, surnames: set[str]) -> bool:
    # a short word in capitals is more likely to be an abbreviation
    return token.kind == "word" and key in surnames and not (token.text.isupper() and len(token.text) < 5)


def _repeat(finder: _Finder, part: list[_Token], known: set[str], surnames: set[str]) -> Generator[PersonName]:
    """Find a person again who is named in full elsewhere in the text."""
    # every token has a word or more, so no longer piece can be a known name: a page of capitals stays fast
    longest = max((len(name.split()) for name in known), default=1)
    index = 0
    while index < len(part):
        for last in range(min(len(part), index + longest), index, -1):
            piece = part[index:last]
            key = _name_key(" ".join(token.text for token in piece))
            if (len(piece) > 1 and key in known) or (
                len(piece) == 1 and len(part) == 1 and _is_surname(piece[0], key, surnames)
            ):
                start, end = piece[0].start, piece[-1].end
                if not finder.is_taken(start, end) and not (
                    len(piece) == 1 and (AFTER_COMPANY.match(finder.text, end))
                ):
                    yield finder.finish(piece)
                index = last
                break
        else:
            index += 1
