"""
Countries, regions and cities, with the use that a contract makes of them.

    >>> for place in find_places("Acme Inc., a Delaware corporation, and the laws of England and Wales"):
    ...     print(place.text, place.kind, place.country, place.role)
    Delaware region US incorporation
    England region GB governing_law
    Wales region GB governing_law

The lists come with the package. Names inside company names, people's names and
streets are not places. Georgia is the US state unless the text points to the
country, and New York is the city or the state by the words around it.
"""

import re
from bisect import bisect_right
from collections.abc import Generator
from dataclasses import dataclass

from lexnlp.config.en.company_types import COMPANY_TYPES
from lexnlp.extract.common import gazetteer
from lexnlp.extract.common.gazetteer import CITY, COUNTRY, REGION, Place, fold
from lexnlp.extract.en.addresses.postal_addresses import LETTER, UPPER, PostalAddress, find_postal_addresses
from lexnlp.extract.en.entities.legal_form_names import compile_legal_forms, find_legal_form_names
from lexnlp.extract.en.entities.person_names import NOT_A_PERSON, find_person_names

GOVERNING_LAW, INCORPORATION, ADDRESS, COURT, OTHER = "governing_law", "incorporation", "address", "court", "other"


@dataclass(frozen=True, slots=True)
class PlaceMention:
    """A place, its position in the text and what it is used for."""

    start: int
    end: int
    text: str
    kind: str  # country, region or city
    name: str
    country: str  # ISO 3166-1 alpha-2
    region: str = ""
    role: str = OTHER


# regions of these countries are named in contracts without their country; "Central" or "Norte" are not listed alone
REGION_COUNTRIES = frozenset(["US", "CA", "AU", "GB", "DE", "CH", "ES", "IT", "NL", "BE"])
MIN_CITY_POPULATION = 50_000
LARGE_CITY_POPULATION = 1_000_000
MAX_WORDS = 7
WORD = rf"(?:(?:[{UPPER}]\.[ ]?){{2,}}|[{UPPER}][{LETTER}]*(?:['’-][{LETTER}]+)*\.?|of|and|the|de|la|del|am|an|der|upon|do|da)"
PHRASE = re.compile(
    rf"(?<![\w@.-])(?=[{UPPER}]){WORD}(?:(?:[ \t\xa0]+|[ ]?\n[ ]?|-){WORD}){{0,40}}(?![\w@$])", re.UNICODE
)
TOKEN = re.compile(rf"(?:[{UPPER}]\.[ ]?)+[{UPPER}]\.|[^\W\d_]+(?:['’-][^\W\d_]+)*\.?", re.UNICODE)

STATE_CODES = {code: name for name, code in gazetteer.US_STATES.items()}
WORD_CODES = frozenset({"OR", "IN", "ME", "OK", "HI"})
# "in the State of Georgia", "Commonwealth of Massachusetts"
STATE_OF = re.compile(r"(?i)\b(?:state|commonwealth|states)\s+of\s+(?:the\s+)?$")
CITY_OF = re.compile(r"(?i)\b(?:city|town|borough|village|municipality)(?:\s+and\s+county)?\s+of\s+$")
COUNTY_OF = re.compile(r"(?i)\b(?:county|parish|district)\s+of\s+$")
LEGAL_ENTITY = re.compile(
    r"(?i)[\s,]+(?:(?:limited|general|professional|public|private|statutory|business|exempted?|registered|non-?profit|not-for-profit|"
    r"closed|joint|state|chartered|banking|insurance|stock|trust|national|foreign|municipal|close|unlimited|series|charitable|s|c)[\s-]+){0,3}"
    r"(?:liability\s+|stock\s+|life\s+|savings\s+|investment\s+)*(?:corporation|company|partnership|llc|l\.l\.c|limited|trust|association|bank|"
    r"llp|l\.p|lp|statutory|gmbh|entity|business\s+trust|cooperative|incorporated)\b"
)
INCORPORATED = re.compile(
    r"(?i)\b(?:incorporated|organi[sz]ed|formed|existing|registered|established|constituted|chartered|created|domiciled|incorporation|"
    r"organi[sz]ation|register(?:ed)?\s+n(?:umber|o\.?)|registered\s+in|(?:company|corporation|partnership|association)[^.;]{0,50}\bunder)\b[^.;\n]{0,90}$"
)
LAW = re.compile(
    r"(?i)(?:\b(?:laws?|legislation|statutes)\s+(?:and\s+\w+\s+)?of\s+(?:the\s+)?(?:(?:state|commonwealth|republic|kingdom|province|city|people's republic|grand duchy)\s+of\s+(?:the\s+)?)?|"
    r"\b(?:governed|construed|interpreted)\b[^.;]{0,120})$"
)
LAW_AFTER = re.compile(r"(?i)[ \n]+(?:state[ \n]+)?(?:substantive[ \n]+)?(?:law|laws)\b")
COURT_NEAR = re.compile(
    r"(?i)\b(?:courts?|jurisdiction|venue|arbitration|arbitral|tribunal|litigated|hearings?|judicial|amtsgericht|r\.c\.s)\b(?:[^.;\n]|\n(?!\s*\n)){0,80}$"
)
COURT_AFTER = re.compile(r"(?i)[ \n]+(?:(?:state|federal|district|superior|supreme|county|chancery)[ \n]+)*courts?\b")
# "U.S. dollars", "New York Stock Exchange", "Delaware Trust": the name of something else
ADJECTIVE_ONLY = frozenset({"us", "u.s", "u.s.", "uk", "u.k", "u.k.", "america", "united states"})
NOUN_AFTER = re.compile(
    rf"[ \xa0]+(?!and\b|or\b|in\b|on\b|at\b|to\b|by\b|with\b|for\b|from\b|as\b|is\b|was\b|shall\b|that\b|which\b|law|court)[{LETTER}]|[ \xa0]*\$"
)
NAME_AFTER = re.compile(
    r"(?:['’]s)?[ \n\xa0]+(?:&(?=[ ]?[A-Z])|(?:Stock|Exchange|Bank|Trust|Department|Securities|State|Commission|Mercantile|University|Life|Insurance|Times|Holdings?|Group|"
    r"Capital|Partners|Airlines|Power|Gas|Electric|Energy|Dollars?|Mail|Bankruptcy|Code|Patent|Treasury|Postal|Internal|Government|"
    r"General|Business|Civil|Uniform|Commercial|Revised|Branch|International|National|American|Street|Avenue|Road|Drive|Boulevard|Way|Park|"
    r"Hospital|College|School|Railroad|River|Bay|Beach|Act|Convention|Interbank|Clearing|Board|Office|Center|Centre|House|"
    r"Society|Institute|Financial|Properties|Realty|Resources|Technologies|Systems|Services|Industries|Health|Medical|Foundation|"
    r"STOCK|EXCHANGE|BANK|TRUST|DEPARTMENT|SECURITIES|HOLDINGS?|GROUP|CAPITAL|PARTNERS|DOLLARS?|INTERNATIONAL|AVENUE|STREET|OFFICE|BRANCH|INSURANCE|LIFE)\b)"
)
NAME_BEFORE = re.compile(
    r"(?:(?i:\b(?:bank|trust|university|church|college|banco|banque|institute|hospital|port|voice|company|co\.)\s+(?:company\s+)?(?:of|de)\s+(?:the\s+)?)|"
    r"\b(?:Bank|Credit|Crédit|University|Port|Fort|Lake|Mount|North|South|East|West|New|San|Santa|Saint|St\.|El|Los|Las|Bishop|Duke|Earl|Mr\.|Ms\.|Mrs\.|Dr\.)[ ]+|&[ ]*)$"
)
IN_PLACE = re.compile(r"(?i)\b(?:in|at|of|from|near|to|between|and|or|within|outside)\s+(?:the\s+)?$|(?:^|\n)[ \t]*$")
TOWN_AND_STATE = re.compile(
    rf"(?:\b(?:[Ii]n|[Aa]t|[Ff]rom|[Oo]f|[Nn]ear)\s+|(?:^|\n)[ \t]*)(?P<town>(?!(?:In|At|The|From|Of)\b)[{UPPER}][{LETTER}.'’-]+(?:[ ][{UPPER}][{LETTER}.'’-]+){{0,2}})(?=,\s*(?:the\s+)?[{UPPER}])"
)
COUNTY = re.compile(
    rf"\b(?P<name>(?:[{UPPER}][{LETTER}.'’-]+[ \n]){{1,3}}County)\b(?=\s*(?:,|\)|\.|;|\n))|\b(?:County|COUNTY)[ ]+(?:of|OF)[ ]+(?P<of>[{UPPER}][{LETTER}'’-]+(?:[ ][{UPPER}][{LETTER}'’-]+)?)"
)
PARTS_OF_PLACES = frozenset(
    ["in", "at", "the", "of", "from", "republic", "kingdom", "city", "state", "province", "district", "main"]
)
_COMPANY_FORMS = compile_legal_forms(COMPANY_TYPES)


class _Spans:
    """Tells whether a position lies inside one of a set of spans."""

    def __init__(self, spans: list[tuple[int, int]]) -> None:
        self.spans = sorted(spans)

    def covers(self, start: int, end: int) -> bool:
        index = bisect_right(self.spans, (start, float("inf")))
        return any(a < end and start < b for a, b in self.spans[max(0, index - 3) : index + 1])


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text)).strip()


def _look_up(text: str) -> list[Place]:
    """Every place with this name: countries, then regions, then cities by population."""
    key = _key(text)
    found: list[Place] = []
    for name in dict.fromkeys((key, key.rstrip("."), key.replace(". ", "."), key.removeprefix("the "))):
        if name in gazetteer.countries():
            found.append(gazetteer.countries()[name])
        found += [place for place in gazetteer.regions().get(name, []) if place.country in REGION_COUNTRIES]
        found += gazetteer.cities().get(name, [])
        if found:
            break
    return found


class _Finder:
    def __init__(self, text: str) -> None:
        self.text = text
        self.addresses = list(find_postal_addresses(text))
        self.in_address = _Spans([(a.start, a.end) for a in self.addresses])
        self.address_cities = {_key(a.city) for a in self.addresses if a.city}
        names = [(name.start, name.end) for name in find_legal_form_names(text, _COMPANY_FORMS)]
        self.in_name = _Spans(names + [(person.start, person.end) for person in find_person_names(text)])
        self.near_us = bool(
            re.search(r"\b(?:Delaware|United States|U\.S\.|New York|California|Atlanta|Florida)\b", text)
        )
        self.georgia_is_country = bool(
            re.search(r"\b(?:Tbilisi|Republic of Georgia|Batumi|Kutaisi)\b", text)
        ) and not re.search(r"\b(?:Atlanta|State of Georgia|Savannah)\b|Georgia (?:corporation|limited)", text)

    def from_address(self, address: PostalAddress) -> Generator[PlaceMention]:
        text = self.text
        position = (
            address.start + len(address.street or "")
            if address.street and address.text.startswith(address.street)
            else address.start
        )
        for kind, value in ((CITY, address.city), (REGION, address.region), (COUNTRY, address.country)):
            if not value:
                continue
            start = text.find(value, position, address.end)
            if start < 0:
                start = text.find(value, address.start, address.end)
            country = address.country_code or ""
            end = start + len(value)
            if kind != COUNTRY:
                position = end
            name, region = " ".join(value.split()), ""
            bare = re.sub(r"\s\d{1,2}$", "", value)  # "Dublin 2"
            if kind == CITY and bare != value:
                end, name = start + len(bare), bare
            if kind == COUNTRY:
                article = re.match(r"(?i)the\s+", value)
                start += article.end() if article else 0
                name = next((place.name for place in _look_up(value) if place.kind == COUNTRY), name)
            if kind == REGION and country == "US":
                region = _state_code(value)
                name = STATE_CODES.get(region, name)
            yield PlaceMention(start, end, text[start:end], kind, name, country, region, ADDRESS)

    def scan(self) -> Generator[PlaceMention]:
        """Yield places outside addresses."""
        text = self.text
        position = 0
        while match := PHRASE.search(text, position):
            tokens = [token.span() for token in TOKEN.finditer(text, match.start(), match.end())]
            position = max(match.end(), match.start() + 1)
            index = 0
            while index < len(tokens):
                for last in range(min(len(tokens), index + MAX_WORDS), index, -1):
                    start, end = tokens[index][0], tokens[last - 1][1]
                    mention = self.judge(start, end)
                    if mention:
                        yield mention
                        index = last
                        break
                else:
                    index += 1

    def scan_towns(self) -> Generator[PlaceMention]:
        """Yield towns which are not in the lists: "Oak Brook, Illinois", "Elkhart County", "COUNTY OF ELKHART"."""
        for match in TOWN_AND_STATE.finditer(self.text):
            start, end = match.span("town")
            follower = self._place_after(self.text[end : end + 60])
            words = _key(match["town"]).split()
            if (
                follower
                and words[-1] not in NOT_A_PERSON | {"chancery"}
                and not set(words) <= gazetteer.common_words()
                and not self._is_covered(start, end)
            ):
                place = Place(" ".join(match["town"].split()), CITY, follower.country, follower.region)
                yield self._mention(
                    start, end, place, self.text[max(0, start - 160) : start], self.text[end : end + 90]
                )
        for match in COUNTY.finditer(self.text):
            start, end = match.span(match.lastgroup)
            if not self._is_covered(start, end):
                name = " ".join(self.text[start:end].split())
                place = Place(name, REGION, "GB" if name in gazetteer.UK_COUNTIES else "US")
                yield self._mention(
                    start, end, place, self.text[max(0, start - 160) : start], self.text[end : end + 90]
                )

    def _is_covered(self, start: int, end: int) -> bool:
        return self.in_address.covers(start, end) or self.in_name.covers(start, end)

    def judge(self, start: int, end: int) -> PlaceMention | None:
        text = self.text
        value = text[start:end]
        if not value[0].isupper() or self._is_covered(start, end):
            return None
        if value.endswith(".") and not re.search(r"\.\w\.$", value):
            end, value = end - 1, value[:-1]
        places = _look_up(value)
        if value.startswith("The ") and places and places[0].kind == COUNTRY:
            start, value = start + 4, value[4:]
        before = text[max(0, start - 160) : start]
        after = text[end : end + 90]
        if not places:
            if value in WORD_CODES and not re.match(r"\s*\d{5}", after):
                return None
            code = _state_code(value) if value.isupper() or after.startswith(".") else ""  # "MA", "Mass."
            if code and re.search(r",\s*$", before) and not re.match(r"[ ]*[A-Za-z]", after[:2]):
                return self._mention(start, end, Place(STATE_CODES[code], REGION, "US", code), before, after)
            return None
        if len(value) <= 3 and "." not in value and value not in ("US", "UK", "USA", "UAE", "PRC", "BVI"):
            return None
        if NAME_BEFORE.search(before) or NAME_AFTER.match(after):
            return None
        if COUNTY_OF.search(before) or re.match(r"[ ]+(?:County|COUNTY)\b", after):
            return None
        if value in ("US", "USA", "UK") and re.search(r"(?:\b[A-Z][\w-]+|/)[ ]?$", before):
            return None  # "Acme US"
        if _key(value) in ADJECTIVE_ONLY and NOUN_AFTER.match(after) and not LEGAL_ENTITY.match(after):
            return None
        place = self.choose(value, places, before, after)
        return self._mention(start, end, place, before, after) if place else None

    def choose(self, value: str, places: list[Place], before: str, after: str) -> Place | None:
        """Pick the right one of several places with the same name, or none."""
        key = _key(value)
        countries = [place for place in places if place.kind == COUNTRY]
        states = [place for place in places if place.kind == REGION]
        cities = [place for place in places if place.kind == CITY]
        if key == "georgia":
            return countries[0] if self.georgia_is_country or re.search(r"(?i)republic\s+of\s+$", before) else states[0]
        if countries:
            return None if self._ends_a_name(before) else countries[0]
        if re.match(r"[ \n]+of\b", after) and not states:
            return None  # "the Canton of Zurich"
        follower = self._place_after(after)
        if CITY_OF.search(before) and cities:
            return self._city(cities, follower)
        if states and (STATE_OF.search(before) or not cities or not follower):
            law = LAW_AFTER.match(after) or LEGAL_ENTITY.match(after)
            if key not in (
                "new york",
                "washington",
                "quebec",
                "zurich",
                "geneva",
                "berlin",
                "hamburg",
                "bremen",
                "basel",
                "bern",
                "madrid",
            ):
                if not cities or states[0].country in ("US", "CA", "AU", "GB"):
                    return states[0]
            elif (
                STATE_OF.search(before)
                or law
                or re.search(r",\s*$", before)
                or (key in ("new york", "washington") and LAW.search(before))
            ):
                return states[0]
        if not cities:
            return None
        if follower:
            return self._city(cities, follower)
        if key in self.address_cities:
            return cities[0] if not re.match(rf"[ ][{UPPER}]", after) else None
        if (
            key in gazetteer.common_words()
            and key not in gazetteer.LOCAL_CITY_NAMES
            and cities[0].population < LARGE_CITY_POPULATION
        ):
            return None
        if cities[0].population < MIN_CITY_POPULATION:
            return None
        if not IN_PLACE.search(before) and (
            cities[0].population < LARGE_CITY_POPULATION or re.search(r"[A-Z][\w.]*[ ]$", before)
        ):
            return None
        # "San Antonio Shoes", "Austin Powers"
        return None if re.match(rf"[ ][{UPPER}]", after) else cities[0]

    @staticmethod
    def _ends_a_name(before: str) -> bool:
        """Tell "Credit Suisse" and "Veoneer Sweden" from "Milan Italy" and "In China"."""
        word = re.search(rf"([{UPPER}][{LETTER}-]+)[ ]$", before)
        if not word:
            return False
        key = _key(word[1])
        return key not in gazetteer.common_words() and key not in PARTS_OF_PLACES and not _look_up(word[1])

    @staticmethod
    def _place_after(after: str) -> Place | None:
        """Read the state or country in "Goshen, Indiana" and "Milan, Italy"."""
        match = re.match(rf"[ ]?,\s*(?:the\s+|The\s+|State\s+of\s+)?((?:[{UPPER}][{LETTER}.]*\s?){{1,3}})", after)
        if not match:
            return None
        words = match[1].split()
        for count in range(len(words), 0, -1):
            name = " ".join(words[:count])
            code = _state_code(name)
            if code:
                return Place(STATE_CODES[code], REGION, "US", code)
            for place in _look_up(name):
                if place.kind != CITY:
                    return place
        return None

    @staticmethod
    def _city(cities: list[Place], follower: Place | None) -> Place | None:
        if follower is None:
            return cities[0]
        for city in cities:
            if city.country == follower.country and (
                follower.kind == COUNTRY
                or not follower.region
                or city.region == follower.region
                or follower.country != "US"
            ):
                return city
        return None

    def _mention(self, start: int, end: int, place: Place, before: str, after: str) -> PlaceMention:
        return PlaceMention(
            start,
            end,
            self.text[start:end],
            place.kind,
            place.name,
            place.country,
            place.region,
            self.role(place, before, after),
        )

    @staticmethod
    def role(place: Place, before: str, after: str) -> str:
        if LEGAL_ENTITY.match(after) or re.match(r"\s+with\s+(?:company|registered|registration)", after):
            return INCORPORATION
        # "England and Wales", "Delaware, USA": the words before the first place count for the second
        before = (
            re.sub(
                rf"(?:[{UPPER}][{LETTER}.]+\s?){{1,3}}(?:\s*,\s*|\s*\(\s*|\s+of\s+the\s+|\s+and\s+)(?:the\s+)?$",
                "",
                before,
            )
            if not LAW.search(before)
            else before
        )
        law = LAW.search(before) or LAW_AFTER.match(after)
        clause = before[max(before.rfind("."), before.rfind(";")) + 1 :] if not law else before
        if law:
            return (
                INCORPORATION
                if INCORPORATED.search(before[: law.start() if hasattr(law, "start") and law.re is LAW else None])
                else GOVERNING_LAW
            )
        if COURT_AFTER.match(after) or (
            COURT_NEAR.search(clause) and not re.search(r"(?i)registered\s+office[^,]*$|\bregistered\s+in\b", clause)
        ):
            return COURT
        if place.kind != CITY and re.search(
            r"(?i)\b(?:incorporated|organi[sz]ed|formed|registered|established)\s+(?:and\s+\w+\s+)?(?:in|under)\s+(?:the\s+)?(?:(?:state|republic|commonwealth|kingdom)\s+of\s+(?:the\s+)?)?$|\bcompan(?:y|ies)\s+(?:number|no\.?)[^.\n]{0,25}\($|\bregistered\s+(?:number|no\.?)[^.\n]{0,25}\($",
            before,
        ):
            return INCORPORATION
        return OTHER


def _state_code(value: str) -> str:
    """Return the postal abbreviation of a US state, whichever way it is written."""
    name = " ".join(value.split()).strip(" ,")
    if name.upper().rstrip(".") in STATE_CODES and len(name.rstrip(".")) == 2:
        return name.upper().rstrip(".")
    old = gazetteer.US_STATE_ABBREVIATIONS.get(name.replace(" ", "").rstrip("."))
    if old:
        return old
    return next((code for state, code in gazetteer.US_STATES.items() if state.lower() == name.lower()), "")


def find_places(text: str) -> Generator[PlaceMention]:
    """
    Find countries, regions and cities in a text.

    :param text: the text to search
    :return: places in the order of the text, without overlaps; ``text[p.start:p.end] == p.text``
    """
    finder = _Finder(text)
    found = [mention for address in finder.addresses for mention in finder.from_address(address)]
    found += finder.scan()
    taken = _Spans([(mention.start, mention.end) for mention in found])
    found += [mention for mention in finder.scan_towns() if not taken.covers(mention.start, mention.end)]
    yield from sorted(found, key=lambda mention: mention.start)
