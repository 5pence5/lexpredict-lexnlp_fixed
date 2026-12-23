"""
Postal addresses read from their structure.

An address is a street line, a PO box or a building, followed by a town and by a
postcode, a state or a country. Each of these has a fixed form, so the finder
starts at a street line and reads on part by part until the address is complete.
Nothing is reported unless a town, postcode or country closes the address, which
is what keeps section numbers, dates and company names out.

US, Canadian, British, Irish and European forms are covered, and addresses
elsewhere that end with the name of a country.
"""

import re
from collections.abc import Generator, Iterable
from dataclasses import dataclass, replace

from lexnlp.extract.common import gazetteer
from lexnlp.extract.common.gazetteer import fold


@dataclass(frozen=True, slots=True)
class PostalAddress:
    """An address, its position in the text and its parts as they are written."""

    start: int
    end: int
    text: str
    street: str | None = None
    city: str | None = None
    region: str | None = None
    postcode: str | None = None
    country: str | None = None
    country_code: str | None = None


def _longest_first(words: Iterable[str]) -> list[str]:
    return sorted(set(words), key=lambda word: (-len(word), word))


def _any(words: str) -> str:
    """Make an alternation out of a list of words, the longest first."""
    return "|".join(re.escape(word) for word in _longest_first(words.split()))


def _phrases(names: list[str]) -> str:
    """Make an alternation out of names of several words which may be wrapped or written in capitals."""
    forms = {form for name in names for form in (name, name.upper())}
    return "|".join(re.escape(name).replace(r"\ ", r"\s+") for name in _longest_first(forms))


UPPER = "A-ZÀ-ÖØ-ÞŁŚŠŽČĆŘĎŤŇŐŰİĞŞĄĘŻŹŮĚ"
LOWER = "a-zß-öø-ÿłśšžčćřďťňőűığşąężźůě"
LETTER = UPPER + LOWER
# "Boylston", "McKinley", "O'Hare", "N.W.", "l’Eau", "MAHWAH", "Hata’asiya"
# The number of hyphens is limited and letters are never given back, or "Aa-Aa-Aa-..." would take minutes.
_LETTERS = rf"(?:[{LETTER}]|['’](?=[{LETTER}]))*+"
CAPITALISED = rf"(?:[dlDL]['’])?[{UPPER}]{_LETTERS}(?:-(?=[{LETTER}]){_LETTERS}){{0,4}}\.?"
# between two words; a hyphen in front of a capital belongs to the word
_GAP = rf"(?:\s|-(?![{UPPER}]))+"
PARTICLE = (
    r"(?:de|del|della|dei|degli|delle|di|da|do|dos|das|du|des|la|le|les|los|las|el|the|The|of|and|y|e|et|en|an|am|"
    r"der|den|dem|van|von|vom|zur|zum|im|in|sur|sous|aan|op|a\.d\.|a\.|St\.|&|n°)"
)
ORDINAL = r"\d{1,3}(?:(?i:st|nd|rd|th)|er|e)"
NUMBER_WORD = (
    r"(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|"
    r"ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE)"
)
HOUSE_NUMBER = r"(?:No\.?[ ]?)?\d{1,5}(?:[ ]?[-–—/&][ ]?\d{1,5}(?:(?i:st|nd|rd|th)\b)?)?(?:[ ]?[A-Za-z](?![\w'’.]))?(?:[ ]?[-/][ ]?\d{1,3})?"

STREET_WORDS = _any(
    "Street St Avenue Ave Av Boulevard Blvd Boul Road Rd Drive Dr Lane Ln Way Court Ct Place Pl Plaza Plz Parkway Pkwy "
    "Pky Highway Hwy Freeway Fwy Expressway Expy Turnpike Tpke Pike Circle Cir Terrace Ter Trail Trl Square Sq Loop "
    "Alley Row Walk Crescent Cres Close Gardens Gate Grove Hill Mews Quay Broadway Bishopsgate Cheapside Piccadilly "
    "Strand Crossing Xing Causeway Cswy Extension Esplanade Embankment Concourse Center Centre Park Mall Route Rte "
    "Wharf Run Commons Point Pointe Pass Path Ridge Green Yard Bypass Landing Promenade Circus Friars House Tower "
    "Heights Glen Bend Cove Common Junction Driveway Mount"
)
STREET_WORDS = rf"(?:{STREET_WORDS}|(?i:{STREET_WORDS}))"
# streets named by number: "Route 17", "US Hwy 1", "Highway 101", "County Road 5"
NUMBERED_ROAD = (
    r"(?:(?:US|U\.S\.|State|County|Interstate|Old|North|South|East|West|N\.?|S\.?|E\.?|W\.?|STATE|COUNTY)\s+){0,2}"
    r"(?:Route|Rte\.?|Highway|Hwy\.?|Road|ROUTE|HIGHWAY|HWY\.?|Interstate|I-?|FM|Farm[ ]Road)\s*\d{1,4}[A-Z]?\b(?:\s+(?:North|South|East|West|[NSEW]\.?)(?!\w))?"
)
DIRECTION = r"(?:N\.?\s?W|N\.?\s?E|S\.?\s?W|S\.?\s?E|N|S|E|W|North(?:east|west)?|South(?:east|west)?|East|West)\b\.?"
# "1844 South 3850 West", as in Utah
GRID_STREET = r"(?:North|South|East|West|[NSEW]\.?)\s+\d{2,5}\s+(?:North|South|East|West|[NSEW]\b\.?)"
OF_THE = r"\s+(?i:of\s+(?:the\s+)?)(?:Americas|Stars|Industry|Commerce|Finance|AMERICAS|STARS)"

ENGLISH_STREET = (
    rf"(?:{HOUSE_NUMBER}|{NUMBER_WORD}),?\s+"
    rf"(?:{NUMBERED_ROAD}|{GRID_STREET}|(?:Avenue|AVENUE)[ ](?:of|OF)[ ](?:the|THE)[ ](?:Americas|AMERICAS|Stars|STARS)|"
    rf"(?:St\.?[ ]+(?=[{UPPER}]))?(?:(?:{CAPITALISED}|[NSEW]\.[ ]?[NSEW]\.|{ORDINAL}|{PARTICLE}|Of|The)\s+){{0,5}}?(?:\d{{1,3}}\s+)?(?:{STREET_WORDS})\b\.?(?!['’])"
    rf"(?:{OF_THE})?(?:\s+(?:{STREET_WORDS})\b\.?(?=\s*[,\n#(]))?(?:,?\s+(?:{DIRECTION}(?=\s*[,\n#|])|(?:NW|NE|SW|SE)(?=[ ][{UPPER}][{LOWER}])))?"
    rf"(?:\s+\d{{1,4}}(?=\s*[,\n]))?)"
)
# "Primrose Street", "Earlsfort Terrace", "Imperial Square": no number, so only part of an address begun or a UK one
UNNUMBERED_STREET = rf"(?:{CAPITALISED}[ ]+){{1,3}}(?:{STREET_WORDS})\b(?:[ ]+(?:North|South|East|West))?"
# "600 Washington", "31 Musick", "An der Welle 3": only good if a full town line follows
WEAK_STREET = rf"\d{{1,5}}[ ]+(?:[NSEW],[ ]+)?(?:{CAPITALISED})(?:[ ]+{CAPITALISED}){{0,3}}"
CONTINENTAL_WORD = (
    r"(?:rue|avenue|boulevard|place|quai|allée|chemin|impasse|cours|square|passage|route|Rue|Avenue|Boulevard|Place|"
    r"Quai|Allée|Chemin|Impasse|Cours|Passage|Route|RUE|AVENUE|BOULEVARD|PLACE|QUAI|"
    r"via|viale|corso|piazza|piazzale|largo|vicolo|Via|Viale|Corso|Piazza|Piazzale|Largo|Vicolo|Strada|VIA|VIALE|CORSO|"
    r"calle|avenida|paseo|plaza|carretera|c/|C/|Calle|Avinguda|Av\.|[Bb]v?d\.?|Avenida|Paseo|Plaza|Carretera|Avda\.?|Rambla|Ronda|Carrer|CALLE|"
    r"Rua|Praça|Alameda|Travessa|Estrada|ul\.|Ul\.|ulica|al\.|Al\.)"
)
CONTINENTAL_NAME = rf"(?:(?:{CAPITALISED}|{PARTICLE}|[dl]['’]\s?|\d{{1,2}})[ ]*){{1,6}}?"
CONTINENTAL_NUMBER = r"(?:[nN][°ºo.]\s*|n\(0\)\s*|no\.\s*|n[úu]m\.\s*)?\d{1,4}(?:[-–/]\d{1,4}|[ ]?[-–/][ ]?\d{1,3}(?!\d))?(?:[ ]?[A-Za-z](?![\w.'’-]))?(?:[ ]B-\d)?(?:[ ](?:bis|ter)\b)?"
# "18, Rue de l’Eau"
NUMBER_FIRST = rf"(?!\d+[ ](?i:avenue[ ]of[ ]the)){CONTINENTAL_NUMBER},?\s+(?:{CONTINENTAL_WORD})\s+(?:{PARTICLE}\s+|[dl]['’]\s?)*(?:{CAPITALISED}|[{LOWER}]{{4,}})(?:[ -]+(?:{PARTICLE}[ ]+)*{CAPITALISED}(?![ ]*-[ ]*\d)){{0,3}}"
# "Via Agostino Depretis 86", "Avenida de Cantabria s/n"
NUMBER_LAST = rf"(?:{CONTINENTAL_WORD})[ ]*{CONTINENTAL_NAME},?[ ]*(?:{CONTINENTAL_NUMBER}|s/n)(?!\w)"
# one word which contains the word for street: "Taunusanlage 15", "Herikerbergweg 238", "Neue Strasse 12"
COMPOUND_STREET = (
    r"(?:stra(?:ss|ß)e|str\.|weg|allee|platz|ring|gasse|damm|ufer|anlage|markt|landstra(?:ss|ß)e|chaussee|berg|"
    r"stra+t|laan|gracht|plein|kade|dreef|singel|dijk|burgwal|haven|"
    r"gatan|gata|vägen|vagen|gade|vej|vei|veien|torg|torget|plads|katu|tie|allé|"
    r"náměstí|namesti|ulice|třída|utca|út|körút|STRASSE|STRAAT|WEG|LAAN|PLATZ)"
)
COMPOUND = (
    rf"(?:(?:{CAPITALISED}|{PARTICLE})[ -]+){{0,3}}?(?:[{UPPER}][{LETTER}]*)?(?i:{COMPOUND_STREET})"
    rf"(?:[ ]+(?:Oost|West|Noord|Zuid))?,?[ ]*{CONTINENTAL_NUMBER}(?!\w)|"
    rf"{CAPITALISED}[ ](?:gate|gata|vei|veien|vej|vägen|utca|ulica)[ ]+{CONTINENTAL_NUMBER}(?!\w)"  # "Eksempels gate 2"
)
# "An der Welle 3", "Kornblumenring 3", "Overtoom 238", "Dam 5B", "Pendelis 16"
NAME_AND_NUMBER = rf"(?:{CAPITALISED}|An|Am|Im|In|Zur|Zum)(?:(?:[ ]|-(?![{UPPER}]))+(?:{PARTICLE}|{CAPITALISED})){{0,3}}[ ]+{CONTINENTAL_NUMBER}(?!\w)"

PO_BOX = (
    r"(?:(?:[Pp]\.?\s?[Oo0]\.?|Post\s+Office|POST\s+OFFICE)\s*(?:Box|BOX|Drawer|DRAWER)|Postfach|Postbus|Postboks|"
    r"Apartado|Casella\s+Postale|B\.?P\.?|Box|GPO\s+Box|Locked\s+Bag)(?:\s+(?:No\.?|\#))?\s*[A-Z]{0,2}-?\d[\d\s-]*\d?(?!\w)[A-Z]{0,2}\b|"
    r"P\.?[O0]\.?\s+Box\s+\d+[A-Z]{2}\b"
)
UNIT_WORDS = r"(?:Suites?|SUITE|Fl\.?|Ste\.?|STE\.?|Room|ROOM|Rm\.?|Unit|UNIT|Units|Apt\.?|Apartment|APT\.?|Floors?|FLOOR|Flat|Level|LEVEL|Box|MS|M/S|Mail\s+Stop|Mailstop|Dept\.?|Bldg\.?|Building|BUILDING|Block|Tower|Office|Lot|Phase|Stop|PMB|Bay|Penthouse|PH)"
FLOOR_ORDINAL = rf"(?:{ORDINAL}|\d{{1,2}}/F|(?i:ground|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|top|lower|upper))"
UNIT = (
    rf"(?:(?:Suite\s+|{UNIT_WORDS}[ ]*)(?:No\.?[ ]*|\#[ ]*)?(?:\d[\w]*(?:[ ]?[-–&,/][ ]?\d\w*(?=\s*[,\n]))*|[A-Z](?:-?\d+)?)(?!\w)(?:[-–]\d+)?|"
    rf"\#\s*[A-Z]?-?\d[\w-]*|(?:{FLOOR_ORDINAL})\s+(?:Floors?|FLOOR|Fl\.?|floor|Storey)\b(?:,?\s+(?:North|South|East|West)\b)?|\d{{1,2}}/F\b|\((?:Suite|Room|Unit)[ ]\w+\))"
)
BUILDING_WORDS = _any(
    "House Tower Towers Building Centre Center Plaza Court Arcade Park Hall Chambers Works Quadrangle Inn Mansion "
    "Mansions Complex Campus Tour Gebäude Welle Place City Square Point Arena ArenA Quay Exchange Wharf Estate"
)
BUILDING = rf"(?:(?:The|THE)\s+)?(?:{CAPITALISED}[ ]+(?:&[ ]+)?){{0,4}}(?:{BUILDING_WORDS}|{BUILDING_WORDS.upper()})\b(?:[ ]+(?:[IVX]+|\d{{1,3}}(?=\s*[,\n])|One|Two|Three|West|East|North|South)\b)?"

STATE_NAMES = _phrases([*gazetteer.US_STATES, *gazetteer.US_TERRITORIES])
STATE_CODES = "|".join([*gazetteer.US_STATES.values(), *gazetteer.US_TERRITORIES.values(), "VI"])
STATE_OLD = "|".join(
    re.escape(name).replace(r"\.", r"\.\s?") + r"\b\.?"
    for name in sorted(gazetteer.US_STATE_ABBREVIATIONS, key=len, reverse=True)
)
US_STATE = rf"(?:{STATE_NAMES}|{STATE_CODES})(?![A-Za-z])|{STATE_OLD}"
US_ZIP = r"\d{5}(?:\s?[-–—]\s?\d{4})?(?![\w-])"
CANADA_STATE = rf"(?:{_phrases([*gazetteer.CANADA_PROVINCES])}|{'|'.join(sorted(set(gazetteer.CANADA_PROVINCES.values())))})(?![A-Za-z])"
CANADA_ZIP = r"[A-CEGHJ-NPR-TVXY]\d[A-Z]\s?-?\d[A-Z]\d(?!\w)"
AUSTRALIA_STATE = rf"(?:{'|'.join(gazetteer.AUSTRALIA_STATES.values())}|{_phrases([*gazetteer.AUSTRALIA_STATES])})\b"
UK_POSTCODE = r"(?:[A-Z]{1,2}\s?\d[A-Z\d]?\s{0,2}\d[ABD-HJLNP-UW-Z]{2}|KY\d-\d{4}|BT\d{1,2}\s\d[A-Z]{2}|HM\s?(?:\d\d|[A-Z]{2})|GY\s?\d[A-Z]{2}|[A-Z]{3}\s?\d{2}(?:\d\d)?|GIR\s?0AA)(?!\w)"
IRISH_CODE = r"[A-Z]\d[\dW]\s?[A-Z\d]{4}(?!\w)"
COUNTRY_PREFIX = (
    r"(?:A|B|CH|D|DE|DK|E|F|FIN?|FL|I|IT|L|LU|N|NL|NO|S|SE|P|PL|CZ|SK|H|GR|RO|LV|LT|EE|HR|SI|MC|BE|AT|ES|FR)"
)
EU_POSTCODE = (
    rf"(?:{COUNTRY_PREFIX}\s?[-–]\s?)?(?:[1-9]\d{{3}}\s?(?!US|SA|SD|SS)[A-Z]{{2}}(?![A-Za-z])|\d{{3}}\s\d{{2}}(?!\d)|\d{{2}}-\d{{3}}|"
    rf"\d{{4}}-\d{{3}}|\d{{2}}\.\d{{3}}|\d{{4,6}})(?![\w])"
)
EU_WORD = rf"(?:[dl]['’])?[{UPPER}](?:[{LETTER}]|['’](?=[{LETTER}])|-(?=[{LETTER}]))*(?:\.(?=[ ]?[{UPPER}]))?"
EU_CITY = (
    rf"(?:'[sS]-)?{EU_WORD}(?:(?:[ \n]|/|\s[—–]\s)(?:(?:am|an|der|den|im|in|de|del|della|di|la|le|les|lès|sur|sous|bei|ob|OT|upon|op|aan)\s+)*(?:'[a-z]\s)?{EU_WORD}){{0,3}}"
    r"(?:\s\d{1,2}(?!\d))?"
)

COUNTRY = (
    r"(?:The\s+|the\s+|THE\s+)?(?:"
    + _phrases(
        [
            *{place.name for place in gazetteer.countries().values()},
            *gazetteer.alpha_3_codes(),
            *[
                "United States of America", "U.S.A.", "USA", "U.S.", "UK", "U.K.", "Great Britain", "England", "Scotland",
                "Wales", "Northern Ireland", "Holland", "Federal Republic of Germany", "Grand Duchy of Luxembourg",
                "Grand-Duchy of Luxembourg", "Czech Republic", "Republic of Ireland", "People's Republic of China",
                "People’s Republic of China", "PRC", "P.R.C.", "P.R. China", "PR China", "P. R. China", "Curaçao",
                "Republic of Korea", "Korea", "Russian Federation", "Republic of Singapore", "Kingdom of Thailand",
                "Kingdom of the Netherlands", "Hong Kong SAR", "British Virgin Islands", "Republic of the Marshall Islands",
                "Deutschland", "Italia", "España", "Schweiz", "Suisse", "Österreich", "Bailiwick of Guernsey", "UAE",
                "St. Vincent and the Grenadines", "Republic of Cyprus", "Channel Islands", "Viet Nam", "Taiwan, R.O.C.",
                "Taiwan ROC", "Republic of China", "US",
            ],
        ]
    )
    + r")(?![\w-])\.?"
)  # fmt: skip
UK_COUNTIES = _phrases([*gazetteer.UK_COUNTIES])

# what may stand between two parts: punctuation, a rule of dashes, a page number
SEP = r"(?:[\s,;•·|>]|(?<=[Ff]l)\.|\((?=\(?U\.?S)|-[ ]?\d{1,3}[ ]?-|[-–—](?=[\s\d])|-{3,}|_{3,}|<PAGE>\s*\d*|\bin\s+the\b|\bCity\s+of\b)*"
NOISE_LINE = r"(?:(?:Facsimile|Telephone|Fax|Phone|Tel)\.?:?\s*(?:No\.?:?)?\s*[\d\s()+.-]+\n)?"

_FLAGS = re.UNICODE
_re = {
    name: re.compile(pattern, _FLAGS)
    for name, pattern in {
        "sep": SEP,
        "noise": NOISE_LINE,
        "unit": UNIT,
        "box": PO_BOX,
        "english": ENGLISH_STREET,
        "unnumbered": UNNUMBERED_STREET,
        "weak": WEAK_STREET,
        "number_first": NUMBER_FIRST,
        "number_last": NUMBER_LAST,
        "compound": COMPOUND,
        "name_number": NAME_AND_NUMBER,
        "building": BUILDING,
        "country": COUNTRY,
    }.items()
}
CITY_WORD = rf"(?:{CAPITALISED}|[{UPPER}]\.|(?:de|la|del|of|on|upon|the|le|du|and|in)\b)"
CITY = rf"(?P<city>(?:St\.?\s+|Ft\.?\s+|Mt\.?\s+)?{CAPITALISED}(?:{_GAP}{CITY_WORD}){{0,4}}?(?:\s\d{{1,2}}(?=\s*,))?)"
_TAILS = [
    # Boston, MA 02199-3600 / Beverly Hills CA 90211 / Encinitas, Ca. 92024 / Warsaw, Indiana USA 46580
    (
        "US",
        re.compile(
            rf"{CITY}[\s,]+(?P<region>{US_STATE})[\s,.]*(?:USA?[\s,]+)?(?:-{{3,}}\s*)?(?P<postcode>{US_ZIP})", _FLAGS
        ),
    ),
    (
        "CA",
        re.compile(
            rf"{CITY}[\s,]+\(?(?P<region>{CANADA_STATE})\)?[\s,]+(?:Canada[\s,]+)?(?P<postcode>{CANADA_ZIP})", _FLAGS
        ),
    ),
    ("AU", re.compile(rf"{CITY}[\s,]+(?P<region>{AUSTRALIA_STATE})[\s,]+(?P<postcode>\d{{4}})(?!\w)", _FLAGS)),
    # London EC2A 2HS / Botley, Oxfordshire, OX2 0JB / Southampton, United Kingdom, SO17 1BJ
    (
        "GB",
        re.compile(
            rf"{CITY}(?:[\s,]+(?P<region>{UK_COUNTIES}|Grand\s+Cayman))?(?:[\s,]+(?P<country>{COUNTRY}))?[\s,]+(?P<postcode>{UK_POSTCODE})",
            _FLAGS,
        ),
    ),
    # Migdal Ha’emek 2309407 Israel / Singapore 049318, Singapore
    (
        "",
        re.compile(
            rf"{CITY}[\s,-]+(?P<postcode>\d{{3}}[ ]\d{{3}}|\d{{4,7}}|\d{{5}}-\d{{3}})[\s,]+(?P<country>{COUNTRY})",
            _FLAGS,
        ),
    ),
    (
        "IE",
        re.compile(
            rf"(?P<city>(?:Dublin|DUBLIN|Cork|CORK|Belfast)(?:\s\d{{1,2}}W?)?)(?:[\s,]+(?P<postcode>{IRISH_CODE}))?(?![\w-])",
            _FLAGS,
        ),
    ),
    # 60323 Frankfurt am Main / SE-104 40 Stockholm / 1102 BD Amsterdam / 26012 Castelleone (CR) / Paris Cedex 08
    (
        "",
        re.compile(
            rf"(?P<postcode>{EU_POSTCODE})[\s,]+(?P<city>{EU_CITY})(?:\s*\(?(?:Cedex|CEDEX)\)?(?:\s\d{{1,2}})?)?(?:\s*\((?P<region>[{UPPER}][{LETTER}]+)\))?",
            _FLAGS,
        ),
    ),
]
_US_TOWN_AFTER_ZIP = re.compile(rf"({EU_WORD}(?:[ ]{EU_WORD}){{0,3}}?)[ ,]+([A-Z]{{2}})(?![\w-])", _FLAGS)
# without a postcode: Miami, Florida
_US_SHORT = re.compile(rf"{CITY}[\s,]+(?P<region>{US_STATE})(?![\w'’])", _FLAGS)
_US_ZIP_FIRST = re.compile(rf"{CITY}[\s,]+(?P<region>{US_STATE})", _FLAGS)
_CITY_LAST = re.compile(rf"(?P<city>{EU_CITY})", _FLAGS)
_CODE_AFTER_COUNTRY = re.compile(rf"[\s,]*(?P<postcode>{US_ZIP}|{CANADA_ZIP}|{UK_POSTCODE}|\d{{5,6}}(?!\w))", _FLAGS)
_LOCALITY = re.compile(
    rf"(?:The\s+)?(?:{CAPITALISED}|\d{{1,2}}(?=\s+[{UPPER}]))(?:(?:[ ]|-(?![{UPPER}]))+(?:{PARTICLE}\s+)?{CAPITALISED}){{0,3}}(?=\s*[,\n]|\s\([A-Z]{{2}}\))",
    _FLAGS,
)
_START = re.compile(
    rf"(?<![\w.$€£#/§%-])(?<!\w['’])(?:(?={CONTINENTAL_WORD}[ ])|(?=[cC]/[{UPPER}])|(?=(?:No\.?\s?)?\d)|(?={NUMBER_WORD}\s+[{UPPER}])|(?=[{UPPER}]))",
    _FLAGS,
)
_PROVINCE = re.compile(rf",[ ]*({CAPITALISED}(?:[ -]{CAPITALISED})?)(?!\w)", _FLAGS)
# "3333 Richmond Road, 340"
_ENDS_AS_STREET = re.compile(rf"\s(?:{STREET_WORDS})\.?$|\b(?:Hwy|Highway|Route)\b")
_STREET_WORD = re.compile(rf"(?:{STREET_WORDS})\.?|(?:OF|OR|AND)\s.*", _FLAGS)
# countries which write the postcode in front of the town
_POSTCODE_FIRST = frozenset(
    [
        "DE",
        "FR",
        "IT",
        "ES",
        "CH",
        "AT",
        "NL",
        "BE",
        "LU",
        "SE",
        "DK",
        "NO",
        "FI",
        "PL",
        "CZ",
        "SK",
        "PT",
        "GR",
        "HU",
        "RO",
        "BG",
        "HR",
        "SI",
        "EE",
        "LV",
        "LT",
        "MC",
        "LI",
        "IS",
        "TR",
        "IL",
        "MX",
    ]
)
_PLATE_CODES = {
    "A": "AT", "B": "BE", "D": "DE", "E": "ES", "F": "FR", "FL": "LI", "FIN": "FI", "I": "IT", "L": "LU", "N": "NO",
    "S": "SE", "P": "PT", "H": "HU",
}  # fmt: skip
_EUROPEAN_KINDS = {"number_first", "number_last", "compound", "name_number", "box"}
_BARE_UNIT = re.compile(r"(?:\d{1,4}(?=[ ]*\n)|[A-Z]-?\d{2,4}(?:-\d{1,4})*(?=\s*[,\n]))")
# "4500, 855-2nd Street SW": the suite first, as in Canada
_SUITE_FIRST = re.compile(r"\d{2,4},[ ]+(?=\d{1,5}(?:[ ]|-\d))")
_CITY_FIRST = re.compile(
    rf"(?P<city>{EU_WORD}(?:\s{EU_WORD})?),\s+(?P<street>(?:calle|paseo|plaza|avenida|Calle|Paseo|Plaza|Avenida)\s+{CONTINENTAL_NAME}\s?{CONTINENTAL_NUMBER})(?!\w)",
    _FLAGS,
)
# a "house number" which is really the end of something else
_NOT_BEFORE = re.compile(
    r"(?:\b(?:Section|Sections|SECTION|Article|ARTICLE|Exhibit|EXHIBIT|Schedule|Clause|Page|page|Rule|Item|Paragraph|"
    r"January|February|March|April|May|June|July|August|September|October|November|December|Act|No\.|Nos\.|Form)\s*|[$€£§]\s?|\d[.,])$"
)
_MONTH_END = re.compile(r"(?:January|February|March|April|May|June|July|August|September|October|November|December) $")
_NOT_A_DATE = re.compile(r"(?:3[2-9]|[4-9]\d|\d{3})(?!\d)")
_MONTH = re.compile(
    r"(?i)\b(?:january|february|march|april|june|july|august|september|october|november|december|(?:jan|feb|aug|sept?|oct|nov|dec)\.)"
)
_LEGAL_FORM = re.compile(
    r"\b(?:Inc|INC|LLC|L\.L\.C|LLP|L\.L\.P|Ltd|LTD|Limited|LIMITED|Corp|CORP|Corporation|CORPORATION|Company|COMPANY|GmbH|AG|"
    r"S\.A|SA|B\.V|BV|N\.V|NV|PLC|plc|L\.P|LP|N\.A|Commission|COMMISSION|Department|Committee|Securities|SECURITIES|Bank|BANK|Trust|TRUST|Attention|Attn|Agreement|AGREEMENT|Section|Article)\b"
)
MAX_PARTS = 9


def _clean(value: str | None) -> str | None:
    return value.strip(" \t\n,;-–—") or None if value else None


def _without_full_stop(end: int, value: str) -> tuple[int, str]:
    """Leave out the full stop that ends the sentence: "France.", but not "U.S.A."."""
    if value.endswith(".") and not re.search(r"\.\s?\w\.$", value):
        return end - 1, value[:-1]
    return end, value


class _Reader:
    """Reads one address from a given position."""

    def __init__(self, text: str) -> None:
        self.text = text

    def _end(self, name: str, position: int) -> int:
        match = _re[name].match(self.text, position)
        return match.end() if match else position

    def _skip(self, position: int) -> int:
        position = self._end("sep", position)
        noise_end = self._end("noise", position)
        return self._end("sep", noise_end) if noise_end > position else position

    def street_part(self, position: int, begun: bool) -> tuple[int, str] | None:
        """Match a line that belongs before the town. Returns its end and its kind."""
        best: tuple[int, str] | None = None
        kinds = ["box", "unit", "number_first", "number_last", "compound", "english"]
        if begun:
            bare = _BARE_UNIT.match(self.text, position)
            if bare:
                return bare.end(), "unit"
        for kind in kinds:
            match = _re[kind].match(self.text, position)
            if match and self._is_street(match.group(), kind) and (best is None or match.end() > best[0]):
                best = (match.end(), kind)
                if kind in ("box", "unit"):
                    break
        if best is None:
            match = _re["building"].match(self.text, position)
            if match and not _LEGAL_FORM.search(match.group()):
                best = (match.end(), "building")
            match = _re["unnumbered"].match(self.text, position)
            if match and not _LEGAL_FORM.search(match.group()) and (best is None or match.end() > best[0]):
                best = (match.end(), "unnumbered")
        return best

    @staticmethod
    def _is_street(value: str, kind: str) -> bool:
        if kind in ("box", "unit"):
            return True
        if re.match(rf"\d+[ ](?:Bank|Trust|Commission)[ ](?:{STREET_WORDS})$", value):
            return True  # "1 Bank Plaza"
        return not _MONTH.search(value) and not _LEGAL_FORM.search(value) and value.count("\n") <= 2

    def tail(self, position: int, strong_only: bool = False) -> tuple[int, dict[str, str | None], str] | None:
        """Match the town line. Returns its end, its parts and the country it implies."""
        for country, pattern in _TAILS:
            match = pattern.match(self.text, position)
            if not match:
                continue
            parts = match.groupdict()
            if country == "" and parts.get("country"):
                if len(parts["city"]) < 3 or self._is_two_lines(parts["city"]):
                    continue  # "L-1449 Luxembourg"
                end, parts["country"] = _without_full_stop(match.end(), parts["country"])
                return end, parts, ""
            if country == "":
                state = _US_TOWN_AFTER_ZIP.match(self.text, match.start("city")) if parts["city"] else None
                if state and state[2] in gazetteer.US_STATES.values() and re.fullmatch(r"\d{5}", parts["postcode"]):
                    # "80241 Thornton CO"
                    parts["city"], parts["region"] = state.groups()
                    return state.end(), parts, "US"
            if country == "" and not self._is_eu_town(parts):
                continue
            if country and self._is_two_lines(parts["city"]):
                continue
            if country == "":
                end, city = self._trim_eu_city(match, parts["city"])
                parts["city"] = city
                return end, parts, country
            return match.end(), parts, country
        if strong_only:
            return None
        match = _US_SHORT.match(self.text, position)
        if match and not self._is_two_lines(match["city"]) and not _STREET_WORD.fullmatch(match["city"]):
            return match.end(), match.groupdict(), "US"
        return None

    @staticmethod
    def _is_two_lines(city: str) -> bool:
        """Tell "New\\nYork", a wrapped name, from "Primrose Street\\nLondon"."""
        if len(city) > 40 or _LEGAL_FORM.search(city):
            return True
        return "\n" in city and fold(" ".join(city.split())) not in gazetteer.cities()

    def _is_eu_town(self, parts: dict[str, str | None]) -> bool:
        city, code = parts["city"], parts["postcode"]
        if city and _ENDS_AS_STREET.search(city.split("\n")[0]):
            return False
        if not city or _MONTH.search(city) or _LEGAL_FORM.search(city.split("\n")[0]):
            return False
        # a bare group of digits may be anything: "2008 Annual Report"
        first = fold(re.split(r"[\s/]", city)[0])
        if re.fullmatch(r"\d{4}", code) and first in gazetteer.common_words() and first not in gazetteer.cities():
            return False
        return not re.fullmatch(r"(?:19|20)\d\d", code) or fold(city) in gazetteer.cities()

    def _trim_eu_city(self, match: re.Match, city: str) -> tuple[int, str]:
        """Cut a country, or a line that belongs to something else, off the end of a town."""
        start = match.start("city")
        country = re.search(rf"\s(?:{COUNTRY})", city)
        if country:
            city = city[: country.start()]
            return start + len(city), city
        cedex = re.search(r"(?i)\s+cedex\b", city)
        if cedex:
            digits = re.match(r"\)?(?:\s\d{1,2}(?!\d))?", self.text[start + cedex.end() :][:5])
            return start + cedex.end() + digits.end(), city[: cedex.start()]
        lines = city.split("\n")
        if len(lines) > 1 and lines[0].strip() and not lines[0].endswith((" am", " de", " del", " la")):
            # "Boadilla del\nMonte" is wrapped, "Paris\nAttention" is not
            city = lines[0]
            return start + len(city), city
        return match.end(), city

    def country(self, position: int) -> tuple[int, str] | None:
        start = self._skip(position)
        if self.text.count("\n", position, start) > 2:
            return None
        match = _re["country"].match(self.text, start)
        if not match:
            return None
        end = match.end()
        value = match.group()
        if "(" in self.text[position:start] and self.text.startswith(")", end):
            return end + 1, value
        return _without_full_stop(end, value)


def _country_code(country: str | None, implied: str) -> str | None:
    if not country:
        return implied or None
    name = fold(re.sub(r"\s+", " ", country)).strip(" (")
    for key in (name, name.removeprefix("the "), name.rstrip(".")):
        if key in gazetteer.countries():
            return gazetteer.countries()[key].country
    if country in gazetteer.alpha_3_codes():
        return gazetteer.alpha_3_codes()[country]
    if name in ("england", "scotland", "wales", "northern ireland"):
        return "GB"
    return implied or None


_TOWN_AND_COUNTRY = re.compile(rf"(?P<city>{EU_WORD}(?:[ ]{EU_WORD}){{0,2}}?),?\s+(?P<country>{COUNTRY})", _FLAGS)


def _town_and_country(reader: _Reader, position: int) -> tuple[int, dict[str, str | None], str] | None:
    """Read "Tel Aviv, Israel", if it is a known town of that country."""
    match = _TOWN_AND_COUNTRY.match(reader.text, position)
    if not match:
        return None
    code = _country_code(match["country"], "")
    if not any(place.country == code for place in gazetteer.cities().get(fold(match["city"]), [])):
        return None
    end, country = _without_full_stop(match.end(), match["country"])
    return end, {"city": match["city"], "country": country}, ""


def _guess_country(city: str, postcode: str | None) -> str:
    """Tell the country of a town line which does not name it: "20121 Milan", "D-80331 München"."""
    prefix = re.match(r"[A-Z]{1,3}(?=\s?[-–])", postcode or "")
    if prefix:
        return _PLATE_CODES.get(prefix[0], prefix[0] if len(prefix[0]) == 2 else "")
    words = re.split(r"[ \n]", re.sub(r"\s\d{1,2}$", "", city))
    for count in range(len(words), 0, -1):
        for place in gazetteer.cities().get(fold(" ".join(words[:count])), []):
            if place.country in _POSTCODE_FIRST:
                return place.country
    return ""


def _read_address(reader: _Reader, start: int) -> PostalAddress | None:
    text, position = reader.text, start
    suite = _SUITE_FIRST.match(text, start)
    if suite:
        address = _read_address(reader, suite.end())
        return address and replace(
            address,
            start=start,
            text=text[start : address.end],
            street=text[start : suite.end()] + (address.street or ""),
        )
    kinds: list[str] = []
    street_end = start
    localities: list[tuple[int, int]] = []
    town: tuple[int, dict[str, str | None], str] | None = None
    country: tuple[int, str] | None = None
    for _ in range(MAX_PARTS):
        if kinds:
            at = reader._skip(position)
            if text.count("\n", position, at) > (8 if not text[position:at].strip(" \n\xa0,") else 4):
                break
            position_next = at
        else:
            position_next = position
        if kinds:
            town = reader.tail(position_next)
            if town:
                break
            if localities or text.count("\n", position, position_next) > 1:
                if all(kind in ("building", "unnumbered") for kind in kinds) and "\n\n" in text[start:position_next]:
                    return None  # a building or a name further up, not the start of this address
        part = reader.street_part(position_next, bool(kinds))
        if part and (
            not localities or part[1] in ("unit", "box", "english", "number_first", "number_last", "compound")
        ):
            before_street = all(kind in ("building", "unnumbered") for kind in kinds)
            position, kind = part
            kinds.append(kind)
            street_end = position
            if localities and before_street:
                return None  # "Cary H. Hall, Hall & Partners, P.O. Box 7": the first line is a name
            localities = []
            continue
        if not kinds:
            break
        country = reader.country(position) if localities or kinds else None
        if country:
            break
        locality = _LOCALITY.match(text, position_next)
        if locality and len(localities) < 3 and not _LEGAL_FORM.search(locality.group()):
            position, name = _without_full_stop(locality.end(), locality.group())
            if name != locality.group() and fold(name) not in gazetteer.cities():
                position = locality.end()  # "St."
            localities.append((locality.start(), position))
            continue
        break
    if not kinds:
        # a weak street needs the whole town line behind it
        for kind in ("weak", "name_number"):
            match = _re[kind].match(text, start)
            if not match or _LEGAL_FORM.search(match.group()) or _MONTH.search(match.group()):
                continue
            at = reader._skip(match.end())
            unit = _re["unit"].match(text, at)
            end = unit.end() if unit else match.end()
            at = reader._skip(end)
            town = reader.tail(at, strong_only=not unit)
            if town and (kind == "weak") == bool(town[1].get("region")):
                kinds, street_end = [kind], end
                break
            town = _town_and_country(reader, at)
            if town:
                kinds, street_end = [kind], end
                break
        if not town:
            return None
    return _finish(reader, start, kinds, street_end, localities, town, country)


def _read_city_first(text: str, start: int) -> PostalAddress | None:
    """Read "Madrid, calle Espalter 6"."""
    match = _CITY_FIRST.match(text, start)
    if not match or not (places := gazetteer.cities().get(fold(match["city"]))):
        return None
    return PostalAddress(
        start, match.end(), match.group(), street=match["street"], city=match["city"], country_code=places[0].country
    )


def _finish(
    reader: _Reader,
    start: int,
    kinds: list[str],
    street_end: int,
    localities: list[tuple[int, int]],
    town: tuple[int, dict[str, str | None], str] | None,
    country: tuple[int, str] | None,
) -> PostalAddress | None:
    text = reader.text
    without_localities = street_end
    has_street = any(kind not in ("unit", "building", "unnumbered") for kind in kinds)
    parts: dict[str, str | None] = {}
    implied = ""
    if town:
        end, parts, implied = town
        if implied == "US" and not parts.get("postcode") and not has_street:
            return None
        if implied == "IE" and not (has_street or {"unnumbered", "building"} & set(kinds) or reader.country(end)):
            return None
        if implied == "" and not parts.get("country") and not (_EUROPEAN_KINDS & set(kinds) or reader.country(end)):
            if fold(" ".join(parts["city"].split())) not in gazetteer.cities():
                return None
        if localities:
            street_end = localities[-1][1]
        if implied == "" and not parts.get("region"):
            province = _PROVINCE.match(text, end)
            if province:
                province_end, name = _without_full_stop(province.end(), province[1])
                if fold(name) in gazetteer.regions():
                    parts["region"], end = name, province_end
        if parts.get("country"):
            islands = re.compile(r",[ \n](?:The |the )?Channel Islands\b").match(text, end)
            end = islands.end() if islands else end
        else:
            country = reader.country(end)
            if country and implied in ("US", "CA", "AU") and _country_code(country[1], implied) != implied:
                country = None  # "Jersey City, NJ 07302 Jersey City"
            if country:
                end = country[0]
                second = reader.country(end)  # "Guernsey GY1 2HL, The Channel Islands"
                if second and "\n" not in text[end : second[0]]:
                    end = second[0]
                code = _CODE_AFTER_COUNTRY.match(text, end)
                if code and not parts.get("postcode"):
                    parts["postcode"], end = code["postcode"], code.end()
    elif country:
        end = country[0]
        if not has_street and len(kinds) < 2 and not (localities and kinds[0] == "unit"):
            return None
        if localities:
            last = localities[-1]
            parts["city"] = text[last[0] : last[1]]
            if len(localities) > 1:
                street_end = localities[-2][1]
        elif fold(country[1]) == "luxembourg":
            parts["city"], country, implied = country[1], None, "LU"
        code = _CODE_AFTER_COUNTRY.match(text, end)
        if code:
            parts["postcode"], end = code["postcode"], code.end()
    elif localities and has_street:
        # "29 Boulevard Haussmann, Paris": the town must be a known one
        for index, (a, b) in enumerate(localities):
            if index and text[a:b] in gazetteer.US_STATES:  # "77 Avenue, Miami\nFlorida"
                end, parts["region"], implied = b, text[a:b], "US"
                parts["city"] = text[slice(*localities[index - 1])]
                street_end = localities[index - 2][1] if index > 1 else street_end
                break
            places = gazetteer.cities().get(fold(re.sub(r"\s+", " ", text[a:b])))
            if text[a:b] in gazetteer.US_STATES:
                return None
            if places and (places[0].population >= 50_000 or {"number_first", "number_last"} & set(kinds)):
                end, parts["city"] = b, text[a:b]
                province = re.compile(r"\s*\(([A-Z]{2})\)").match(text, b)
                if province:
                    parts["region"], end = province[1], province.end()
                street_end = localities[index - 1][1] if index else street_end
                implied = places[0].country
                break
        else:
            return None
    else:
        return None
    if len(localities) > 1 and re.match(r"(?:Co\.|County)\s", parts.get("city") or ""):
        # "Shannon, Co. Clare"
        parts["region"], parts["city"] = parts["city"], text[slice(*localities[-2])]
        street_end = localities[-3][1] if len(localities) > 2 else without_localities
    district = re.fullmatch(r"(?i)(dublin)\s(\d{1,2}W?)", parts.get("city") or "")
    if district:
        parts["city"], parts["postcode"] = district[1], parts.get("postcode") or district[2]
    if parts.get("region") in gazetteer.US_TERRITORIES:
        implied = "PR" if parts["region"] == "Puerto Rico" else "GU"
    if not implied and parts.get("city"):
        implied = _guess_country(parts["city"], parts.get("postcode"))
    country_text = parts.get("country") or (country[1] if country else None)
    return PostalAddress(
        start,
        end,
        text[start:end],
        street=_clean(text[start:street_end]),
        city=_clean(parts.get("city")),
        region=_clean(parts.get("region")),
        postcode=_clean(parts.get("postcode")),
        country=_clean(country_text),
        country_code=_country_code(country_text, implied),
    )


_NEEDS_READING = re.compile(rf"\d|{CONTINENTAL_WORD}\s|{NUMBER_WORD}\s|[{UPPER}]", _FLAGS)


def find_postal_addresses(text: str) -> Generator[PostalAddress]:
    """
    Find postal addresses in a text.

    :param text: the text to search
    :return: addresses in the order of the text, without overlaps; ``text[a.start:a.end] == a.text``
    """
    reader = _Reader(text)
    position = 0
    for match in _START.finditer(text):
        start = match.start()
        before = _NOT_BEFORE.search(text, max(0, start - 14), start)
        # "4 May 900 N. Michigan Avenue": no day and no year
        if start < position or (before and not (_MONTH_END.search(before.group()) and _NOT_A_DATE.match(text, start))):
            continue
        address = _read_city_first(text, start) or _read_address(reader, start)
        if address:
            yield address
            position = address.end
