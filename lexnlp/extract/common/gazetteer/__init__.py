"""Lists of places, personal names and common words. See ``README.md`` in this folder for their sources."""

import csv
import gzip
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_FOLDER = Path(__file__).parent

COUNTRY, REGION, CITY = "country", "region", "city"


@dataclass(frozen=True, slots=True)
class Place:
    """A country, region or city in the lists."""

    name: str
    kind: str
    country: str  # ISO 3166-1 alpha-2
    region: str = ""  # GeoNames code; for the US the postal abbreviation
    population: int = 0


US_STATES = {
    line[3:]: line[:2]
    for line in """\
AL Alabama|AK Alaska|AZ Arizona|AR Arkansas|CA California|CO Colorado|CT Connecticut|DE Delaware
DC District of Columbia|FL Florida|GA Georgia|HI Hawaii|ID Idaho|IL Illinois|IN Indiana|IA Iowa|KS Kansas
KY Kentucky|LA Louisiana|ME Maine|MD Maryland|MA Massachusetts|MI Michigan|MN Minnesota|MS Mississippi
MO Missouri|MT Montana|NE Nebraska|NV Nevada|NH New Hampshire|NJ New Jersey|NM New Mexico|NY New York
NC North Carolina|ND North Dakota|OH Ohio|OK Oklahoma|OR Oregon|PA Pennsylvania|RI Rhode Island
SC South Carolina|SD South Dakota|TN Tennessee|TX Texas|UT Utah|VT Vermont|VA Virginia|WA Washington
WV West Virginia|WI Wisconsin|WY Wyoming""".replace("\n", "|").split("|")
}
# older abbreviations, still common in addresses
US_STATE_ABBREVIATIONS = {
    "Ala": "AL", "Ariz": "AZ", "Ark": "AR", "Calif": "CA", "Cal": "CA", "Colo": "CO", "Conn": "CT", "Del": "DE",
    "D.C": "DC", "Fla": "FL", "Ga": "GA", "Ill": "IL", "Ind": "IN", "Kan": "KS", "Ky": "KY", "La": "LA", "Mass": "MA",
    "Md": "MD", "Mich": "MI", "Minn": "MN", "Miss": "MS", "Mo": "MO", "Neb": "NE", "Nev": "NV", "N.H": "NH",
    "N.J": "NJ", "N.M": "NM", "N.Y": "NY", "N.C": "NC", "N.D": "ND", "Okla": "OK", "Ore": "OR", "Pa": "PA",
    "R.I": "RI", "S.C": "SC", "S.D": "SD", "Tenn": "TN", "Tex": "TX", "Vt": "VT", "Va": "VA", "Wash": "WA",
    "W.Va": "WV", "Wis": "WI", "Wyo": "WY", "Ca": "CA", "Tx": "TX", "Az": "AZ", "Ct": "CT",
}  # fmt: skip
US_TERRITORIES = {"Puerto Rico": "PR", "Guam": "GU"}
CANADA_PROVINCES = {
    "Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB", "New Brunswick": "NB",
    "Newfoundland and Labrador": "NL", "Newfoundland": "NL", "Nova Scotia": "NS", "Northwest Territories": "NT",
    "Nunavut": "NU", "Ontario": "ON", "Prince Edward Island": "PE", "Quebec": "QC", "Québec": "QC",
    "Saskatchewan": "SK", "Yukon": "YT",
}  # fmt: skip
AUSTRALIA_STATES = {
    "New South Wales": "NSW", "Victoria": "VIC", "Queensland": "QLD", "South Australia": "SA",
    "Western Australia": "WA", "Tasmania": "TAS", "Northern Territory": "NT", "Australian Capital Territory": "ACT",
}  # fmt: skip
UK_NATIONS = ("England", "Scotland", "Wales", "Northern Ireland")
UK_COUNTIES = """\
Bedfordshire|Berkshire|Buckinghamshire|Cambridgeshire|Cheshire|Cornwall|Cumbria|Derbyshire|Devon|Dorset|East Sussex
Essex|Gloucestershire|Greater London|Greater Manchester|Hampshire|Herefordshire|Hertfordshire|Kent|Lancashire
Leicestershire|Lincolnshire|Merseyside|Middlesex|Norfolk|Northamptonshire|Northumberland|Nottinghamshire|Oxfordshire
Shropshire|Somerset|South Yorkshire|Staffordshire|Suffolk|Surrey|Tyne and Wear|Warwickshire|West Midlands|West Sussex
West Yorkshire|North Yorkshire|Yorkshire|Wiltshire|Worcestershire|County Antrim|County Down""".replace("\n", "|").split(
    "|"
)
# other spellings of cities which GeoNames lists under one name only
LOCAL_CITY_NAMES = {
    "Köln": "Cologne", "München": "Munich", "Muenchen": "Munich", "Wien": "Vienna", "Nuremberg": "Nürnberg",
    "Zuerich": "Zürich", "Genève": "Geneva", "Genf": "Geneva", "Basle": "Basel", "Berne": "Bern", "Milano": "Milan",
    "Roma": "Rome", "Torino": "Turin", "Firenze": "Florence", "Venezia": "Venice", "Napoli": "Naples",
    "Genova": "Genoa", "Bruxelles": "Brussels", "Brussel": "Brussels", "Antwerpen": "Antwerp", "Gent": "Ghent",
    "København": "Copenhagen", "Göteborg": "Gothenburg", "Goteborg": "Gothenburg", "Praha": "Prague",
    "Warszawa": "Warsaw", "Lisboa": "Lisbon", "Den Haag": "The Hague", "'s-Gravenhage": "The Hague",
    "Sevilla": "Seville", "Moskva": "Moscow", "Marseilles": "Marseille", "Lyons": "Lyon", "Peking": "Beijing",
    "New York City": "New York", "Saint Louis": "St. Louis", "Saint Paul": "St. Paul",
}  # fmt: skip


def fold(text: str) -> str:
    """Lower-case a name and strip its accents."""
    text = text.replace("’", "'").replace("ß", "ss").replace("ø", "o").replace("Ø", "O").replace("ł", "l")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return text.lower()


def _read(name: str) -> list[str]:
    return gzip.decompress((_FOLDER / name).read_bytes()).decode("utf-8").splitlines()


@cache
def given_names() -> frozenset[str]:
    """Given names, folded."""
    return frozenset(_read("given_names.txt.gz"))


@cache
def family_names() -> frozenset[str]:
    """Family names, folded."""
    return frozenset(_read("family_names.txt.gz"))


@cache
def common_words() -> frozenset[str]:
    """Words which contracts also write in lower case."""
    return frozenset(_read("common_words.txt.gz"))


@cache
def countries() -> dict[str, Place]:
    """Every name and alias of a country, folded, and the country it stands for."""
    found: dict[str, Place] = {}
    with (_FOLDER / "countries.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            place = Place(row["name"], COUNTRY, row["alpha_2"])
            for name in (row["name"], *filter(None, row["aliases"].split(";"))):
                found[fold(name)] = place
    return found


@cache
def alpha_3_codes() -> dict[str, str]:
    """Three-letter country codes, and the two-letter codes they stand for. Codes which are English words are left out."""
    with (_FOLDER / "countries.csv").open(encoding="utf-8", newline="") as f:
        codes = {row["alpha_3"]: row["alpha_2"] for row in csv.DictReader(f)}
    return {code: short for code, short in codes.items() if code not in ("AND", "ARE", "MAR", "PER")}


@cache
def regions() -> dict[str, list[Place]]:
    """Every first-level region, by folded name."""
    found: dict[str, list[Place]] = {}
    codes = {"US": US_STATES, "CA": CANADA_PROVINCES, "AU": AUSTRALIA_STATES}

    def add(name: str, country: str, code: str) -> None:
        places = found.setdefault(fold(name), [])
        if not any(place.country == country for place in places):
            places.append(Place(name, REGION, country, code))

    for country, names in codes.items():
        for name, code in names.items():
            add(name, country, code)
    for name in (*UK_NATIONS, *UK_COUNTIES):
        add(name, "GB", "")
    for line in _read("regions.tsv.gz"):
        name, country, code = line.split("\t")
        add(name, country, code)
    return found


@cache
def cities() -> dict[str, list[Place]]:
    """Every city, by folded name, the largest first."""
    found: dict[str, list[Place]] = {}
    for line in _read("cities.tsv.gz"):
        name, country, region, population = line.split("\t")
        found.setdefault(fold(name), []).append(Place(name, CITY, country, region, int(population)))
    for places in found.values():
        places.sort(key=lambda place: -place.population)
    for local, name in LOCAL_CITY_NAMES.items():
        places = (found.get(fold(name)) or found.get(fold(local)) or [])[:1]
        found.setdefault(fold(local), places)
        found.setdefault(fold(name), places)
    return found
