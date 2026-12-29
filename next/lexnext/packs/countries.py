# ruff: noqa: E501
"""Names of countries and provinces, and which of them a text is about.

The names are common knowledge, written by hand. Codes are ISO 3166, in lower case.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Final

from lexnext.scanning import Scanner

from .homeland import land

__all__ = ["COUNTRY_NAMES", "REGION_TAGS", "country_after", "country_before", "country_of"]

_TABLE: Final = """
ae|United Arab Emirates,UAE,U.A.E.,Dubai,Abu Dhabi|Emirati
af|Afghanistan|Afghan
ag|Antigua and Barbuda|Antiguan
al|Albania|Albanian
am|Armenia|Armenian
ao|Angola|Angolan
ar|Argentina,Argentine Republic|Argentine,Argentinian
at|Austria|Austrian
au|Australia,Commonwealth of Australia|Australian
az|Azerbaijan|Azerbaijani
ba|Bosnia and Herzegovina|Bosnian
bb|Barbados|Barbadian
bd|Bangladesh|Bangladeshi
be|Belgium|Belgian
bf|Burkina Faso|Burkinabe
bg|Bulgaria|Bulgarian
bh|Bahrain|Bahraini
bj|Benin|Beninese
bm|Bermuda|Bermudian
bn|Brunei|Bruneian
bo|Bolivia|Bolivian
br|Brazil|Brazilian
bs|Bahamas|Bahamian
bt|Bhutan|Bhutanese
bw|Botswana|
by|Belarus|Belarusian
bz|Belize|Belizean
ca|Canada|Canadian
ch|Switzerland,Swiss Confederation|Swiss
ci|Ivory Coast|Ivorian
cl|Chile|Chilean
cm|Cameroon|Cameroonian
cn|China,People's Republic of China,PRC|Chinese
co|Colombia|Colombian
cr|Costa Rica|Costa Rican
cu|Cuba|Cuban
cy|Cyprus|Cypriot
cz|Czech Republic,Czechia|Czech
de|Germany,Federal Republic of Germany|German
dk|Denmark|Danish
dm|Commonwealth of Dominica|
do|Dominican Republic|Dominican
dz|Algeria|Algerian
ec|Ecuador|Ecuadorian
ee|Estonia|Estonian
eg|Egypt,Arab Republic of Egypt|Egyptian
er|Eritrea|Eritrean
es|Spain|Spanish
et|Ethiopia|Ethiopian
fi|Finland|Finnish
fj|Fiji|Fijian
fm|Federated States of Micronesia,Micronesia|Micronesian
fr|France,French Republic|French
ga|Gabon|Gabonese
gd|Grenada|Grenadian
ge|Republic of Georgia|Georgian
gg|Guernsey|
gh|Ghana|Ghanaian
gi|Gibraltar|
gm|Gambia|Gambian
gr|Greece,Hellenic Republic|Greek,Hellenic
gt|Guatemala|Guatemalan
gy|Guyana|Guyanese
hk|Hong Kong,Hong Kong SAR|
hn|Honduras|Honduran
hr|Croatia|Croatian
ht|Haiti|Haitian
hu|Hungary|Hungarian
id|Indonesia|Indonesian
ie|Ireland,Republic of Ireland|Irish
il|Israel|Israeli
im|Isle of Man|Manx
in|India|Indian
iq|Iraq|Iraqi
ir|Iran,Islamic Republic of Iran|Iranian
is|Iceland|Icelandic
it|Italy,Italian Republic|Italian
je|Jersey|
jm|Jamaica|Jamaican
jo|Hashemite Kingdom of Jordan|Jordanian
jp|Japan|Japanese
ke|Kenya|Kenyan
kg|Kyrgyzstan,Kyrgyz Republic|Kyrgyz
kh|Cambodia|Cambodian
ki|Kiribati|
kr|Korea,South Korea,Republic of Korea|Korean
kw|Kuwait|Kuwaiti
ky|Cayman Islands|Cayman
kz|Kazakhstan|Kazakh,Kazakhstani
la|Laos,Lao PDR|Lao,Laotian
lb|Lebanon|Lebanese
lc|Saint Lucia,St Lucia,St. Lucia|
lk|Sri Lanka|Sri Lankan
lr|Liberia|Liberian
ls|Lesotho|
lt|Lithuania|Lithuanian
lu|Luxembourg,Grand Duchy of Luxembourg|Luxembourgish
lv|Latvia|Latvian
ly|Libya|Libyan
ma|Morocco|Moroccan
md|Moldova|Moldovan
me|Montenegro|Montenegrin
mg|Madagascar|Malagasy
mh|Marshall Islands,Republic of the Marshall Islands|Marshallese
mk|North Macedonia|Macedonian
mm|Myanmar,Union of Myanmar|Burmese
mn|Mongolia|Mongolian
mr|Mauritania|Mauritanian
mt|Malta|Maltese
mu|Mauritius|Mauritian
mv|Maldives|Maldivian
mw|Malawi|Malawian
mx|Mexico,United Mexican States|Mexican
my|Malaysia|Malaysian
mz|Mozambique|Mozambican
na|Namibia|Namibian
ng|Nigeria,Federal Republic of Nigeria|Nigerian
ni|Nicaragua|Nicaraguan
nl|Netherlands,The Netherlands|Dutch,Netherlands
no|Norway|Norwegian
np|Nepal|Nepalese,Nepali
nr|Nauru|Nauruan
nz|New Zealand,Aotearoa|New Zealand
om|Oman|Omani
pa|Panama|Panamanian
pe|Peru|Peruvian
pg|Papua New Guinea|
ph|Philippines,Republic of the Philippines|Philippine,Filipino
pk|Pakistan|Pakistani
pl|Poland|Polish
pt|Portugal|Portuguese
pw|Palau|Palauan
py|Paraguay|Paraguayan
qa|Qatar|Qatari
ro|Romania|Romanian
rs|Serbia|Serbian
ru|Russia,Russian Federation|Russian
rw|Rwanda|Rwandan
sa|Saudi Arabia|Saudi,Saudi Arabian
sb|Solomon Islands|
sc|Seychelles|Seychellois
se|Sweden|Swedish
sg|Singapore|Singaporean,Singapore
si|Slovenia|Slovenian
sk|Slovakia,Slovak Republic|Slovak
sl|Sierra Leone|Sierra Leonean
sn|Senegal|Senegalese
so|Somalia|Somali
sr|Suriname|Surinamese
ss|South Sudan|South Sudanese
sv|El Salvador|Salvadoran
sz|Eswatini,Swaziland|Swazi
th|Thailand|Thai
tj|Tajikistan|Tajik
tl|Timor-Leste|Timorese
tm|Turkmenistan|Turkmen
tn|Tunisia|Tunisian
to|Tonga|Tongan
tr|Turkey,T\u00fcrkiye|Turkish
tt|Trinidad and Tobago|Trinidadian
tv|Tuvalu|Tuvaluan
tw|Taiwan|Taiwanese
tz|Tanzania,United Republic of Tanzania|Tanzanian
ua|Ukraine|Ukrainian
ug|Uganda|Ugandan
uy|Uruguay|Uruguayan
uz|Uzbekistan|Uzbek
ve|Venezuela|Venezuelan
vg|British Virgin Islands|BVI
vn|Vietnam,Viet Nam|Vietnamese
vu|Vanuatu|
ws|Samoa|Samoan
xk|Kosovo|Kosovan
ye|Yemen|Yemeni
za|South Africa,Republic of South Africa,RSA|South African
zm|Zambia|Zambian
zw|Zimbabwe|Zimbabwean
gb|United Kingdom,UK,U.K.,England,England and Wales,Scotland,Northern Ireland,Great Britain|British,English,Scottish
us|United States,United States of America,USA,U.S.,US|American
au-act|Australian Capital Territory|
au-nsw|New South Wales|
au-nt|Northern Territory|
au-qld|Queensland|
au-sa|South Australia|
au-tas|Tasmania|Tasmanian
au-vic|Victoria|Victorian
au-wa|Western Australia|Western Australian
ca-ab|Alberta|
ca-bc|British Columbia|
ca-mb|Manitoba|
ca-nb|New Brunswick|
ca-nl|Newfoundland and Labrador,Newfoundland|
ca-ns|Nova Scotia|
ca-nt|Northwest Territories|
ca-nu|Nunavut|
ca-on|Ontario|
ca-pe|Prince Edward Island|
ca-qc|Quebec,Qu\u00e9bec|
ca-sk|Saskatchewan|
ca-yt|Yukon|
"""
_AMBIGUOUS: Final = frozenset(
    {"Jersey", "Victoria", "US", "Korea", "Lao", "Thai", "Cayman", "Indian"}
)
"""Names that are too often something else to count as a sign by themselves."""
REGION_TAGS: Final = {
    "Cth": "au", "Commonwealth": "au", "C'th": "au", "NSW": "au-nsw", "Vic": "au-vic", "VIC": "au-vic",
    "Qld": "au-qld", "QLD": "au-qld", "WA": "au-wa", "SA": "au-sa", "Tas": "au-tas", "TAS": "au-tas",
    "ACT": "au-act", "NT": "au-nt", "NZ": "nz", "Ont": "ca-on", "Ontario": "ca-on", "Alberta": "ca-ab",
    "BC": "ca-bc", "Canada": "ca", "Ireland": "ie", "India": "in", "Singapore": "sg", "Malaysia": "my",
    "BVI": "vg", "PNG": "pg", "Ghana": "gh", "Kenya": "ke", "Nigeria": "ng", "Malta": "mt",
}  # fmt: skip
"""What stands in brackets after the title of an act: "(Cth)"."""


def _read() -> tuple[dict[str, str], dict[str, str]]:
    names: dict[str, str] = {}
    adjectives: dict[str, str] = {}
    for line in _TABLE.strip().splitlines():
        code, own, people = line.split("|")
        names.update(dict.fromkeys(filter(None, own.split(",")), code))
        adjectives.update(dict.fromkeys(filter(None, people.split(",")), code))
    return names, adjectives


COUNTRY_NAMES, _ADJECTIVES = _read()
_ALL: Final = {**_ADJECTIVES, **COUNTRY_NAMES}
_LOWER: Final = {name.lower(): code for name, code in _ALL.items()}


def _pattern(names: dict[str, str]) -> str:
    spelled = sorted(names, key=lambda n: (-len(n), n))
    return "|".join(re.escape(n).replace(r"\ ", r"\s{1,3}") for n in spelled)


_NAMES: Final = _pattern(COUNTRY_NAMES)
_WORDS: Final = _pattern(_ALL)
_STATE: Final = (
    r"(?:the\s{1,3})?(?:(?:State|Province|Commonwealth|Territory|Government|Kingdom|(?:[A-Z][a-z]+\s{1,3}){0,3}Republic|"
    r"Laws?|Parliament|Special\s{1,3}Administrative\s{1,3}Region)\s{1,3}of\s{1,3}(?:the\s{1,3})?)?"
)
_BEFORE: Final = re.compile(
    rf"\b(?<!New\s)(?P<name>{_WORDS})(?:['\u2019]s)?\s{{1,3}}(?:the\s{{1,3}})?$"
)
_AFTER: Final = re.compile(
    rf"(?:\s{{0,3}}\([^()\n]{{1,60}}\))?,?\s{{1,3}}(?:(?:as\s{{1,3}})?in\s{{1,3}}force\s{{1,3}})?(?:of|in)\s{{1,3}}{_STATE}(?P<name>{_NAMES})\b"
)
_LAW_OF: Final = Scanner(
    rf"\b(?i:laws?|legislation)\s{{1,3}}(?:in\s{{1,3}}force\s{{1,3}})?(?:of|in)\s{{1,3}}{_STATE}(?P<name>{_NAMES})\b"
    rf"|(?=[A-Z])\b(?P<own>{_WORDS})\s{{1,3}}(?i:law)\s{{1,3}}(?i:governs|applies|shall)\b"
)
_SIGN: Final = Scanner(
    rf"(?=[A-Z])(?<![A-Za-z])(?:(?<!Northern\s)(?<!New\s)(?P<name>{_WORDS}))\b(?!\.\w)"
)
_LONG: Final = 5000
_TRIBES: Final = re.compile(r"\bTrib(?:es?|al)\b")
_TAIWAN: Final = re.compile(r"(?<!People['\u2019]s\s)\bRepublic\s+of\s+China\b")


def _code(name: str) -> str:
    return _LOWER[" ".join(name.split()).lower()]


def country_before(text: str, start: int) -> str | None:
    """Return the code of a country or province named right before a law: "the Danish …"."""
    found = _BEFORE.search(text, max(0, start - 50), start)
    return _code(found["name"]) if found else None


def country_after(text: str, end: int) -> str | None:
    """Return the code of the country named right after a law: "… of the Slovak Republic"."""
    found = _AFTER.match(text, end)
    if found and found["name"] == "China" and _TAIWAN.search(found[0]):
        return "tw"
    return _code(found["name"]) if found else None


@lru_cache(maxsize=4)
def country_of(text: str, locale: str = "") -> str:
    """Return the code of the country or province a document is about, or an empty string.

    The clause on the governing law decides, then the country in the locale, then the
    country that is named most.
    """
    parts = locale.replace("_", "-").split("-")[1:]
    region = next((p.lower() for p in parts if len(p) == 2), "")
    region = "gb" if region == "uk" else region
    laws = Counter(
        _code(m["name"] or m["own"])
        for m in _LAW_OF.finditer(text)
        if m["own"] != "Indian" or not _TRIBES.search(text)
    )
    whole = Counter(code.partition("-")[0] for code in laws.elements())
    if whole:
        first, count = max(whole.items(), key=lambda c: (c[1], c[0] == region, c[0]))
        if count * 2 > whole.total():
            return _province(laws, first)
    named: Counter[str] = Counter()
    for match in _SIGN.finditer(text):
        if match["name"] not in _AMBIGUOUS:
            named[_code(match["name"])] += 1
    if region:
        return _province(named, region)
    home = land(text, locale)
    if home in ("us", "gb"):
        return home
    whole = Counter(code.partition("-")[0] for code in named.elements())
    if not whole:
        return ""
    first, count = max(whole.items(), key=lambda c: (c[1], c[0]))
    if count * 2 <= whole.total() or (count < 2 and len(text) > _LONG):
        return ""
    return _province(named, first)


def _province(counts: Counter[str], country: str) -> str:
    """Return the province where a text names one of them and no other."""
    inside = [code for code in counts if code.startswith(f"{country}-")]
    return inside[0] if len(inside) == 1 and not counts[country] else country
