# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""ISO 4217 currencies and the ways contracts write them.

Codes and minor units follow the ISO 4217 list published by SIX on 2026-09-17. Withdrawn codes
stay readable, because old contracts still use them.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .words import word_set

__all__ = ["CURRENCIES", "Currency", "names_index", "symbols_index"]


@dataclass(frozen=True, slots=True)
class Currency:
    """One currency.

    ``names`` are lower-case singular forms. ``historic`` marks codes no longer in use.
    """

    code: str
    minor_units: int
    names: tuple[str, ...]
    historic: bool = False


# code | minor units | names, most formal first
_ACTIVE = """
AED|2|uae dirham,emirati dirham,united arab emirates dirham
AFN|2|afghani
ALL|2|albanian lek
AMD|2|armenian dram
AOA|2|angolan kwanza
ARS|2|argentine peso,argentinian peso
AUD|2|australian dollar
AWG|2|aruban florin
AZN|2|azerbaijani manat,azerbaijan manat
BAM|2|convertible mark
BBD|2|barbados dollar,barbadian dollar
BDT|2|bangladeshi taka,taka
BHD|3|bahraini dinar
BIF|0|burundi franc
BMD|2|bermudian dollar,bermuda dollar
BND|2|brunei dollar
BOB|2|boliviano
BRL|2|brazilian real
BSD|2|bahamian dollar
BTN|2|ngultrum
BWP|2|botswana pula
BYN|2|belarusian ruble
BZD|2|belize dollar
CAD|2|canadian dollar
CDF|2|congolese franc
CHF|2|swiss franc
CLF|4|unidad de fomento
CLP|0|chilean peso
CNY|2|yuan,renminbi,chinese yuan,yuan renminbi,renminbi yuan,chinese renminbi
COP|2|colombian peso
CRC|2|costa rican colon
CUP|2|cuban peso
CVE|2|cape verde escudo,cabo verde escudo
CZK|2|czech koruna,czech crown
DJF|0|djibouti franc
DKK|2|danish krone,danish crown
DOP|2|dominican peso
DZD|2|algerian dinar
EGP|2|egyptian pound
ERN|2|eritrean nakfa,nakfa
ETB|2|ethiopian birr,birr
EUR|2|euro
FJD|2|fiji dollar,fijian dollar
FKP|2|falkland islands pound
GBP|2|pound sterling,british pound,british pound sterling,uk pound,u.k. pound,uk pound sterling
GEL|2|georgian lari
GHS|2|ghana cedi,ghanaian cedi
GIP|2|gibraltar pound
GMD|2|gambian dalasi,dalasi
GNF|0|guinean franc
GTQ|2|guatemalan quetzal,quetzal
GYD|2|guyana dollar,guyanese dollar
HKD|2|hong kong dollar
HNL|2|honduran lempira,lempira
HTG|2|haitian gourde,gourde
HUF|2|hungarian forint,forint
IDR|2|indonesian rupiah,rupiah
ILS|2|new israeli shekel,israeli shekel,new israeli sheqel,shekel
INR|2|indian rupee
IQD|3|iraqi dinar
IRR|2|iranian rial
ISK|0|icelandic krona,iceland krona
JMD|2|jamaican dollar
JOD|3|jordanian dinar
JPY|0|yen,japanese yen
KES|2|kenyan shilling,kenya shilling
KGS|2|kyrgyzstani som
KHR|2|cambodian riel
KMF|0|comorian franc
KPW|2|north korean won
KRW|0|south korean won,korean won
KWD|3|kuwaiti dinar
KYD|2|cayman islands dollar,cayman dollar
KZT|2|kazakhstani tenge,tenge
LAK|2|lao kip
LBP|2|lebanese pound
LKR|2|sri lankan rupee,sri lanka rupee
LRD|2|liberian dollar
LSL|2|lesotho loti
LYD|3|libyan dinar
MAD|2|moroccan dirham
MDL|2|moldovan leu
MGA|2|malagasy ariary,ariary
MKD|2|macedonian denar
MMK|2|myanmar kyat,kyat
MNT|2|mongolian tugrik,tugrik
MOP|2|macanese pataca,macau pataca,pataca
MRU|2|mauritanian ouguiya,ouguiya
MUR|2|mauritian rupee,mauritius rupee
MVR|2|maldivian rufiyaa,rufiyaa
MWK|2|malawian kwacha,malawi kwacha
MXN|2|mexican peso
MYR|2|malaysian ringgit,ringgit
MZN|2|mozambican metical,mozambique metical
NAD|2|namibian dollar,namibia dollar
NGN|2|nigerian naira,naira
NIO|2|nicaraguan cordoba
NOK|2|norwegian krone,norwegian crown,norwegian kroner
NPR|2|nepalese rupee
NZD|2|new zealand dollar
OMR|3|omani rial,rial omani
PAB|2|panamanian balboa,balboa
PEN|2|peruvian sol,peruvian nuevo sol
PGK|2|papua new guinean kina
PHP|2|philippine peso
PKR|2|pakistani rupee,pakistan rupee
PLN|2|polish zloty,polish złoty,zloty,złoty
PYG|0|paraguayan guarani
QAR|2|qatari riyal,qatari rial
RON|2|romanian leu
RSD|2|serbian dinar
RUB|2|russian ruble,russian rouble,ruble,rouble
RWF|0|rwandan franc,rwanda franc
SAR|2|saudi riyal,saudi arabian riyal
SBD|2|solomon islands dollar
SCR|2|seychellois rupee,seychelles rupee
SDG|2|sudanese pound
SEK|2|swedish krona,swedish crown,swedish kronor
SGD|2|singapore dollar,singaporean dollar
SHP|2|saint helena pound
SLE|2|sierra leonean leone
SOS|2|somali shilling
SRD|2|surinamese dollar,surinam dollar
SSP|2|south sudanese pound
STN|2|são tomé and príncipe dobra
SVC|2|el salvador colon
SYP|2|syrian pound
SZL|2|swazi lilangeni
THB|2|thai baht,baht
TJS|2|tajikistani somoni
TMT|2|turkmenistan manat
TND|3|tunisian dinar
TOP|2|tongan paanga
TRY|2|turkish lira,new turkish lira
TTD|2|trinidad and tobago dollar
TWD|2|new taiwan dollar,taiwan dollar
TZS|2|tanzanian shilling
UAH|2|ukrainian hryvnia,hryvnia
UGX|0|ugandan shilling,uganda shilling
USD|2|us dollar,u.s. dollar,united states dollar,american dollar,united states of america dollar
UYU|2|uruguayan peso
UZS|2|uzbekistani sum
VES|2|venezuelan bolivar
VND|0|vietnamese dong
VUV|0|vanuatu vatu
WST|2|samoan tala
XAF|0|central african cfa franc
XCD|2|east caribbean dollar
XCG|2|caribbean guilder
XDR|0|special drawing right
XOF|0|west african cfa franc,cfa franc
XPF|0|cfp franc
YER|2|yemeni rial
ZAR|2|south african rand,rand
ZMW|2|zambian kwacha
ZWG|2|zimbabwe gold
"""

_HISTORIC = """
ANG|2|netherlands antillean guilder
ATS|2|austrian schilling
BEF|0|belgian franc
BGN|2|bulgarian lev
CYP|2|cyprus pound
DEM|2|deutsche mark,german mark,deutschmark
EEK|2|estonian kroon
ESP|0|spanish peseta,peseta
FIM|2|finnish markka
FRF|2|french franc
GRD|0|greek drachma
HRK|2|croatian kuna
IEP|2|irish pound,irish punt
ITL|0|italian lira
LTL|2|lithuanian litas
LUF|0|luxembourg franc
LVL|2|latvian lats
MTL|2|maltese lira
NLG|2|dutch guilder,netherlands guilder
PTE|0|portuguese escudo
SIT|2|slovenian tolar
SKK|2|slovak koruna
SLL|2|
XEU|2|european currency unit,european unit of account
VEF|2|bolivar fuerte
ZWL|2|zimbabwe dollar
"""

# Pounds that ended before ISO 4217 began, so these codes are common usage and not ISO's.
_BEFORE_ISO = """
AUP|2|australian pound
NZP|2|new zealand pound
"""


def _load() -> dict[str, Currency]:
    table: dict[str, Currency] = {}
    for block, historic in ((_ACTIVE, False), (_HISTORIC, True), (_BEFORE_ISO, True)):
        for line in block.split("\n"):
            if line:
                code, minor, names = line.split("|")
                table[code] = Currency(
                    code, int(minor), tuple(n for n in names.split(",") if n), historic
                )
    return table


CURRENCIES = MappingProxyType(_load())

# A code that is also an English word is trusted only after a number: "500 TRY", never "ALL 50
# employees".
WORD_LIKE_CODES = word_set("ALL TOP CUP TRY MOP LAK PEN GEL BAM COP MAD SOS ANG SIT RON")

# Codes so common in contracts that they are always read as money. Any other code needs a reason,
# because its letters may stand for something else: "SHP2" is a protein and "VES-01" a well.
COMMON_CODES = word_set("USD GBP EUR JPY CNY CHF CAD AUD NZD HKD SGD INR SEK NOK DKK ZAR")

# Abbreviations that are not ISO codes. Spellings are compared exactly.
ALIASES = MappingProxyType(
    {
        "RMB": "CNY",
        "NIS": "ILS",
        "STG": "GBP",
        "UKP": "GBP",
        "NTD": "TWD",
        "CDN": "CAD",
        "CND": "CAD",
        "Rs": "INR",
        "Rs.": "INR",
        "DM": "DEM",
        "ECU": "XEU",
        "ECUs": "XEU",
        "SFr": "CHF",
        "Fr": "CHF",
        "zł": "PLN",
        "Kč": "CZK",
        "RM": "MYR",
        "Dhs": "AED",
        "Dh": "AED",
        "Rp": "IDR",
        "SDR": "XDR",
        "SDRs": "XDR",
        "kr": "",
    }
)

# Letters directly before a "$".
DOLLAR_PREFIXES = MappingProxyType(
    {
        "US": "USD",
        "U.S.": "USD",
        "USD": "USD",
        "C": "CAD",
        "CA": "CAD",
        "CAD": "CAD",
        "CDN": "CAD",
        "Cdn": "CAD",
        "Can": "CAD",
        "A": "AUD",
        "AU": "AUD",
        "AUD": "AUD",
        "NZ": "NZD",
        "NZD": "NZD",
        "HK": "HKD",
        "HKD": "HKD",
        "S": "SGD",
        "SG": "SGD",
        "SGD": "SGD",
        "NT": "TWD",
        "R": "BRL",
        "MX": "MXN",
        "Mex": "MXN",
        "J": "JMD",
        "TT": "TTD",
        "BZ": "BZD",
        "EC": "XCD",
        "N": "NAD",
        "CI": "KYD",
        "Bds": "BBD",
        "FJ": "FJD",
    }
)

# Letters beside a "£" that make it another country's pound: "£A 500" and "£NZ500".
POUND_SUFFIXES = MappingProxyType({"A": "AUP", "NZ": "NZP", "IR": "IEP", "E": "EGP", "STG": "GBP"})

# Letters that belong to a "$" even with a space between: "Can $500".
SPACED_PREFIXES = word_set("US U.S. Can CAN Cdn CDN NZ HK")

# "$" and "¥" are shared by several currencies, so the reader treats them as open until the
# document settles them.
SYMBOLS = MappingProxyType(
    {
        "$": "",
        "＄": "",
        "¥": "",
        "￥": "",
        "€": "EUR",
        "£": "GBP",
        "￡": "GBP",
        "₹": "INR",
        "₨": "",
        "₩": "KRW",
        "₽": "RUB",
        "₺": "TRY",
        "₪": "ILS",
        "₫": "VND",
        "฿": "THB",
        "₦": "NGN",
        "₱": "PHP",
        "₴": "UAH",
        "₡": "CRC",
        "₲": "PYG",
        "₵": "GHS",
        "₸": "KZT",
        "₭": "LAK",
        "₮": "MNT",
        "₼": "AZN",
        "₾": "GEL",
        "֏": "AMD",
        "₣": "FRF",
        "₤": "GBP",
        "₧": "ESP",
    }
)

#: Names shared by several currencies, with the readings to offer. The first is the default.
AMBIGUOUS_NAMES = MappingProxyType(
    {
        "dollar": ("USD", "CAD", "AUD", "NZD", "HKD", "SGD"),
        "pound": ("GBP",),
        "rupee": ("INR", "PKR", "LKR", "NPR"),
        "peso": ("MXN", "ARS", "COP", "CLP", "PHP"),
        "franc": ("CHF", "FRF"),
        "krone": ("NOK", "DKK"),
        "kroner": ("NOK", "DKK"),
        "krona": ("SEK", "ISK"),
        "kronor": ("SEK",),
        "dirham": ("AED", "MAD"),
        "dinar": ("KWD", "BHD", "JOD"),
        "riyal": ("SAR", "QAR"),
        "shilling": ("KES", "TZS", "UGX"),
    }
)

SYMBOL_READINGS = MappingProxyType(
    {
        "$": ("USD", "CAD", "AUD", "NZD", "HKD", "SGD"),
        "¥": ("JPY", "CNY"),
        "₨": ("INR", "PKR", "LKR", "NPR"),
        "kr": ("SEK", "NOK", "DKK"),
    }
)

#: Names for a hundredth of a currency: "one-half cent", "50 pence".
SUBUNITS = MappingProxyType(
    {
        "cent": "dollar",
        "cents": "dollar",
        "¢": "dollar",
        "pence": "pound",
        "penny": "pound",
        "eurocent": "euro",
        "eurocents": "euro",
    }
)

_IRREGULAR = {
    "renminbi",
    "yen",
    "yuan",
    "won",
    "baht",
    "rand",
    "ringgit",
    "kroner",
    "kronor",
    "krona",
    "sol",
}


def _plural(name: str) -> set[str]:
    head, _, last = name.rpartition(" ")
    forms = {name}
    if last not in _IRREGULAR:
        forms.add(f"{name}s")
    if last == "sterling":
        forms.add(name.replace("pound", "pounds"))
    if last == "real":
        forms.add(f"{head} reais")
    if last == "peso":
        forms.add(f"{head} pesos")
    if last in {"rand", "euro", "yen", "ringgit"}:
        forms.add(f"{name}s")
    return {f.strip() for f in forms}


def names_index() -> dict[tuple[str, ...], str]:
    """Return every written name as lower-case words. Ambiguous names map to ``"?name"``."""
    index: dict[tuple[str, ...], str] = {}
    for currency in CURRENCIES.values():
        for name in currency.names:
            for form in _plural(name):
                index[tuple(form.split())] = currency.code
    for name in AMBIGUOUS_NAMES:
        for form in _plural(name):
            index.setdefault(tuple(form.split()), f"?{name}")
    return index


def symbols_index() -> dict[str, str]:
    """Symbols and exact-case abbreviations. Shared ones map to ``"?symbol"``."""
    index = {
        s: code or f"?{s.replace('＄', '$').replace('￥', '¥')}" for s, code in SYMBOLS.items()
    }
    index.update({a: code or f"?{a}" for a, code in ALIASES.items()})
    return index
