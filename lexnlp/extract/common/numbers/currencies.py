"""Currency codes, symbols and names in the languages LexNLP reads.

``currency_data`` holds what comes from ISO 4217 and CLDR. This module adds what those sources leave out: the names
contracts use, inflected forms, prefixes such as "HK$", and which of all these are also ordinary words.

All lookups are lower case, except :data:`SYMBOLS` and the codes. Names contain single spaces.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import re
import unicodedata
from collections.abc import Iterable
from decimal import Decimal

from lexnlp.extract.common.numbers.currency_data import (
    ACTIVE_CODES,
    CLDR_NAMES,
    TERRITORY_CURRENCY,
    WITHDRAWN_CODES,
)

#: Not in ISO 4217, but amounts are stated in them. The value is the number of decimal places.
NON_ISO_CODES: dict[str, int] = {"BTC": 8, "ETH": 18}

CURRENCY_CODES: frozenset[str] = frozenset([*ACTIVE_CODES, *WITHDRAWN_CODES, *NON_ISO_CODES])

#: Decimal places. Codes for which ISO 4217 defines none, such as gold (XAU), are left out.
MINOR_UNITS: dict[str, int] = {
    code: places for code, places in {**WITHDRAWN_CODES, **ACTIVE_CODES, **NON_ISO_CODES}.items() if places is not None
}

#: "$" and "¥" are shared by many currencies. These are the defaults; see :data:`REGION_CURRENCY` for "$".
SYMBOLS: dict[str, str] = {
    "$": "USD",
    "＄": "USD",
    "€": "EUR",
    "₠": "EUR",
    "£": "GBP",
    "￡": "GBP",
    "¥": "JPY",
    "￥": "JPY",
    "円": "JPY",
    "元": "CNY",
    "₹": "INR",
    "₨": "INR",
    "₺": "TRY",
    "₽": "RUB",
    "₩": "KRW",
    "￦": "KRW",
    "₪": "ILS",
    "₫": "VND",
    "₱": "PHP",
    "฿": "THB",
    "₦": "NGN",
    "₴": "UAH",
    "₸": "KZT",
    "₡": "CRC",
    "₲": "PYG",
    "₵": "GHS",
    "₮": "MNT",
    "₭": "LAK",
    "₾": "GEL",
    "₼": "AZN",
    "֏": "AMD",
    "৳": "BDT",
    "៛": "KHR",
    "₧": "ESP",
    "₣": "FRF",
    "₯": "GRD",
    "₿": "BTC",
    "Ξ": "ETH",
}

#: Compound prefixes, lower case and without spaces: "HK $ 5" has to be looked up as "hk$".
#: "kr" (Danish, Norwegian, Swedish and Icelandic), "Bs." and "FCFA" are left out, because each is several currencies.
PREFIXES: dict[str, str] = {
    "us$": "USD",
    "u.s.$": "USD",
    "usd$": "USD",
    "u$s": "USD",
    "u$d": "USD",
    "a$": "AUD",
    "au$": "AUD",
    "aud$": "AUD",
    "c$": "CAD",
    "ca$": "CAD",
    "can$": "CAD",
    "cdn$": "CAD",
    "cad$": "CAD",
    "nz$": "NZD",
    "nzd$": "NZD",
    "hk$": "HKD",
    "hkd$": "HKD",
    "s$": "SGD",
    "sg$": "SGD",
    "sgd$": "SGD",
    "nt$": "TWD",
    "ntd$": "TWD",
    "mop$": "MOP",
    "r$": "BRL",
    "mx$": "MXN",
    "mex$": "MXN",
    "mxn$": "MXN",
    "ar$": "ARS",
    "clp$": "CLP",
    "col$": "COP",
    "cop$": "COP",
    "$u": "UYU",
    "rd$": "DOP",
    "ec$": "XCD",
    "j$": "JMD",
    "ja$": "JMD",
    "tt$": "TTD",
    "bds$": "BBD",
    "bz$": "BZD",
    "ci$": "KYD",
    "fj$": "FJD",
    "n$": "NAD",
    "£stg": "GBP",
    "stg£": "GBP",
    "gb£": "GBP",
    "uk£": "GBP",
    "ir£": "IEP",
    "e£": "EGP",
    "cn¥": "CNY",
    "rmb¥": "CNY",
    "rmb": "CNY",
    "jp¥": "JPY",
    "chf": "CHF",
    "sfr": "CHF",
    "sfr.": "CHF",
    "dm": "DEM",
    "rs": "INR",
    "rs.": "INR",
    "rp": "IDR",
    "rp.": "IDR",
    "rm": "MYR",
    "s/": "PEN",
    "s/.": "PEN",
    "dhs": "AED",
    "dhs.": "AED",
    "ksh": "KES",
    "kshs": "KES",
    "kshs.": "KES",
    "ushs": "UGX",
    "tshs": "TZS",
    "skr": "SEK",
    "nkr": "NOK",
    "dkr": "DKK",
    "kč": "CZK",
    "zł": "PLN",
}

#: Prefixes which are safe only when spelled exactly like this. "Rm. 500" is a room, "a $5 fee" is not Australian.
CASED_PREFIXES: dict[str, str] = {
    **{prefix: prefix.upper() for prefix in ("a$", "c$", "s$", "r$", "n$", "j$", "$u", "rm", "dm", "s/", "s/.", "e£")},
    "rp": "Rp",
    "rp.": "Rp.",
}

#: Prefixes that must touch the symbol: "Schedule A $500", "Class C $5".
UNSPACED_PREFIXES: frozenset[str] = frozenset(["a$", "c$", "s$", "r$", "n$", "j$", "$u", "e£"])

# Names that CLDR does not have. Bare names belong to the currency that contracts in the language usually mean.
_NAMES: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "USD": (
            "dollar",
            "dollars",
            "us dollar",
            "us dollars",
            "u.s. dollar",
            "u.s. dollars",
            "u. s. dollar",
            "u. s. dollars",
            "american dollar",
            "american dollars",
            "united states dollar",
            "united states dollars",
            "dollars of the united states",
            "dollars of the united states of america",
        ),
        "EUR": ("euro", "euros"),
        "GBP": (
            "pound",
            "pounds",
            "pound sterling",
            "pounds sterling",
            "sterling",
            "uk pound",
            "uk pounds",
            "u.k. pound",
            "u.k. pounds",
        ),
        "JPY": ("yen", "yens"),
        "CNY": ("yuan", "yuans", "chinese yuans", "renminbi", "chinese renminbi", "renminbi yuan", "yuan renminbi"),
        "INR": ("rupee", "rupees"),
        "CHF": ("swiss francs",),
        "RUB": ("ruble", "rubles", "rouble", "roubles", "russian rouble", "russian roubles"),
        "BRL": ("reais", "brazilian reais", "real", "reals"),
        "KRW": ("won", "korean won"),
        "PLN": ("zloty", "zlotys", "polish zlotys"),
        "RON": ("lei",),
        "BRR": ("brazilian cruzeiro", "brazilian cruzeiros"),
        "SEK": ("swedish kronor", "swedish krone", "swedish crown", "swedish crowns"),
        "NOK": ("norwegian crown", "norwegian crowns"),
        "DKK": ("danish crown", "danish crowns", "danish krones"),
        "CZK": ("czech crown", "czech crowns", "czech koruny"),
        "HUF": ("forint", "forints"),
        "ILS": ("shekel", "shekels", "new israeli shekel", "new israeli shekels", "israeli shekel", "israeli shekels"),
        "THB": ("baht", "bahts"),
        "MYR": ("ringgit", "ringgits"),
        "IDR": ("rupiah", "rupiahs"),
        "VND": ("vietnamese dongs",),
        "ZAR": ("rand", "rands", "south african rands"),
        "NGN": ("naira", "nairas"),
        "TRY": ("turkish liras",),
        "AED": ("emirati dirham", "emirati dirhams", "united arab emirates dirhams"),
        "SAR": ("saudi arabian riyal", "saudi arabian riyals"),
        "QAR": ("qatari rial", "qatari rials"),
        "TWD": ("taiwan dollar", "taiwan dollars", "taiwanese dollar", "taiwanese dollars", "nt dollar", "nt dollars"),
        "HKD": ("hk dollar", "hk dollars"),
        "BMD": ("bermudian dollar", "bermudian dollars", "bermuda dollar", "bermuda dollars"),
        "KYD": ("cayman dollar", "cayman dollars", "cayman islands dollar", "cayman islands dollars"),
        "GYD": ("guyanese dollar", "guyanese dollars", "guyana dollar", "guyana dollars"),
        "ARS": ("argentinian peso", "argentinian pesos"),
        "PEN": ("peruvian nuevo sol", "peruvian nuevos soles", "peruvian soles"),
        "DEM": (
            "deutsche mark",
            "deutsche marks",
            "deutschmark",
            "deutschmarks",
            "deutschemark",
            "deutschemarks",
        ),
        "NLG": ("dutch guilders",),
        "ITL": ("italian lire",),
        "XDR": ("special drawing right", "special drawing rights"),
        "BTC": ("bitcoin", "bitcoins"),
        "ETH": ("ether", "ethers", "ethereum"),
    },
    "de": {
        "USD": (
            "dollar",
            "us dollar",
            "us-dollar",
            "u.s. dollar",
            "u.s.-dollar",
            "amerikanischer dollar",
            "amerikanische dollar",
        ),
        "EUR": ("euro", "euronen"),
        "GBP": ("pfund", "pfund sterling", "englisches pfund", "englische pfund", "britische pfund sterling"),
        "JPY": ("yen",),
        "CNY": ("yuan", "renminbi", "chinesische yuan"),
        "INR": ("rupie", "rupien"),
        "CHF": ("schweizer franken", "schweizerische franken", "franken"),
        "RUB": ("rubel",),
        "KRW": ("koreanischer won", "koreanische won"),
        "PLN": ("zloty", "polnischer zloty", "polnische zloty"),
        "RON": ("lei", "rumänische lei"),
        "BRR": ("brasilianischer cruzeiro", "brasilianische cruzeiros"),
        "HUF": ("forint",),
        "TWD": ("taiwan-dollar",),
        "TRY": ("türkische lira", "türkische lire"),
        "DEM": ("mark", "d-mark", "deutsche mark"),
        "ATS": ("schilling",),
        "NLG": ("holländischer gulden", "holländische gulden"),
        "XOF": ("cfa-franc bceao", "cfa-francs bceao", "cfa-franc (bceao)", "cfa-francs (bceao)"),
        "XAF": ("cfa-franc beac", "cfa-francs beac", "cfa-franc (beac)", "cfa-francs (beac)"),
        "XDR": ("sonderziehungsrecht", "sonderziehungsrechte"),
        "BTC": ("bitcoin", "bitcoins"),
        "ETH": ("ether", "ethereum"),
    },
    "es": {
        "USD": (
            "dólar",
            "dólares",
            "dólar americano",
            "dólares americanos",
            "dólar norteamericano",
            "dólares norteamericanos",
            "dólar de los estados unidos",
            "dólares de los estados unidos",
            "dólares de los estados unidos de américa",
            "dólares de estados unidos",
            "dólares de estados unidos de américa",
            "dólares usa",
        ),
        "EUR": ("euro", "euros"),
        "GBP": ("libra", "libras", "libra británica", "libras británicas"),
        "JPY": ("yen", "yenes"),
        "CNY": ("yuan", "yuanes", "renminbi", "yuan chino", "yuanes chinos"),
        "INR": ("rupia", "rupias"),
        "CHF": ("franco suizo", "francos suizos"),
        "RUB": ("rublo", "rublos"),
        "BRL": ("real", "reales"),
        "MXN": ("peso m.n.", "pesos m.n."),
        "PEN": ("sol", "soles", "nuevo sol", "nuevos soles", "nuevos soles peruanos"),
        "PYG": ("guaraní", "guaraníes"),
        "GTQ": ("quetzal", "quetzales"),
        "HNL": ("lempira", "lempiras"),
        "NIO": ("córdoba", "córdobas"),
        "PAB": ("balboa", "balboas"),
        "VES": ("bolívar", "bolívares", "bolívar digital", "bolívares digitales"),
        "VEF": ("bolívar fuerte", "bolívares fuertes"),
        "CLF": ("unidad de fomento", "unidades de fomento"),
        "MXV": ("unidad de inversión", "unidades de inversión"),
        "ESP": ("peseta", "pesetas"),
        "PLN": ("zloty", "zlotys", "zloty polaco", "zlotys polacos"),
        "RON": ("lei",),
        "BRR": ("cruceiro brasileño", "cruceiros brasileños"),
        "HKD": ("dólar de hong kong", "dólares de hong kong"),
        "SGD": ("dólar de singapur", "dólares de singapur"),
        "XDR": ("derecho especial de giro", "derechos especiales de giro"),
        "BTC": ("bitcoin", "bitcoins"),
        "ETH": ("ether", "ethereum"),
    },
    "pt": {
        "USD": (
            "dólar",
            "dólares",
            "dólar norte-americano",
            "dólares norte-americanos",
            "dólar norteamericano",
            "dólares norteamericanos",
            "dólar estadunidense",
            "dólares estadunidenses",
            "dólares dos estados unidos da américa",
            "dólares dos eua",
        ),
        "EUR": ("euro", "euros"),
        "GBP": ("libra", "libras", "libra britânica", "libras britânicas"),
        "JPY": ("iene", "ienes", "yen", "yens"),
        "CNY": ("yuan", "yuans", "iuan", "iuans", "iuanes", "renminbi"),
        "INR": ("rupia", "rupias"),
        "CHF": ("franco suíço", "francos suíços"),
        "RUB": ("rublo", "rublos"),
        "BRL": ("real", "reais"),
        "BRR": (
            "cruzeiro real",
            "cruzeiros reais",
            "cruzeiro",
            "cruzeiros",
            "cruzeiro brasileiro",
            "cruzeiros brasileiros",
        ),
        "BRC": ("cruzado", "cruzados"),
        "BRN": ("cruzado novo", "cruzados novos"),
        "AOA": ("kwanza", "kwanzas"),
        "MZN": ("metical", "meticais"),
        "MOP": ("pataca", "patacas"),
        "PTE": ("escudo", "escudos"),
        "CAD": ("dólar do canadá", "dólares do canadá"),
        "SGD": ("dólar de singapura", "dólares de singapura"),
        "XDR": ("direito de saque especial", "direitos de saque especiais", "direitos especiais de saque"),
        "BTC": ("bitcoin", "bitcoins"),
        "ETH": ("ether", "ethereum"),
    },
}

# Nouns shared by the currencies of several countries -> the noun as it stands in the CLDR names
_SHARED_NOUNS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "dollar": ("dollar", "dollars"),
        "peso": ("peso", "pesos"),
        "franc": ("franc", "francs"),
        "pound": ("pound", "pounds"),
        "rupee": ("rupee", "rupees"),
        "dinar": ("dinar", "dinars"),
        "dirham": ("dirham", "dirhams"),
        "riyal": ("riyal", "riyals", "rial", "rials"),
        "shilling": ("shilling", "shillings"),
        "krone": ("krone", "kroner", "krona", "kronor", "króna", "krónur", "koruna", "crown", "crowns"),
        "cfa": ("cfa franc", "cfa francs"),
        "lira": ("lira", "liras"),
    },
    "de": {
        "dollar": ("dollar", "dollars"),
        "peso": ("peso", "pesos"),
        "franc": ("franc", "francs", "franken"),
        "pound": ("pfund",),
        "rupee": ("rupie", "rupien"),
        "dinar": ("dinar", "dinare"),
        "dirham": ("dirham",),
        "riyal": ("rial", "riyal", "rials"),
        "shilling": ("schilling",),
        "krone": ("krone", "kronen"),
        "cfa": ("cfa-franc", "cfa-francs"),
        "lira": ("lira", "lire"),
    },
    "es": {
        "dollar": ("dólar", "dólares"),
        "peso": ("peso", "pesos"),
        "franc": ("franco", "francos"),
        "pound": ("libra", "libras"),
        "colón": ("colón", "colones"),
        "rupee": ("rupia", "rupias"),
        "dinar": ("dinar", "dinares"),
        "dirham": ("dírham", "dírhams"),
        "riyal": ("rial", "riales"),
        "krone": ("corona", "coronas"),
        "cfa": ("franco cfa", "francos cfa"),
        "lira": ("lira", "liras"),
    },
    "pt": {
        "dollar": ("dólar", "dólares"),
        "peso": ("peso", "pesos"),
        "franc": ("franco", "francos"),
        "pound": ("libra", "libras"),
        "rupee": ("rupia", "rupias"),
        "dinar": ("dinar", "dinares"),
        "dirham": ("dirham", "dirhams"),
        "riyal": ("rial", "riais", "riyal"),
        "escudo": ("escudo", "escudos"),
        "krone": ("coroa", "coroas"),
        "cfa": ("franco cfa", "francos cfa"),
        "lira": ("lira", "liras"),
    },
}


def _without_accents(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c))


_GERMAN_ADJECTIVE_RE = re.compile(r"(.*(?:isch|neu|deutsch))(?:e|er|es)")


def _inflect_german(name: str) -> Iterable[str]:
    """Yield the forms of "kanadischer dollar" in every case: "kanadischen dollar", "kanadische dollars", ..."""
    *adjectives, noun = name.split(" ")
    stems = [_GERMAN_ADJECTIVE_RE.fullmatch(word) for word in adjectives]
    nouns = {noun}
    if noun.endswith("pfund"):
        nouns.update([f"{noun}e", f"{noun}es", f"{noun}s", f"{noun}en"])
    elif noun.endswith(("krone", "rupie", "drachme")):
        nouns.add(f"{noun}n")
    elif noun.endswith("recht"):
        nouns.update([f"{noun}e", f"{noun}s", f"{noun}en"])
    elif not noun.endswith(("s", "n", "e")):
        nouns.add(f"{noun}s")
    endings = ("e", "en", "er", "es", "em") if any(stems) else ("",)
    for ending in endings:
        words = [stem.group(1) + ending if stem else word for stem, word in zip(stems, adjectives, strict=True)]
        for form in nouns:
            yield " ".join([*words, form])


def _variants(language: str, name: str) -> Iterable[str]:
    forms = [name, *_inflect_german(name)] if language == "de" else [name]
    for form in forms:
        yield form
        if language == "de":
            yield form.replace("-", " ")
        else:
            yield _without_accents(form)  # frequent in scanned text


def _build_names(language: str) -> dict[str, str]:
    names: dict[str, str] = {}
    # Names chosen here come first. An active currency keeps its name against a withdrawn one (Turkish lira).
    own = [(code, name) for code, values in _NAMES[language].items() for name in values]
    cldr = [
        (code, name)
        for codes in (ACTIVE_CODES, WITHDRAWN_CODES)
        for code in codes
        for name in CLDR_NAMES[language].get(code, ())
    ]
    unclear = _SHARED_NOUNS[language]["cfa"]  # CLDR tells the two CFA francs apart in brackets only
    for code, name in [*own, *cldr]:
        if name in unclear:
            continue
        for form in _variants(language, name):
            if form not in names:
                names[form] = code
    return names


#: Language -> name -> code. Accented and unaccented spellings are both included, except in German.
NAMES: dict[str, dict[str, str]] = {language: _build_names(language) for language in _NAMES}


def _build_shared_names(language: str) -> dict[str, frozenset[str]]:
    shared: dict[str, frozenset[str]] = {}
    for nouns in _SHARED_NOUNS[language].values():
        word_re = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, nouns))})(?!\w)")
        codes = frozenset(
            code for code in ACTIVE_CODES if any(word_re.search(name) for name in CLDR_NAMES[language].get(code, ()))
        )
        for noun in nouns:
            for form in _variants(language, noun):
                shared[form] = codes
    return shared


#: Language -> bare name -> the currencies it can mean. If the currency of the region (:data:`TERRITORY_CURRENCY`) is one
#: of them, it is meant: "pesos" in Chile. Otherwise :data:`NAMES` has the usual meaning, if there is one: "pesos" alone
#: has none, "dollars" are US dollars.
SHARED_NAMES: dict[str, dict[str, frozenset[str]]] = {language: _build_shared_names(language) for language in _NAMES}

_CENT = Decimal("0.01")

#: Language -> name of a hundredth -> (code, or None for "a hundredth of the currency in use", fraction)
MINOR_NAMES: dict[str, dict[str, tuple[str | None, Decimal]]] = {
    "en": {
        "cent": (None, _CENT),
        "cents": (None, _CENT),
        "us cent": ("USD", _CENT),
        "us cents": ("USD", _CENT),
        "u.s. cent": ("USD", _CENT),
        "u.s. cents": ("USD", _CENT),
        "euro cent": ("EUR", _CENT),
        "euro cents": ("EUR", _CENT),
        "eurocent": ("EUR", _CENT),
        "eurocents": ("EUR", _CENT),
        "penny": (None, _CENT),
        "pennies": (None, _CENT),
        "pence": ("GBP", _CENT),
        "pence sterling": ("GBP", _CENT),
        "paisa": ("INR", _CENT),
        "paise": ("INR", _CENT),
        "kopeck": ("RUB", _CENT),
        "kopecks": ("RUB", _CENT),
        "centavo": (None, _CENT),
        "centavos": (None, _CENT),
    },
    "de": {
        "cent": (None, _CENT),
        "cents": (None, _CENT),
        "eurocent": ("EUR", _CENT),
        "euro-cent": ("EUR", _CENT),
        "us-cent": ("USD", _CENT),
        "us-cents": ("USD", _CENT),
        "rappen": ("CHF", _CENT),
        "pfennig": ("DEM", _CENT),
        "pfennige": ("DEM", _CENT),
        "groschen": ("ATS", _CENT),
        "pence": ("GBP", _CENT),
    },
    "es": {
        "céntimo": (None, _CENT),
        "centimo": (None, _CENT),
        "céntimos": (None, _CENT),
        "centimos": (None, _CENT),
        "céntimo de euro": ("EUR", _CENT),
        "centimo de euro": ("EUR", _CENT),
        "céntimos de euro": ("EUR", _CENT),
        "centimos de euro": ("EUR", _CENT),
        "centavo": (None, _CENT),
        "centavos": (None, _CENT),
        "centavo de dólar": ("USD", _CENT),
        "centavo de dolar": ("USD", _CENT),
        "centavos de dólar": ("USD", _CENT),
        "centavos de dolar": ("USD", _CENT),
        "peniques": ("GBP", _CENT),
    },
    "pt": {
        "centavo": (None, _CENT),
        "centavos": (None, _CENT),
        "centavo de real": ("BRL", _CENT),
        "centavos de real": ("BRL", _CENT),
        "centavos de dólar": ("USD", _CENT),
        "centavos de dolar": ("USD", _CENT),
        "cêntimo": (None, _CENT),
        "centimo": (None, _CENT),
        "cêntimos": (None, _CENT),
        "centimos": (None, _CENT),
        "cêntimos de euro": ("EUR", _CENT),
        "centimos de euro": ("EUR", _CENT),
    },
}

#: Symbols of a hundredth, written after the number: "50¢"
MINOR_SYMBOLS: dict[str, tuple[str | None, Decimal]] = {"¢": (None, _CENT), "￠": (None, _CENT)}

#: Codes that are also words or abbreviations written in capitals in contracts and filings: "ALL 5 UNITS", "TRY 3
#: TIMES", "MDL 2741" (multidistrict litigation), "CVE 2021", "MGA" (managing general agent), "PTE LTD", "SAR" (stock
#: appreciation right), "ARS" (auction rate security). Accept them only with more evidence, such as a grouped or
#: decimal number, a magnitude, or the same code elsewhere in the document.
AMBIGUOUS_CODES: frozenset[str] = frozenset(
    """
    ALL AMD AFN ANG AOA ARS ATS AWG BAM BEF BIF BMD BND BOB BOV BRC BRE BSD BTN CDF CHE CHW COP COU CRC CUC CUP CVE CYP
    DEM DOP ERN ESP ETB ETH FIM GEL GHC GHS GIP GMD IEP ILS ITL JOD LAK LRD LSL LTL LYD MAD MDL MGA MMK MNT MOP MRO MRU
    MTL MUR MVR MXP NAD NIO NPR OMR PAB PEN PGK PHP PTE ROL RON SAR SBD SCR SIT SLE SLL SOS SRD SSP STD STN SVC TMT
    TND TOP TRL TRY USN UYI VEB VED VES WST XAD XAG XAU XBA XBB XBC XBD XCD XCG XPD XPT XSU XUA
    """.split()  # noqa: SIM905
)

#: Names that also mean something else next to a number: weights ("5,000 pounds"), verbs ("won 3 awards"), adjectives.
AMBIGUOUS_NAMES: dict[str, frozenset[str]] = {
    "en": frozenset(
        ["pound", "pounds", "real", "reals", "won", "rand", "crown", "crowns", "ether", "krone", "sterling", "lei"]
    ),
    "de": frozenset(["pfund", "pfunde", "pfunden", "pfunds", "pfundes", "mark", "marks", "krone", "kronen", "ether"]),
    "es": frozenset(
        [
            *("libra", "libras", "real", "reales", "sol", "soles", "corona", "coronas", "peso", "franco", "francos"),
            *("córdoba", "cordoba", "bolívar", "bolivar", "balboa", "colón", "colon", "guaraní", "guarani", "quetzal"),
            *("unidad de inversión", "unidades de inversión", "unidad de inversion", "unidades de inversion", "ether"),
        ]
    ),
    "pt": frozenset(
        ["libra", "libras", "real", "coroa", "coroas", "peso", "franco", "francos", "escudo", "escudos", "cruzado"]
        + ["cruzados", "ether"]
    ),
}

# Currencies that are written with a bare "$" at home
_DOLLAR_SIGN_CODES = frozenset(
    """
    USD CAD AUD NZD HKD SGD TWD BBD BMD BND BSD BZD FJD GYD JMD KYD LRD NAD SBD SRD TTD XCD
    ARS CLP COP CUP DOP MXN UYU
    """.split()  # noqa: SIM905
)

#: Region -> currency of a bare "$", where the region uses one: "$ 5,000" is Mexican pesos in Mexico.
REGION_CURRENCY: dict[str, str] = {
    region: code for region, code in TERRITORY_CURRENCY.items() if code in _DOLLAR_SIGN_CODES
}

__all__ = [
    "AMBIGUOUS_CODES",
    "AMBIGUOUS_NAMES",
    "CASED_PREFIXES",
    "CURRENCY_CODES",
    "MINOR_NAMES",
    "MINOR_SYMBOLS",
    "MINOR_UNITS",
    "NAMES",
    "NON_ISO_CODES",
    "PREFIXES",
    "REGION_CURRENCY",
    "SHARED_NAMES",
    "SYMBOLS",
    "TERRITORY_CURRENCY",
]
