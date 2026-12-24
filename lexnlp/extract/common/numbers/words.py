"""How each language writes numbers: number words, scales, fractions and separators.

The reader in ``reader`` is the same for every language. Adding a language means adding a :class:`NumberLanguage` here.
Words are looked up in lower case. Accents are optional, because scanned text often loses them.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from functools import cached_property

import regex as re


def without_accents(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def _accent_free(words: dict) -> dict:
    return {**{without_accents(word): value for word, value in words.items()}, **words}


@dataclass(frozen=True)
class NumberLanguage:
    code: str
    #: Words that are added up: "seven", "seventeen", "seventy", "setecientos"
    small: dict[str, int]
    #: Words that multiply by a hundred: "hundred"
    hundreds: frozenset[str]
    #: Words that multiply everything before them: "thousand", "millones"
    scales: dict[str, int]
    #: Short scales, which only count right behind digits: "5 mm", "2 Mrd."
    short_scales: dict[str, int]
    #: "a" in "a hundred", "a half"
    articles: frozenset[str]
    #: Words that join parts of one number: "two hundred and five"
    joiners: frozenset[str]
    #: "one half", "una mitad"
    halves: frozenset[str]
    #: Denominator -> value. The numerator comes first: "three quarters"
    denominators: dict[str, int]
    #: "ninety-seven point five"
    points: frozenset[str]
    #: "." or ","
    decimal: str
    #: Whether a plain space can separate thousands: "25 200 EUR"
    space_groups: bool = True
    #: Words that stand for a whole number with a fraction: "anderthalb"
    mixed: dict[str, Decimal] = field(default_factory=dict)
    #: Splits compound words: "zweihundertfünfzigtausend"
    compound: re.Pattern | None = None

    @cached_property
    def _starters(self) -> frozenset[str]:
        return frozenset().union(
            self.small, self.hundreds, self.scales, self.mixed, self.articles, self.halves, self.denominators
        )

    def starts_number(self, word: str) -> bool:
        return word in self._starters


def _numbered(words: str, start: int = 0, step: int = 1) -> dict[str, int]:
    return {word: start + step * index for index, word in enumerate(words.split())}


def _all(words: Iterable[str]) -> frozenset[str]:
    return frozenset(words) | frozenset(without_accents(word) for word in words)


_EN_ORDINALS = {
    "third": 3,
    "fourth": 4,
    "quarter": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "fifteenth": 15,
    "sixteenth": 16,
    "twentieth": 20,
    "thirtieth": 30,
    "hundredth": 100,
    "thousandth": 1000,
}

ENGLISH = NumberLanguage(
    code="en",
    small={
        **_numbered("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"),
        **_numbered("sixteen seventeen eighteen nineteen", 16),
        **_numbered("twenty thirty forty fifty sixty seventy eighty ninety", 20, 10),
        "fourty": 40,
    },
    hundreds=frozenset(["hundred"]),
    scales={
        "thousand": 10**3,
        "million": 10**6,
        "billion": 10**9,
        "trillion": 10**12,
        "lakh": 10**5,
        "lakhs": 10**5,
        "lac": 10**5,
        "lacs": 10**5,
        "crore": 10**7,
        "crores": 10**7,
    },
    short_scales={
        "k": 10**3,
        "m": 10**6,
        "mm": 10**6,
        "mn": 10**6,
        "mln": 10**6,
        "mil": 10**6,
        "mill": 10**6,
        "millions": 10**6,
        "b": 10**9,
        "bn": 10**9,
        "bil": 10**9,
        "bln": 10**9,
        "billions": 10**9,
        "tn": 10**12,
        "trn": 10**12,
        "trill": 10**12,
        "cr": 10**7,
    },
    articles=frozenset(["a", "an"]),
    joiners=frozenset(["and"]),
    halves=frozenset(["half", "halves"]),
    denominators={**_EN_ORDINALS, **{f"{word}s": value for word, value in _EN_ORDINALS.items()}},
    points=frozenset(["point"]),
    decimal=".",
    space_groups=False,
)

_DE_SMALL = {
    **_numbered("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn"),
    **_numbered("sechzehn siebzehn achtzehn neunzehn", 16),
    **_numbered("zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig", 20, 10),
    **dict.fromkeys(["ein", "eine", "einen", "einem", "einer", "eines"], 1),
    "dreissig": 30,
    "zwo": 2,
}
_DE_SMALL.update(
    {word.replace("ü", "ue").replace("ö", "oe"): n for word, n in _DE_SMALL.items() if "ü" in word or "ö" in word}
)
_DE_SCALES = {
    "tausend": 10**3,
    "million": 10**6,
    "millionen": 10**6,
    "milliarde": 10**9,
    "milliarden": 10**9,
    "billion": 10**12,
    "billionen": 10**12,
}
_DE_DENOMINATORS = {
    "drittel": 3,
    "viertel": 4,
    "fünftel": 5,
    "sechstel": 6,
    "siebtel": 7,
    "achtel": 8,
    "neuntel": 9,
    "zehntel": 10,
    "zwölftel": 12,
    "zwanzigstel": 20,
    "hundertstel": 100,
    "tausendstel": 1000,
}
_DE_PARTS = sorted(
    [*_DE_SMALL, *_DE_SCALES, *_DE_DENOMINATORS, "hundert", "einhalb", "halb", "und"], key=len, reverse=True
)

_DE_MIXED = {"anderthalb": Decimal("1.5"), "eineinhalb": Decimal("1.5"), "zweieinhalb": Decimal("2.5")}
for _word, _value in {"ein": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6}.items():
    # "eineinviertel", "zweidreiviertel"
    _DE_MIXED[f"{_word}einviertel"] = _value + Decimal("0.25")
    _DE_MIXED[f"{_word}dreiviertel"] = _value + Decimal("0.75")

GERMAN = NumberLanguage(
    code="de",
    small=_DE_SMALL,
    hundreds=frozenset(["hundert"]),
    scales=_DE_SCALES,
    short_scales={
        "tsd": 10**3,
        "tds": 10**3,
        "k": 10**3,
        "t€": 10**3,
        "mio": 10**6,
        "mill": 10**6,
        "mrd": 10**9,
        "mia": 10**9,
        "bio": 10**12,
    },
    articles=frozenset(),
    joiners=frozenset(["und"]),
    halves=frozenset(["halb", "halbe", "halben", "halber", "halbes", "einhalb"]),
    denominators={**_DE_DENOMINATORS, **{f"{word}n": value for word, value in _DE_DENOMINATORS.items()}},
    points=frozenset(["komma"]),
    decimal=",",
    mixed=_DE_MIXED,
    compound=re.compile(rf"(?:({'|'.join(_DE_PARTS)}))+"),
)

_ES_TEENS = "diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós"
SPANISH = NumberLanguage(
    code="es",
    small=_accent_free(
        {
            **_numbered("cero uno dos tres cuatro cinco seis siete ocho nueve"),
            **_numbered(_ES_TEENS, 10),
            **_numbered("veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve", 23),
            **_numbered("treinta cuarenta cincuenta sesenta setenta ochenta noventa", 30, 10),
            **_numbered("cien doscientos trescientos cuatrocientos quinientos seiscientos", 100, 100),
            **_numbered("setecientos ochocientos novecientos", 700, 100),
            **_numbered("doscientas trescientas cuatrocientas quinientas seiscientas", 200, 100),
            **_numbered("setecientas ochocientas novecientas", 700, 100),
            "un": 1,
            "una": 1,
            "ciento": 100,
            "veintiún": 21,
            "veintiuna": 21,
        }
    ),
    hundreds=frozenset(),
    scales=_accent_free({"mil": 10**3, "millón": 10**6, "millones": 10**6, "billón": 10**12, "billones": 10**12}),
    short_scales={"mdp": 10**6, "mill": 10**6, "mills": 10**6, "mm": 10**6, "mn": 10**6, "mdd": 10**6, "m": 10**6},
    articles=frozenset(),
    joiners=frozenset(["y", "e"]),
    halves=_all(["medio", "media"]),
    denominators=_accent_free(
        {
            "tercio": 3,
            "tercios": 3,
            "cuarto": 4,
            "cuartos": 4,
            "quinto": 5,
            "quintos": 5,
            "sexto": 6,
            "sextos": 6,
            "octavo": 8,
            "octavos": 8,
            "décimo": 10,
            "décimos": 10,
            "centésimo": 100,
            "centésimos": 100,
            "milésimo": 1000,
            "milésimos": 1000,
        }
    ),
    points=frozenset(["punto", "coma"]),
    decimal=",",
)

PORTUGUESE = NumberLanguage(
    code="pt",
    small=_accent_free(
        {
            **_numbered("zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze"),
            **_numbered("dezesseis dezessete dezoito dezenove", 16),
            **_numbered("dezasseis dezassete dezoito dezanove", 16),
            **_numbered("vinte trinta quarenta cinquenta sessenta setenta oitenta noventa", 20, 10),
            **_numbered("cem duzentos trezentos quatrocentos quinhentos seiscentos", 100, 100),
            **_numbered("setecentos oitocentos novecentos", 700, 100),
            **_numbered("duzentas trezentas quatrocentas quinhentas seiscentas", 200, 100),
            **_numbered("setecentas oitocentas novecentas", 700, 100),
            "uma": 1,
            "duas": 2,
            "quatorze": 14,
            "cinqüenta": 50,
            "cincoenta": 50,
            "cento": 100,
        }
    ),
    hundreds=frozenset(),
    scales=_accent_free(
        {
            "mil": 10**3,
            "milhão": 10**6,
            "milhões": 10**6,
            "bilhão": 10**9,
            "bilhões": 10**9,
            "bilião": 10**12,
            "biliões": 10**12,
            "trilhão": 10**12,
            "trilhões": 10**12,
        }
    ),
    short_scales={"mi": 10**6, "mm": 10**6, "bi": 10**9, "tri": 10**12, "k": 10**3},
    articles=frozenset(),
    joiners=frozenset(["e"]),
    halves=_all(["meio", "meia"]),
    denominators=_accent_free(
        {
            "terço": 3,
            "terços": 3,
            "quarto": 4,
            "quartos": 4,
            "quinto": 5,
            "quintos": 5,
            "sexto": 6,
            "sextos": 6,
            "oitavo": 8,
            "oitavos": 8,
            "décimo": 10,
            "décimos": 10,
            "centésimo": 100,
            "centésimos": 100,
            "milésimo": 1000,
            "milésimos": 1000,
        }
    ),
    points=_all(["vírgula", "ponto"]),
    decimal=",",
)

LANGUAGES: dict[str, NumberLanguage] = {language.code: language for language in (ENGLISH, GERMAN, SPANISH, PORTUGUESE)}
_EN_COUNTING = {
    "first": 1,
    "second": 2,
    **{word: value for word, value in _EN_ORDINALS.items() if word != "quarter" and value < 100},
    **_numbered("thirteenth fourteenth", 13),
    **_numbered("seventeenth eighteenth nineteenth", 17),
    **_numbered("fortieth fiftieth sixtieth seventieth eightieth ninetieth", 40, 10),
}
_DE_ENDINGS = ("e", "en", "er", "es", "em")
_DE_COUNTING = {
    stem + ending: value
    for stem, value in {
        **{"erst": 1, "zweit": 2, "dritt": 3, "viert": 4, "fünft": 5, "sechst": 6, "siebt": 7, "siebent": 7},
        **{"acht": 8, "neunt": 9, "zehnt": 10, "elft": 11, "zwölft": 12},
        **{f"{word}t": value for word, value in _DE_SMALL.items() if 13 <= value < 20},
        **{f"{word}st": value for word, value in _DE_SMALL.items() if value >= 20},
    }.items()
    for ending in _DE_ENDINGS
}
_DE_COUNTING_SCALES = {
    f"{stem}st{ending}": value
    for stem, value in {"tausend": 10**3, "million": 10**6, "milliard": 10**9, "billion": 10**12}.items()
    for ending in _DE_ENDINGS
}
_DE_COUNTING_HUNDREDS = frozenset(f"hundertst{ending}" for ending in _DE_ENDINGS)

#: For lists of all numbers of a text, which have "first", "twenty-fifth" and "a dozen" as well
WITH_ORDINALS: dict[str, NumberLanguage] = {
    **LANGUAGES,
    "en": replace(
        ENGLISH,
        small={**ENGLISH.small, **_EN_COUNTING},
        hundreds=ENGLISH.hundreds | {"hundredth"},
        scales={**ENGLISH.scales, "thousandth": 10**3, "millionth": 10**6, "dozen": 12},
    ),
    "de": replace(
        GERMAN,
        small={**_DE_SMALL, **_DE_COUNTING},
        hundreds=GERMAN.hundreds | _DE_COUNTING_HUNDREDS,
        scales={**_DE_SCALES, **_DE_COUNTING_SCALES},
        compound=re.compile(
            rf"(?:({'|'.join(sorted([*_DE_PARTS, *_DE_COUNTING, *_DE_COUNTING_SCALES, *_DE_COUNTING_HUNDREDS], key=len, reverse=True))}))+"
        ),
    ),
}
