"""Turns a counter into the characters Word prints for it.

The rules follow ECMA-376 Part 1, section 17.18.59, corrected by Microsoft's own list of
deviations, [MS-OI29500] section 2.1.548. See SOURCES.md.
"""

# ruff: noqa: RUF001

from __future__ import annotations

from collections.abc import Callable
from typing import Final

_ROMAN: Final = (
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
)  # fmt: skip
_ONES: Final = (
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
)  # fmt: skip
_TENS: Final = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)  # fmt: skip
_ORDINAL_WORDS: Final = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip
_LATIN: Final = "abcdefghijklmnopqrstuvwxyz"
_RUSSIAN: Final = "абвгдежзиклмнопрстуфхцчшщыэюя"
_BULGARIAN: Final = "абвгдежзийклмнопрстуфхцчшщъюя"
_TURKISH: Final = "abcçdefgğhıijklmnoöprsştuüvyz"
_ARABIC_ALPHA: Final = "أبتثجحخدذرزسشصضطظعغفقكلمنهوي"
_ARABIC_ABJAD: Final = "أبجدهوزحطيكلمنسعفصقرشتثخذضظغ"
_HEBREW_LETTERS: Final = "אבגדהוזחטיכלמנסעפצקרשת"
_THAI: Final = "กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ"
_GANADA: Final = "가나다라마바사아자차카타파하"
_CHOSUNG: Final = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"
_AIUEO: Final = (
    "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
)
_IROHA: Final = (
    "イロハニホヘトチリヌルヲワカヨタレソツネナラムウ"
    "ヰノオクヤマケフコエテアサキユメミシヱヒモセスン"
)
_STEMS: Final = "甲乙丙丁戊己庚辛壬癸"
_BRANCHES: Final = "子丑寅卯辰巳午未申酉戌亥"
_HAN_DIGITS: Final = "〇一二三四五六七八九"
_CUSTOM: Final = {
    "001, 002, 003, ...": 3,
    "0001, 0002, 0003, ...": 4,
    "00001, 00002, 00003, ...": 5,
}
_ORDINAL_SUFFIX: Final = {
    "de": ".", "da": ".", "nb": ".", "nn": ".", "no": ".", "pl": ".", "cs": ".", "sk": ".",
    "fi": ".", "hu": ".", "es": "º", "pt": "º", "it": "°", "nl": "e",
}  # fmt: skip


def _repeat(letters: str) -> Callable[[int], str]:
    def convert(number: int) -> str:
        if number < 1:
            return ""
        times, index = divmod(number - 1, len(letters))
        # Word stops printing long before this. The cap only keeps hostile files cheap.
        return letters[index] * min(times + 1, 64)

    return convert


def _cycle(letters: str) -> Callable[[int], str]:
    return lambda number: letters[(number - 1) % len(letters)] if number > 0 else ""


def _digits(digits: str) -> Callable[[int], str]:
    table = str.maketrans("0123456789", digits)
    return lambda number: str(number).translate(table)


def _listed(letters: str) -> Callable[[int], str]:
    return lambda number: letters[number - 1] if 0 < number <= len(letters) else str(number)


def _upper(convert: Callable[[int], str]) -> Callable[[int], str]:
    return lambda number: convert(number).upper()


def roman(number: int) -> str:
    """Return an upper-case Roman number. Zero gives nothing."""
    if number < 1:
        return ""
    thousands, number = divmod(number, 1000)
    out = ["M" * min(thousands, 64)]
    for value, letters in _ROMAN[1:]:
        while number >= value:
            out.append(letters)
            number -= value
    return "".join(out)


def _words(number: int) -> list[str]:
    out: list[str] = []
    if number >= 1000:
        out += [*_words(number // 1000), "thousand"]
        number %= 1000
    if number >= 100:
        out += [_ONES[number // 100], "hundred"]
        number %= 100
    if number >= 20:
        tens, ones = divmod(number, 10)
        out.append(_TENS[tens] + ("-" + _ONES[ones] if ones else ""))
    elif number:
        out.append(_ONES[number])
    return out


def cardinal_words(number: int) -> str:
    """Return an English number in words, such as ``Twenty-One``."""
    if not 0 < number < 1_000_000:
        return str(number)
    return " ".join(_words(number)).title()


def ordinal_words(number: int) -> str:
    """Return an English ordinal in words, such as ``Twenty-First``."""
    if not 0 < number < 1_000_000:
        return str(number)
    words = _words(number)
    head, dash, last = words[-1].rpartition("-")
    if last in _ORDINAL_WORDS:
        last = _ORDINAL_WORDS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    words[-1] = head + dash + last
    return " ".join(words).title()


def _ordinal(number: int, language: str) -> str:
    code = language[:2].lower()
    if code == "fr":
        return "1er" if number == 1 else f"{number}e"
    if code in _ORDINAL_SUFFIX:
        return f"{number}{_ORDINAL_SUFFIX[code]}"
    if code == "sv":
        return f"{number}:{'a' if number % 10 in (1, 2) and number % 100 not in (11, 12) else 'e'}"
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def _hebrew(number: int) -> str:
    if not 0 < number < 1000:
        return str(number)
    out = []
    hundreds, rest = divmod(number, 100)
    while hundreds > 4:
        out.append("ת")
        hundreds -= 4
    if hundreds:
        out.append("קרשת"[hundreds - 1])
    if rest in (15, 16):
        out.append("טו" if rest == 15 else "טז")
    else:
        tens, ones = divmod(rest, 10)
        out.append("יכלמנסעפצ"[tens - 1] if tens else "")
        out.append("אבגדהוזחט"[ones - 1] if ones else "")
    return "".join(out)


def _hebrew_letters(number: int) -> str:
    if number < 1:
        return ""
    times, index = divmod(number - 1, 22)
    return _HEBREW_LETTERS[index] + "ת" * min(times, 64)


def _greek(number: int) -> str:
    if not 0 < number < 1000:
        return str(number)
    hundreds, rest = divmod(number, 100)
    tens, ones = divmod(rest, 10)
    return (
        ("ΡΣΤΥΦΧΨΩϠ"[hundreds - 1] if hundreds else "")
        + ("ΙΚΛΜΝΞΟΠϞ"[tens - 1] if tens else "")
        + ("ΑΒΓΔΕϚΖΗΘ"[ones - 1] if ones else "")
    )


def _grouped(digits: str, units: str, zero: str, *, drop_one: bool) -> Callable[[int], str]:
    ten, hundred, thousand, myriad = tuple(units)

    def below_myriad(number: int) -> str:
        out = ""
        gap = False
        for size, unit in ((1000, thousand), (100, hundred), (10, ten), (1, "")):
            digit = number // size % 10
            if digit:
                out += (zero if gap and out else "") + digits[digit - 1] + unit
                gap = False
            else:
                gap = True
        return out

    def convert(number: int) -> str:
        if not 0 < number < 1_000_000:
            return str(number)
        high, low = divmod(number, 10_000)
        out = below_myriad(high) + myriad if high else ""
        out += below_myriad(low)
        if drop_one and 10 <= number < 20:
            out = out[1:]
        return out

    return convert


def _chicago(number: int) -> str:
    if number < 1:
        return ""
    times, index = divmod(number - 1, 4)
    return "*†‡§"[index] * min(times + 1, 64)


def _circled(first: int, last: int) -> Callable[[int], str]:
    return lambda number: chr(first + number - 1) if 0 < number <= last else str(number)


def _zodiac_pair(number: int) -> str:
    return _STEMS[(number - 1) % 10] + _BRANCHES[(number - 1) % 12] if number > 0 else ""


def _han_below_hundred(zero: str) -> Callable[[int], str]:
    small = _grouped("一二三四五六七八九", "十百千万", "", drop_one=True)
    large = _digits(zero + _HAN_DIGITS[1:])
    return lambda number: small(number) if 0 < number < 100 else large(number)


_lower_letter = _repeat(_LATIN)
_FORMATS: Final[dict[str, Callable[[int], str]]] = {
    "decimal": str,
    "decimalHalfWidth": str,
    "dollarText": str,
    "bahtText": str,
    "decimalZero": lambda number: f"{number:02d}",
    "upperRoman": roman,
    "lowerRoman": lambda number: roman(number).lower(),
    "upperLetter": _upper(_lower_letter),
    "lowerLetter": _lower_letter,
    "none": lambda _: "",
    "bullet": lambda _: "",
    "hex": lambda number: f"{number:X}" if 0 <= number <= 0xFFFF else "",
    "chicago": _chicago,
    "numberInDash": lambda number: f"- {number} -",
    "arabicAlpha": _repeat(_ARABIC_ALPHA),
    "arabicAbjad": _repeat(_ARABIC_ABJAD),
    "hebrew1": _hebrew,
    "hebrew2": _hebrew_letters,
    "hindiVowels": _repeat("".join(map(chr, range(0x915, 0x93A)))),
    "hindiConsonants": _repeat("".join(map(chr, range(0x905, 0x915)))),
    "hindiNumbers": _digits("०१२३४५६७८९"),
    "thaiLetters": _repeat(_THAI),
    "thaiNumbers": _digits("๐๑๒๓๔๕๖๗๘๙"),
    "russianLower": _repeat(_RUSSIAN),
    "russianUpper": _upper(_repeat(_RUSSIAN)),
    "aiueo": _cycle(_AIUEO),
    "aiueoFullWidth": _cycle(_AIUEO),
    "iroha": _cycle(_IROHA),
    "irohaFullWidth": _cycle(_IROHA),
    "ganada": _cycle(_GANADA),
    "chosung": _cycle(_CHOSUNG),
    "decimalFullWidth": _digits("".join(map(chr, range(0xFF10, 0xFF1A)))),
    "decimalFullWidth2": _digits("".join(map(chr, range(0xFF10, 0xFF1A)))),
    "decimalEnclosedCircle": _circled(0x2460, 20),
    "decimalEnclosedParen": _circled(0x2474, 20),
    "decimalEnclosedFullstop": _circled(0x2488, 20),
    "decimalEnclosedCircleChinese": _circled(0x2460, 10),
    "ideographEnclosedCircle": _circled(0x3220, 10),
    "ideographTraditional": _listed(_STEMS),
    "ideographZodiac": _listed(_BRANCHES),
    "ideographZodiacTraditional": _zodiac_pair,
    "ideographDigital": _digits(_HAN_DIGITS),
    "japaneseDigitalTenThousand": _digits(_HAN_DIGITS),
    "taiwaneseDigital": _digits("○一二三四五六七八九"),
    "koreanDigital": _digits("영일이삼사오육칠팔구"),
    "koreanDigital2": _digits("零一二三四五六七八九"),
    "chineseCounting": _han_below_hundred("○"),
    "taiwaneseCounting": _han_below_hundred("○"),
    "chineseCountingThousand": _grouped("一二三四五六七八九", "十百千万", "零", drop_one=True),
    "taiwaneseCountingThousand": _grouped("一二三四五六七八九", "十百千萬", "零", drop_one=True),
    "japaneseCounting": _grouped("一二三四五六七八九", "十百千万", "", drop_one=True),
    "koreanCounting": _grouped("일이삼사오육칠팔구", "십백천만", "", drop_one=True),
    "chineseLegalSimplified": _grouped("壹贰叁肆伍陆柒捌玖", "拾佰仟萬", "零", drop_one=False),
    "ideographLegalTraditional": _grouped("壹貳叁肆伍陸柒捌玖", "拾佰仟萬", "零", drop_one=False),
    "japaneseLegal": _grouped("壱弐参四伍六七八九", "拾百阡萬", "", drop_one=False),
}
_CUSTOM_ALPHABETS: Final[dict[str, Callable[[int], str]]] = {
    "А, Й, К, ...": _upper(_repeat(_BULGARIAN)),
    "а, й, к, ...": _repeat(_BULGARIAN),
    "A, Ç, Ğ, ...": _repeat("ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ"),
    "a, ç, ğ, ...": _repeat(_TURKISH),
    "Α, Β, Γ, ...": _greek,
    "α, β, γ, ...": lambda number: _greek(number).lower(),
}


def is_supported(name: str, language: str = "en") -> bool:
    """Return whether ``format_number`` knows this format in this language."""
    if name in {"cardinalText", "ordinalText"}:
        return language[:2].lower() == "en"
    if name.startswith("custom:"):
        return name[7:] in _CUSTOM or name[7:] in _CUSTOM_ALPHABETS
    return name in _FORMATS or name == "ordinal"


def format_number(number: int, name: str, language: str = "en") -> str:
    """Return the text of a counter. Unknown formats give plain digits."""
    if name in {"cardinalText", "ordinalText"} and language[:2].lower() == "en":
        return cardinal_words(number) if name == "cardinalText" else ordinal_words(number)
    if name == "ordinal":
        return _ordinal(number, language)
    if name.startswith("custom:"):
        pattern = name[7:]
        if pattern in _CUSTOM:
            return f"{number:0{_CUSTOM[pattern]}d}"
        return _CUSTOM_ALPHABETS.get(pattern, str)(number)
    return _FORMATS.get(name, str)(number)
