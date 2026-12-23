"""Check digits of European company, tax and bank numbers.

Each function takes the normalised number and says whether its check digit
fits. The data files name them by function name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

_LETTERS: Final = "TRWAGMYFPDXBNJZSQVHLCKE"
_CIF_LETTERS: Final = "JABCDEFGHI"


def luhn(value: str) -> bool:
    """Luhn, as used for SIREN and SIRET."""
    total = 0
    for place, char in enumerate(reversed(value)):
        digit = int(char) * (1 + place % 2)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def siret(value: str) -> bool:
    """SIRET. The post office (La Poste) numbers its branches by digit sum instead."""
    if value.startswith("356000000"):
        return sum(map(int, value)) % 5 == 0 or luhn(value)
    return luhn(value) and luhn(value[:9])


def mod97(value: str) -> bool:
    """ISO 7064 mod 97-10 over letters and digits, as used for LEI."""
    return int("".join(str(int(c, 36)) for c in value)) % 97 == 1


def iban(value: str) -> bool:
    """IBAN: mod 97 with the first four characters moved to the end."""
    return mod97(value[4:] + value[:4])


def isin(value: str) -> bool:
    """ISIN: Luhn over the letters written as two digits."""
    return luhn("".join(str(int(c, 36)) for c in value))


def mod11_10(value: str) -> bool:
    """ISO 7064 mod 11,10, as used for German VAT and tax numbers."""
    digits = [int(c) for c in value if c.isdigit()]
    product = 10
    for digit in digits[:-1]:
        total = (digit + product) % 10 or 10
        product = 2 * total % 11
    return (11 - product) % 10 == digits[-1]


def fr_vat(value: str) -> bool | None:
    """French VAT: two characters in front of the SIREN."""
    key, siren = value[-11:-9], value[-9:]
    if not key.isdigit():
        return None
    return int(key) == (12 + 3 * (int(siren) % 97)) % 97 and luhn(siren)


def es_nif(value: str) -> bool:
    """Spanish DNI, NIE and company NIF (once called CIF)."""
    value = value.removeprefix("ES")
    head, body, last = value[0], value[1:-1], value[-1]
    if head.isdigit():
        return _LETTERS[int(value[:-1]) % 23] == last
    if head in "XYZ":
        return _LETTERS[int(str("XYZ".index(head)) + body) % 23] == last
    if head in "KLM":
        return _LETTERS[int(body) % 23] == last or _cif(head, body, last)
    return _cif(head, body, last)


def _cif(head: str, body: str, last: str) -> bool:
    odd = sum(sum(divmod(2 * int(c), 10)) for c in body[::2])
    control = (10 - (odd + sum(int(c) for c in body[1::2])) % 10) % 10
    if head in "ABEH":
        return last == str(control)
    if head in "KPQSNW":
        return last == _CIF_LETTERS[control]
    return last in (str(control), _CIF_LETTERS[control])


def pt_nif(value: str) -> bool:
    """Portuguese NIF and NIPC."""
    digits = [int(c) for c in value if c.isdigit()]
    rest = sum(d * w for d, w in zip(digits[:8], range(9, 1, -1), strict=True)) % 11
    return digits[8] == (0 if rest < 2 else 11 - rest)


CHECKS: Final[dict[str, Callable[[str], bool | None]]] = {
    f.__name__: f for f in (luhn, siret, mod97, iban, isin, mod11_10, fr_vat, es_nif, pt_nif)
}
