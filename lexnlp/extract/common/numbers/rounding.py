"""How extracted values are rounded."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from decimal import Decimal, DecimalTuple, InvalidOperation

# A longer fractional part comes from a division
MAX_WRITTEN_DECIMALS = 10


def quantize_by_float_digit(amount: Decimal, float_digits: int) -> Decimal:
    """
    Round the result of a division, such as 1/3, to ``float_digits`` decimals. A number below one which was
    written out is left as it is: a par value of $0.00001 must not become zero.
    """
    amount_as_tuple: DecimalTuple = amount.as_tuple()
    exponent: int = amount_as_tuple.exponent
    abs_exponent: int = abs(exponent)
    try:
        if abs_exponent == 0:
            return amount.quantize(Decimal("0.0"))
        if abs(amount) < 1 and float_digits < abs_exponent <= MAX_WRITTEN_DECIMALS:
            return amount
        if abs_exponent > float_digits:
            if any(amount_as_tuple.digits[exponent:]):
                return amount.quantize(Decimal(f"0.{'0' * float_digits}"))
            return amount.quantize(Decimal("0.0"))
        return amount
    except InvalidOperation:
        # TODO: fix this problem in a better way later
        # raise InvalidOperation(
        #     f'{amount=}, {float_digits=}, {getcontext().prec=}'
        # ) from invalid_operation
        return amount


def round_value(value: Decimal, float_digits: int | None, language: str = "en") -> Decimal:
    """
    Round a value as the extractors of its language always have. 0 means "do not round", but in Portuguese "round to a
    whole number".
    """
    if language == "pt" and float_digits is not None:
        try:
            return round(value, float_digits)
        except InvalidOperation:  # longer than the decimal context
            return value
    return quantize_by_float_digit(value, float_digits) if float_digits else value
