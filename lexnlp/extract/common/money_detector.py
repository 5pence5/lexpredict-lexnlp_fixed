__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Callable, Generator
from decimal import Decimal

import regex as re

from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation

# Currency codes that are written in lower case often enough. The others match in upper case only,
# because "try 5 times" does not mention Turkish liras.
LOWERCASE_CODES = {"usd", "eur", "gbp", "chf", "cny", "jpy", "inr", "krw", "cad", "aud", "dem", "brl"}


def _alternatives(items) -> str:
    """Longest first: "us$" has to be tried before "$"."""
    escaped = [re.escape(i).replace(r"\ ", r"\s+") for i in sorted(set(items), key=lambda i: (-len(i), i))]
    return "|".join(escaped)


class MoneyDetector:
    def __init__(
        self,
        locale: str,
        default_currency: str,
        currency_token_map: dict[str, str],
        currency_symbol_map,
        currency_preffix_map: dict[str, str],
        num_ptn: str,
        trigger_words: list[str],
        get_amounts: Callable,
        prefixed_num_ptn: str | None = None,
        currency_codes: tuple[str, ...] = (),
        not_money_before: str = "",
        not_money_after: str = r"%",
        symbol_after_amount: bool = False,
    ):
        """
        :param currency_token_map: currency names which follow the amount, {"dollars": "USD", ...}
        :param currency_symbol_map: {"$": "USD", ...
        :param currency_preffix_map: other prefixes, {"rmb": "CNY", "hk$": "HKD", ...
        :param num_ptn: pattern of a number without capturing groups
        :param trigger_words: words after which a bare number is money, ['price', 'cost']
        :param prefixed_num_ptn: pattern of a number which directly follows a currency ("USD5,000"),
            num_ptn by default
        :param currency_codes: ISO codes to recognize in addition to the codes from the maps above
        :param not_money_before: pattern of a word which makes a bare number something else ("Section 5")
        :param not_money_after: pattern of a unit which makes a bare number something else ("30 days")
        :param symbol_after_amount: the locale writes "500 €" rather than "€ 500"
        """
        self.locale = locale
        self.default_currency = default_currency  # 'USD' or ...
        self.currency_token_map = {self._normalize(k): v for k, v in currency_token_map.items()}
        self.currency_symbol_map = currency_symbol_map
        self.currency_preffix_map = {self._normalize(k, ""): v for k, v in currency_preffix_map.items()}
        self.currency_abbr_list = {
            *currency_symbol_map.values(),
            *currency_token_map.values(),
            *currency_preffix_map.values(),
            *currency_codes,
        }
        self.num_ptn = num_ptn
        self.prefixed_num_ptn = prefixed_num_ptn or num_ptn
        self.trigger_words = trigger_words
        self.not_money_before = not_money_before
        self.not_money_after = not_money_after
        self.symbol_after_amount = symbol_after_amount
        currency_ptrn = self.build_currency_pattern()
        self.currency_ptn_re = re.compile(currency_ptrn, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)
        self.get_amounts = get_amounts

    @staticmethod
    def _normalize(currency: str, space: str = " ") -> str:
        return space.join(currency.lower().split())

    def build_currency_pattern(self) -> str:
        symbols = _alternatives(self.currency_symbol_map)
        # "US$", "US $"
        prefixes = _alternatives(self.currency_preffix_map).replace(r"\$", r"\s*\$")
        tokens = _alternatives(self.currency_token_map)
        codes = "|".join(sorted([*self.currency_abbr_list, *(LOWERCASE_CODES & self._lower_codes())]))
        codes = rf"(?-i:{codes})"

        # "-$500", but not "$100-$200" or "$100 -$200"
        prefixed = (
            rf"(?:(?<!\S)(?<!\d\s+)(?P<minus>[-−])(?=\S))?"
            rf"(?:(?<!\w)(?P<code>{codes})\s*(?:{symbols})|(?P<prefix>(?<!\w)(?:{prefixes})|{symbols})|"
            rf"(?<!\w)(?P<code>{codes}))\s*(?P<amount>{self.prefixed_num_ptn})(?!\w)"
            # "$500 CAD", but not "$500 CAD 600"
            rf"(?:\s*(?P<code_after>{codes})(?!\w|\s*\.?\d))?"
        )
        # The symbol in "5 $ 500" belongs to the second number, in "5 € 500" of a German text to the first
        number_behind = r"\.?\d" if self.symbol_after_amount else r"\s*\.?\d"
        postfixed = (
            rf"(?P<amount>{self.num_ptn})[\s\-]*"
            rf"(?:(?P<postfix>{tokens})(?!\w)|(?P<code>{codes})(?!\w)|(?P<prefix>{symbols})(?!{number_behind}))"
        )
        before = rf"(?<!(?<!\w)(?:{self.not_money_before})\s*)" if self.not_money_before else ""
        bare = rf"(?=\.?\d){before}(?P<amount>{self.num_ptn})(?!\w|[\s\-\)]*(?:{self.not_money_after}))"
        # The gap between "price" and the amount stays within the sentence. The currency is looked for
        # first, so that "the price is €5" is not reported in the default currency.
        gap = r"\s(?:[^\d\.]|\.(?!\s)){0,100}?"
        trigger_words = _alternatives(self.trigger_words)
        return (
            rf"(?P<text>(?<!\w)(?P<trigger_word>{trigger_words}){gap}(?:{prefixed}|{postfixed}|{bare})|"
            rf"{prefixed}|{postfixed})"
        )

    def _lower_codes(self) -> set[str]:
        return {c.lower() for c in self.currency_abbr_list}

    def _get_currency(self, match: re.Match) -> str:
        code = match.group("code") or match.group("code_after")
        prefix = match.group("prefix")
        if prefix and self._normalize(prefix, "") in self.currency_preffix_map:
            return self.currency_preffix_map[self._normalize(prefix, "")]
        if code:
            return code.upper()
        if prefix:
            return self.currency_symbol_map[prefix]
        if match.group("postfix"):
            return self.currency_token_map[self._normalize(match.group("postfix"))]
        return self.default_currency

    def get_money(
        self, text: str, return_sources: bool = False, float_digits: int = 4
    ) -> Generator[tuple[str, str, str] | tuple[str, str]]:
        for ant in self.get_money_annotations(text, float_digits):
            yield (ant.amount, ant.currency, ant.text) if return_sources else (ant.amount, ant.currency)

    def get_money_annotations(self, text: str, float_digits: int = 4) -> Generator[MoneyAnnotation]:
        for match in self.currency_ptn_re.finditer(text):
            amount: list[Decimal | tuple[Decimal, str]] = list(
                self.get_amounts(match.group("amount"), float_digits=float_digits)
            )
            if len(amount) != 1:
                continue
            yield MoneyAnnotation(
                locale=self.locale,
                coords=match.span("text"),
                amount=-amount[0] if match.group("minus") else amount[0],
                text=match.group("text"),
                currency=self._get_currency(match),
            )
