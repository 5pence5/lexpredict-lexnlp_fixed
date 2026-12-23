.. _extract_en_money:

========================================================================
:mod:`lexnlp.extract.en.money`: Extracting money and currency references
========================================================================

The :mod:`lexnlp.extract.en.money` module contains methods that allow for the extraction
of money and currency amounts from text.  Example references that are covered by default in this module include:

 * five dollars
 * 5 dollars
 * 5 USD
 * $5

Not every ISO 4217 code is detected, because many of them frequently result in false positive matches in real
documents. The most common currencies are found by code, name and symbol:

 * USD/$: US Dollars
 * EUR/€: Euros
 * GBP/£: Great British pounds
 * JPY/¥: Japanese Yen
 * CNY/元: Chinese Yuan/Renminbi, also "RMB" in front of the number
 * INR/₨/₹: Indian Rupee

`CURRENCY_CODES`, `CURRENCY_TOKEN_MAP`, `CURRENCY_SYMBOL_MAP` and `CURRENCY_PREFIX_MAP` hold further codes, names,
symbols and prefixes, such as AUD, "Swiss francs", ₩ and "C$".

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_money


.. currentmodule:: lexnlp.extract.en.money


Extracting money and currency references
----------------------------------------
.. autofunction:: get_money

Example ::

    >>> import lexnlp.extract.en.money
    >>> text = "The price will be 5 million GBP."
    >>> print(list(lexnlp.extract.en.money.get_money(text)))
    [(Decimal('5000000.0'), 'GBP')]

    >>> import lexnlp.extract.en.money
    >>> text = "The price will be ¥250000000"
    >>> print(list(lexnlp.extract.en.money.get_money(text)))
    [(Decimal('250000000.0'), 'JPY')]
