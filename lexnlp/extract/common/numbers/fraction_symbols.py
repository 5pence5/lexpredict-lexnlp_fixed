"""The value of each fraction symbol. Importing this loads nothing else, unlike the amount extractors."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

fraction_smb_to_value = {
    "½": 1.0 / 2,
    "⅓": 1.0 / 3,
    "⅔": 2.0 / 3,
    "¼": 1.0 / 4,
    "¾": 3.0 / 4,
    "⅕": 1.0 / 5,
    "⅖": 2.0 / 5,
    "⅗": 3.0 / 5,
    "⅘": 4.0 / 5,
    "⅙": 1.0 / 6,
    "⅚": 5.0 / 6,
    "⅐": 1.0 / 7,
    "⅛": 1.0 / 8,
    "⅜": 3.0 / 8,
    "⅝": 5.0 / 8,
    "⅞": 7.0 / 8,
    "⅑": 1.0 / 9,
    "⅒": 1.0 / 10,
}
fraction_smb_to_string = {k: str(fraction_smb_to_value[k])[1:] for k in fraction_smb_to_value}

fraction_symbols = "".join(fraction_smb_to_value)
