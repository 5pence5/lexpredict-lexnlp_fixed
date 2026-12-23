"""Amounts, money and percentages in Spanish text. Kept for existing imports: each has a module of its own now."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from lexnlp.extract.common.numbers.expressions import POINT_DECIMAL_REGIONS
from lexnlp.extract.es.amounts import get_amount_annotations
from lexnlp.extract.es.money import get_money_annotations
from lexnlp.extract.es.percents import get_percent_annotations

__all__ = ["POINT_DECIMAL_REGIONS", "get_amount_annotations", "get_money_annotations", "get_percent_annotations"]
