"""Business days of the languages other than English."""

from decimal import Decimal

import pytest

from lexnlp.extract.de.durations import DeDurationParser
from lexnlp.extract.pt.durations import get_duration_annotation_list


@pytest.mark.parametrize(
    ("find", "text", "days", "business"),
    [
        (DeDurationParser.get_annotations, "zehn (10) Bankarbeitstagen", 14, {"business day": 10}),
        # Saturday is a Werktag
        (DeDurationParser.get_annotations, "innerhalb von 12 Werktagen", 14, {"business day": 12}),
        (DeDurationParser.get_annotations, "2 Wochen und 5 Arbeitstage", 21, {"wochen": 2, "business day": 5}),
        (DeDurationParser.get_annotations, "14 Kalendertage", 14, None),
        (get_duration_annotation_list, "dez (10) dias úteis", 14, {"business day": 10}),
        (get_duration_annotation_list, "2 semanas e 5 dias úteis", 21, {"semanas": 2, "business day": 5}),
        (get_duration_annotation_list, "10 dias corridos", 10, None),
    ],
)
def test_business_days(find, text, days, business):
    (annotation,) = find(text)
    assert annotation.duration_days == Decimal(days)
    assert annotation.has_business_days == bool(business)
    if business:
        assert annotation.value_dict == business


@pytest.mark.parametrize(
    ("find", "text"),
    [
        (DeDurationParser.get_annotations, "5 Arbeitstage, 3 Tage"),
        (get_duration_annotation_list, "5 dias úteis, 3 dias"),
    ],
)
def test_kinds_of_days_are_not_summed(find, text):
    assert [a.duration_days for a in find(text)] == [7, 3]
