from __future__ import annotations

import pytest

from lexnext.core.document import Document
from lexnext.portfolio.exits import find_exits
from lexnext.structure import sentences


def exits(text: str) -> list[bool]:
    return [e.either for e in find_exits(text, sentences(Document(text)))]


@pytest.mark.parametrize(
    "text",
    [
        "Either party may terminate this Agreement at any time on 30 days' written notice.",
        "Either party may cancel this Agreement for any reason or no reason.",
    ],
)
def test_both_may_leave_freely(text: str) -> None:
    assert exits(text) == [True]


def test_one_side_may_leave_freely() -> None:
    assert exits("The Buyer may terminate this Agreement for its convenience on notice.") == [False]


@pytest.mark.parametrize(
    "text",
    [
        "Either party may terminate this Agreement if the other party commits a material breach.",
        "The Lender may terminate this Agreement on notice if the Borrower becomes insolvent.",
        "Neither party may terminate this Agreement without cause.",
        "The Supplier shall keep its insurance and may not cancel the policy without notice.",
        "This Agreement may be terminated by mutual written consent of the parties.",
    ],
)
def test_a_right_that_needs_a_reason_does_not_count(text: str) -> None:
    assert exits(text) == []
