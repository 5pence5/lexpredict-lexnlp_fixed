import json
import lzma

import pytest

import lexnext
from lexnext import Block, Document, Label
from lexnext.extractors.clauses.captions import ALIASES, types_of
from lexnext.extractors.clauses.extractor import ClauseExtractor, clauses_of
from lexnext.extractors.clauses.features import features_of, words_of
from lexnext.extractors.clauses.model import ClauseModel
from lexnext.extractors.clauses.plugin import register
from lexnext.extractors.clauses.segment import find_caption, split_clauses
from lexnext.extractors.clauses.taxonomy import TYPES
from lexnext.testing import check_extractor, check_hostile, check_scaling

CONTRACT = """SERVICES AGREEMENT

1. Term. This Agreement begins on the Effective Date and continues for two years, and renews for
successive periods of one year unless either party gives notice of non-renewal.

2. Fees and Payment. The Customer shall pay each invoice within thirty days of receipt. Late
amounts bear interest at one percent per month.

3. Confidentiality. Each party shall keep the other party's Confidential Information secret and
shall not disclose it to any third party without prior written consent.

4. Limitation of Liability. In no event shall either party be liable for any indirect, incidental
or consequential damages, even if advised of the possibility of such damages.

5. Force Majeure. Neither party is liable for any delay or failure to perform caused by events
beyond its reasonable control, including acts of God, war, fire, flood or strikes.

6. Governing Law. This Agreement shall be governed by and construed in accordance with the laws of
England and Wales, without regard to conflict of laws principles.

7. Counterparts. This Agreement may be executed in any number of counterparts, each of which is an
original and all of which together constitute one and the same instrument.
"""
UNTITLED = {
    "indemnification": "The Supplier shall indemnify, defend and hold harmless the Customer from "
    "and against all claims, losses, damages and expenses arising out of any breach.",
    "severability": "If any provision of this Agreement is held to be invalid or unenforceable, "
    "the remaining provisions shall remain in full force and effect.",
    "entire_agreement": "This Agreement constitutes the entire agreement between the parties and "
    "supersedes all prior agreements and understandings, written or oral.",
    "insurance": "The Contractor shall maintain commercial general liability insurance with limits "
    "of at least $1,000,000 per occurrence and name the Owner as an additional insured.",
}
NONSENSE = (
    "Purple bicycles sing quietly under the seventh moon while nine otters paint the harbour."
)


def kinds(text: str | Document) -> list[str]:
    return [e.kind for e in lexnext.extract(text, kinds=["clause"], locale="en")]


def test_labels_a_whole_contract() -> None:
    found = kinds(CONTRACT)
    for kind in ("term", "confidentiality", "limitation_of_liability", "force_majeure"):
        assert f"clause.{kind}" in found
    assert {"clause.governing_law", "clause.counterparts"} <= set(found)


@pytest.mark.parametrize("kind", UNTITLED)
def test_works_without_headings(kind: str) -> None:
    assert f"clause.{kind}" in kinds(UNTITLED[kind])


def test_says_when_it_does_not_know() -> None:
    (only,) = lexnext.extract(NONSENSE, kinds=["clause"], locale="en")
    assert only.kind == "clause.unknown"
    assert len(only.alternatives) == 3


def test_every_answer_has_a_measured_confidence_and_position() -> None:
    result = lexnext.extract(CONTRACT, kinds=["clause"], locale="en", min_confidence=0.5)
    assert result.extractions
    for item in result:
        assert item.confidence is not None
        assert 0.5 <= item.confidence < 1
        assert CONTRACT[item.start : item.end] == item.text
        for span in item.evidence:
            assert item.start <= span.start < span.end <= item.end


def test_plugin_rules() -> None:
    samples = [CONTRACT, *UNTITLED.values(), NONSENSE, "", "§ 1 \u201cX\u201d \U0001f600"]

    def setup(registry: lexnext.Registry) -> None:
        register(registry)

    check_extractor(ClauseExtractor(), samples, "en", setup=setup)
    check_scaling(ClauseExtractor(), CONTRACT, setup=setup)
    check_hostile(ClauseExtractor(), setup=setup)


def test_uses_the_structure_a_reader_found() -> None:
    law = "This Agreement is governed by the laws of the State of New York."
    pay = "The Buyer shall pay all undisputed invoices within thirty days of receipt."
    text = f"9 General\n9.1 Governing Law\n{law}\n9.2 Payment\n{pay}"
    first, second = text.index("9.1"), text.index("9.2")
    document = Document(
        text,
        blocks=(
            Block("a", "clause", 0, len(text), label=Label("9")),
            Block("b", "clause", first, second, parent="a", label=Label("9.1")),
            Block("h", "heading", first + 4, first + 17, parent="b"),
            Block("c", "clause", second, len(text), parent="a", label=Label("9.2")),
        ),
    )
    found = list(clauses_of(document))
    assert [(c.label, c.caption) for c in found[-2:]] == [
        ("9.1", "Governing Law"),
        ("9.2", "Payment"),
    ]
    assert text[found[-2].body :].startswith("This Agreement")
    assert {"clause.governing_law", "clause.payment"} <= set(kinds(document))


@pytest.mark.parametrize(
    ("text", "caption"),
    [
        ("Waiver\nof Jury Trial. Each party", "Waiver of Jury Trial"),
        ("LIMITATION OF LIABILITY\n\nIN NO EVENT SHALL", "LIMITATION OF LIABILITY"),
        ("Term and termination\nThis agreement lasts", "Term and termination"),
        ("THIS DEMAND\nNOTE SHALL BE GOVERNED", None),
        ("The Consultant\nshall be paid", None),
        ("The Company shall pay. Then", None),
        ("", None),
    ],
)
def test_captions(text: str, caption: str | None) -> None:
    assert find_caption(text, 0, len(text))[0] == caption


def test_numbers_in_running_text_do_not_start_a_clause() -> None:
    text = "1. One. As set out in Section 2.1 The Parties agree.\n2. Two. Yes.\n3. Three. No."
    assert [c.label for c in split_clauses(text)] == ["1", "2", "3"]


@pytest.mark.parametrize(
    ("caption", "types"),
    [
        ("Choice of Law; Venue", {"governing_law", "jurisdiction"}),
        ("AMENDMENTS AND WAIVERS", {"amendments", "waiver"}),
        ("Attorneys\u2019 Fees", {"expenses"}),
        ("Quality Agreement", set()),
        ("Miscellaneous", None),
        ("The", None),
    ],
)
def test_types_of_captions(caption: str, types: set[str] | None) -> None:
    assert types_of(caption) == types


def test_the_same_types_everywhere() -> None:
    assert set(ALIASES) == set(TYPES) == set(ClauseModel.bundled().types)


def test_features() -> None:
    assert features_of("Pay 30 days")["^pay 0"] == 1
    assert features_of("Pay 30 days")["pay 0 days"] == 1
    assert len(words_of("word " * 1000)) == 400


def test_rejects_a_damaged_model() -> None:
    with pytest.raises(ValueError, match="format"):
        ClauseModel(lzma.compress(json.dumps({"format": "x"}).encode() + b"\n\n\n"))
