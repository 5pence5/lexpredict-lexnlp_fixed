import json
import lzma

import pytest

import lexnext
from lexnext import Block, Document, Label
from lexnext.extractors.clauses.captions import ALIASES, form_lines, types_of
from lexnext.extractors.clauses.extractor import (
    HEADING_BONUS,
    THRESHOLD,
    ClauseExtractor,
    ClauseValue,
    clauses_of,
    judge,
)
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
ONLY = ["clauses.linear"]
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


TERM = "This Agreement begins on the Effective Date and continues for two years."
SECRET = "Each party shall keep the information of the other party secret."
LAW = "This Agreement is governed by the laws of the State of New York."


def split(text: str) -> list[tuple[str | None, str | None, str]]:
    """Return number, heading and own words of each clause."""
    return [(c.label, c.caption, text[c.body : c.end]) for c in split_clauses(text)]


def kinds(text: str | Document) -> list[str]:
    return [e.kind for e in lexnext.extract(text, extractors=ONLY, locale="en")]


def test_labels_a_whole_contract() -> None:
    found = kinds(CONTRACT)
    for kind in ("term", "confidentiality", "limitation_of_liability", "force_majeure"):
        assert f"clause.{kind}" in found
    assert {"clause.governing_law", "clause.counterparts"} <= set(found)


@pytest.mark.parametrize("kind", UNTITLED)
def test_works_without_headings(kind: str) -> None:
    assert f"clause.{kind}" in kinds(UNTITLED[kind])


def test_says_when_it_does_not_know() -> None:
    (only,) = lexnext.extract(NONSENSE, extractors=ONLY, locale="en")
    assert only.kind == "clause.unknown"
    assert len(only.alternatives) == 3


def test_every_answer_has_a_measured_confidence_and_position() -> None:
    result = lexnext.extract(CONTRACT, extractors=ONLY, locale="en", min_confidence=0.5)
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
    check_hostile(ClauseExtractor(), setup=setup, samples=["8.1 Payment terms 5"])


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
        ("Interest on late payment", {"interest", "payment"}),
        ("Termination of this Deed", {"termination"}),
        ("Tenant\u2019s Break Right", {"termination"}),
        ("VAT", {"taxes"}),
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


def test_values_carry_number_heading_and_title() -> None:
    (law,) = lexnext.extract(CONTRACT, kinds=["clause.governing_law"], locale="en")
    assert law.value == ClauseValue("governing_law", "Governing law", "6", "Governing Law")
    assert law.provenance.rule_id == "text+heading"
    assert law.text.startswith("6. Governing Law. This Agreement")
    assert law.text.endswith("conflict of laws principles.")
    words = " ".join(CONTRACT[span.start : span.end] for span in law.evidence)
    assert law.evidence
    assert "laws" in words or "governed" in words


def test_a_heading_adds_to_the_score_but_does_not_decide() -> None:
    scores = {"term": THRESHOLD - HEADING_BONUS / 2, "notices": THRESHOLD - 0.01, "taxes": -2.0}
    assert judge(scores, None).chosen == ()
    helped = judge(scores, "Term")
    assert [kind for kind, _ in helped.chosen] == ["term"]
    assert helped.from_heading == {"term"}
    assert [kind for kind, _ in helped.runners_up] == ["notices", "taxes"]
    assert judge(scores, "Taxes").chosen == ()


def test_one_clause_can_have_several_types() -> None:
    text = f"1. General. {UNTITLED['severability']} {UNTITLED['entire_agreement']} {LAW}"
    result = lexnext.extract(text, extractors=ONLY, locale="en")
    assert {"clause.severability", "clause.entire_agreement", "clause.governing_law"} <= {
        e.kind for e in result
    }
    assert {(e.start, e.end) for e in result} == {(0, len(text))}


def test_finds_a_type_that_only_one_sentence_is_about() -> None:
    filler = (
        "The Supplier shall deliver the Goods to the warehouse named in each purchase order and "
        "shall pack them for sea freight. The Buyer shall inspect the Goods on arrival and report "
        "any shortage or damage to the Supplier. The Supplier shall then replace the damaged Goods "
        "within ten days. "
    )
    text = filler * 6 + LAW + " " + filler * 6
    (law,) = lexnext.extract(text, kinds=["clause.governing_law"], locale="en")
    assert law.provenance.rule_id == "sentence"
    assert [(s.start, s.end) for s in law.evidence] == [
        (text.index(LAW), text.index(LAW) + len(LAW))
    ]


def test_unknown_words_weaken_every_score() -> None:
    model = ClauseModel.bundled()
    kind = model.types.index("governing_law")
    strange = " ".join(f"zq{chr(97 + i)}x" for i in range(20))
    assert model.score(LAW + " " + strange).scores[kind] < model.score(LAW).scores[kind] - 0.3


@pytest.mark.parametrize(
    ("text", "kind", "rule"),
    [
        ("1. Notices. See Schedule 3.\n2. Term. " + TERM, "clause.notices", "heading"),
        ("1. Widgets. See Schedule 3.\n2. Term. " + TERM, "clause.unknown", "text"),
    ],
)
def test_a_very_short_clause_goes_by_its_heading(text: str, kind: str, rule: str) -> None:
    first = lexnext.extract(text, extractors=ONLY, locale="en").extractions[0]
    assert (first.kind, first.provenance.rule_id) == (kind, rule)
    assert first.confidence is not None


def test_stray_words_are_not_clauses() -> None:
    assert kinds("Page 7") == []


def test_paragraphs_are_clauses_when_nothing_is_numbered() -> None:
    assert split(f"{TERM}\n\n{SECRET}\n\n{LAW}") == [
        (None, None, TERM),
        (None, None, SECRET),
        (None, None, LAW),
    ]


def test_one_numbered_clause_on_its_own() -> None:
    assert split(f"6. Governing Law. {LAW}") == [("6", "Governing Law", LAW)]


def test_text_before_the_first_number_is_kept() -> None:
    found = split(f"This is an agreement between A and B.\n\n1. Term. {TERM}\n2. Law. {LAW}")
    assert found[0] == (None, None, "This is an agreement between A and B.")
    assert found[1:] == [("1", "Term", TERM), ("2", "Law", LAW)]


@pytest.mark.parametrize("word", ["Section", "ARTICLE", "Clause"])
def test_numbers_with_a_word(word: str) -> None:
    text = f"{word} 1. Term. {TERM}\n\n{word} 2. Law. {LAW}"
    assert split(text) == [(f"{word} 1", "Term", TERM), (f"{word} 2", "Law", LAW)]


def test_references_are_not_clauses() -> None:
    text = (
        f"9. Term. {TERM} Except for a breach of\nSection 5 (Confidentiality), it ends in December"
        f"\n31. The Customer may renew it.\n10. Law. {LAW}"
    )
    assert [c.label for c in split_clauses(text)] == ["9", "10"]


def test_a_heading_passes_down_to_sub_clauses() -> None:
    text = f"5. NON-COMPETITION\n5.1 {SECRET}\n5.2 {TERM}\n6. LAW\n6.1 {LAW}"
    assert split(text) == [
        ("5.1", "NON-COMPETITION", SECRET),
        ("5.2", "NON-COMPETITION", TERM),
        ("6.1", "LAW", LAW),
    ]


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
@pytest.mark.parametrize("space", [" ", "\u00a0"])
def test_line_ends_and_spaces_do_not_matter(line_end: str, space: str) -> None:
    text = f"1. Term\n{TERM}\n2. Governing Law\n{LAW}".replace(" ", space)
    text = text.replace("\n", line_end)
    found = [(c.label, c.caption) for c in split_clauses(text)]
    assert found == [("1", "Term"), ("2", "Governing Law")]
    assert {"clause.term", "clause.governing_law"} <= set(kinds(text))


def test_a_contents_page_is_left_out() -> None:
    text = (
        "CONTENTS\n1. Term ........ 1\n2. Secrecy ...... 2\n3. Governing Law 4\n\n"
        f"1. Term. {TERM}\n2. Secrecy. {SECRET}\n3. Governing Law. {LAW}"
    )
    found = split(text)[-3:]
    assert found == [("1", "Term", TERM), ("2", "Secrecy", SECRET), ("3", "Governing Law", LAW)]
    assert [c.label for c in split_clauses(text)].count("1") == 1


def test_schedules_and_signatures_do_not_join_the_last_clause() -> None:
    text = f"1. Term. {TERM}\n2. Law. {LAW}\n\nSCHEDULE 1\n\n{SECRET}\n\nSIGNED by the parties"
    found = split(text)
    assert found[1] == ("2", "Law", LAW)
    assert ("SCHEDULE 1", SECRET) in {(label, words[-len(SECRET) :]) for label, _, words in found}
    assert all("SIGNED" not in words or words.startswith("SIGNED") for _, _, words in found)


def test_no_text_is_lost_between_the_blocks_of_a_reader() -> None:
    text = f"{SECRET}\n1. {TERM}\n{LAW}"
    start = text.index("1.")
    end = text.index(LAW)
    document = Document(text, blocks=(Block("a", "clause", start, end - 1, label=Label("1")),))
    assert [(c.label, text[c.start : c.end]) for c in clauses_of(document)] == [
        (None, SECRET),
        ("1", f"1. {TERM}"),
        (None, LAW),
    ]


def test_letters_after_a_number_and_square_brackets() -> None:
    text = f"6. GENERAL\n6.A {SECRET}\n6.B {TERM}\n[7. Law\n[7.1 {LAW}]"
    assert [(c.label, c.caption) for c in split_clauses(text)] == [
        ("6.A", "GENERAL"),
        ("6.B", "GENERAL"),
        ("7.1", "Law"),
    ]


def test_a_heading_on_its_own_belongs_to_the_paragraph_below() -> None:
    assert split(f"Employment Term:\n\n{TERM}\n\nSalary\n\n{SECRET}") == [
        (None, "Employment Term", TERM),
        (None, "Salary", SECRET),
    ]


@pytest.mark.parametrize(("labels", "count"), [(("1.1", "1.2"), 2), (("(a)", "(b)"), 1)])
def test_numbered_sub_clauses_of_a_reader_are_clauses(labels: tuple[str, str], count: int) -> None:
    text = f"1 {labels[0]} {SECRET}\n{labels[1]} {TERM}"
    middle = text.index(labels[1])
    document = Document(
        text,
        blocks=(
            Block("a", "clause", 0, len(text), label=Label("1")),
            Block("b", "clause", 2, middle - 1, parent="a", label=Label(labels[0])),
            Block("c", "clause", middle, len(text), parent="a", label=Label(labels[1])),
        ),
    )
    assert len([c for c in clauses_of(document) if c.end - c.body > 5]) == count


def test_lines_of_a_form_are_read() -> None:
    text = "Minimum Term: 12 months\nNotice Period 3 Months\nGoverning law: England\nRent \u00a3500"
    lines = form_lines(text, 0, len(text))
    assert {kind: text[a:b] for kind, (a, b) in lines.items()} == {
        "term": "Minimum Term: 12 months",
        "termination": "Notice Period 3 Months",
        "governing_law": "Governing law: England",
        "rent": "Rent \u00a3500",
    }


@pytest.mark.parametrize(
    "text",
    [
        "termination for a period of six (6) years",
        "Contract Period and for a minimum of 6 years after it",
        "Terminated within twenty (20) Business Days",
        "Governing law\t50",
    ],
)
def test_prose_and_contents_are_no_form_lines(text: str) -> None:
    assert form_lines(text, 0, len(text)) == {}


def test_a_short_form_line_gets_its_type() -> None:
    result = lexnext.extract("Notice Period 3 Months", extractors=["clauses.linear"], locale="en")
    assert [item.kind for item in result] == ["clause.termination"]
    assert result[0].confidence is not None


@pytest.mark.parametrize(
    "text",
    [
        "  27\n\t   \t GOVERNING LAW\t \t \t\n\t   \t J",
        "1. Particulars\n\t  Notice period: 3 months \t\r\n \t Rent: \u00a3500  \n",
        "\t Governing law:\tEngland\u00a0\t",
    ],
)
def test_tabs_around_a_form_line_do_no_harm(text: str) -> None:
    for item in lexnext.extract(text, extractors=["clauses.linear"], locale="en"):
        for span in item.evidence:
            assert text[span.start : span.end] == text[span.start : span.end].strip()


def test_a_heading_followed_by_tabs_is_no_form_line() -> None:
    text = "27\t GOVERNING LAW\t \t \nThis contract"
    assert form_lines(text, 0, len(text)) == {}
