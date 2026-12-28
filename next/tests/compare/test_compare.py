"""What a lawyer would expect a comparison to say."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext import (
    Block,
    Candidate,
    Document,
    Engine,
    ExtractorSpec,
    Label,
    MoneyValue,
    Registry,
    extract,
)
from lexnext.compare import Comparison, compare
from lexnext.compare.__main__ import main
from lexnext.compare.report import to_html, to_markdown
from tests.clock import check_growth

HEAD = 'This Agreement is made between Acme Limited ("Supplier") and Beta Limited ("Customer").\n\n'
OLD = (
    HEAD
    + """1. Services

1.1 The Supplier shall provide the Services with reasonable care and skill.

1.2 The Supplier may appoint subcontractors to perform the Services.

2. Payment

2.1 The Customer shall pay each invoice within thirty (30) days of receipt.

2.2 Interest accrues on late sums at 4% per annum.

3. Liability

3.1 The total liability of the Supplier under this Agreement shall not exceed £1,000,000.

3.2 Nothing in clause 3.1 limits liability for fraud.

4. Termination

4.1 Either party may terminate this Agreement on ninety (90) days' written notice.

4.2 The Supplier shall return all Customer data within 10 days after termination.
"""
)


def only(result: Comparison) -> tuple[str, str]:
    assert len(result.substantive) == 1, [c.summary for c in result.substantive]
    change = result.substantive[0]
    return change.kind, change.direction


def edit(*pairs: tuple[str, str]) -> Comparison:
    new = OLD
    for a, b in pairs:
        assert new.count(a) == 1
        new = new.replace(a, b)
    return compare(OLD, new)


@pytest.mark.parametrize(
    ("before", "after", "kind", "direction"),
    [
        ("£1,000,000", "£2 million", "amount", "increased"),
        ("ninety (90) days'", "30 days'", "duration", "decreased"),
        ("within 10 days", "within 10 business days", "duration", "increased"),
        ("at 4%", "at eight per cent (8%)", "percent", "increased"),
        ("Supplier may appoint", "Supplier shall not appoint", "modality", "strengthened"),
        ("Supplier shall return", "Supplier may return", "modality", "weakened"),
        ("Either party may", "The Customer may", "party", "narrowed"),
        ("The Customer shall pay", "The Supplier shall pay", "party", "changed"),
        ("fraud.", "fraud or death.", "scope", "broadened"),
        ("the Services.", "the Services with the Customer's consent.", "condition", "added"),
        (
            "\n\n2.2 Interest accrues on late sums at 4% per annum.",
            "",
            "clause_removed",
            "removed",
        ),
    ],
)
def test_one_change_of_substance(before: str, after: str, kind: str, direction: str) -> None:
    assert only(edit((before, after))) == (kind, direction)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("thirty (30) days", "30 days"),
        ("The Supplier may appoint", "The Supplier is entitled to appoint"),
        ("The Customer shall pay each invoice", "Each invoice shall be paid by the Customer"),
        ("shall provide", "will provide"),
        ("under this Agreement", "hereunder"),
        ("£1,000,000", "£1 million"),
        ("on ninety", "upon ninety"),
        ("4% per annum", "four per cent (4%) per year"),
        ("2. Payment", "2. Charges and payment"),
    ],
)
def test_same_meaning(before: str, after: str) -> None:
    result = edit((before, after))
    assert result.substantive == ()


def test_active_to_passive_with_another_actor_is_a_change() -> None:
    result = edit(
        ("The Customer shall pay each invoice", "Each invoice shall be paid by the Supplier")
    )
    assert result.substantive


def test_values_and_positions_on_both_sides() -> None:
    result = edit(("£1,000,000", "£2 million"))
    change = result.substantive[0]
    assert (change.old_value, change.new_value) == ("£1,000,000", "£2,000,000")
    assert change.old is not None
    assert change.new is not None
    assert result.old_text[change.old.start : change.old.end] == "£1,000,000"
    assert result.new_text[change.new.start : change.new.end] == "£2 million"
    assert change.old_clause is not None
    assert change.old_clause.label == "3.1"
    assert change.summary == "Liability cap raised from £1,000,000 to £2,000,000."


def test_moved_and_renumbered_clause_with_an_edit() -> None:
    block = (
        "3. Liability\n\n3.1 The total liability of the Supplier under this Agreement shall not "
        "exceed £1,000,000.\n\n3.2 Nothing in clause 3.1 limits liability for fraud.\n\n"
    )
    assert block in OLD
    new = OLD.replace(block, "").replace("4. ", "3. ").replace("4.1 ", "3.1 ")
    new = new.replace("4.2 ", "3.2 ")
    new += "\n" + block.replace("3.", "4.").replace("£1,000,000", "£500,000")
    result = compare(OLD, new)
    assert only(result) == ("amount", "decreased")
    labels = {
        m.old[0].label: m.new[0].label for m in result.matches if m.old and m.new and m.old[0].label
    }
    assert labels["3.1"] == "4.1"
    assert labels["4.1"] == "3.1"
    assert any(c.kind == "reference_updated" for c in result.neutral)


def test_stale_reference_is_found_although_its_words_did_not_change() -> None:
    new = OLD.replace(
        "3.1 The total", "3.1 The Customer shall insure the Goods.\n\n3.2 The total"
    ).replace("3.2 Nothing", "3.3 Nothing")
    result = compare(OLD, new)
    assert [(c.kind, c.rule) for c in result.substantive] == [
        ("clause_added", "clause.unmatched"),
        ("reference", "reference.stale"),
    ]


def test_renamed_party_is_one_difference() -> None:
    result = compare(OLD, OLD.replace("Supplier", "Provider"))
    assert result.substantive == ()
    assert result.renamed_terms == (("Supplier", "Provider"),)


def test_split_clause() -> None:
    old = HEAD + (
        "1. The Supplier shall deliver the Goods to the warehouse in Leeds. The Supplier shall "
        "insure the Goods against theft and fire while in transit.\n\n2. The Customer shall pay."
    )
    new = HEAD + (
        "1. The Supplier shall deliver the Goods to the warehouse in Leeds.\n\n2. The Supplier "
        "shall insure the Goods against theft and fire while in transit.\n\n"
        "3. The Customer shall pay."
    )
    result = compare(old, new)
    assert result.substantive == ()
    assert [len(m.new) for m in result.matches if m.old and m.old[0].label == "1"] == [2]


def test_mirrored_clauses_are_not_confused() -> None:
    supplier = "The Supplier shall indemnify the Customer against all losses from its breach."
    customer = "The Customer shall indemnify the Supplier against all losses from its breach."
    old = f"{HEAD}1. {supplier}\n\n2. {customer}"
    new = f"{HEAD}1. {customer}\n\n2. {supplier}"
    result = compare(old, new)
    assert result.substantive == ()
    assert any(c.kind == "moved" for c in result.neutral)


def test_changed_definition_lists_the_clauses_it_reaches() -> None:
    old = HEAD + (
        '1. "Losses" means direct losses.\n\n2. The Supplier shall pay all Losses.\n\n'
        "3. The Customer shall pay the price."
    )
    result = compare(old, old.replace("direct losses", "direct and indirect losses"))
    (impact,) = result.impacts
    assert impact.term == "Losses"
    assert [ref.label for ref in impact.clauses] == ["2"]


def test_judge_settles_what_no_rule_explains() -> None:
    old, new = "1. The goods sent to site are robust.", "1. The goods sent to site are sturdy."
    result = compare(old, new)
    assert len(result.unexplained) == 1
    assert compare(old, new, judge=lambda _: False).substantive == ()
    assert compare(old, new, judge=lambda _: True).unexplained == ()
    assert compare(old, new, judge=lambda _: None) == result


def test_template_blanks() -> None:
    old = HEAD + "1. The fee is [●].\n\n2. The Supplier shall use best endeavours to help."
    new = HEAD + "1. The fee is £500.\n\n2. The Supplier shall use reasonable endeavours to help."
    result = compare(old, new)
    assert only(result) == ("standard", "weakened")
    assert any(c.kind == "filled_blank" for c in result.neutral)


def test_reader_blocks_are_used() -> None:
    def document(period: str, number: int) -> Document:
        body = f"The Customer shall pay within {period}."
        text = f"{number}.{body}"
        label = Label(f"{number}.", full=str(number), value=(number,))
        return Document(text, blocks=(Block("a", "clause", 0, len(text), label=label),))

    result = compare(document("30 days", 4), document("60 days", 7))
    assert only(result) == ("duration", "increased")
    assert result.matches[0].renumbered
    assert result.matches[0].new[0].label == "7"


def test_extracted_facts_replace_the_built_in_reading() -> None:
    class Money:
        spec = ExtractorSpec(
            id="test.money", version="1", kinds=frozenset({"money"}), locales=frozenset({"en"})
        )

        def extract(self, view, context):  # type: ignore[no-untyped-def]
            start = view.text.find("a grand")
            if start >= 0:
                yield Candidate(
                    kind="money", start=start, end=start + 7, value=MoneyValue(Decimal(1000), "GBP")
                )

    registry = Registry()
    registry.add(Money())
    old, new = "1. The fee is a grand.", "1. The fee is £2,000."
    facts = extract(old, locale="en", engine=Engine(registry))
    change = compare(old, new, old_facts=facts).substantive[0]
    assert (change.kind, change.direction, change.old_value) == ("amount", "increased", "£1,000")


def test_identical_texts() -> None:
    result = compare(OLD, OLD)
    assert result.changes == ()
    assert all(m.status == "matched" and m.similarity > 0.99 for m in result.matches if m.old)


@pytest.mark.parametrize("side", ["old", "new"])
def test_a_reused_money_result_cannot_hide_a_price_change(side: str) -> None:
    old, new = "The Buyer shall pay $500.", "The Buyer shall pay $900."
    stale = extract(old if side == "new" else new, locale="en", kinds={"money"})
    assert stale
    for facts in (stale, list(stale), iter(stale)):
        before, after = (stale, facts) if side == "new" else (facts, stale)
        with pytest.raises(ValueError, match=f"{side}_facts"):
            compare(old, new, old_facts=before, new_facts=after)


def test_the_result_identifies_the_whole_version_even_if_a_quote_still_fits() -> None:
    old = "The Buyer shall pay $500."
    new = old.replace("Buyer", "Agent")
    facts = extract(old, locale="en", kinds={"money"})
    with pytest.raises(ValueError, match="new_facts"):
        compare(old, new, new_facts=facts)
    # With a list of individual facts the only check available is the quote.
    assert compare(old, new, new_facts=list(facts)).substantive
    [amount] = facts
    with pytest.raises(ValueError, match="old_facts"):
        compare(old, new, old_facts=[replace(amount, start=-5, end=-1)])


def test_an_out_of_bounds_extraction_is_not_truncated_to_fit() -> None:
    old = "The price is $500"
    [fact] = extract(old, locale="en", kinds={"money"})
    with pytest.raises(ValueError, match="new_facts"):
        compare(old, old, new_facts=[replace(fact, end=len(old) + 1)])


@pytest.mark.parametrize("pair", [("", ""), ("", OLD), (OLD, ""), ("\n\n", "x"), ("1.", "(a)")])
def test_odd_input(pair: tuple[str, str]) -> None:
    result = compare(*pair)
    json.dumps(result.to_dict())
    to_html(result)


WORDS = "the Supplier Customer shall may not pay deliver goods within 30 days 5% $100 . ; 1.1 (a)"
TEXTS = st.lists(st.sampled_from([*WORDS.split(), "\n\n", "\n", "“", "\U0001f600"]), max_size=60)


@settings(max_examples=150, deadline=None)
@given(TEXTS, TEXTS)
def test_every_change_quotes_its_source(a: list[str], b: list[str]) -> None:
    result = compare(" ".join(a), " ".join(b))
    for change in result.changes:
        for span, quote, text in (
            (change.old, change.old_text, result.old_text),
            (change.new, change.new_text, result.new_text),
        ):
            assert (
                text[span.start : span.end] if span else ""
            ) == quote or change.kind == "renamed"
        assert change.old or change.new
    json.dumps(result.to_dict())


NOUNS = [
    "goods",
    "invoices",
    "records",
    "premises",
    "samples",
    "drawings",
    "vehicles",
    "software",
    "reports",
    "keys",
]


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.sampled_from(NOUNS), min_size=3, max_size=8, unique=True),
    st.data(),
)
def test_no_new_word_is_ever_hidden(nouns: list[str], data: st.DataObject) -> None:
    """Whatever word is swapped in, some change of substance must cover it."""
    clauses = [f"{n}. The Supplier shall store the {w} safely." for n, w in enumerate(nouns, 1)]
    index = data.draw(st.integers(0, len(clauses) - 1))
    word = data.draw(st.sampled_from(["asbestos", "gold", "livestock"]))
    changed = list(clauses)
    changed[index] = changed[index].replace(nouns[index], word)
    result = compare("\n\n".join(clauses), "\n\n".join(changed))
    position = result.new_text.index(word)
    assert any(c.new and c.new.start <= position < c.new.end for c in result.substantive)


def test_reports_escape_the_contract() -> None:
    result = compare("1. Pay <b>5</b> now.", "1. Pay <script>x</script> now.")
    page = to_html(result)
    assert "<script>" not in page
    assert "script</mark>&gt;" in page
    assert "# What changed" in to_markdown(replace(result, impacts=()))


@pytest.mark.parametrize("index", [0, 1])
def test_the_report_cannot_replace_either_version(tmp_path: Path, index: int) -> None:
    files = [tmp_path / "old.txt", tmp_path / "new.txt"]
    for path in files:
        path.write_text(OLD, encoding="utf-8")
    assert main([str(f) for f in files] + ["-o", str(files[index])]) == 2
    assert files[index].read_text(encoding="utf-8") == OLD


def test_command_line(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    old, new = tmp_path / "old.txt", tmp_path / "new.txt"
    old.write_text(OLD, encoding="utf-8")
    new.write_text(OLD.replace("4%", "5%"), encoding="utf-8")
    assert main([str(old), str(new), "--format", "json"]) == 1
    assert json.loads(capsys.readouterr().out)["changes"][0]["kind"] == "percent"
    assert main([str(old), str(old)]) == 0
    assert main([str(old), str(tmp_path / "absent.txt")]) == 2
    page = tmp_path / "report.html"
    assert main([str(old), str(new), "--format", "html", "-o", str(page)]) == 1
    assert "5%" in page.read_text(encoding="utf-8")
    (tmp_path / "old.docx").write_bytes(b"no Word file")
    assert main([str(tmp_path / "old.docx"), str(new)]) == 2


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("1. The Supplier bears risk.", "1. The Customer bears risk."),
        ("Setup | $5,000 | Customer", "Setup | $9,000 | Customer"),
        ("Territory: North America", "Territory: Worldwide"),
        ("1. You shall indemnify us for claims.", "1. We shall indemnify you for claims."),
        (
            "1. The Customer shall notify the Supplier of any defect found.",
            "1. The Customer shall be notified by the Supplier of any defect found.",
        ),
        (
            "1. The Supplier may assign the work at its own cost.",
            "1. The Supplier may assign the work at the Customer's cost.",
        ),
        (
            "1. No change is effective unless it is in writing and signed by both parties.",
            "1. No change is effective unless it is in writing or signed by both parties.",
        ),
        (
            "1. The Supplier shall pay costs under clauses 3 and 8 of the plan.",
            "1. The Supplier shall pay costs under clauses 3 to 8 of the plan.",
        ),
        (
            "1. The Customer shall pay within sixty (30) days of invoice.",
            "1. The Customer shall pay within thirty (30) days of invoice.",
        ),
        (
            "1. The Supplier shall take 30 calls daily for free.",
            "1. The Supplier shall take 30 emails daily for free.",
        ),
        (
            "1. The laws of England apply to this deal.\n\n2. The courts of England shall decide.",
            "1. The laws of Texas apply to this deal.\n\n2. The courts of Texas shall decide.",
        ),
        (
            "1. The Customer shall pay the following monthly price.\n\n500",
            "1. The Customer shall pay the following monthly price.\n\n850",
        ),
        (
            "1. The price falls if the index is < 5% in any year.",
            "1. The price falls if the index is > 5% in any year.",
        ),
        (
            "1. If they conflict, the order of priority is the Schedule, the Annex, the Plan.",
            "1. If they conflict, the order of priority is the Annex, the Schedule, the Plan.",
        ),
        (
            "1. The Supplier shall:\n(a) pay all import taxes;\n(b) insure the equipment.\n\n"
            "2. The Customer shall:\n(a) prepare the site.",
            "1. The Supplier shall:\n(a) insure the equipment.\n\n"
            "2. The Customer shall:\n(a) prepare the site;\n(b) pay all import taxes.",
        ),
    ],
)
def test_small_edits_that_matter_are_flagged(old: str, new: str) -> None:
    assert compare(HEAD + old, HEAD + new).substantive


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("for three years after signing", "for thirty-six months after signing"),
        ("a fee of $1,000,000 on signing", "a fee of $1.000.000 on signing"),
        ("a fee of $1,000,000 on signing", "a fee of $1 million on signing"),
        ("interest of 1.5% on arrears", "interest of 1,5% on arrears"),
    ],
)
def test_the_same_value_written_differently_is_no_change(old: str, new: str) -> None:
    text = "1. The Customer owes the Supplier {}."
    assert compare(HEAD + text.format(old), HEAD + text.format(new)).substantive == ()


def test_a_blank_filled_with_a_new_condition_is_flagged() -> None:
    old = "1. The Customer shall pay a fee of [AMOUNT] per month."
    plain, loaded = "$500", "$500, which is due even if the Supplier never performs,"
    assert compare(old, old.replace("[AMOUNT]", plain), template=True).substantive == ()
    assert compare(old, old.replace("[AMOUNT]", loaded), template=True).substantive


@pytest.mark.parametrize("sentence", ["The Supplier shall pay the Customer. ", "one ", "Yes\n\n"])
def test_repetitive_text_stays_fast(sentence: str) -> None:
    text = sentence * 2000
    start = time.perf_counter()
    compare("1. " + text, "1. " + text + "The Supplier may pay.")
    assert time.perf_counter() - start < 10


def test_a_line_break_elsewhere_is_no_change() -> None:
    old = (
        "1. Records\n\nThe Supplier shall keep records of all deliveries and shall send\n\n"
        "a copy of those records to the Customer at the end of every quarter.\n\n2. Price"
    )
    new = (
        "1. Records\n\nThe Supplier shall keep records of all\n\n"
        "deliveries and shall send a copy of "
        "those records to the Customer at the end of every quarter.\n\n2. Price"
    )
    assert compare(old, new).substantive == ()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Services Agreement", "Amended and Restated Services Agreement"),
        ("1. The Supplier shall not interfere.", "1. The Supplier shall not interere."),
        ("Last updated: 3 May 2023", "Last updated: 9 June 2024"),
        ("1. The Supplier shall pay.", "1. The Supplier shall pay.\n\n(Signature page follows)"),
        ("WHEREAS, the Supplier makes bolts.", "A. The Supplier makes bolts."),
    ],
)
def test_tidying_is_no_change(old: str, new: str) -> None:
    assert compare(HEAD + old, HEAD + new).substantive == ()


def test_a_change_repeated_everywhere_is_reported_once() -> None:
    lines = [f"{n}. The {w} shall reach acme.example daily." for n, w in enumerate("abcd", 1)]
    old = "\n\n".join(lines)
    result = compare(old, old.replace("daily", "often"))
    assert len(result.substantive) == 1
    assert "3 more places" in result.substantive[0].summary


def test_words_with_the_same_meaning_are_listed() -> None:
    result = compare(
        "1. The Supplier shall answer no later than ten days after notice.",
        "1. The Supplier must answer within ten days after notice.",
    )
    assert result.substantive == ()
    assert [c.old_text for c in result.neutral] == ["shall", "no later than"]


@pytest.mark.parametrize(
    ("old", "new", "worse"),
    [
        ("The liability of the Supplier is limited to $5.", "$50", "Supplier"),
        ("The Customer shall pay each invoice within 5 days.", "50 days", "Supplier"),
        ("The Supplier may terminate on 5 days notice.", "50 days", "Supplier"),
        ("The Customer shall pay a fee of $5.", "$50", "Customer"),
    ],
)
def test_the_party_that_loses_is_named(old: str, new: str, worse: str) -> None:
    changed = old.replace("$5", "$50").replace(" 5 days", " 50 days")
    (change,) = compare(HEAD + "1. " + old, HEAD + "1. " + changed).substantive
    assert (change.new_value or "").replace(" ", "").startswith(new.replace(" ", ""))
    assert dict(change.effects)[worse] == "worse"


def test_ranking_puts_what_hurts_a_party_first() -> None:
    old = HEAD + (
        "1. The Customer shall pay a fee of $500.\n\n2. The Supplier shall insure the goods.\n\n"
        "3. The Supplier shall keep records of all bolts."
    )
    new = old.replace("$500", "$900").replace("shall insure", "may insure")
    result = compare(old, new)
    assert result.ranked("Customer")[0].kind in {"amount", "modality"}
    assert dict(result.ranked("Customer")[0].effects)["Customer"] == "worse"
    assert to_markdown(result, "Customer").count("orse for Customer") == 2


def test_obligation_facts_name_who_is_bound() -> None:
    result = compare(HEAD + "1. The Supplier shall act.", HEAD + "1. The Supplier may act.")
    assert result.to_dict()["changes"][0]["effects"] == {"Supplier": "better", "Customer": "worse"}


def test_an_item_takes_the_number_of_the_clause_above() -> None:
    def document(period: str) -> Document:
        body = f"The Customer shall pay within {period}."
        text = f"Fees\n{body}"
        return Document(
            text,
            blocks=(
                Block("a", "clause", 0, len(text), label=Label("1", full="1", value=(1,))),
                Block("b", "heading", 0, 4, parent="a"),
                Block("c", "paragraph", 5, len(text), parent="a"),
            ),
        )

    (change,) = compare(document("30 days"), document("60 days")).substantive
    assert change.new_clause is not None
    assert change.new_clause.label == "1"


# Problems found on real pairs of sister contracts


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "1.1 Fees. The Buyer shall pay the\nSeller within 30 days.\n"
            "1.2 Tax. The Buyer shall pay\nall taxes.",
            "1.1 Fees. The Buyer shall pay the Seller within 30 days.\n"
            "1.2 Tax. The Buyer shall pay all taxes.",
        ),
        (
            "The Parties agree as follows:\nARTICLE 1\nEMPLOYMENT\n1.1 Role. The Company shall "
            "employ the Executive.",
            "The Parties agree as follows: ARTICLE 1 EMPLOYMENT\n1.1 Role. The Company shall "
            "employ the Executive.",
        ),
    ],
)
def test_line_breaks_change_nothing(old: str, new: str) -> None:
    assert not compare(old, new).substantive
    assert not compare(new, old).substantive


def test_page_heads_and_contents_numbers_are_no_changes() -> None:
    filler = "Then more text follows here. " * 30
    clauses = [f"{n}. The Buyer shall pay fee number {n} on time. {filler}" for n in range(1, 7)]
    old = "\n".join(clauses)
    new = "\n".join(
        f"{c}\nSupply Agreement for Widgets   Page {n}" for n, c in enumerate(clauses, 3)
    )
    assert len(compare(old, new).substantive) <= 1  # the first one could be a title


@pytest.mark.parametrize(
    ("old", "new"),
    [("Widget\t50\n", "Widget\t60\n"), ("Total due 500\n", "Total due 600\n")],
)
def test_figures_at_the_end_of_a_line_are_kept(old: str, new: str) -> None:
    filler = "The goods are described in the catalogue that the Seller keeps. " * 12 + "\n"
    rows = "Bolt\t10\nNut\t12\nPin\t9\nScrew\t14\n"
    before = rows + "".join(filler + old for _ in range(5))
    after = rows + "".join(filler + old for _ in range(4)) + filler + new
    assert compare(before, after).substantive


def test_another_edition_of_a_law_is_no_larger_number() -> None:
    old = "1. The Agent shall comply with the Data Protection Act 1998 at all times."
    [change] = compare(old, old.replace("1998", "2018")).substantive
    assert (change.kind, change.rule) == ("law", "law.year")
    assert change.old_value == "Data Protection Act 1998"


def test_a_replaced_party_is_one_change() -> None:
    old = "1. Notices go to the Seller.\n\nACME LIMITED\n10 High Street"
    new = "1. Notices go to the Seller.\n\nZENITH INC\n20 Low Road"
    rules = [c.rule for c in compare(old, new).substantive]
    assert rules == ["party.entity", "line.replaced"]


def test_a_new_party_in_the_signature_block_is_reported() -> None:
    old = "1. The Fund shall pay.\n\nSigned for and on behalf of\n\nACME LIMITED"
    [change] = compare(old, old + "\n\nBOLT HOLDINGS LIMITED").substantive
    assert change.new_text == "BOLT HOLDINGS LIMITED"


def test_wider_use_is_not_the_same_meaning() -> None:
    old = "1. The Licensee may use the images for non-commercial purposes only."
    assert compare(old, old.replace("non-", "commercial or non-")).substantive


def test_text_on_the_same_subject_has_not_moved() -> None:
    old = "1. The Manager owns all rights in the project and in every work.\n2. Fees are due."
    new = (
        "1. Fees are due.\n2. The parties agree jointly on all use of the project rights and work."
    )
    assert not [
        c for c in compare(old, new).neutral if c.kind == "moved" and "Manager" in c.old_text
    ]


def test_a_contract_on_one_line_is_split() -> None:
    clauses = [
        f"{n}. Payment. The Buyer shall pay the Seller fee {n} within {n + 20} days of the invoice."
        for n in range(1, 60)
    ]
    old = " ".join(clauses)
    new = "\n".join(clauses).replace("within 45 days", "within 90 days")
    for a, b in ((old, new), (new, old)):
        [change] = compare(a, b).substantive
        assert change.kind == "duration"


# Problems found in the second run on real pairs


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "1. The Tenant shall give prompt notice of any change to the depot.",
            "1. The Tenant shall not change the depot without the Owner's consent.",
        ),
        (
            "1. The images may be used for teaching, charitable or other non-commercial use.",
            "1. The images may be used for teaching or charitable use, whether commercial or not.",
        ),
    ],
)
def test_small_words_in_a_rewritten_sentence_are_not_called_harmless(old: str, new: str) -> None:
    result = compare(old, new)
    assert result.substantive
    assert not result.neutral


def test_another_clause_under_the_same_letter_is_a_replacement() -> None:
    old = (
        "3. The Company represents that:\n(j) Title. The Company owns its assets.\n"
        "(k) No Filing Needed. No filing with any authority is needed for this sale.\n"
        "(l) Taxes. All taxes are paid."
    )
    new = old.replace(
        "No Filing Needed. No filing with any authority is needed for this sale.",
        "Breach of Warranty. The Company shall pay for any loss from a breach of warranty.",
    )
    result = compare(old, new)
    assert len(result.substantive) == 1
    assert "Breach of Warranty" in result.substantive[0].new_text
    assert not result.neutral


def test_a_company_on_the_cover_page_is_no_heading() -> None:
    old = "LICENCE\n\nAlder Ltd\n\nDated 1 May 2020\n1. The licensee pays."
    [change] = compare(old, old.replace("Alder", "Birch")).substantive
    assert change.rule == "party.entity"


def test_a_new_name_with_a_new_definition_is_substantive() -> None:
    old = (
        '1. "Agent B Share" means 40% of the fees.\n'
        "2. The Agent B Share is paid monthly. The Agent B Share is final."
    )
    new = old.replace("Agent B Share", "Balance Share").replace("40% of the fees", "the rest")
    assert "term.redefined" in {c.rule for c in compare(old, new).substantive}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Call the Seller on +44 20 7946 0123.", "Call the Seller on +44 20 7946 0999."),
        ("The goods have certificate No. 48213.", "The goods have certificate No. 59111."),
        ("The Company issues Series X-B-3 Notes.", "The Company issues Series B-3 Notes."),
        ("Notices go to 12 High Street.", "Notices go to 98 High Street."),
        ("The area starts at 57\u00b027'00.0\"N.", "The area starts at 57\u00b028'00.0\"N."),
    ],
)
def test_names_made_of_figures_are_not_quantities(old: str, new: str) -> None:
    [change] = compare(f"1. {old}", f"1. {new}").substantive
    assert (change.kind, change.direction) == ("identifier", "changed")


def test_a_point_added_to_a_map_is_reported() -> None:
    old = "SCHEDULE 1\n\n(1) 57\u00b027'00.0\"N 2\u00b004'00.0\"E"
    [change] = compare(old, old + "\n\n(2) 57\u00b029'00.0\"N 2\u00b009'00.0\"E").substantive
    assert "57\u00b029'" in change.new_text


def test_page_marks_inside_a_line_are_ignored() -> None:
    parts = ["The Buyer pays", "the Seller on", "the first day of", "each month and", "in cash"]
    marks = " ".join(f"{p} Page {n} of 38" for n, p in enumerate(parts, 2))
    assert not compare(f"1. {' '.join(parts)}.", f"1. {marks}.").changes


def test_a_heading_that_joined_its_clause_is_not_listed() -> None:
    body = "The Seller gives the Buyer the right to use the software at one site."
    for old, new in (
        (f"1. License. {body}", f"1. License {body}"),
        (f"1. License {body}", f"1. License. {body}"),
    ):
        assert not [c for c in compare(old, new).changes if c.rule == "layout.heading"]


def test_no_harmless_difference_shows_the_same_text_twice() -> None:
    old = "1. Fees are due.\n2. Section 1 applies to taxes.\n3. Section 2 applies to costs."
    result = compare(old, old.replace("Section 2", "Section\u00a02"))
    assert not [c for c in result.changes if c.old_text.split() == c.new_text.split()]


def test_a_heading_on_a_line_before_its_clause_is_not_listed() -> None:
    body = "The Seller gives the Buyer the right to use the software at one site."
    old = f"1. Fees. The fees are due each month.\n2. License. {body}"
    new = f"1. Fees. The fees are due each month.\nLicense\n2. {body}"
    assert not [c for c in compare(old, new).changes if c.rule == "layout.heading"]


@dataclass(frozen=True)
class _Same:
    old: int
    new: int
    length: int


def test_words_known_to_be_the_same_are_not_reported() -> None:
    kept = "The fees of tier 1 apply to all goods. "
    old = f"1. {kept}{kept}The Buyer pays."
    new = f"1. {kept}The Buyer pays."
    # The first sentence is the one that went.
    start = 3 + len(kept)
    same = [_Same(0, 0, 3), _Same(start, 3, len(old) - start)]
    [change] = compare(old, new, same=same).changes
    assert change.old is not None
    assert (change.old.start, change.old.end) == (3, start - 2)


def test_same_text_that_is_not_the_same_is_refused() -> None:
    with pytest.raises(ValueError, match="differ"):
        compare("1. The Buyer pays.", "1. The Seller pays.", same=[_Same(0, 0, 10)])


@pytest.mark.parametrize(
    "bad",
    [
        _Same(0, 0, 8),
        _Same(5, 5, 3),
        _Same(9, 9, 0),
        _Same(99, 99, 1),
        _Same(False, 0, 2),
        _Same(0, 0, -1),
        _Same(0, 0, 1.5),  # type: ignore[arg-type]
    ],
)
def test_unchanged_words_need_real_coordinates(bad: _Same) -> None:
    with pytest.raises(ValueError, match="same"):
        compare("pay pay", "pay pay", same=[bad])


@pytest.mark.parametrize("other", [_Same(4, 0, 3), _Same(0, 4, 3)])
def test_the_same_three_characters_cannot_be_in_two_places(other: _Same) -> None:
    with pytest.raises(ValueError, match="overlap"):
        compare("pay pay", "pay pay", same=[_Same(0, 0, 3), other])


def test_overlapping_stretches_that_agree_keep_the_whole_word_pinned() -> None:
    from lexnext.compare.known import Known
    from lexnext.compare.tokens import Token

    stretches = [_Same(4, 0, 2), _Same(5, 1, 2), _Same(0, 4, 3), _Same(4, 0, 0)]
    known = Known(stretches, "pay pay", "pay pay")
    assert known.twin(Token(4, 7, "pay", "word")) == (0, 3)
    assert known.twin(Token(0, 3, "pay", "word")) == (4, 7)
    assert not Known([_Same(7, 7, 0)], "pay pay", "pay pay")


def test_known_words_do_not_hide_a_reference_that_leads_elsewhere() -> None:
    old = "1. Fees are due.\n2. Taxes are due.\n3. Section 1 applies to the Buyer at all times."
    new = "1. Taxes are due.\n2. Section 1 applies to the Buyer at all times."
    tail = "Section 1 applies to the Buyer at all times."
    same = [_Same(old.index(tail), new.index(tail), len(tail)), _Same(old.index("Taxes"), 3, 14)]
    assert "reference" in {c.kind for c in compare(old, new, same=same).substantive}


def test_long_lists_of_harmless_differences_are_folded() -> None:
    things = ("rent", "tax", "gas", "water", "repairs", "parking", "insurance", "heat", "waste")
    old, new = (
        "\n".join(
            f"{n}. The Tenant pays for {what} each month." for n, what in enumerate(things, at)
        )
        for at in (1, 2)
    )
    assert "<summary>Renumbered (9)</summary>" in to_html(compare(old, new))


@pytest.mark.parametrize("unit", [".", ". ", "\t", "\t ", "1.", "A\n", "a\n"])
def test_long_rows_of_one_mark_stay_quick(unit: str) -> None:
    row = "1. Term " + unit * (20_000 // len(unit)) + " x"
    begin = time.perf_counter()
    compare(row, "2. Fees " + row, template=False)
    assert time.perf_counter() - begin < 10


def test_a_report_shows_the_words_of_a_contract_and_never_runs_them() -> None:
    old = "1. Fee. The Buyer shall pay $5 to the Seller."
    new = "1. Fee. The Buyer shall pay $9 <img src=x> ![a](http://x.test/) to the Seller."
    report = to_markdown(compare(old, new))
    assert "<" not in report
    assert not re.search(r"(?<!\\)\]\(", report)  # "\\](" makes no link


def _other_in_every_clause(count: int) -> tuple[str, str]:
    old = "\n\n".join(
        f"{n}. The Supplier shall deliver item{n} and part{7 * n} to site{3 * n} "
        f"within {n % 30 + 1} days of order{5 * n}."
        for n in range(1, count + 1)
    )
    return old, old.replace("days", "weeks")


def test_time_grows_with_the_number_of_clauses() -> None:
    result = check_growth(
        lambda pair: compare(*pair),
        _other_in_every_clause,
        1500,
        "clauses that all changed",
        times=5,
        first=100,
    )
    assert len(result.substantive) == 1500
