# SPDX-License-Identifier: MIT
"""Draft repair suggestions must resolve to actual words without changing any input."""

import io
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from .. import __main__ as commands
from .. import records, spans, store


def suggest(text: str, reference: str) -> list[str]:
    quotes = spans.Quotes(text)
    with pytest.raises(spans.QuoteError) as caught:
        quotes.find(reference)
    options = re.findall(r"\d+#\d+\|", str(caught.value).partition("Check exact matches at ")[2])
    assert len(options) <= 4
    words = reference.split("|", 1)[1]
    for option in options:
        start, end = quotes.find(option + words)
        assert text[start:end]
    return options


def test_cross_unit_words_preserve_original_positions_and_fold_typography() -> None:
    text = "\U0001f4c4 Service —\r\n\r\n“cost” is due.\n\nAn unrelated clause."
    quotes = spans.Quotes(text)
    start, end = quotes.find('1|- "cost"')
    assert text[start:end] == "—\r\n\r\n“cost”"
    assert suggest(text, '3|- "cost"') == ["1#1|"]
    assert suggest(text, '0|Service - "cost"') == ["1#1|"]


def test_occurrences_are_numbered_in_their_actual_units() -> None:
    text = "Buyer Buyers Buyer\n\nSellers\n\nBuyer."
    assert suggest(text, "2|Buyer") == ["1#1|", "1#2|", "3#1|"]
    assert suggest(text, "8|Buy") == []
    assert suggest(text, "3|Buyerx") == []
    assert suggest(text, "1|Seller") == []


def test_locations_omit_unusable_ends_and_partial_words() -> None:
    text = "shall pay\n\nthe fee\n\nshall pay feeSimple"
    assert suggest(text, "3|shall >> fee") == ["1#1|"]
    assert suggest(text, "2|shall >> no such ending") == []
    assert suggest(text, "0|shall >> fees") == []


def test_one_unit_slips_prioritise_neighbours_even_late_in_a_long_contract() -> None:
    text = "Buyer.\n\n" * 25 + "Nobody.\n\nBuyer."
    options = suggest(text, "26|Buyer")
    assert len(options) == 4
    assert options[:2] == ["25#1|", "27#1|"]
    assert len(set(options)) == 4


def test_repeated_phrases_surface_the_nearest_units_even_when_neither_is_adjacent() -> None:
    text = "Buyer.\n\n" * 24 + "Buyer Buyer.\n\nOne.\n\nTwo.\n\nThree.\n\nBuyer."
    assert suggest(text, "27|Buyer") == ["25#1|", "25#2|", "29#1|", "24#1|"]


def test_nearby_heads_still_need_an_exact_later_ending() -> None:
    text = "shall pay.\n\n" * 20 + "shall pay, shall pay.\n\nfee.\n\nOther.\n\nOther.\n\nshall pay."
    assert suggest(text, "23|shall >> fee") == ["21#1|", "21#2|", "20#1|", "19#1|"]


def test_a_unique_alternative_is_still_an_error_with_the_field_name() -> None:
    draft = {"norms": [{"id": "n2", "type": "obligation", "action": "1|pay the fee"}]}
    _, problems = records.build(draft, "Summary.\n\nBuyer shall pay the fee.")
    assert any("norms n2 action" in p and "2#1|" in p for p in problems)
    assert draft["norms"][0]["action"] == "1|pay the fee"


def test_a_quote_may_start_at_the_last_character_of_a_unit() -> None:
    text = "Pay A\n\nB\n\nC\n\nA\n\nB"
    quotes = spans.Quotes(text)
    for number in [1, 4]:
        start, end = quotes.find(f"{number}|A B")
        assert text[start:end] == "A\n\nB"
    assert suggest(text, "2|A B") == ["1#1|", "4#1|"]


def excerpts(text: str, reference: str) -> list[str]:
    quotes = spans.Quotes(text)
    with pytest.raises(spans.QuoteError):
        quotes.find(reference)
    options = quotes.candidates(reference)
    assert len(options) <= 4
    for candidate, a, b in options:
        assert quotes.find(candidate) == (a, b)
        assert text[a:b] == candidate.split("|", 1)[1]
    return [candidate for candidate, _, _ in options]


def test_excerpts_distinguish_repeated_words_and_prefer_an_exact_match_elsewhere() -> None:
    text = "Buyer must pay the full fee. Buyer may cancel.\n\nBuyer shall pay the fee."
    assert excerpts(text, "1|Buyer") == ["1#1|Buyer", "1#2|Buyer", "2#1|Buyer"]
    assert excerpts(text, "1|pay the fee") == ["2#1|pay the fee"]
    assert excerpts("Buyer " * 8, "1#9|Buyer") == [f"1#{n}|Buyer" for n in range(1, 5)]


@pytest.mark.parametrize(
    "words", ["Pay the service fee", "pay the fee", "pay the contract fee", "pay the service, fee"]
)
def test_suggestions_copy_the_actual_words_and_whitespace(words: str) -> None:
    text = "📄 Payable today. We must pay the “service”\r\nfee."
    assert excerpts(text, "1|" + words) == ["1#1|pay the “service”\r\nfee"]


@pytest.mark.parametrize(
    ("words", "source"),
    [
        ("pay the $50 fee", "pay the £50 fee"),
        ("pay within 60 days", "pay within 30 days"),
        ("Buyer shall pay the fee", "Buyer shall not pay the fee"),
        ("Buyer may pay the fee", "Buyer must pay the fee"),
        ("give written notice before delivery", "give written notice after delivery"),
        ("pay the charge", "pay the fee"),
        ("pay the full charge promptly", "pay the overdue fee promptly"),
        ("pay A to B promptly", "pay to A B promptly"),
        ("pay the fee", "Other.\n\npay the full fee"),
        ("pay >> charge", "pay the fee"),
    ],
)
def test_no_guess_for_changed_figures_polarity_or_unanchored_phrases(words: str, source: str) -> None:
    assert excerpts(source, "1|" + words) == []


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Buyer can pay the fee", "Buyer cannot pay the fee"),
        ("Buyer can pay the fee", "Buyer can’t pay the fee"),
        ("Buyer won't pay the fee", "Buyer can’t pay the fee"),
        ("Buyer isn't liable for loss", "Buyer wasn’t liable for loss"),
        ("pay by 1 June", "pay on 1 June"),
        ("pay through 1 June", "pay until 1 June"),
        ("pay within 30 business days", "pay within 30 calendar days"),
        ("pay within 30 days of delivery", "pay within 30 months of delivery"),
        ("pay by 1 Jun 2027", "pay by 1 Jul 2027"),
        ("pay by Monday next week", "pay by Friday next week"),
        ("pay before 5am on Monday", "pay before 5pm on Monday"),
        ("pay at least 5 pounds", "pay at most 5 pounds"),
        ("pay no more than 5 pounds", "pay no fewer than 5 pounds"),
        ("pay on or before 1 June", "pay on and before 1 June"),
        ("pay < 50 per item", "pay <= 50 per item"),
        ("pay ≤ 50 per item", "pay ≥ 50 per item"),
        ("pay the 50 USD fee", "pay the 50 GBP fee"),
        ("pay the US$50 fee", "pay the C$50 fee"),
        ("pay 50 US dollars today", "pay 50 Canadian dollars today"),
        ("pay the ₩50 fee", "pay the ₽50 fee"),
        ("convert the USD/EUR balance", "convert the USD/GBP balance"),
        ("convert the HKD / NZD balance", "convert the HKD / MXN balance"),
    ],
)
def test_similar_phrases_cannot_swap_critical_terms(left: str, right: str) -> None:
    assert excerpts(left, "1|" + right) == []
    assert excerpts(right, "1|" + left) == []


@pytest.mark.parametrize(
    ("words", "source"),
    [
        ("Buyer won't pay the fee", "Buyer won’t pay the full fee"),
        ("Buyer isn’t liable for loss", "Buyer isn't liable for that loss"),
        ("convert the USD/EUR balance", "convert the USD / EUR balance"),
        ("pay a $50 fee", "pay the $50 fee"),
        ("pay a business-day fee", "pay a business day fee"),
    ],
)
def test_equivalent_typography_and_small_edits_still_offer_the_original(words: str, source: str) -> None:
    assert excerpts(source, "1|" + words) == ["1#1|" + source]


def test_inspection_is_opt_in_and_never_accepts_or_edits_a_draft(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = "📄 Buyer shall pay the “service”\nfee."
    ref = "1|pay the fee"
    draft = {"norms": [{"id": "n1", "type": "obligation", "action": ref}]}
    monkeypatch.setattr(store, "TEXTS", tmp_path)
    (tmp_path / "demo.txt").write_text(source, encoding="utf-8", newline="")
    path = tmp_path / "demo.candidate.json"
    path.write_text(json.dumps(draft), encoding="utf-8")
    before = {file: file.read_bytes() for file in tmp_path.iterdir()}
    args = ["dataset", "check-draft", str(path)]
    monkeypatch.setattr(sys, "argv", args)
    assert commands.main() == 1
    ordinary = capsys.readouterr().out
    assert "norms n1 action" in ordinary
    assert "Inspect" not in ordinary
    monkeypatch.setattr(sys, "argv", [*args, "--suggest"])
    assert commands.main() == 1
    report = capsys.readouterr().out
    assert ordinary.rstrip() in report
    ((candidate, a, b),) = spans.Quotes(source).candidates(ref)
    assert f"Inspect {json.dumps(candidate, ensure_ascii=False)} at [{a}, {b})" in report
    assert "Buyer shall" in report
    assert "Impact comparison skipped" not in report
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == before
    assert records.build(draft, source, suggest=True)[0]["norms"] == []
    draft["norms"][0]["action"] = candidate
    assert records.build(draft, source, suggest=True) == records.build(draft, source)


def test_repeated_words_have_distinct_context_without_marking_up_the_source() -> None:
    source = '📄 Buyer pays\r\n"Buyer".'
    draft = {"parties": [dict(id="p1", name="Buyer", kind="company", at="1|Buyer")]}
    _, (report,) = records.build(draft, source, suggest=True)
    for n, start in enumerate((source.index("Buyer"), source.rindex("Buyer")), 1):
        end = start + len("Buyer")
        candidate = f"1#{n}|Buyer"
        assert spans.Quotes(source).find(candidate) == (start, end)
        before = json.dumps(source[:start], ensure_ascii=False)
        after = json.dumps(source[end:], ensure_ascii=False)
        assert f'Inspect "{candidate}" at [{start}, {end})\n    Before {before}  After {after}' in report


def test_multiple_quote_failures_are_listed_in_stable_field_order() -> None:
    draft = {
        "norms": [dict(id="n1", type="obligation", trigger="1|must", action="1|send")],
        "amounts": [dict(id="a1", kind="cap", measure="1|dollars", base="1|price", at="1|fee")],
    }
    _, errors = records.build(draft, "Other text.", suggest=True)
    assert [error.partition(":")[0] for error in errors] == [
        "amounts a1 at",
        "amounts a1 base",
        "amounts a1 measure",
        "norms n1 action",
        "norms n1 trigger",
    ]


@pytest.mark.parametrize("errors", ["strict", "replace"])
def test_ascii_diagnostics_round_trip_json_and_continue_to_the_next_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: str
) -> None:
    source = '📄 Buyer shall pay the “café” \\ "😀"\r\nfee.'
    monkeypatch.setattr(store, "TEXTS", tmp_path)
    monkeypatch.setattr(store, "LABELS", tmp_path)
    (tmp_path / "demo.txt").write_text(source, encoding="utf-8", newline="")
    row = dict(id="n1", type="obligation", action="1|pay")
    layers, problems = records.build({"norms": [row]}, source)
    assert not problems
    store.save(store.prepare("demo", {}, layers, source_text=source, guide="1.7"))
    first, second = tmp_path / "demo.é.json", tmp_path / "demo.next.json"
    first.write_text(json.dumps({"norms": [dict(row, action="1|pay the service fee")]}), encoding="utf-8")
    second.write_text(json.dumps({"norms": [dict(row, id="β")]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["dataset", "check-draft", "--suggest", "--impact", str(first), str(second)])
    target = io.BytesIO()
    with io.TextIOWrapper(target, encoding="ascii", errors=errors, write_through=True) as stream:
        with redirect_stdout(stream):
            assert commands.main() == 1
            assert sys.stdout is stream
            assert (stream.encoding, stream.errors) == ("ascii", errors)
        report = target.getvalue().decode("ascii")
    candidate, _ = json.JSONDecoder().raw_decode(report.partition("Inspect ")[2])
    a, b = spans.Quotes(source).find(candidate)
    assert source[a:b] == source[source.index("pay") : -1]
    assert candidate.split("|", 1)[1] == source[a:b]
    assert f"at [{a}, {b})" in report
    assert r"demo.\u00e9.json: Impact comparison skipped" in report
    assert report.count("Impact comparison skipped") == 1
    assert report.index("Impact comparison skipped") < report.index("demo.next.json")
    assert r"New records: \u03b2" in report
