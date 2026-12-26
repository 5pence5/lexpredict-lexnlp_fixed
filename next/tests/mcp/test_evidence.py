"""Check the boundaries and source positions of the quotes an assistant relies on."""

from __future__ import annotations

from pathlib import Path

import pytest

from lexnext import Annotation, Document
from lexnext.mcp import Folders, RefusedError, Toolbox
from lexnext.mcp.contracts import Contract
from lexnext.mcp.quotes import check_quotes
from lexnext.mcp.show import one_line

from ..readers.word.build import docx, para, run


def contract(text: str) -> Contract:
    return Contract("test.txt", Document(text))


@pytest.mark.parametrize(
    ("text", "invalid", "valid"),
    [
        ("The adjustment is -$500.", "$500", "-$500"),
        ("The adjustment is +$500.", "$500", "+$500"),
        ("The fee is USD 500 and 10% of sales.", "500", "USD 500"),
        ("The fee is 500 EUR.", "500", "500 EUR"),
        ("The fee is GBP\u202f2,000.", "2,000", "GBP 2,000"),
        ("The adjustment is \u2212 $500.", "$500", "\u2212 $500"),
        ("Allow 1 000 days.", "1", "1 000"),
        ("Allow 1\u202f000 days.", "000 days", "1 000 days"),
        ("The cap is $5 million.", "$5", "$5 million"),
        ("The fee is 5 percent.", "5", "5 percent"),
        ("Apply 5.25%.", "5.25", "5.25%"),
        ("A non-exclusive licence.", "exclusive", "non-exclusive"),
        ("A term of 5 to 10 years.", "10 years", "5 to 10 years"),
        ("Use Section 5.3.", "Section 5", "Section 5.3"),
        ("You can't assign.", "can", "can't"),
    ],
)
def test_no_piece_of_a_word_or_figure(text: str, invalid: str, valid: str) -> None:
    bad, good = check_quotes(contract(text), [invalid, valid])
    assert bad["found"] is False
    assert good["found"] is True


def test_omissions_keep_positions_and_explain_the_risk(tmp_path: Path) -> None:
    text = "1. The  Buyer shall\r\nnot pay  $500 unless the Seller agrees."
    (tmp_path / "agreement.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]))
    joined, part, whole = tools.check_quotes(
        "agreement.txt",
        ["The Buyer shall ... pay $500", "pay $500", text[3:]],
    )["items"]
    assert joined["found"] is True
    assert "not" in joined["warning"]
    assert joined["left_out"] == ["not"]
    assert [text[a:b] for a, b in joined["at"]] == ["The  Buyer shall", "pay  $500"]
    assert part["found"] is True
    assert "warning" in part
    start, end = part["context_at"]
    assert "unless" in tools.read_clause("agreement.txt", start=start, end=end)["text"]
    assert whole["found"] is True
    assert "warning" not in whole


def test_the_omission_warning_looks_past_the_preview() -> None:
    text = "The Seller shall " + "as agreed " * 40 + "not transfer the licence."
    (answer,) = check_quotes(contract(text), ["The Seller shall ... transfer the licence"])
    assert answer["found"] is True
    assert "not" not in answer["left_out"][0]
    assert "not" in answer["warning"]


def test_a_later_complete_passage_wins_over_short_cross_clause_pairs() -> None:
    text = "".join(f"{2 * i + 1}. Alpha\n{2 * i + 2}. Omega\n" for i in range(24))
    text += "49. Alpha then on the day of delivery Omega."
    (answer,) = check_quotes(contract(text), ["Alpha ... Omega"])
    assert answer["found"] is True
    assert answer["clause"] == "49"
    assert answer["left_out"] == ["then on the day of delivery"]


def test_unnumbered_opening_and_a_clause_are_separate_passages() -> None:
    text = "Opening line\n1. This section shall close."
    (answer,) = check_quotes(contract(text), ["Opening ... shall close"])
    assert answer["found"] == "in pieces"


def test_quotes_cannot_join_nonconsecutive_pages() -> None:
    text = "Pay within\n\nninety days."
    gap = Annotation("reading.gap", 10, 12)
    source = Contract("agreement.pdf", Document(text, annotations=(gap,)))
    direct, parts, one = check_quotes(
        source, ["Pay within ninety days", "Pay ... days", "ninety days"]
    )
    assert direct["found"] is False
    assert parts["found"] == "in pieces"
    assert one["at"] == [12, 23]


def test_repeated_and_overlapping_phrases_keep_their_positions() -> None:
    text = "\n\n  fee  fee\t\tfee \n"
    first, repeated = check_quotes(contract(text), ["fee fee", "fee ... fee ... fee"])
    assert first["times"] == 2
    assert first["at"] == [4, 12]
    assert repeated["at"] == [[4, 7], [9, 12], [14, 17]]


def test_terms_with_and_without_a_cut_in_the_same_document() -> None:
    text = "The adjustment is -$500. The deposit is $500."
    (answer,) = check_quotes(contract(text), ["$500"])
    assert answer["at"] == [text.rindex("$"), len(text) - 1]
    assert "times" not in answer


def test_too_many_ellipses_are_reported() -> None:
    with pytest.raises(RefusedError, match="at most 10"):
        check_quotes(contract("Pay on time."), [" ... ".join(["Pay"] * 11)])


@pytest.mark.parametrize("suffix", [".html", ".docx"])
def test_the_quote_includes_a_struck_negation(tmp_path: Path, suffix: str) -> None:
    file = tmp_path / ("terms" + suffix)
    if suffix == ".html":
        file.write_bytes(b"<p>The Buyer shall <s>not</s> pay $500.</p>")
    else:
        file.write_bytes(
            docx(para(run("The Buyer shall ") + run("not", "<w:strike/>") + run(" pay $500.")))
        )
    tools = Toolbox(Folders([tmp_path]))
    whole, short, fragment = tools.check_quotes(
        file.name, ["The Buyer shall not pay $500.", "The Buyer shall ... pay $500.", "pay $500"]
    )["items"]
    struck = [{"at": [16, 19], "quote": "not"}]
    for answer in (whole, short, fragment):
        assert answer["found"] is True
        assert answer["struck"] == struck
        assert "struck out" in answer["warning"]
    assert "not" in short["warning"]
    assert tools.read_clause(file.name)["struck"] == struck
    assert tools.read_clause(file.name, start=17, end=22)["struck"] == [
        {"at": [17, 19], "quote": "ot"}
    ]
    assert "struck" not in tools.read_clause(file.name, start=20)


def test_words_crossed_out_in_an_amount_are_visible_in_facts(tmp_path: Path) -> None:
    file = tmp_path / "terms.html"
    file.write_bytes(b"<p>Pay <strike>$500</strike> or $700.</p>")
    first, other = Toolbox(Folders([tmp_path])).get_facts(file.name, ["money"])["items"]
    assert first["struck"] == [{"at": [4, 8], "quote": "$500"}]
    assert "struck" not in other


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_rate_has_its_own_quote_and_positions(tmp_path: Path, newline: str) -> None:
    text = (
        f"Pay £5 per user{newline}per month. Interest is 3% a year. The fee is 75 bps per annum. "
        "Pay USD [**] per share. The deposit is £500."
    )
    file = tmp_path / "fees.txt"
    file.write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    page = tools.get_facts(file.name, ["money", "percent"])
    fee, interest, points, blank, flat = page["items"]
    assert fee["value"] == {"amount": "5", "currency": "GBP"}
    assert interest["value"] == "3"
    assert points["value"] == "0.75"
    assert "value" not in blank
    assert flat["quote"] == "£500"
    assert "per" not in flat
    assert "rate" not in flat
    for item, figure, wording, unit in [
        (fee, "£5", f"£5 per user{newline}per month", "user per month"),
        (interest, "3%", "3% a year", "year"),
        (points, "75 bps", "75 bps per annum", "year"),
        (blank, "USD [**]", "USD [**] per share", "share"),
    ]:
        assert item["quote"] == text[slice(*item["at"])] == figure
        assert item["per"] == unit
        rate = item["rate"]
        assert rate["quote"] == one_line(wording)
        assert text[slice(*rate["at"])] == wording
        (full,) = tools.check_quotes(file.name, [rate["quote"]])["items"]
        assert full["found"] is True
        assert "warning" not in full
    assert file.read_bytes() == text.encode()


@pytest.mark.parametrize("suffix", [".html", ".docx"])
def test_a_struck_unit_is_visible_in_the_rate(tmp_path: Path, suffix: str) -> None:
    file = tmp_path / ("fees" + suffix)
    if suffix == ".html":
        file.write_bytes(b"<p>Pay $5 per <s>share</s>.</p>")
    else:
        file.write_bytes(docx(para(run("Pay $5 per ") + run("share", "<w:strike/>") + run("."))))
    (item,) = Toolbox(Folders([tmp_path]), locale="en").get_facts(file.name, ["money"])["items"]
    assert item["quote"] == "$5"
    assert "struck" not in item
    assert item["rate"]["quote"] == "$5 per share"
    assert item["rate"]["struck"] == [{"quote": "share", "at": [11, 16]}]


def test_report_when_only_the_first_strikes_are_shown() -> None:
    text = "word " * 25
    changes = tuple(Annotation("emphasis.strike", i, i + 4) for i in range(0, len(text), 5))
    source = Contract("t.docx", Document(text, annotations=changes))
    quote = source.quote(0, len(text))
    assert len(quote["struck"]) == 20
    assert quote["more_struck"] == 5
