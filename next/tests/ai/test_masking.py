"""Masked names never reach a model, and everything maps back to the source."""

from __future__ import annotations

import re
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext.ai import Asker, Field, Mask, MaskLeakError, Request
from lexnext.core.document import Document
from tests.ai.fakes import NOTHING, Fake, gives, points, says

ACME = Mask({"Acme Ltd": "Buyer One"})


def masked(names, text: str) -> str:
    """The view, after checking that hiding the text directly gives the same."""
    mask = names if isinstance(names, Mask) else Mask(names)
    view = mask.view(Document(text)).text
    assert mask.hide(text) == view
    mask.check(view)
    return view


def everything_sent(model: Fake) -> str:
    return "\n".join(
        f"{r.system}\n{r.document}\n{r.task}\n{r.schema}" for r in model.requests
    ).casefold()


# Finding names


@pytest.mark.parametrize(
    "spelling",
    [
        "Acme Ltd",
        "ACME LTD",
        "acme   ltd",
        "Acme\nLtd",
        "Acme\r\n   Ltd",
        "Acme\u00a0Ltd",
        "Acme_Ltd",
        "Ac\u00adme Ltd",
        "Acme\u200b Ltd",
        "Ac-\nme Ltd",
        "Ac\u2010\r\n me Ltd",
    ],
)
def test_ways_to_write_a_name(spelling: str) -> None:
    assert masked(ACME, f"Fees of {spelling} are due.") == "Fees of Buyer One are due."


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("", "'s"),
        ("", "\u2019s"),
        ("(", ")"),
        ('"', '",'),
        ("____", "____"),
        ("www.", ".com"),
        ("1", ""),
        ("", "\u00b9"),
        ("", "1"),
        ("甲方为", "的"),
        ("و", ""),
    ],
)
def test_what_may_touch_a_name(before: str, after: str) -> None:
    assert masked(ACME, f"{before}Acme Ltd{after}") == f"{before}Buyer One{after}"


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("O'Neil", "O\u2019NEIL"),
        ("O\u2019Neil", "O'Neil"),
        ("Smith-Jones", "Smith\u2011Jones"),
        ("Müller", "Mu\u0308ller"),
        ("Mu\u0308ller", "MÜLLER"),
        ("Weiß GmbH", "WEISS GMBH"),
        ("Weiss", "Weiß"),
        ("Griffith", "Gri\ufb03th"),
        ("Griffith", "Gri\ufb00ith"),
        ("istanbul", "\u0130stanbul"),
        ("Kelvin", "\u212aelvin"),
        ("北京宏达公司", "北京宏达公司"),
        ("C++ (UK) [2] $x|y^.*", "c++ (uk) [2] $X|Y^.*"),
        ("Acme Inc.", "Acme Inc."),
        ("3M", "3m"),
    ],
)
def test_a_name_in_another_form(name: str, written: str) -> None:
    text = f"By {written}, today."
    assert masked([name], text) == "By Name1, today."
    # The sentence that follows without a space must not hide a name that ends in a stop.
    assert masked(["Acme Inc."], "Acme Inc.The") == "Name1The"


def test_a_name_inside_another_word_or_number_is_left() -> None:
    assert masked(["Ann", "3M", "Fund 1"], "Annex, Anna, 13M, Fund 12.") == (
        "Annex, Anna, 13M, Fund 12."
    )


def test_the_longest_name_wins() -> None:
    names = {"Acme": "A", "Acme Holdings": "B", "Acme Holdings Ltd": "C"}
    text = "Acme, Acme Holdings, Acme\nHoldings Ltd"
    assert masked(names, text) == "A, B, C"
    assert masked(list(names), text) == "Name1, Name2, Name3"


def test_digits_after_a_name_do_not_make_another_stand_in() -> None:
    names = [f"Party {letter}" for letter in "ABCDEFGHIJKL"]
    mask = Mask(names)
    text = "Party A2 pays Party L."
    view = mask.view(Document(text))
    assert view.text == "Name1 2 pays Name12."
    assert mask.reveal("Name1 pays Name12") == "Party A pays Party L"
    start = view.text.index("2 pays")
    assert view.to_source(start, start + 1).start == text.index("2 pays")


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(["Acme", "ACME", "Bo+", "é", " ", "\n", "x", "1", "_", "."])))
def test_every_other_character_maps_back(parts: list[str]) -> None:
    text = "".join(parts)
    mask = Mask({"Acme": "Alpha", "Bo+": "Beta"})
    view = mask.view(Document(text))
    mask.check(view.text)
    for match in re.finditer(r"Alpha|Beta|.", view.text, re.DOTALL):
        span = view.to_source(match.start(), match.end())
        source = text[span.start : span.end]
        assert source.casefold() == {"Alpha": "acme", "Beta": "bo+"}.get(
            match[0], match[0].casefold()
        )


def test_many_names_in_a_long_document_are_quick() -> None:
    names = [f"Company {n} GmbH" for n in range(200)]
    started = time.perf_counter()
    masked(names, "The parties agree with Company 7 GmbH. " * 1000)
    masked(["a b"], "a" + " " * 50_000 + "a" + "-\n" * 20_000)
    assert time.perf_counter() - started < 10


# Masks that cannot work


@pytest.mark.parametrize(
    "names",
    [
        {"": "X"},
        {" ": "X"},
        {"Acme": ""},
        {"Acme": "X\n"},
        {"Acme": "<X>"},
        {"Acme": "X", "Bolt": "x"},
        {"Acme": "New Acme"},
        {"Smith": "Jones", "Jones": "Smith"},
    ],
)
def test_masks_that_are_refused(names: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="stand-in") as caught:
        Mask(names)
    assert "Acme" not in str(caught.value)


def test_a_single_string_is_refused() -> None:
    with pytest.raises(TypeError):
        Mask("Acme")


def test_a_stand_in_that_is_already_in_the_document_is_refused() -> None:
    with pytest.raises(ValueError, match="already used"):
        ACME.view(Document("BUYER\nONE and Acme Ltd"))


def test_a_mask_does_not_show_its_names() -> None:
    assert repr(ACME) == "Mask(names=1)"
    assert not Mask([])
    assert Mask([]).hide("Acme") == Mask([]).reveal("Acme") == "Acme"


# Whole questions


TEXT = "Preamble.\n\nACME\n Ltd shall pay Bolt Co $500 within 30 days of the invoice."
SEEN = "Buyer One shall pay Seller $500 within 30 days of the invoice."
NAMES = {"Acme Ltd": "Buyer One", "Bolt Co": "Seller"}


def test_a_question_and_its_answer() -> None:
    model = Fake(points(("Buyer One pays Seller $500.", "Buyer One")))
    answer = Asker(model, mask=NAMES).ask(TEXT, "What does acme ltd pay to Bolt Co?")
    assert answer.text == "Acme Ltd pays Bolt Co $500."
    quote = answer.quotes[0]
    assert quote.text == TEXT[quote.start : quote.end] == TEXT[11:]
    assert model.judged
    sent = everything_sent(model)
    assert "acme" not in sent
    assert "bolt" not in sent


def test_a_name_that_the_model_guesses_is_not_repeated_to_it() -> None:
    guess = says(("Acme Ltd pays $500.", TEXT[11:]), ("Bolt Co is paid.", "Bolt Co made this up."))
    model = Fake(guess)
    Asker(model, mask=NAMES, read="all").ask(TEXT, "Who pays?")
    assert len(model.requests) > 1
    sent = everything_sent(model)
    assert "acme" not in sent
    assert "bolt" not in sent


def test_a_name_in_a_field_description() -> None:
    fee = Field("fee", "What Acme Ltd pays", type="text")
    model = Fake(gives(fee=[("Buyer One", SEEN)]))
    result = Asker(model, mask=NAMES).fill(TEXT, [fee])["fee"]
    assert result.value == "ACME\n Ltd"
    assert result.found[0].position is not None
    assert result.found[0].position.start == 11
    assert "acme" not in everything_sent(model)


@pytest.mark.parametrize(
    "field",
    [
        Field("payer", "Who pays?", type="choice", choices=("Acme Ltd", "nobody")),
        Field("payer", "Who pays?", type="choice", choices=("Acme\nLtd", "nobody")),
        Field("payer", "Who pays?", type="choice", choices=("Acme\u00a0Ltd", "nobody")),
        Field("payer", "Who pays?", type="choice", choices=("'Acme\"\\Acme Ltd", "nobody")),
        Field("acme_ltd_fee", "The fee"),
    ],
)
def test_names_in_choices_and_field_names_stop_everything(field: Field) -> None:
    model = Fake(NOTHING)
    with pytest.raises(MaskLeakError) as caught:
        Asker(model, mask=NAMES).fill(TEXT, [field])
    assert "Acme" not in str(caught.value)
    assert model.requests == []


def test_the_markers_do_not_give_away_a_hash_of_the_real_text() -> None:
    # Whoever has the masked text could otherwise test guesses at the names.
    def shown(text: str, name: str) -> Request:
        model = Fake(NOTHING)
        Asker(model, mask={name: "Buyer One"}).ask(text, "Who pays?")
        return model.requests[0]

    assert shown("Acme pays.", "Acme") == shown("Bolt pays.", "Bolt")
