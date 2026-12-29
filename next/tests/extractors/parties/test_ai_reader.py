# SPDX-License-Identifier: MIT
"""Parties listed by a model and checked against the text. All names are invented."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from lexnext import Engine, Registry, extract
from lexnext.ai import Destination, ModelError, Reply, Request, SendingNotAllowedError
from lexnext.extractors.parties import extract_parties, read_parties
from lexnext.extractors.parties.ai_reader import request_for, view_of
from lexnext.extractors.parties.plugin import register_with_model


@dataclass
class _Fake:
    """Says what it is told to say, and keeps what it was asked."""

    says: object
    host: str = "localhost"
    finish: str = "done"
    asked: list[Request] = field(default_factory=list)
    name: str = "fake"
    allow_send_to: str | None = None
    context_tokens: int = 8192

    @property
    def destination(self) -> Destination:
        return Destination(self.host, on_this_machine=self.host == "localhost")

    def generate(self, request: Request) -> Reply:
        self.asked.append(request)
        text = self.says if isinstance(self.says, str) else json.dumps({"parties": self.says})
        return Reply(text, self.name, self.finish)  # type: ignore[arg-type]


def _said(name: str, *called: str) -> dict[str, object]:
    return {"name": name, "called": list(called), "role": ""}


_TERMS = (
    "Hall hire\n\nThe Events Team of Alder Town Council looks after the hall. The hirer locks the "
    "door. A visitor may look round. The hirer pays the Council before the day.\n"
)


def test_model_finds_parties_that_the_rules_miss():
    found = read_parties(
        _TERMS, model=_Fake([_said("Alder Town Council", "the Council"), _said("the hirer")])
    )
    council, hirer = found.parties
    assert council.name == "Alder Town Council"
    assert _TERMS[council.start : council.end] == "Alder Town Council"
    assert hirer.name is None
    assert "hirer" in {a.text.removeprefix("the ") for a in hirer.aliases}
    assert len(found.mentions_of(hirer.id)) == 2


def test_name_that_is_not_in_the_text_is_never_returned():
    found = read_parties(_TERMS, model=_Fake([_said("Birch Borough Council", "Lessor")]))
    assert found.parties == ()


def test_rules_complete_what_the_model_lists_and_drop_the_rest():
    text = (
        "This agreement is made between Alder Oil, Inc., a Delaware corporation (the “Seller”), "
        "and Birch Capital LLC, a Nevada limited liability company (the “Buyer”).\n"
    )
    seller = read_parties(text, model=_Fake([_said("Alder  Oil, Inc.")])).parties
    assert [(p.name, p.role, p.jurisdiction_code) for p in seller] == [
        ("Alder Oil, Inc.", "Seller", "US-DE")
    ]


def test_same_party_twice_is_one():
    twice = [_said("Alder Town Council"), _said("ALDER TOWN COUNCIL", "Council")]
    assert len(read_parties(_TERMS, model=_Fake(twice)).parties) == 1


@pytest.mark.parametrize("says", ["not json", "[]", '{"parties": 3}'])
def test_bad_reply_is_an_error(says: str):
    with pytest.raises(ModelError):
        read_parties(_TERMS, model=_Fake(says))


def test_reply_cut_short_is_an_error():
    with pytest.raises(ModelError):
        read_parties(_TERMS, model=_Fake([], finish="length"))


def test_odd_items_are_skipped():
    says = json.dumps({"parties": [1, {"name": 2}, {"name": "", "called": [3]}, _said("(")]})
    assert read_parties(_TERMS, model=_Fake(says)).parties == ()


def test_nothing_is_sent_to_another_machine_unasked():
    model = _Fake([], host="models.example.com")
    with pytest.raises(SendingNotAllowedError):
        read_parties(_TERMS, model=model)
    assert model.asked == []


def test_long_text_is_sent_as_its_two_ends():
    text = "Start. " + "middle " * 9000 + "The end."
    shown = view_of(text)
    assert len(shown) < 19_000
    assert shown.startswith("Start.")
    assert shown.endswith("The end.")
    assert shown in request_for(text).document


def test_as_an_extractor():
    registry = Registry()
    register_with_model(registry, _Fake([_said("the hirer")]))
    (party,) = extract(_TERMS, locale="en", kinds={"party"}, engine=Engine(registry))
    assert party.provenance.extractor_id == "parties.model"
    assert party.provenance.rule_id == "model_only"


@pytest.mark.parametrize(
    "name",
    [
        "CRA LIMITED",
        "Waka Kotahi Alder Agency",
        "Government of the Birch Islands",
        "THE ALDER COMPANY OF AUSTRALIA LIMITED",
    ],
)
def test_small_words_inside_a_name_are_kept(name: str):
    text = f"The parties below agree as follows.\n\nSigned for {name} on the day above.\n"
    (party,) = read_parties(text, model=_Fake([_said(name)])).parties
    assert party.name == text[party.start : party.end]
    assert party.name.removeprefix("THE ") == name.removeprefix("THE ")


def test_marks_may_have_another_shape():
    text = "This note is from Reed’s Boats – Alder.\n"  # noqa: RUF001
    (party,) = read_parties(text, model=_Fake([_said("Reed's Boats - Alder")])).parties
    assert party.name == "Reed’s Boats – Alder"  # noqa: RUF001


def test_says_whether_the_rules_found_a_party_too():
    text = (
        "This agreement is made between Alder Oil, Inc., a Delaware corporation (the “Seller”), "
        "and Birch Capital LLC, a Nevada limited liability company (the “Buyer”). Cedar Parks "
        "Service is bound as well.\n"
    )
    said = [_said("Alder Oil, Inc."), _said("Birch Capital LLC"), _said("Cedar Parks Service")]
    parties = read_parties(text, model=_Fake(said)).parties
    assert [p.rules_agree for p in parties] == [True, True, False]
    assert [p.rules_agree for p in extract_parties(text).parties] == [None, None]


def test_the_trained_model_gets_its_own_shorter_request():
    text = "A" * 10_000 + "B" * 10_000
    general, own = request_for(text), request_for(text, trained=True)
    assert len(own.document) < len(general.document)
    assert view_of(text, trained=True) == "A" * 5_500 + "\n\n[...]\n\n" + "B" * 2_000
    assert own.schema == general.schema
    assert len(own.task) < len(general.task)


_BLOCK = "{0}\n\nBy: /s/ {1}\nName: {1}\nTitle: Vice President\n\n"
_LOAN = (
    "CREDIT AGREEMENT\n\nThis Credit Agreement is made among Alder Foods, Inc. (the "
    '"Borrower") and the banks and other lenders party hereto (the "Lenders").\n\n'
    + "The Borrower repays each loan on its due date.\n\n" * 8
    + "IN WITNESS WHEREOF, the parties have signed this Agreement.\n\n"
    + _BLOCK.format("ALDER FOODS, INC.", "Ann Lee")
    + _BLOCK.format("BIRCH BANK, N.A.", "Bo Ray")
    + _BLOCK.format("CEDAR BANK, N.A.", "Cy Dell")
)


def test_members_of_a_group_are_read_from_the_signature_pages():
    said = [_said("Alder Foods, Inc.", "Borrower"), _said("Lenders", "Lenders")]
    found = read_parties(_LOAN, model=_Fake(said))
    assert [p.name for p in found.parties] == [
        "Alder Foods, Inc.",
        "BIRCH BANK, N.A.",
        "CEDAR BANK, N.A.",
    ]


def test_signers_are_not_added_when_no_group_is_named():
    text = _LOAN.replace('the banks and other lenders party hereto (the "Lenders")', "others")
    found = read_parties(text, model=_Fake([_said("Alder Foods, Inc.", "Borrower")]))
    assert [p.name for p in found.parties] == ["Alder Foods, Inc."]


@pytest.mark.parametrize(
    "name",
    [
        "Birch Capital Partners, L.P.",
        "First Community Banks, Inc.",
        "First Community Banks",
        "Alder Investors LLC",
        "The Partners Group",
        "Lenders Holding Corp.",
    ],
)
@pytest.mark.parametrize("group", [True, False])
def test_a_company_with_a_group_word_in_its_name_is_kept(name, group):
    text = _LOAN.replace("Alder Foods, Inc.", name).replace("ALDER FOODS, INC.", name.upper())
    said = [_said(name, "Borrower")] + [_said("Lenders", "Lenders")] * group
    found = read_parties(text, model=_Fake(said))
    assert [p.name for p in found.parties] == [name, "BIRCH BANK, N.A.", "CEDAR BANK, N.A."]


@pytest.mark.parametrize(
    "group",
    ["the Lenders", "Loan Parties", "THE SEVERAL BANKS", "Lenders from time to time party hereto"],
)
def test_the_name_of_a_group_gives_way_to_its_members(group):
    text = _LOAN.replace("the banks and other lenders party hereto", group)
    found = read_parties(text, model=_Fake([_said("Alder Foods, Inc.", None), _said(group, None)]))
    assert [p.name for p in found.parties][1:] == ["BIRCH BANK, N.A.", "CEDAR BANK, N.A."]


def _names(text: str, *said: dict[str, object]) -> list[str | None]:
    return [p.name for p in read_parties(text, model=_Fake(list(said))).parties]


def test_states_listed_after_being():
    text = (
        "NATIONAL PARTNERSHIP AGREEMENT\n\nAn agreement between\n\n"
        "the Commonwealth of Lomaria; and\n\n"
        "the States and Territories, being:\n\n• New Alder\n• Birchland\n• South Marlow\n\n"
        "The outcome of this agreement will be better roads.\n"
    )
    group = _said("the States and Territories")
    names = _names(text, _said("the Commonwealth of Lomaria"), group)
    assert names == ["Commonwealth of Lomaria", "New Alder", "Birchland", "South Marlow"]


def test_group_that_a_definition_lists():
    text = (
        "PRIZE RULES\n\nEntrants must keep to these rules. "
        "“Prize Organizers” means Alder Foundation, "
        "Birch University and Marlow Trust. The Prize Organizers may end the prize.\n"
    )
    assert _names(text, _said("Prize Organizers")) == [
        "Alder Foundation",
        "Birch University",
        "Marlow Trust",
    ]


def test_group_without_a_list_stays_as_it_is():
    text = "The Tribes shall keep the river clean. The Agency shall pay the Tribes each year.\n"
    found = read_parties(text, model=_Fake([_said("the Tribes"), _said("the Agency")]))
    assert len(found.parties) == 2


@pytest.mark.parametrize("name", ["N/A", "none", "Not applicable", "-"])
def test_no_name_is_not_a_name(name: str):
    text = "The Customer shall pay. N/A. None - not applicable. The Customer shall lock the door.\n"
    found = read_parties(text, model=_Fake([_said(name), _said(name, "Customer")]))
    assert [(p.name, p.role) for p in found.parties] == [(None, "Customer")]


def test_blank_to_fill_in_is_the_role():
    text = "Between <insert full legal Supplier name> and Alder Council. The Supplier shall pay.\n"
    blank, council = read_parties(
        text, model=_Fake([_said("insert full legal Supplier name"), _said("Alder Council")])
    ).parties
    assert (blank.name, blank.role) == (None, "Supplier")
    assert council.name == "Alder Council"


def test_short_form_in_brackets_is_a_label():
    text = "An agreement between Alder Housing Agency (AHA) and Birch Borough Council. AHA pays.\n"
    agency = read_parties(text, model=_Fake([_said("Alder Housing Agency (AHA)")])).parties[0]
    assert agency.name == "Alder Housing Agency"
    assert [a.text for a in agency.aliases] == ["AHA"]
