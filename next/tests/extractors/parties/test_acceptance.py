# SPDX-License-Identifier: MIT
"""Signatures can be printed on the same line as an execution statement."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.introduction import Draft
from lexnext.extractors.parties.mentions import short_names
from lexnext.extractors.parties.records import Alias, Value
from lexnext.extractors.parties.signatures import accepted_pair

FIRST = "NORTH HARBOUR SUPPLIERS, INC."
SECOND = "PIKE BELLS INC."
BODY = "North Harbour Suppliers shall report. North Harbour Suppliers will issue receipts."
CUE = "IN WITNESS WHEREOF, the parties have executed this Agreement."


def _sale(
    intro="This agreement is for Pike Bells, Inc.",
    *,
    body=BODY,
    mark="",
    suffix=":",
    space=" ",
    head="Acceptance by",
):
    return (
        f"{intro}\n\n{body}\n\n{CUE} "
        f"{head} Supplier{mark} {FIRST} By: /s/ Lee Hart{space}"
        f"{head} Client{suffix} {SECOND} By: /s/ Mira Dale"
    )


@pytest.mark.parametrize("space", [" ", "\n", "\n\n"])
@pytest.mark.parametrize("head", ["ACCEPTANCE BY", "Acceptance by"])
@pytest.mark.parametrize(("mark", "suffix"), [("", ":"), (":", ""), (":", ":"), ("", "")])
def test_each_signed_heading_supplies_one_role_company_and_signer(space, head, mark, suffix):
    text = _sale("", body="", head=head, space=space, mark=mark, suffix=suffix)
    supplier, client = extract_parties(text).parties
    for party, role, company, signer in (
        (supplier, "Supplier", FIRST, "Lee Hart"),
        (client, "Client", SECOND, "Mira Dale"),
    ):
        assert (party.name, party.role) == (company, role)
        assert not party.in_introduction
        assert text[party.start : party.end] == company
        assert [s.name for s in party.signatories] == [signer]
        assert [text[s.start : s.end] for s in party.signatories] == [signer]
        assert [text[a.start : a.end] for a in party.aliases if a.stated] == [role]


def test_a_signed_role_enriches_the_existing_record_and_signatures_stop_at_the_next_heading():
    text = _sale().replace("Lee Hart ", "Lee Hart Lee Hart, VP ")
    client, supplier = extract_parties(text).parties
    assert client.in_introduction
    assert (client.name, client.role) == ("Pike Bells, Inc.", "Client")
    assert text[client.start : client.end] == client.name
    assert (supplier.name, supplier.role, supplier.in_introduction) == (FIRST, "Supplier", False)
    assert [(s.name, s.title) for s in supplier.signatories] == [("Lee Hart", "VP")]
    assert [s.name for s in client.signatories] == ["Mira Dale"]
    assert [a.text for a in supplier.aliases if not a.stated] == ["North Harbour Suppliers"]


def test_both_supplier_mentions_refer_to_the_signed_company_through_the_engine():
    text = _sale()
    result = extract(text, locale="en")
    assert not result.issues
    supplier = next(item for item in result if item.kind == "party" and item.text == FIRST)
    assert supplier.value.role == "Supplier"
    assert supplier.value.short_names == ("North Harbour Suppliers",)
    names = [m for m in result if m.kind == "mention.party" and m.text == "North Harbour Suppliers"]
    assert len(names) == 2
    assert {m.id for m in names} <= {
        e.source_id
        for e in result.relations
        if e.kind == "mention.refers_to" and e.target_id == supplier.id
    }


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (CUE, "Specimen."),
        ("Lee Hart", "_____"),
        ("Mira Dale", "_____"),
        ("By: /s/ Lee Hart", "By: Lee Hart"),
        ("Client:", "Supplier:"),
        ("Client:", "Witness:"),
        ("Supplier", "Examiner"),
        (FIRST, "NORTH HARBOUR"),
        (SECOND, "NORTH HARBOUR SUPPLIERS, LTD."),
        ("Acceptance by Client", "Witnessed by Client"),
        ("Lee Hart", "Lee Hart /s/ Lee Hart"),
    ],
)
def test_an_incomplete_or_contradictory_pair_provides_no_new_role_links(old, new):
    text = _sale(body="").replace(old, new)
    assert not accepted_pair(text, [])


def test_no_fuzzy_merging_or_changing_an_earlier_role():
    text = _sale()
    start = text.index("Pike Bells, Inc.")
    existing = Draft("Pike Bells, Inc.", start, start + len("Pike Bells, Inc."))
    known = replace(existing, address=Value("the wharf", 0, 9))
    client, _ = accepted_pair(text, [known])
    assert client.address == known.address
    assert client.aliases[0].text == "Client"
    assert not known.aliases
    for name in ("Pike Belles, Inc.", "Pike Bells, Ltd.", "Lark Inc."):
        assert not accepted_pair(text, [replace(existing, name=name)])
    conflicting = replace(existing, aliases=[Alias("Vendor", 0, 6, is_role=True)])
    assert not accepted_pair(text, [conflicting])
    competing = replace(existing, aliases=[Alias("Supplier", 0, 8, is_role=False)])
    assert not accepted_pair(text, [competing])


@pytest.mark.parametrize(
    "body",
    [
        "North Harbour Suppliers shall report.",
        "North Harbour Suppliers Group will pay. North Harbour Suppliers Ltd will file.",
        "North Harbour will pay. North Harbour shall file.",
        "north harbour suppliers shall report. north harbour suppliers will file.",
    ],
)
def test_do_not_infer_a_role_like_short_name_from_partial_or_isolated_mentions(body):
    text = _sale(body=body)
    supplier = next(d for d in accepted_pair(text, []) if d.name == FIRST)
    assert not any(a.text == "North Harbour Suppliers" for a in short_names(text, supplier, set()))


def test_no_inference_for_another_role_or_a_name_already_claimed():
    text = _sale()
    supplier = next(d for d in accepted_pair(text, []) if d.name == FIRST)
    assert not short_names(text, supplier, {"north harbour suppliers"})
    other = replace(supplier, aliases=[replace(supplier.aliases[0], text="Seller")])
    assert not short_names(text, other, set())
