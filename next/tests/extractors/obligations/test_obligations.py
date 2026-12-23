# ruff: noqa: E501
"""What the obligations extractor finds, in made-up sentences."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lexnext import extract as core_extract
from lexnext.extractors.obligations import Norm, extract
from lexnext.extractors.obligations.plugin import NormValue, ObligationExtractor, register
from lexnext.testing import check_extractor, check_hostile, check_scaling

SAMPLES = [
    "The Supplier shall deliver the Goods to the Buyer within 30 days after receipt of the Order.",
    "If the Fee is late, the Agent may suspend the Services unless the Client objects in writing.",
    "The Tenant shall: (a) pay the Rent; (b) keep the Premises clean; and (c) not sublet the "
    "Premises without the Landlord's consent.",
    "Overdue sums bear interest at 4% per annum.",
    "Nothing here is a duty.",
]
# Each one used to fail when the text stopped after "will", "not be" or "by".
FRAGMENTS = [
    "In no event will the City will be liable, and they will not be the owner of the Site.",
    "All fees will be paid by the Buyer, and the Agent shall be solely responsible for tax.",
    "Upon termination of this Agreement the Licensee shall not be entitled to use the Marks.",
]


def one(text: str) -> Norm:
    norms = extract(text).norms
    assert len(norms) == 1, [n.span.text for n in norms]
    return norms[0]


def texts(spans: tuple[object, ...]) -> list[str]:
    return [s.text for s in spans]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("text", "kind", "trigger", "bearer", "action"),
    [
        ("The Supplier shall deliver the Goods.", "obligation", "shall", "The Supplier", "deliver the Goods"),
        ("You must not share your password.", "prohibition", "must not", "You", "share your password"),
        ("Neither party may assign this Agreement.", "prohibition", "may", "Neither party", "assign this Agreement"),
        ("Acme reserves the right to change the design.", "right", "reserves the right to", "Acme", "change the design"),
        ("The Buyer is entitled to inspect the Goods.", "right", "is entitled to", "The Buyer", "inspect the Goods"),
        ("The Bank is not obliged to make any Advance.", "exemption", "is not obliged to", "The Bank", "make any Advance"),
        ("Neither party shall be liable for any delay.", "exemption", "shall be liable for", "Neither party", "any delay"),
        ("The Fees shall be paid by the Client.", "obligation", "shall", "the Client", "be paid by the Client"),
        ("All invoices shall be paid in euro.", "obligation", "shall", None, "be paid in euro"),
        ("The Agent undertakes to keep the records.", "obligation", "undertakes to", "The Agent", "keep the records"),
        ("The Agent agrees not to solicit any employee.", "prohibition", "agrees not to", "The Agent", "solicit any employee"),
        ("The Seller is responsible for all shipping costs.", "obligation", "is responsible for", "The Seller", "all shipping costs"),
        ("Licensor hereby grants to Licensee a licence to use the Marks.", "right", "hereby grants", "Licensee", "use the Marks"),
        ("In no event shall the Agent disclose the Data.", "prohibition", "In no event shall", "the Agent", "disclose the Data"),
        ("Nothing in this clause shall require the Bank to disclose its records.", "exemption", "shall require", "the Bank", "disclose its records"),
    ],
)  # fmt: skip
def test_force_and_actor(
    text: str, kind: str, trigger: str, bearer: str | None, action: str
) -> None:
    n = one(text)
    assert (n.kind, n.trigger.text) == (kind, trigger)
    assert (n.bearer.text if n.bearer else None) == bearer
    assert n.action.text == action


@pytest.mark.parametrize(
    "text",
    [
        '"Business Day" shall mean any day on which banks are open.',
        "This Agreement shall be governed by the laws of England.",
        "This Agreement shall terminate on 31 December 2030.",
        "The parties met in May 2020.",
        "Costs that may arise are described in Schedule 2.",
        "The Supplier represents that it has the authority to enter into this Agreement.",
        "The Notice shall be deemed received on the next day.",
        "All information Licensor may request is listed in Annex 1.",
    ],
)
def test_statements_are_not_rules(text: str) -> None:
    assert extract(text).norms == ()


def test_list_items_share_actor_and_condition() -> None:
    norms = extract(
        "Upon termination, the Tenant shall: (a) return the keys; (b) remove its goods; and "
        "(c) not enter the Premises."
    ).norms
    assert [(n.label, n.kind, n.action.text) for n in norms] == [
        ("(a)", "obligation", "return the keys"),
        ("(b)", "obligation", "remove its goods"),
        ("(c)", "prohibition", "enter the Premises"),
    ]
    assert {n.bearer.text for n in norms if n.bearer} == {"the Tenant"}
    assert {tuple(texts(n.conditions)) for n in norms} == {("Upon termination",)}


def test_conditions_exceptions_timing_and_counterparty() -> None:
    n = one(
        "If the Buyer rejects the Goods, the Supplier shall refund the price to the Buyer within "
        "10 days after the rejection, unless the Goods were damaged in transit."
    )
    assert texts(n.conditions) == ["If the Buyer rejects the Goods"]
    assert texts(n.exceptions) == ["unless the Goods were damaged in transit"]
    assert texts(n.timing) == ["within 10 days after the rejection"]
    assert texts(n.counterparties) == ["the Buyer"]
    assert n.action.text == "refund the price to the Buyer"


def test_second_verb_shares_the_actor() -> None:
    norms = extract("The Client shall pay the Fee and shall not withhold any part of it.").norms
    assert [(n.kind, n.bearer and n.bearer.text) for n in norms] == [
        ("obligation", "The Client"),
        ("prohibition", "The Client"),
    ]


def test_pronoun_is_resolved() -> None:
    n = one("The Contractor agrees that it will keep the Data secret.")
    assert n.bearer is not None
    assert n.bearer_resolved is not None
    assert (n.bearer.text, n.bearer_resolved.text) == ("it", "The Contractor")


@pytest.mark.parametrize(
    ("text", "cue", "effect"),
    [
        ("Overdue sums bear interest at 4%.", "bear", "Overdue sums bear interest at 4%"),
        (
            "The Supplier shall deliver by 1 May, failing which the fee is reduced by 10%.",
            "failing which",
            "the fee is reduced by 10%",
        ),
    ],
)
def test_consequences(text: str, cue: str, effect: str) -> None:
    (c,) = extract(text).consequences
    assert (c.cue.text, c.effect.text) == (cue, effect)


def labelled() -> list[dict[str, object]]:
    path = Path(__file__).parent / "data" / "contracts.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_span_is_the_exact_source_text() -> None:
    for row in labelled():
        text = str(row["text"])
        for n in extract(text).norms:
            named = [n.span, n.trigger, n.verb, n.action, n.bearer, n.bearer_resolved]
            for s in [*named, *n.counterparties, *n.conditions, *n.exceptions, *n.timing]:
                assert s is None or (text[s.start : s.end] == s.text and s.text == s.text.strip())
                assert s is None or s.text


def test_accuracy_does_not_drop() -> None:
    from scripts.score_obligations import load, score_documents, total

    dev = total(score_documents(load("dev")))
    assert dev["find"].precision >= 0.95
    assert dev["find"].recall >= 0.90
    assert dev["kind and actor"].f1 >= 0.88


def test_plugin_rules() -> None:
    check_extractor(ObligationExtractor(), SAMPLES, "en", setup=register)
    check_scaling(ObligationExtractor(), SAMPLES[2], setup=register)
    check_hostile(ObligationExtractor(), setup=register)


@pytest.mark.parametrize(
    "text",
    [
        "3. Fees and payment\n\n3.1 The Customer shall pay the Fees.",
        "2. Term\n2.1 The Customer shall pay the Fees.",
        "2. Term and renewal\nThe Customer shall pay the Fees.",
        "Section 4 Notices to parties\nThe Customer shall pay the Fees.",
        'Clause 2 now reads: "The Customer shall pay the Fees."\n\n3. Other terms stay.',
    ],
)
def test_title_or_quotation_beside_a_norm(text: str) -> None:
    assert one(text).span.text == "The Customer shall pay the Fees"


@pytest.mark.parametrize(
    ("text", "kind", "actor"),
    [
        ("The CMA and HFEA will protect all information.", "obligation", "The CMA and HFEA"),
        ("The United States will notify the City.", "obligation", "The United States"),
        ("Users will have to upload a tax document.", "obligation", "Users"),
        ("You need to get a permit.", "obligation", "You"),
        ("The Buyer does not have to pay the Fee.", "exemption", "The Buyer"),
    ],
)
def test_public_bodies_and_plain_english(text: str, kind: str, actor: str) -> None:
    norm = one(text)
    assert norm.bearer is not None
    assert (norm.kind, norm.bearer.text) == (kind, actor)


def test_capitals_that_wrap_inside_the_subject() -> None:
    norm = one("EXCEPT FOR SECTION 3.02, NEITHER PARTY'S\nLIABILITY SHALL EXCEED $5,000,000.")
    assert norm.kind == "exemption"


@pytest.mark.parametrize(
    "text",
    [
        "The masculine gender shall include the feminine.",
        "Any reference to the Buyer shall include a reference to its successors.",
        "The Buyer has had the opportunity to ask questions.",
        "IS AND IS LY\nRESPONSIBLE FOR L",
    ],
)
def test_reading_rules_facts_and_debris_are_no_norms(text: str) -> None:
    assert extract(text).norms == ()


def test_subject_stops_before_an_earlier_verb() -> None:
    norm = one("The Note has not been registered and may not be sold.")
    assert norm.subject is not None
    assert (norm.subject.text, norm.action.text) == ("The Note", "be sold")


def test_numbered_list_is_not_a_title() -> None:
    norm = one("The Supplier shall provide the following:\n1. Office space\n2. Cleaning.")
    assert norm.verb.text == "provide"


@pytest.mark.parametrize("text", [*SAMPLES, *FRAGMENTS])
def test_text_cut_anywhere(text: str) -> None:
    for i in range(len(text) + 1):
        for piece in (text[:i], text[i:]):
            for norm in extract(piece).norms:
                assert piece[norm.span.start : norm.span.end] == norm.span.text


def test_cue_without_content_is_no_condition() -> None:
    norm = one("The Buyer shall accept all orders, provided, however, that")
    assert norm.conditions == ()


def test_through_the_core() -> None:
    (found,) = core_extract(SAMPLES[0], kinds=["obligation"], locale="en")
    assert found.value == NormValue(verb="deliver", trigger="shall", actor="The Supplier")
    roles = {p.role: SAMPLES[0][p.start : p.end] for p in found.parts}
    assert roles == {
        "actor": "The Supplier",
        "subject": "The Supplier",
        "trigger": "shall",
        "action": "deliver the Goods to the Buyer",
        "counterparty": "the Buyer",
        "timing": "within 30 days after receipt of the Order",
    }


@pytest.mark.parametrize(
    ("text", "action", "conditions"),
    [
        (
            "The Bank may close the account if the Client breaches this Agreement, moves abroad, or fails to pay.",
            "close the account",
            ["if the Client breaches this Agreement, moves abroad, or fails to pay"],
        ),
        (
            "The Seller shall refund the price at the Buyer's request.",
            "refund the price",
            ["at the Buyer's request"],
        ),
        (
            "The Seller may, at its option, repair the Goods.",
            "repair the Goods",
            [],
        ),
    ],
)
def test_where_a_condition_stops(text: str, action: str, conditions: list[str]) -> None:
    norm = one(text)
    assert norm.action.text == action
    assert texts(norm.conditions) == conditions


def test_people_who_share_an_article_stay_together() -> None:
    norm = one("The Agent shall indemnify the Owner and its officers, employees and agents.")
    assert texts(norm.counterparties) == ["the Owner", "its officers, employees and agents"]
    assert texts(one("The parties shall indemnify each other.").counterparties) == ["each other"]


def test_a_month_is_not_a_person() -> None:
    assert one("The Client shall pay the fee from January to June.").counterparties == ()


def test_a_numbered_list_gives_one_norm_per_item() -> None:
    text = (
        "In carrying out the Services Acme undertakes to the Customer that it shall:-\n"
        "2.2.1 comply with all laws;\n2.2.2 not copy the Data; and\n2.2.3 keep records.\n"
    )
    norms = extract(text).norms
    assert [n.action.text for n in norms] == [
        "comply with all laws",
        "copy the Data",
        "keep records",
    ]
    assert [n.kind for n in norms] == ["obligation", "prohibition", "obligation"]
    assert {n.bearer_resolved.text for n in norms if n.bearer_resolved} == {"Acme"}
    assert all(n.bearer_resolved for n in norms)


@pytest.mark.parametrize(
    ("text", "kind", "actor"),
    [
        ("[Local authority's name] agrees to share key contacts.", "obligation", "Local authority's name"),
        ("The State of Delaware agrees to waive any defenses.", "obligation", "The State of Delaware"),
        ("Upon termination of this Agreement plan_b shall delete the Content.", "obligation", "plan_b"),
        ("Either you or we may terminate this Agreement.", "right", "Either you or we"),
        ("The Department agrees to refrain from filing suit.", "prohibition", "The Department"),
        ("Neither party will be in breach of any obligation by publishing the Results.", "exemption", "Neither party"),
        ("The liability of either party shall not exceed the Fees.", "exemption", None),
        ("The Agency must have a complaints process in place.", "obligation", "The Agency"),
    ],
)  # fmt: skip
def test_who_and_what_kind(text: str, kind: str, actor: str | None) -> None:
    norm = one(text)
    assert norm.kind == kind
    assert (norm.bearer.text if norm.bearer else None) == actor


def test_it_means_the_party_in_the_same_sentence() -> None:
    norm = extract(
        "The recipient shall keep the Data safe. If the University receives a request, it shall tell the Company."
    ).norms[1]
    assert norm.bearer_resolved is not None
    assert norm.bearer_resolved.text == "the University"


@pytest.mark.parametrize(
    "text",
    [
        "The Supplier shall pay all expenses that may be incurred by the Buyer.",
        "The Supplier shall defend any suit that may arise against the Buyer.",
    ],
)
def test_what_may_happen_is_not_a_right(text: str) -> None:
    assert one(text).kind == "obligation"


def test_a_date_with_a_comma_stays_whole() -> None:
    norm = one("Acme may, by notice given on or before September 30, 2027, extend the Term.")
    assert norm.action.text == "extend the Term"
    assert texts(norm.timing) == ["on or before September 30, 2027"]


def test_a_right_at_any_time_to_do_listed_things() -> None:
    norms = extract(
        "Acme shall have the right at any time to (i) inspect the site, and (ii) audit the books."
    ).norms
    assert [n.action.text for n in norms] == ["inspect the site", "audit the books"]
    assert [texts(n.timing) for n in norms] == [["at any time"], ["at any time"]]


def test_the_subject_is_kept_when_nobody_is_named() -> None:
    norm = one("The Fees shall be paid in euro.")
    assert norm.bearer is None
    assert norm.subject is not None
    assert norm.subject.text == "The Fees"
    assert norm.span.text == "The Fees shall be paid in euro"
