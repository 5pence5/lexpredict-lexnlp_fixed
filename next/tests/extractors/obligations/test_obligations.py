# ruff: noqa: E501
"""What the obligations extractor finds, in made-up sentences."""

from __future__ import annotations

import json
import time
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


@pytest.mark.parametrize(
    "text",
    [
        "None of the representations of the Seller contain or will contain any untrue statement.",
        "The Buyer acknowledges that it shall acquire no proprietary rights in the Marks.",
        "Any rule of construction shall not be employed in the interpretation of this Agreement.",
        "They shall not form part of the Contract.",
        "We cannot guarantee the accuracy of any information.",
        "Each Party's liability for fraud will not be capped.",
        "This Guarantee does not and will not violate its charter.",
    ],
)
def test_what_only_sounds_like_a_ban(text: str) -> None:
    assert not extract(text).norms


@pytest.mark.parametrize(
    ("text", "actor"),
    [
        ("The Agency shall incur no liability to the Recipient.", "The Agency"),
        ("The Agent shall not be held responsible for any losses.", "The Agent"),
        ("Neither party shall be under any obligation to agree to this.", "Neither party"),
        ("No interest shall be paid by the Landlord on the deposit.", "the Landlord"),
        ("No interest shall be payable on any refunded amount.", None),
    ],
)
def test_who_is_spared(text: str, actor: str | None) -> None:
    norm = one(text)
    assert norm.kind == "exemption"
    assert (norm.bearer.text if norm.bearer else None) == actor


def test_no_claim_to_money_scores_lower_than_a_ban() -> None:
    money = one("The Contractor shall not be entitled to any compensation.")
    act = one("The Contractor shall not be entitled to assign this Agreement.")
    assert money.kind == act.kind == "prohibition"
    assert money.confidence < act.confidence


def test_short_forms() -> None:
    norms = extract("We'll send the form and you won't copy it. You don't have to pay.").norms
    assert [(n.kind, n.trigger.text) for n in norms] == [
        ("obligation", "'ll"),
        ("prohibition", "won't"),
        ("exemption", "don't have to"),
    ]


def test_it_is_who_acknowledged() -> None:
    norm = one("Each Borrower acknowledges that it has read this and it shall pay the Lender.")
    assert norm.bearer_resolved
    assert norm.bearer_resolved.text == "Each Borrower"


def test_a_clause_number_is_not_the_actor() -> None:
    norm = one("Section 10.2 The Supplier shall repair the car.")
    assert norm.bearer
    assert norm.bearer.text == "The Supplier"


def test_a_list_of_covenants_over_many_sentences() -> None:
    text = """The Tenant covenants with the Landlord as follows:

(i) To pay the rent. Rent is due monthly.

(ii) Not to keep pets and not to smoke in the flat.

(iii) To be responsible for the garden.

4. GENERAL

The Landlord may enter the flat."""
    found = [
        (n.kind, n.label, n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms
    ]
    assert found == [
        ("obligation", "i", "The Tenant", "pay the rent"),
        ("prohibition", "ii", "The Tenant", "keep pets"),
        ("prohibition", "ii", "The Tenant", "smoke in the flat"),
        ("obligation", "iii", "The Tenant", "be responsible for the garden"),
        ("right", None, "The Landlord", "enter the flat"),
    ]


def test_a_list_with_one_line_for_each_duty() -> None:
    text = """The Adviser agrees to: -

Maintain all registrations.

Respond to complaints quickly.

Fees

The Client agrees to:

Pay each invoice."""
    assert [(n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms] == [
        ("The Adviser", "Maintain all registrations"),
        ("The Adviser", "Respond to complaints quickly"),
        ("The Client", "Pay each invoice"),
    ]


def test_a_numbered_list_of_rights() -> None:
    text = "2.5. You may:\n\n2.5.1. load the Software. It is large.\n\n2.5.2. copy the Manual."
    assert [(n.kind, n.action.text) for n in extract(text).norms] == [
        ("right", "load the Software"),
        ("right", "copy the Manual"),
    ]


@pytest.mark.parametrize(
    ("text", "kind", "actor", "verb"),
    [
        (
            "The tenant(s) is/are not entitled to assign it.",
            "prohibition",
            "The tenant(s)",
            "assign",
        ),
        ("It is your responsibility to tell the new owners.", "obligation", "your", "tell"),
        ("It is the duty of the Agent to keep records.", "obligation", "the Agent", "keep"),
        ("The Bank accepts no liability for delay.", "exemption", "The Bank", "delay"),
        (
            "The Seller waives and shall not plead any defence.",
            "prohibition",
            "The Seller",
            "plead",
        ),
        ("The Tenant, and those living with it, may use it.", "right", "The Tenant", "use"),
        (
            "The Trustees undertake to the Bank to sell the Land.",
            "obligation",
            "The Trustees",
            "sell",
        ),
        ("The Buyer is granted the right to use the Mark.", "right", "The Buyer", "use"),
        (
            "The Records Service will ensure that it is right.",
            "obligation",
            "The Records Service",
            "ensure",
        ),
        ("The balance shall become immediately due and payable.", "obligation", None, "due"),
        ("All data will be treated in confidence.", "obligation", None, "treated"),
        ("On expiry, the Buyer shall: repay the grant.", "obligation", "the Buyer", "repay"),
        ("The Parties may jointly— (i) submit the dispute.", "right", "The Parties", "submit"),
    ],
)
def test_wording_from_public_contracts(text: str, kind: str, actor: str | None, verb: str) -> None:
    norm = one(text)
    assert (norm.kind, norm.bearer and norm.bearer.text, norm.verb.text) == (kind, actor, verb)


def test_a_duty_after_and_to_is_its_own_norm() -> None:
    a, b = extract(
        "The Council agrees to name a contact and to provide any updates within 5 days."
    ).norms
    assert (a.action.text, b.action.text) == ("name a contact", "provide any updates")
    assert b.bearer
    assert b.bearer.text == "The Council"
    assert not a.timing
    assert b.timing


def test_and_to_inside_a_longer_action_is_not_split() -> None:
    (n,) = extract(
        "The Tenant agrees to allow the Landlord to inspect and to repair the roof."
    ).norms
    assert n.action.text.endswith("repair the roof")


@pytest.mark.parametrize(
    ("text", "kind", "actor", "verbs"),
    [
        (
            "The Consultant shall not, without the consent of the Company, either during the Term "
            "or at any time thereafter: (a) use any Information; or (b) solicit any customer.",
            "prohibition",
            "The Consultant",
            ["use", "solicit"],
        ),
        (
            "Smith covenants that he will not, unless authorized in writing by the Company, "
            "at any time use any Confidential Information.",
            "prohibition",
            "he",
            ["use"],
        ),
        (
            "The Licensee shall take all steps practicable in order— (a) to prevent the escape "
            "of gas; (b) to conserve the Area.",
            "obligation",
            "The Licensee",
            ["prevent", "conserve"],
        ),
        ("12. Assignment - Neither party will assign it.", "prohibition", "Neither party", None),
        ("The Company may not [***] any portion of an order.", "prohibition", "The Company", None),
        ("In such event the Agency will assume all duties.", "obligation", "the Agency", None),
        ("Licensor indemnifies Licensee against all claims.", "obligation", "Licensor", None),
    ],
)
def test_inserted_phrases_and_odd_openings(
    text: str, kind: str, actor: str, verbs: list[str] | None
) -> None:
    found = extract(text).norms
    assert found
    assert {n.kind for n in found} == {kind}
    assert {n.bearer.text for n in found if n.bearer} == {actor}
    if verbs:
        assert [n.verb.text for n in found] == verbs


def test_a_cap_on_liability_that_opens_with_in_no_event() -> None:
    (n,) = extract("In no event shall a Party's total liability exceed the fees paid.").norms
    assert n.kind == "exemption"


def test_duties_on_bullet_lines() -> None:
    text = "The Executive shall perform the following duties:\n· manage the staff;\n· prepare a budget."
    assert {"manage", "prepare"} <= {n.verb.text for n in extract(text).norms}


@pytest.mark.parametrize("unit", ["is entitled to ", "shall: ", "(a) shall ", "it shall pay, "])
def test_an_endless_sentence_takes_time_in_step_with_its_length(unit: str) -> None:
    def seconds(size: int) -> float:
        text = (unit * size)[:size]
        times = []
        for _ in range(2):
            start = time.process_time()
            extract(text)
            times.append(time.process_time() - start)
        return min(times)

    # About 12 times when nothing disturbs it, and 64 times if it were quadratic.
    assert seconds(32_000) < 30 * seconds(4_000)


@pytest.mark.parametrize(
    ("text", "kind", "actor"),
    [
        ("The Air Force shall not be responsible for any damage.", "exemption", "The Air Force"),
        ("This office may reevaluate its decision.", "right", "This office"),
        (
            "The Government of the Republic of Chad may exceed the amount.",
            "right",
            "The Government of the Republic of Chad",
        ),
        ("The Agency does not accept any liability for delay.", "exemption", "The Agency"),
        ("You are also liable if you break the rules.", "obligation", "You"),
        ("The Licensor will be given notice of the visit.", "obligation", None),
        ("The sample need not be removed from the stand.", "exemption", None),
        ("The sample is not to be loaned to others.", "prohibition", None),
        ("Claims can only be made in writing.", "right", None),
    ],
)
def test_wording_from_permits_and_notices(text: str, kind: str, actor: str | None) -> None:
    n = one(text)
    assert (n.kind, n.bearer.text if n.bearer else None) == (kind, actor)


def test_a_small_letter_role_is_learned_from_its_duties() -> None:
    text = "The crofter shall pay his rent. The crofter shall not sublet the croft."
    assert [n.bearer.text for n in extract(text).norms if n.bearer] == ["The crofter"] * 2


@pytest.mark.parametrize(
    ("lead", "kind"),
    [
        ("You are free, subject to the conditions below, to:", "right"),
        ("You must (where you do any of the above):", "obligation"),
    ],
)
def test_lines_under_an_interrupted_lead(lead: str, kind: str) -> None:
    norms = extract(f"{lead}\n- copy the notice;\n- include a link.").norms
    assert [(n.kind, n.verb.text) for n in norms] == [(kind, "copy"), (kind, "include")]


@pytest.mark.parametrize(
    ("text", "kind", "verbs"),
    [
        (
            "The Borrower may not without the consent of the Bank: (i) sell the Property; "
            "(ii) grant any lease.",
            "prohibition",
            ["sell", "grant"],
        ),
        (
            "The Supplier shall not, without consent: (a) sell the Goods; (b) move the Goods.",
            "prohibition",
            ["sell", "move"],
        ),
        (
            "The Tenant must not without the consent of the Landlord alter the Premises.",
            "prohibition",
            ["alter"],
        ),
        ("The Council shall not agree to any change.", "prohibition", ["agree"]),
        ("The Licensee agrees never to contest the mark.", "prohibition", ["contest"]),
        (
            "The Buyer shall be entitled (a) to terminate this Agreement; and (b) to recover "
            "its costs.",
            "right",
            ["terminate", "recover"],
        ),
        ("The Owner[s] shall notify the Council of the start date.", "obligation", ["notify"]),
        ("The Employee would be obligated to repay the bonus.", "obligation", ["repay"]),
    ],
)
def test_bans_and_duties_missed_in_whole_contracts(text: str, kind: str, verbs: list[str]) -> None:
    norms = extract(text).norms
    assert [(n.kind, n.verb.text) for n in norms] == [(kind, v) for v in verbs]


def test_regard_and_a_ban_in_one_sentence() -> None:
    norms = extract(
        "The Buyer shall have regard to the Code and shall not disclose the Data."
    ).norms
    assert [n.kind for n in norms] == ["obligation", "prohibition"]


def test_a_lettered_condition_is_no_duty() -> None:
    n = one(
        "If (A) the Company shall declare a dividend, or (B) the Company shall merge, "
        "it shall mail a notice to the Holder."
    )
    assert n.action.text == "mail a notice to the Holder"
    assert n.conditions


def test_covenants_set_out_in_a_schedule() -> None:
    norms = extract(
        "The Tenant covenants to observe the Fifth Schedule.\n\nTHE FIFTH SCHEDULE\n"
        "Tenant's covenants\n1. To pay the rent.\n4. Not to assign the lease."
    ).norms
    assert [(n.kind, n.action.text) for n in norms[1:]] == [
        ("obligation", "pay the rent"),
        ("prohibition", "assign the lease"),
    ]
    assert all(n.bearer and n.bearer.text == "The Tenant" for n in norms)


def test_what_a_failure_will_mean() -> None:
    found = extract("Failure to return the form will mean that the grant is withdrawn.")
    assert [c.cue.text for c in found.consequences] == ["will mean"]


@pytest.mark.parametrize("schedule", ["\nTHE FIFTH SCHEDULE", "\nTHE FIFTH SCHEDULE\n1.", ""])
def test_a_schedule_that_is_cut_off(schedule: str) -> None:
    n = one(f"The Tenant covenants to observe the Fifth Schedule.{schedule}")
    assert n.action.text == "observe the Fifth Schedule"


def test_a_ban_that_others_share_keeps_its_list() -> None:
    norms = extract(
        "The Contractor shall not, and shall procure that any Sub-Contractor shall not, without "
        "the consent of the Authority:\n(a) change the terms of any staff;\n(b) dismiss any staff."
    ).norms
    assert [(n.kind, n.verb.text) for n in norms] == [
        ("prohibition", "change"),
        ("prohibition", "dismiss"),
        ("obligation", "procure"),
    ]
    assert texts(norms[0].exceptions) == ["without the consent of the Authority"]


def test_a_second_verb_under_a_ban_is_no_promise() -> None:
    n = one("The Supplier shall not receive or agree to receive, or offer to give, any gift.")
    assert n.kind == "prohibition"
    assert n.action.text == "receive or agree to receive, or offer to give, any gift"


def test_items_share_the_ending_of_the_last_one() -> None:
    norms = extract("The Customer shall not (a) settle or (b) admit it without consent.").norms
    assert [texts(n.exceptions) for n in norms] == [["without consent"]] * 2


def test_covenants_with_headings_and_lists_of_bans() -> None:
    norms = extract(
        "The Tenant covenants with the Landlord:\n1. Rent\nTo pay the rent.\n2. Alterations\n"
        "Not to:\n(a) change the outside; or\n(b) build on the Premises.\n"
        "3. Dealings: not to assign, not to underlet the Premises.\n"
        "4. Within 2 months of completion to send a plan to the Landlord."
    ).norms
    assert [(n.kind, n.action.text) for n in norms] == [
        ("obligation", "pay the rent"),
        ("prohibition", "change the outside"),
        ("prohibition", "build on the Premises"),
        ("prohibition", "assign"),
        ("prohibition", "underlet the Premises"),
        ("obligation", "send a plan to the Landlord"),
    ]
    assert all(n.bearer and n.bearer.text == "The Tenant" for n in norms)


@pytest.mark.parametrize(
    ("text", "actor", "action"),
    [
        (
            "The Supplier acknowledges that the Authority is subject to the FOIA and shall "
            "forward requests.",
            "The Supplier",
            "forward requests",
        ),
        (
            "The Contractor shall have 5 days during which it shall correct the faults.",
            "The Contractor",
            "correct the faults",
        ),
    ],
)
def test_the_actor_stands_further_back(text: str, actor: str, action: str) -> None:
    n = one(text)
    who = n.bearer_resolved or n.bearer
    assert who
    assert (who.text, n.action.text) == (actor, action)


@pytest.mark.parametrize("after", ["22.2 The Buyer shall pay.", "D. The Buyer shall pay."])
def test_a_list_stops_before_the_next_clause(after: str) -> None:
    norms = extract(f"The Supplier must:\na) keep records; and\nb) train staff\n{after}").norms
    assert [n.action.text for n in norms] == ["keep records", "train staff", "pay"]


def test_a_reference_to_an_item_does_not_end_the_list() -> None:
    norms = extract(
        "The Trust must not:\na) sell the Land; or\nb) allow any charge (as defined in a) above); "
        "or\nc) share the Land."
    ).norms
    assert [n.verb.text for n in norms] == ["sell", "allow", "share"]


@pytest.mark.parametrize(
    ("text", "kind", "actor", "actions"),
    [
        (
            "Tower will within seven days of this Agreement:\n8.1 set up an account;\n8.2 pay it.",
            "obligation",
            "Tower",
            ["set up an account", "pay it"],
        ),
        (
            "The Company may within 2 months of the notice — (A) consult the Minister; or "
            "(B) refer the matter to arbitration.",
            "right",
            "The Company",
            ["consult the Minister", "refer the matter to arbitration"],
        ),
        (
            "The Supplier commits to:\n3.3.1. Provide the hardware.\n3.3.2. Maintain the servers.",
            "obligation",
            "The Supplier",
            ["Provide the hardware", "Maintain the servers"],
        ),
        (
            "The Agent agrees to:\nI. Attend the office.\nII. Give advice.",
            "obligation",
            "The Agent",
            ["Attend the office", "Give advice"],
        ),
        (
            "The Company shall on demand by the State from time to time pay to the State interest.",
            "obligation",
            "The Company",
            ["pay to the State interest"],
        ),
        (
            "There is no obligation on either party to amend the draft.",
            "exemption",
            "either party",
            ["amend the draft"],
        ),
        (
            "The client authorises the agent to incur costs.",
            "right",
            "the agent",
            ["incur costs"],
        ),
        (
            "The Commission will close its investigation.",
            "obligation",
            "The Commission",
            ["close its investigation"],
        ),
        (
            "The Supplier remains responsible for the quality of the services.",
            "obligation",
            "The Supplier",
            ["the quality of the services"],
        ),
    ],
)
def test_words_between_the_modal_and_the_act(
    text: str, kind: str, actor: str, actions: list[str]
) -> None:
    norms = extract(text).norms
    assert [n.action.text for n in norms] == actions
    assert {n.kind for n in norms} == {kind}
    assert {n.bearer.text for n in norms if n.bearer} == {actor}


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Please do not pin materials directly to the walls.", "prohibition"),
        ("Please email the team from the address used to book.", "obligation"),
        ("There will be a 20% charge.", "obligation"),
        ("There will be no charge for refreshments.", "exemption"),
        ("The liability of the Supplier shall be limited to the Fees.", "exemption"),
    ],
)
def test_duties_that_name_nobody(text: str, kind: str) -> None:
    n = one(text)
    assert (n.kind, n.bearer) == (kind, None)


@pytest.mark.parametrize(
    "text",
    [
        "Please note the opening hours.",
        "Please sign below.",
        "A breach that would entitle the Buyer to terminate this Agreement has occurred.",
    ],
)
def test_requests_that_bind_nobody(text: str) -> None:
    assert not extract(text).norms


@pytest.mark.parametrize(
    ("text", "action"),
    [
        (
            "Customer shall pay (and Changepoint shall have no liability for), any taxes, tariffs and duties.",
            "liability",
        ),
        ("The Supplier shall have no liability for.", "liability"),
    ],
)
def test_nothing_after_the_trigger_leaves_no_empty_part(text: str, action: str) -> None:
    exemption = next(n for n in extract(text).norms if n.kind == "exemption")
    assert exemption.action.text == action
    result = core_extract(text, kinds=["obligation"], locale="en")
    assert not result.issues


@pytest.mark.parametrize("who", ["State", "Commonwealth", "Commission", "Tribe", "Guest"])
def test_public_bodies_and_groups_can_hold_a_duty(who):
    norms = extract(f"The {who} shall build the road.").norms
    assert [(n.kind, n.bearer.text) for n in norms] == [("obligation", f"The {who}")]
