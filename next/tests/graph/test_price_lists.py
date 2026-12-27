# SPDX-License-Identifier: MIT
"""Keep prices next to their own time or role even after a sentence break."""

import re
from dataclasses import replace
from decimal import Inexact, Rounded, localcontext

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    ContractGraph,
    Facts,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
)

from .helpers import norm

_ROWS = "25% ($250) on signing. 75% ($750) on delivery."
_RATES = "Engineer £150/hr. Analyst £100/hr. Assistant £50/hr."
_LEAD = "Nile shall pay Orla"
_TOTAL = "Total fee: $1000. Payment schedule: "


def _facts(words=_ROWS, *, verb="pay Orla", before="", after="", long=False):
    duty = "Nile shall " + verb
    text = before + duty + ": " + words + after
    utterance = text[len(before) : len(text) - len(after)].strip(".") if long else duty
    figures = []
    for i, m in enumerate(re.finditer(r"(\d+(?:\.\d+)?)%|([$£€])(\d+(?:\.\d+)?)(/hr|/day)?", text)):
        share, currency, price, per = m.groups()
        figures.append(
            Amount(
                id=f"a{i}",
                start=m.start(),
                end=m.end(),
                kind="percent" if share else "rate" if per else "fixed",
                value=price or share,
                currency={"$": "USD", "£": "GBP", "€": "EUR"}.get(currency),
                per={"/hr": "hour", "/day": "day"}.get(per),
            )
        )
    n = norm(text, "n", utterance, bearer="Nile", action=utterance.removeprefix("Nile shall "))
    return Facts(doc="d", text=text, amounts=tuple(figures), norms=(n,))


def _answer(facts):
    graph = build_graph(facts)
    return describe(graph, "n", consequences=False)


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize(
    "before", [_TOTAL, "", "The fees for the project shall be $1000. Payment Schedule: "]
)
def test_one_schedule_includes_the_payment_events_and_the_total_if_given(before, long):
    f = _facts(before=before, long=long, after="\nNext section. Orla may invoice $80 for support.")
    graph = ContractGraph.from_json(build_graph(f).to_json())
    edges = graph.out("n", "amount")
    assert [e.target for e in edges] == [a.id for a in f.amounts[:-1]]
    for edge in edges:
        assert edge.rule == "instalments"
        assert len(edge.evidence) == 3
        assert graph.quote(edge.evidence[0]) == _LEAD + ":"
        assert graph.quote(edge.evidence[1]) == graph.node(edge.target).label
        assert cost_of_delay(graph, edge.target, 1) is None
    match = describe(graph, "n")
    assert len(match.amounts) == 1
    (quote,) = match.amounts
    assert quote.text == graph.quote(quote.span) == before + _LEAD + ": " + _ROWS
    assert "Count each payment once" in " ".join(match.notes)


@pytest.mark.parametrize(
    ("before", "rows", "diagnostic"),
    [
        (_TOTAL.replace("$1000", "$1200"), _ROWS, "do not reconcile"),
        ("", _ROWS.replace("$750", "$650"), "do not reconcile"),
        ("", _ROWS.replace("25%", "27%"), "do not add up to 100%"),
        ("", "50% ($10.01) at launch; 50% ($10.02) by delivery.", "do not reconcile"),
        ("", "25% ($250.125) on May 2. 75% ($750.375) on July 2.", "Count each payment once"),
    ],
)
def test_the_quotation_keeps_disagreements_and_decimal_arithmetic_stays_exact(
    before, rows, diagnostic
):
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[Inexact] = ctx.traps[Rounded] = True
        match = _answer(_facts(rows, before=before))
        assert match.amounts[0].text.endswith(rows)
        assert diagnostic in " ".join(match.notes)


@pytest.mark.parametrize(
    "last", ["on Dec. 3, 2030.", "upon delivery under clause 4.1.", "on checkpoint No. 2"]
)
def test_intermediate_stops_do_not_drop_part_of_the_quotation(last):
    rows = "1) 25% ($250) on Jan. 3, 2030. 2) 75% ($750) " + last
    (quote,) = _answer(_facts(rows)).amounts
    assert quote.text.endswith(rows)


def test_an_uncertain_cell_does_not_establish_a_discrepancy():
    f = _facts()
    unknown = replace(f.amounts[0], value=None, caution="The percentage is blank.")
    match = _answer(replace(f, amounts=(unknown, *f.amounts[1:])))
    assert "The percentage is blank." in match.notes
    assert "Check the instalments" in " ".join(match.notes)
    assert "do not reconcile" not in " ".join(match.notes)


@pytest.mark.parametrize(
    "lead",
    ["A fee of $10. ", "The previous cost was $50. ", "Estimated price: $50. Payment Schedule: "],
)
def test_a_preceding_figure_alone_does_not_establish_a_total(lead):
    match = _answer(_facts(before=lead))
    assert match.amounts[0].text.startswith(_LEAD)
    assert "Count each payment once" in " ".join(match.notes)


@pytest.mark.parametrize(
    "rows",
    [
        _ROWS.replace("$750", "€750"),
        _ROWS.replace("75%", "if approved, 75%"),
        _ROWS.replace("on delivery", "when the rates change"),
        _ROWS.replace("($250)", "$250"),
        _ROWS.replace("75%", "Nile shall pay 75%"),
        _ROWS.replace("75%", "or 75%"),
        "50% ($500) on signing.",
        "25% ($250) on signing. 25% ($250) at delivery. 50% on renewal.",
    ],
)
def test_ambiguous_incomplete_or_conditional_rows_are_not_a_price_list(rows):
    assert not _answer(_facts(rows)).amounts


@pytest.mark.parametrize(
    "verb", ["be paid at the following rates", "pay at the following hourly rates"]
)
def test_list_of_rates_preserves_the_professional_titles_and_single_unit(verb):
    f = _facts(_RATES, verb=verb)
    graph = build_graph(f)
    edges = graph.out("n", "amount")
    assert len(edges) == 3
    assert all(edge.rule == "rate_list" for edge in edges)
    match = describe(graph, "n")
    assert [q.text for q in match.amounts] == [_RATES.rstrip(".")]
    assert all(cost_of_delay(graph, edge.target, 1) is None for edge in edges)


@pytest.mark.parametrize(
    "rows",
    [
        _RATES.replace("£100", "€100"),
        _RATES.replace("£50/hr", "£50/day"),
        _RATES.replace("£150/hr", "£150"),
        _RATES.replace("Engineer", "Example"),
        _RATES.replace("Analyst", "Orla must pay"),
    ],
)
def test_an_unrelated_figure_or_unit_breaks_a_list_of_rates(rows):
    assert not _answer(_facts(rows, verb="be paid at the following rates")).amounts


def test_another_action_starts_before_the_second_row():
    f = _facts()
    other = norm(f.text, "n2", "75% ($750) on delivery", action="75% ($750)")
    graph = build_graph(replace(f, norms=(*f.norms, other)))
    assert not graph.out("n", "amount")


@pytest.mark.parametrize(
    "contract",
    [
        _TOTAL + _LEAD + ": " + _ROWS,
        _LEAD + " in two installments: (i) 50% (USD 500.00) upon acceptance; "
        "(ii) 50% (USD 500.00) at delivery.",
        _LEAD + " at the following rates: Director £110/hour. Associate £80/hour.",
    ],
)
def test_lists_survive_the_whole_reader_and_keep_the_literal_quote(contract):
    f = facts_from_result(extract(contract, locale="en"))
    g = build_graph(f)
    priced = [
        n
        for n in f.norms
        if any(e.rule in {"instalments", "rate_list"} for e in g.out(n.id, "amount"))
    ]
    assert len(priced) == 1
    n = priced[0]
    (quote,) = describe(g, n.id).amounts
    assert quote.text == contract[slice(quote.span.start, quote.span.end)]
    assert all(quote.span.start <= a.start < a.end <= quote.span.end for a in f.amounts)


@pytest.mark.parametrize(
    ("rows", "events"),
    [
        ("$120 on signing. $350 upon delivery.", ["on signing", "upon delivery"]),
        ("10% within 1 day; and 90% within 7 days.", ["within 1 day", "within 7 days"]),
        (
            "(a) 40% ($400) due on Jan. 10, 2030; and (b) 60% ($600) by inspection.",
            ["on Jan. 10, 2030", "on Jan. 10, 2030", "by inspection", "by inspection"],
        ),
        (
            "(i) $70 due at 3:30 p.m. on 7 June 2030; (ii) $25 on or after approval.",
            ["at 3:30 p.m. on 7 June 2030", "on or after approval"],
        ),
    ],
)
@pytest.mark.parametrize("long", [False, True])
def test_each_instalment_identifies_its_own_payment_event(rows, events, long):
    facts = _facts(rows, long=long)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    edges = graph.out("n", "amount")
    assert [edge.target for edge in edges] == [a.id for a in facts.amounts]
    assert [facts.text[slice(*edge.attrs["payment_time"])] for edge in edges] == events
    assert all(edge.rule == "instalments" for edge in edges)
    assert all(cost_of_delay(graph, edge.target, 3) is None for edge in edges)
    (quote,) = describe(graph, "n").amounts
    assert quote.text == facts.text


@pytest.mark.parametrize("last", ["$980.99", "$981.00"])
def test_a_schedule_of_whole_prices_can_be_checked_against_the_printed_total(last):
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.traps[Inexact] = ctx.traps[Rounded] = True
        facts = _facts(f"$19.01 due on signing. {last} due on delivery.", before=_TOTAL)
        graph = build_graph(facts)
        before, first, second = graph.out("n", "amount")
        assert "payment_time" not in before.attrs
        assert facts.text[slice(*first.attrs["payment_time"])] == "on signing"
        assert facts.text[slice(*second.attrs["payment_time"])] == "on delivery"
        notes = " ".join(describe(graph, "n").notes)
        assert ("do not add up" if last == "$981.00" else "Count each payment once") in notes


def test_blank_rates_are_still_matched_with_their_own_events_and_never_totalled():
    contract = (
        "The Buyer shall pay the Seller as follows: "
        "(i) $[***] payable on the Effective Date; "
        "(ii) $[***] payable within 15 days of acceptance; "
        "and (iii) $[***] payable within 60 days of delivery."
    )
    facts = Facts.from_json(facts_from_result(extract(contract, locale="en")).to_json())
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (n,) = facts.norms
    prices = graph.out(n.id, "amount")
    assert [e.attrs["payment_time"] for e in prices] == list(n.timing)
    assert len(prices) == 3
    assert all(graph.node(e.target).attrs.get("value") is None for e in prices)
    match = describe(graph, n.id)
    assert any("blank" in note for note in match.notes)
    assert all("add up" not in note for note in match.notes)
    assert [q.text for q in match.amounts] == [contract]


@pytest.mark.parametrize(
    "rows",
    [
        "$100 on signing; $100 on delivery; or $50 on return.",
        "$100 on signing; $200 on delivery; instead pay in kind.",
        "$100 on signing; $100 on delivery if accepted.",
        "$100 on signing; $100 on delivery, subject to inspection.",
        "$100 on signing; $100 on delivery; unless agreed otherwise.",
        "$100 on signing; $100 on delivery; but only when title passes.",
        "$100 on signing; $100 on delivery; provided that the goods pass inspection.",
        "$100 on signing; 20% on delivery.",
        "$100 on signing; £200 on delivery.",
        "$100 on signing; $200 on delivery; $100 per day of delay.",
        "$100 on signing; $200 on delivery; $300.",
        "$100 on signing; $200 on delivery; USD 100 on return.",
        "$100 on signing; $200 on delivery; 50% of the balance on acceptance.",
    ],
)
def test_other_charges_and_partial_schedules_cannot_create_an_implied_total(rows):
    assert not _answer(_facts(rows, before=_TOTAL)).amounts


def test_an_amount_in_an_exception_cannot_turn_into_an_instalment():
    f = _facts("$100 on signing; $200 on delivery.")
    first = f.amounts[0]
    n = replace(f.norms[0], exceptions=(first.range,))
    assert not _answer(replace(f, norms=(n,))).amounts


def test_a_qualifier_after_the_last_row_prevents_assuming_an_unconditional_schedule():
    contract = (
        _TOTAL + _LEAD + " as follows: $300 by 12 May 2027; and $700 by 19 May 2027; "
        "provided that the goods pass inspection."
    )
    facts = facts_from_result(extract(contract, locale="en"))
    graph = build_graph(facts)
    (duty,) = facts.norms
    assert not graph.out(duty.id, "amount")
    assert not graph.out(duty.id, "due")


@pytest.mark.parametrize("separator", [" and ", ", ", ", and ", ", and (b) ", "; and ", ". "])
@pytest.mark.parametrize("long", [False, True])
def test_separate_amounts_even_when_the_rows_share_a_sentence(separator, long):
    amounts = "$100 on signing" + separator + "$400 on delivery."
    f = _facts(amounts, verb="pay Orla $500 in two instalments", long=long)
    graph = ContractGraph.from_json(build_graph(f).to_json())
    edges = graph.out("n", "amount")
    assert [e.target for e in edges] == [a.id for a in f.amounts]
    assert all(e.rule == "instalments" for e in edges)
    total, first, second = edges
    assert "payment_time" not in total.attrs
    assert f.text[slice(*first.attrs["payment_time"])] == "on signing"
    assert f.text[slice(*second.attrs["payment_time"])] == "on delivery"
    match = describe(graph, "n")
    assert [q.text for q in match.amounts] == [f.text]
    assert any("add up to the stated total" in note for note in match.notes)


@pytest.mark.parametrize(
    ("opening", "rows", "note"),
    [
        ("pay Orla $500 as follows", "$100 by June 3, 2030 and $375 on delivery.", "do not add up"),
        ("pay $500, payable as follows", "$100 at closing, $400 on delivery.", "Count each"),
        ("pay $500 in 2 installments", "(i) $100 on receipt, and (ii) $400 by June.", "Count each"),
        (
            "pay $500 as follows",
            "25% ($125) on signing and 75% ($300) on delivery.",
            "do not reconcile",
        ),
        ("pay $500 as follows", "20% upon signature and 80% at closing.", "Check the base"),
    ],
)
def test_an_inline_total_is_not_a_third_instalment(opening, rows, note):
    f = _facts(rows, verb=opening)
    match = _answer(f)
    assert [q.text for q in match.amounts] == [f.text]
    assert any(note in n for n in match.notes)


@pytest.mark.parametrize(
    "rows",
    [
        "$100 on signing or $400 on delivery.",
        "$100 on signing and $400 on delivery or $10 on request.",
        "$100 on signing, alternatively $400 on delivery.",
        "$100 on signing and $400 on delivery if accepted.",
        "$100 on signing and $400 on delivery, or as otherwise agreed.",
        "$100 on signing and $400 on delivery, and $500.",
        "$100 on signing and $400 on delivery, $50 per day.",
        "$100 on signing, $400 on delivery and £10 on acceptance.",
        "$100 on signing and $400 on delivery of $700 in equipment.",
        "$100 on signing and $400 on delivery, subject to approval.",
    ],
)
def test_a_comma_or_and_cannot_hide_a_qualifier_or_another_amount(rows):
    assert not _answer(_facts(rows, verb="pay Orla as follows")).amounts


@pytest.mark.parametrize(
    "verb",
    [
        "pay Orla $500 in three instalments",
        "pay $500 in 4 installments",
        "pay €500 in two instalments",
    ],
)
def test_a_different_currency_or_missing_instalment_cannot_validate_the_total(verb):
    f = _facts("$100 on signing and $400 on delivery.", verb=verb)
    graph = build_graph(f)
    assert not any(e.rule == "instalments" for e in graph.out("n", "amount"))


def test_a_figure_qualifying_the_payer_is_not_a_total():
    f = _facts(
        "$100 on signing and $400 on delivery.", verb="pay Orla for orders above $450 as follows"
    )
    assert not any("add up" in note for note in _answer(f).notes)


@pytest.mark.parametrize(
    "verb",
    [
        "pay the following fees",
        "pay the Seller the following fees",
        "PAY THE FOLLOWING FEES TO THE SELLER",
        "pay the following fees and charges",
        "pay these fees",
        "pay Orla the following charges",
        "be paid the following prices",
        "remit the following service fees",
        "charge the following fees",
        "be charged these fees",
    ],
)
@pytest.mark.parametrize("long", [False, True])
def test_labelled_fees_keep_one_price_per_row_and_never_add_rates_to_a_fixed_fee(verb, long):
    rows = "(a) Setup: £150.\r\n(b) Maintenance: £30/day.\r\n(c) Call-out: £10/hr."
    f = _facts(rows, verb=verb, before="🍃\r\n", long=long, after="\r\n\r\nClaim: £40.")
    g = ContractGraph.from_json(build_graph(f).to_json())
    edges = g.out("n", "amount")
    assert [e.target for e in edges] == ["a0", "a1", "a2"]
    for edge in edges:
        assert edge.rule == "fee_list"
        assert g.quote(edge.evidence[0]) == verb + ":"
        assert g.quote(edge.evidence[1]) == g.node(edge.target).label
        assert cost_of_delay(g, edge.target, 5) is None
    result = describe(g, "n", consequences=False)
    (quotation,) = result.amounts
    assert quotation.text == g.quote(quotation.span) == verb + ": " + rows.rstrip(".")
    assert "billing period" in " ".join(result.notes)


@pytest.mark.parametrize(
    "rows",
    [
        "Setup: $10; Annual support: $3.",
        "Setup - $10, Training - $3/hr and Travel - $2.",
        "• Setup — $10\n• Training \u2013 $3/day",
        "Design & layout: $50\nWeb hosting: $20",
        "1. Initial licence: £12; and 2. Support: £20.",
        "Setup: $0.00.\nSupport: $2.50/hr.",
    ],
)
def test_an_explicit_fee_heading_allows_different_row_markers(rows):
    f = _facts(rows, verb="pay the following fees")
    assert [e.target for e in build_graph(f).out("n", "amount")] == [a.id for a in f.amounts]


@pytest.mark.parametrize(
    "rows",
    [
        "Setup: $10.",
        "Setup: $10. Setup: $20.",
        "Setup: $10, or training: $30.",
        "Setup: $20. Maximum: $25.",
        "Setup: $20. Sales tax: $2.",
        "Setup: $10. Optional training: $40.",
        "Setup: $10; Training: $40; Total: $50.",
        "Setup: $10; Training: $40, subject to approval.",
        "Setup: $10; Training: $40; Additional service: TBD.",
        "Setup: $10; Training: $40. Service: -$5.",
        "Setup: $10; Training: $40, less a credit of $5.",
        "Setup: $10; Training: $40 for up to three people.",
        "Setup: $10; Training: $40 unless waived.",
        "Setup: $10 on signing; Training: $40 on delivery.",
        "Setup: $10; or instead license: $10.",
        "Setup: $10; Discount: $5.",
        "Setup: $10; Training: £14.",
        "Setup: $10; Commission: 5%.",
        "Setup: $10; If accepted: $15.",
        "Setup: $10. Pike must pay: $20.",
        "Setup: $10.\n\nTraining: $20.",
        "Setup: $10; Training $40.",
        "Setup: $10. Example: $40.",
        "Setup: $10; Renewal: $30; Training up to $5.",
        "Setup: $10; Renewal: $30; Alternative: $25.",
    ],
)
def test_mixed_or_unclear_fee_lists_do_not_attach_new_prices_to_an_action(rows):
    assert not _answer(_facts(rows, verb="pay the following fees")).amounts


@pytest.mark.parametrize(
    "verb",
    [
        "present the following fees",
        "pay a share of the following fees",
        "pay the following invoices",
        "pay the following fees if asked",
        "pay the following fees unless exempt",
        "pay Orla the following fees to Nile",
        "pay OR the following charges",
        "charge NO additional fees",
        "pay the following charges to No Other",
        "pay the maximum of the following fees",
    ],
)
def test_fees_must_have_a_clear_payment_heading(verb):
    assert not _answer(_facts("Setup: $10. Training: $12.", verb=verb)).amounts


@pytest.mark.parametrize("attr", [{"caution": "Ambiguous."}, {"cap": "100"}, {"value": None}])
def test_capped_or_uncertain_prices_are_not_used_for_a_fee_list(attr):
    facts = _facts("Setup: £10; Review: £11/day.", verb="pay the following fees")
    first, second = facts.amounts
    assert not _answer(replace(facts, amounts=(first, replace(second, **attr)))).amounts


def test_an_extracted_fee_list_ends_before_another_duty():
    text = (
        "Asha must pay the following fees:\n"
        "Setup: $100.\nMaintenance: $500 per year.\nShipping: $50.\n"
        "Beryl must pay $90 for insurance."
    )
    facts = facts_from_result(extract(text, locale="en"))
    setup, insurance = facts.norms
    graph = build_graph(facts)
    (list_quote,) = describe(graph, setup.id).amounts
    assert list_quote.text == text[text.index("pay") : text.index(".\nBeryl")]
    assert graph.quote(list_quote.span) == list_quote.text
    assert [q.text for q in describe(graph, insurance.id).amounts] == ["$90"]


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize(
    "tail",
    [
        "Optional training: £12/day.",
        "Maintenance: £22/hr, subject to approval.",
        "Annual fee: TBD.",
        "Discount: £50.",
        "Review: $100.",
        "Total: £90.",
    ],
)
def test_ambiguous_rows_are_quoted_for_review_without_detached_amounts(tail, long):
    from lexnext.graph import Answer, Query, to_markdown

    lead = "pay the following fees"
    rows = "Registration: £75; " + tail
    f = _facts(rows, verb=lead, long=long, after="\n\nInsurance: £25/day.")
    graph = ContractGraph.from_json(build_graph(f).to_json())
    match = describe(graph, "n", consequences=False)
    assert not match.amounts
    assert not graph.out("n", "amount")
    assert match.price_review.text == graph.quote(match.price_review.span) == lead + ": " + rows
    assert "Check the fee list" in " ".join(match.notes)
    assert "Fees to check" in to_markdown(Answer(Query(), (match,)))
    for figure in f.amounts[:-1]:
        assert cost_of_delay(graph, figure.id, 3) is None
    assert cost_of_delay(graph, f.amounts[-1].id, 3) == 75


def test_a_list_with_one_detected_price_does_not_turn_into_a_single_charge():
    f = _facts("Setup: £10. Hosting: as agreed.", verb="pay these fees", long=True)
    match = _answer(f)
    assert not match.amounts
    assert match.price_review.text.endswith("Hosting: as agreed.")


def test_previous_match_state_defaults_to_no_fee_review():
    import pickle

    original = _answer(_facts(_RATES, verb="pay at the following rates"))
    clone = type(original).__new__(type(original))
    earlier = (
        "duty kind who quote deadlines amounts conditions exceptions gives_way_to "
        "consequences confidence notes look_at matched_action matched_instalments"
    )
    clone.__setstate__([getattr(original, key) for key in earlier.split()])
    assert clone.price_review is None
    assert original == clone == pickle.loads(pickle.dumps(original))
