# SPDX-License-Identifier: MIT
"""Costs of restoring property and reconnecting a utility stay with the relevant duty."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

CARE = "take reasonable care not to cause damage to the loading bay"
REPAIR = "repair any damage to the loading bay caused by the negligence of Pike"
DISCONNECT = "allow disconnection of any utility"
RECONNECT = "pay the cost of reconnecting these services"


def restoration(
    *,
    promise=CARE,
    effect=REPAIR,
    prohibition=False,
    other="inspect the loading bay for damage",
    owner="Pike",
    payer="Pike",
    modal="must",
    gap="",
    permission="",
    tagged=True,
):
    rule = f"{owner} must {'not ' if prohibition else ''}{promise}{permission}"
    charge = f"{payer} {modal} {effect}"
    alternative = f"Pike shall {other}"
    return saved(
        contract(
            f"{alternative}. {rule}. {gap}{charge}.",
            [
                duty("other", alternative, "Pike", action=other),
                duty(
                    "rule",
                    rule,
                    owner,
                    kind="prohibition" if prohibition else "obligation",
                    action=promise,
                    exceptions=[permission] if permission and tagged else [],
                ),
                duty(
                    "charge",
                    charge,
                    payer,
                    kind="permission" if modal == "may" else "obligation",
                    action=effect,
                ),
            ],
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"effect": REPAIR.replace("repair any", "make good")},
        {"effect": REPAIR.replace("repair any", "pay the cost of repairing")},
        {"promise": CARE.replace("cause", "cause or allow")},
        {"promise": CARE.replace("cause damage to", "allow damage to be caused to")},
        {
            "prohibition": True,
            "promise": "damage the loading bay",
            "effect": "repair damage to the loading bay caused by Pike",
        },
    ],
)
def test_damage_has_to_be_attributed_to_the_party_charged_for_restoring_the_property(changes):
    graph = restoration(**changes)
    (edge,) = graph.into("charge", "on_breach")
    assert edge.source == "rule"
    assert edge.attrs == {"scope": "duty", "certain": True}
    (answer,) = describe(graph, "rule").consequences
    assert answer.stated
    assert answer.why[0].text.startswith("damage to the loading bay caused")
    assert answer.why[0].text.endswith("Pike")
    assert changes.get("promise", CARE) in answer.why[1].text
    assert not describe(graph, "other").consequences


def test_repair_responsibility_can_also_extend_to_visitors():
    charge = (
        "repair (including replacement) of damage to the loading bay, or loss of its contents, "
        "caused through the fault of Pike, anyone in the household or a visitor"
    )
    graph = restoration(effect=charge)
    (answer,) = describe(graph, "rule").consequences
    assert answer.certain
    assert not answer.stated
    assert answer.why[0].text.endswith("through the fault of Pike")
    assert answer.quote.text.endswith("or a visitor")


@pytest.mark.parametrize(
    "changes",
    [
        {"owner": "Orla"},
        {"payer": "Orla"},
        {"modal": "must not"},
        {"modal": "may"},
        {"effect": REPAIR.replace("negligence of Pike", "negligence of Orla")},
        {"effect": REPAIR.replace("Pike", "Pike's workers")},
        {"effect": REPAIR.replace("the negligence of Pike", "Pike")},
        {"effect": REPAIR.replace("Pike", "Pike or Orla")},
        {"effect": REPAIR.replace("loading bay", "warehouse")},
        {"effect": REPAIR.replace("caused", "not caused")},
        {"effect": REPAIR + " unless Orla agrees otherwise"},
        {"promise": CARE + " door"},
        {"promise": "report damage to the loading bay"},
        {"promise": "repair damage to the loading bay"},
        {"other": CARE.replace("cause", "cause or allow")},
    ],
)
def test_a_cause_alone_does_not_establish_a_failure_to_take_care(changes):
    graph = restoration(**changes)
    assert not graph.into("charge", "on_breach")


def utilities(**changes):
    return restoration(
        **{"promise": DISCONNECT, "effect": RECONNECT, "prohibition": True, **changes}
    )


def test_these_services_refers_to_the_utilities_in_the_preceding_prohibition():
    graph = utilities()
    (answer,) = describe(graph, "rule").consequences
    assert answer.stated
    assert [q.text for q in answer.why] == [RECONNECT, f"Pike must not {DISCONNECT}"]


@pytest.mark.parametrize("tagged", [False, True])
def test_a_consent_exception_keeps_the_reconnection_cost_for_review(tagged):
    graph = utilities(
        promise="seek, or allow, disconnection of any utility",
        permission=" without Orla's consent",
        tagged=tagged,
        effect="bear the cost of reconnection of any of these services",
    )
    (answer,) = describe(graph, "rule").consequences
    assert not answer.stated
    assert not answer.certain
    assert "without Orla's consent" in answer.why[1].text


@pytest.mark.parametrize(
    "changes",
    [
        {"promise": "disconnect the computer"},
        {"promise": "permit connection of any utility"},
        {"prohibition": False},
        {"owner": "Orla"},
        {"payer": "Orla"},
        {"gap": "Orla may provide other services. "},
        {"effect": RECONNECT.replace("these", "other")},
        {"effect": RECONNECT + " unless the supplier objects"},
        {"modal": "must not"},
    ],
)
def test_an_unrelated_or_denied_reconnection_charge_is_not_a_consequence(changes):
    graph = utilities(**changes)
    assert not graph.into("charge", "on_breach")
