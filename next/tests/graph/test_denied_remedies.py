# SPDX-License-Identifier: MIT
"""An express denial cannot establish a positive remedy for a breach."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

RETURN = "Pike shall return the key"
MISSING = "If Pike fails to return the key"
GENERAL = "If Pike breaches this Agreement"


def garden(failure, result, *, tagged=True):
    phrase = f"{failure}, {result}"
    items = [duty("key", RETURN, "Pike", action="return the key")]
    if tagged:
        actor = "Orla" if "Orla" in result else "neither party"
        items.append(duty("end", phrase, actor, kind="right", conditions=[failure]))
    return saved(contract(f"{RETURN}. {phrase}.", items))


@pytest.mark.parametrize("failure", [MISSING, GENERAL, "Failure to do so"])
@pytest.mark.parametrize(
    "denial",
    [
        "Orla may not terminate this Agreement",
        "Orla is not entitled to cancel the lease",
        "Orla shall have no right to suspend service",
        "Orla does not have any right to claim damages",
        "Orla can never recover damages",
        "Orla cannot seek an injunction",
        "Orla must not withhold payment",
        "neither party may accelerate the balance",
    ],
)
def test_a_denied_right_cannot_be_restored_by_a_second_rule(failure, denial):
    graph = garden(failure, denial)
    assert not graph.out("key", "on_breach")
    assert not any(c.stated for c in describe(graph, "key").consequences)


@pytest.mark.parametrize(
    "denial",
    [
        "will not entitle Orla to terminate",
        "will not of itself entitle Orla to claim damages",
        "won't entitle Orla to interest",
        "does not give Orla the right to terminate",
    ],
)
def test_an_untagged_denial_cannot_be_read_as_a_grant_in_the_next_sentence(denial):
    text = f"{RETURN}. Failure to do so {denial}."
    graph = saved(contract(text, [duty("key", RETURN, "Pike")]))
    assert not any(c.stated for c in describe(graph, "key").consequences)


@pytest.mark.parametrize("failure", [MISSING, GENERAL, "Failure to do so"])
@pytest.mark.parametrize("tagged", [True, False])
def test_an_affirmative_grant_remains_available_even_without_a_separate_rule(failure, tagged):
    grant = "Orla may terminate this Agreement without further notice"
    graph = garden(failure, grant, tagged=tagged)
    assert any(c.stated and grant in c.quote.text for c in describe(graph, "key").consequences)


def test_an_ordinary_negated_failure_does_not_revoke_the_remedy():
    act = "Pike must collect the keys"
    when = "If Pike does not collect the keys"
    phrase = f"{when}, Orla may terminate"
    facts = contract(
        f"{act}. {phrase}.",
        [
            duty("keys", act, "Pike", action="collect the keys"),
            duty("end", phrase, "Orla", kind="right", conditions=[when]),
        ],
    )
    graph = saved(facts)
    assert graph.out("keys", "on_breach")
    assert any(c.stated for c in describe(graph, "keys").consequences)


@pytest.mark.parametrize("failure", [MISSING, GENERAL])
def test_a_separate_promise_not_to_withhold_taxes_does_not_deny_recovery(failure):
    result = f"{failure}, Orla may recover damages"
    text = f"{RETURN}. Orla will not withhold taxes; {result}."
    facts = contract(
        text,
        [
            duty("key", RETURN, "Pike", action="return the key"),
            duty("end", result, "Orla", kind="right", conditions=[failure]),
        ],
    )
    assert any(c.stated for c in describe(saved(facts), "key").consequences)
