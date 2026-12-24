# SPDX-License-Identifier: MIT
"""Let a decision model confirm that a remedy follows from a broken duty.

Optional. A decision model picks one of a few given answers and says how sure it is of
each. That makes it possible to state a consequence only when the model is sure enough,
which a plain yes or no does not. The README names the model that was measured.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from math import log
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .confirm import BreachLink, Confirm, Excerpt

if TYPE_CHECKING:
    from lexnext.models import LocalModel

type Decide = Callable[[str, str, Mapping[str, str]], Mapping[str, float]]
"""Takes a text, a question and the possible answers, each with what it means.
Returns the share the model gives to each answer."""

type Sort = Callable[[str, str], float]
"""Takes a duty and a passage. Returns a score that is higher when they belong together."""

_LONGEST: Final = 800
_LEAST: Final = 1e-6
_DUTY_AT_LEAST: Final = 0.5
_WORTH_A_LOOK: Final = -2.34

_FOLLOWS: Final = (
    "Read strictly. Suppose the party bound by the words marked [[ ]] in the DUTY passage fails to "
    "do what they require. On the contract's own words, do the words marked [[ ]] in the SECOND "
    "PASSAGE then apply because of that failure?"
)
_FOLLOWS_ANSWERS: Final = {
    "follows": (
        "They give a remedy, payment, loss or other consequence, and this failure alone triggers "
        "it, because the second passage names this duty or its section, or covers any breach by "
        "that party"
    ),
    "other_trigger": (
        "They give a consequence, but it depends on another duty, another section, the other "
        "party's failure, a dispute or some other event"
    ),
    "no_consequence": (
        "They state no consequence of a failure, or the first passage is not something a party "
        "can fail to do"
    ),
}
_IS_DUTY: Final = (
    "Do the words marked [[ ]] say what a party must do or must not do, so that the party would "
    "break the contract by not complying?"
)
_IS_DUTY_ANSWERS: Final = {
    "duty": "Yes. They put a present duty or ban on a party, which that party can break",
    "not_a_duty": (
        "No. They give a right, a remedy, a consequence of someone's failure, a condition, a "
        "formality for a notice, an exception, a definition, a statement of fact or an agreement "
        "to agree"
    ),
}


def by_deciding(decide: Decide, *, sort: Sort | None = None, line: float = 1.5) -> Confirm:
    """Make a ``Confirm`` from a decision model.

    A link is confirmed when the model's log-odds for "this follows" reach ``line`` and
    the first passage is a duty at all. ``sort`` is an optional small model. Its score is
    added to the log-odds, and pairs it finds hopeless are never shown to ``decide``,
    which saves most of the time. Each link and each duty is asked about once.
    """
    links: dict[tuple[str, str], bool] = {}
    duties: dict[str, bool] = {}

    def is_duty(duty: str) -> bool:
        if duty not in duties:
            shares = decide(f"CONTRACT PASSAGE:\n{duty}", _IS_DUTY, _IS_DUTY_ANSWERS)
            duties[duty] = shares["duty"] >= _DUTY_AT_LEAST
        return duties[duty]

    def look(duty: str, passage: str) -> bool:
        extra = sort(duty, passage) if sort else 0.0
        if sort and extra < _WORTH_A_LOOK:
            return False
        both = f"DUTY PASSAGE:\n{duty}\n\nSECOND PASSAGE OF THE SAME CONTRACT:\n{passage}"
        share = decide(both, _FOLLOWS, _FOLLOWS_ANSWERS)["follows"]
        odds = log(max(share, _LEAST) / max(1 - share, _LEAST))
        return extra + odds >= line and is_duty(duty)

    def confirm(link: BreachLink) -> bool:
        pair = (_marked(link.duty, 200, 80), _marked(link.remedy, 220, 120))
        if pair not in links:
            links[pair] = look(*pair)
        return links[pair]

    return confirm


def sort_with(model: LocalModel) -> Sort:
    """Make a ``Sort`` from a small model that ``lexnext.models.open_model`` loaded.

    The model takes the tokens of a duty followed by those of a passage, and gives one score.
    """

    def score(duty: str, passage: str) -> float:
        pieces = model.tokenize([duty, passage])
        first, second = (next(p.ids for p in pieces if p.text == n) for n in (0, 1))
        # The second text goes without its opening mark, as in training.
        return float(model.run("encoder", ids=[[*first, *second[1:]]])[0][0][0])

    return score


def _marked(part: Excerpt, before: int, after: int) -> str:
    """Return a passage as the models were measured with it."""
    # "<|...|>" would steer the model, so contract text must not hold it.
    start, quote, end = (
        " ".join(s.replace("<|", "< |").replace("|>", "| >").split())
        for s in (part.before, part.quote, part.after)
    )
    return f"{start[-before:]} [[ {quote[:_LONGEST]} ]] {end[:after]}"


class LocalDecisions:
    """A decision model behind llama.cpp's ``llama-server`` on this computer.

    Contracts are private, so any other address is refused, and proxies are ignored.
    """

    def __init__(self, address: str = "http://127.0.0.1:8080", *, timeout: float = 120) -> None:
        parts = urlsplit(address)
        if parts.scheme != "http" or parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
            msg = f"{address!r} is not this computer. Contract text would leave it."
            raise ValueError(msg)
        self._url = address.rstrip("/") + "/v1/systemone"
        self._timeout = timeout
        self._opener = build_opener(ProxyHandler({}))

    def __call__(self, text: str, question: str, answers: Mapping[str, str]) -> dict[str, float]:
        """Return the share the model gives to each answer."""
        asked: dict[str, Any] = {
            "type": "choice",
            "instructions": question,
            "criteria": dict(answers),
        }
        body = json.dumps({"state": text, "questions": {"q": asked}}).encode()
        request = Request(self._url, body, {"Content-Type": "application/json"})  # noqa: S310
        with self._opener.open(request, timeout=self._timeout) as response:
            shares = json.load(response)["answers"]["q"]["probabilities"]
        return {name: float(shares[name]) for name in answers}
