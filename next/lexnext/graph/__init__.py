# SPDX-License-Identifier: MIT
"""One graph per contract: who must do what, by when, for how much, and what if they don't.

Example:
    >>> from lexnext.graph import Facts, Norm, Party, build_graph, ask
    >>> text = "The Supplier shall deliver the goods."
    >>> facts = Facts(
    ...     doc="c1",
    ...     text=text,
    ...     parties=(Party(id="p1", start=4, end=12, name="Supplier"),),
    ...     norms=(Norm(id="n1", start=0, end=37, kind="obligation", bearer=(0, 12)),),
    ... )
    >>> answer = ask(build_graph(facts), "What must the Supplier deliver?")
    >>> answer.matches[0].quote.text
    'The Supplier shall deliver the goods.'
"""

from .amend_apply import Consolidated, carry_facts, consolidate, match_base
from .amend_read import Amendment, Instruction, read_amendment, read_amendments
from .build import BuildOptions, Candidate, Judge, Passage, build_graph
from .confirm import BreachLink, Confirm, Excerpt, by_asking
from .decide import LocalDecisions, by_deciding, sort_with
from .facts import Amount, Clause, Deadline, Facts, Norm, Party, Reference, Term
from .family import ContractFamily, Effect, build_family
from .model import ContractGraph, Edge, Node, Span
from .pick import FactPicker, PickedFact, choose_facts
from .query import (
    Answer,
    ConditionTime,
    Consequence,
    Match,
    Query,
    Quote,
    ask,
    cost_of_delay,
    describe,
    find,
    read_question,
)
from .read_result import facts_from_result, graph_kinds
from .show import to_markdown, to_mermaid
from .timing import Length

__all__ = [
    "Amendment",
    "Amount",
    "Answer",
    "BreachLink",
    "BuildOptions",
    "Candidate",
    "Clause",
    "ConditionTime",
    "Confirm",
    "Consequence",
    "Consolidated",
    "ContractFamily",
    "ContractGraph",
    "Deadline",
    "Edge",
    "Effect",
    "Excerpt",
    "FactPicker",
    "Facts",
    "Instruction",
    "Judge",
    "Length",
    "LocalDecisions",
    "Match",
    "Node",
    "Norm",
    "Party",
    "Passage",
    "PickedFact",
    "Query",
    "Quote",
    "Reference",
    "Span",
    "Term",
    "ask",
    "build_family",
    "build_graph",
    "by_asking",
    "by_deciding",
    "carry_facts",
    "choose_facts",
    "consolidate",
    "cost_of_delay",
    "describe",
    "facts_from_result",
    "find",
    "graph_kinds",
    "match_base",
    "read_amendment",
    "read_amendments",
    "read_question",
    "sort_with",
    "to_markdown",
    "to_mermaid",
]
