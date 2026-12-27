# SPDX-License-Identifier: MIT
"""The graph itself: nodes, edges, and the exact text each one came from.

Offsets are half-open Python code point offsets into one document's text, so
``graph.quote(span)`` is always a literal slice of that document. A graph can
hold several documents (a contract and its amendments), so a span names its
document.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast

SCHEMA_VERSION = 1

NODE_KINDS = frozenset(
    {
        "document",
        "clause",
        "party",
        "term",
        "duty",
        "condition",
        "deadline",
        "amount",
        "change",
    }
)

EDGE_KINDS = frozenset(
    {
        "contains",  # document or clause -> anything stated in it
        "bound",  # duty -> party who must, may or must not act
        "owed_to",  # duty -> party who benefits
        "if",  # duty -> condition that switches it on
        "unless",  # duty -> condition that switches it off
        "due",  # duty -> deadline for the requested action
        "condition_time",  # duty -> time inside a condition or exception
        "amount",  # duty -> amount it states
        "on_breach",  # duty -> duty that applies when the first is not performed
        "limits",  # amount (a cap) -> duty whose cost it limits
        "uses",  # duty or clause -> defined term
        "defines",  # clause -> defined term
        "names",  # term -> party it is a name for
        "refers_to",  # clause or duty -> clause
        "overrides",  # clause -> clause that gives way to it
        "amends",  # document -> document
        "makes",  # document -> change it makes
        "changes",  # change -> clause it changes
    }
)


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A half-open range of code points in one document."""

    doc: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"empty or negative span: {self.doc}[{self.start}:{self.end}]")

    def contains(self, other: Span) -> bool:
        """Return whether ``other`` lies inside this span."""
        return self.doc == other.doc and self.start <= other.start and other.end <= self.end

    def overlaps(self, other: Span) -> bool:
        """Return whether the two share a position."""
        return self.doc == other.doc and self.start < other.end and other.start < self.end


def _frozen(attrs: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: _fixed(v) for k, v in attrs.items()})


def _fixed(value: Any) -> Any:
    """Return a copy that nobody can change."""
    if isinstance(value, Mapping):
        return _frozen(value)
    return tuple(_fixed(v) for v in value) if isinstance(value, list | tuple) else value


def _plain(value: Any) -> Any:
    """Return a copy in the types that JSON has."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, list | tuple) else value


@dataclass(frozen=True, slots=True)
class Node:
    """One thing the contract states."""

    id: str
    kind: str
    label: str
    spans: tuple[Span, ...] = ()
    confidence: float = 1.0
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise ValueError(f"unknown node kind: {self.kind}")
        _check_confidence(self.confidence)
        object.__setattr__(self, "attrs", _frozen(self.attrs))

    def __reduce__(self) -> tuple[Any, ...]:
        """Let a graph be copied and sent to another process."""
        attrs = _plain(self.attrs)
        return Node, (self.id, self.kind, self.label, self.spans, self.confidence, attrs)


@dataclass(frozen=True, slots=True)
class Edge:
    """A link, with the rule that made it and the text that supports it."""

    source: str
    target: str
    kind: str
    rule: str
    evidence: tuple[Span, ...] = ()
    confidence: float = 1.0
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EDGE_KINDS:
            raise ValueError(f"unknown edge kind: {self.kind}")
        _check_confidence(self.confidence)
        object.__setattr__(self, "attrs", _frozen(self.attrs))

    def __reduce__(self) -> tuple[Any, ...]:
        """Let a graph be copied and sent to another process."""
        ends = (self.source, self.target, self.kind, self.rule)
        return Edge, (*ends, self.evidence, self.confidence, _plain(self.attrs))


def _check_confidence(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"confidence must be between 0 and 1: {value}")


class ContractGraph:
    """Nodes and edges over one or more documents."""

    def __init__(self, documents: Mapping[str, str]) -> None:
        self.documents: dict[str, str] = dict(documents)
        self._nodes: dict[str, Node] = {}
        self._out: dict[str, list[Edge]] = defaultdict(list)
        self._in: dict[str, list[Edge]] = defaultdict(list)
        self._seen: set[tuple[str, str, str]] = set()
        self._indexes: tuple[tuple[tuple[str, str], ...], dict[object, object]] | None = None

    def _cached[T](self, build: Callable[[ContractGraph], T]) -> T:
        """Reuse a derived index until the graph or its source text changes.

        A small fixed set of builders supply the keys. No question, answer
        or inference is cached. A reader sees only fully constructed indexes.
        """
        # The documents dict is public, so callers can replace its contents
        # without passing through a graph method. Retain references, not copies.
        documents = tuple(self.documents.items())
        current = self._indexes
        if current is None or documents != current[0]:
            current = self._indexes = (documents, {})
        indexes = current[1]
        if build not in indexes:
            indexes[build] = build(self)
        return cast("T", indexes[build])

    def __getstate__(self) -> dict[str, Any]:
        """Keep transient indexes out of copies and pickles."""
        return {**vars(self), "_indexes": None}

    def add_document(self, doc: str, text: str) -> None:
        """Add another text that spans may point into."""
        if self.documents.setdefault(doc, text) != text:
            raise ValueError(f"two documents have the id {doc!r}")

    def add_node(self, node: Node) -> Node:
        """Add a node. Its id must be new and its spans must be real."""
        if node.id in self._nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self._check_spans(node.spans)
        self._indexes = None
        self._nodes[node.id] = node
        return node

    def add_edge(self, edge: Edge) -> bool:
        """Add a link. A repeat of the same link is ignored, so add the best first."""
        for end in (edge.source, edge.target):
            if end not in self._nodes:
                raise ValueError(f"edge names a node that does not exist: {end}")
        self._check_spans(edge.evidence)
        key = (edge.source, edge.target, edge.kind)
        if key in self._seen:
            return False
        self._indexes = None
        self._seen.add(key)
        self._out[edge.source].append(edge)
        self._in[edge.target].append(edge)
        return True

    def mark(self, node_id: str, **attrs: Any) -> Node:
        """Set attributes on a node that is already in the graph."""
        node = self._nodes[node_id]
        self._indexes = None
        self._nodes[node_id] = replace(node, attrs={**node.attrs, **attrs})
        return self._nodes[node_id]

    def drop_edges(self, source: str, kind: str) -> None:
        """Remove one kind of link from a node, so that better ones can be added."""
        self._indexes = None
        for edge in self.out(source, kind):
            self._out[source].remove(edge)
            self._in[edge.target].remove(edge)
            self._seen.discard((edge.source, edge.target, edge.kind))

    def _check_spans(self, spans: Iterable[Span]) -> None:
        for span in spans:
            if span.doc not in self.documents:
                raise ValueError(f"span names an unknown document: {span.doc}")
            if span.end > len(self.documents[span.doc]):
                raise ValueError(f"span runs past the end of {span.doc}: {span}")

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def node(self, node_id: str) -> Node:
        """Return one node."""
        return self._nodes[node_id]

    def nodes(self, kind: str | None = None) -> Iterator[Node]:
        """Yield the nodes, all or of one kind."""
        return (n for n in self._nodes.values() if kind is None or n.kind == kind)

    def edges(self, kind: str | None = None) -> Iterator[Edge]:
        """Yield the links, all or of one kind."""
        return (e for edges in self._out.values() for e in edges if kind is None or e.kind == kind)

    def out(self, node_id: str, kind: str | None = None) -> list[Edge]:
        """Return the links that start at a node."""
        return [e for e in self._out.get(node_id, ()) if kind is None or e.kind == kind]

    def into(self, node_id: str, kind: str | None = None) -> list[Edge]:
        """Return the links that end at a node."""
        return [e for e in self._in.get(node_id, ()) if kind is None or e.kind == kind]

    def targets(self, node_id: str, kind: str) -> list[Node]:
        """Return the nodes that a node links to."""
        return [self._nodes[e.target] for e in self.out(node_id, kind)]

    def sources(self, node_id: str, kind: str) -> list[Node]:
        """Return the nodes that link to a node."""
        return [self._nodes[e.source] for e in self.into(node_id, kind)]

    def quote(self, span: Span) -> str:
        """Return the literal text of a span."""
        return self.documents[span.doc][span.start : span.end]

    def clause_of(self, node_id: str) -> Node | None:
        """Return the innermost clause that states this node."""
        for edge in self.into(node_id, "contains"):
            source = self._nodes[edge.source]
            if source.kind == "clause":
                return source
        return None

    # -- saving and loading -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return plain data that JSON can hold."""

        def spans(items: Iterable[Span]) -> list[list[Any]]:
            return [[s.doc, s.start, s.end] for s in items]

        return {
            "schema": SCHEMA_VERSION,
            "documents": dict(self.documents),
            "nodes": [
                {
                    "id": n.id,
                    "kind": n.kind,
                    "label": n.label,
                    "spans": spans(n.spans),
                    "confidence": n.confidence,
                    "attrs": _plain(n.attrs),
                }
                for n in self._nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "kind": e.kind,
                    "rule": e.rule,
                    "evidence": spans(e.evidence),
                    "confidence": e.confidence,
                    "attrs": _plain(e.attrs),
                }
                for e in self.edges()
            ],
        }

    def to_json(self, **kwargs: Any) -> str:
        """Return the JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContractGraph:
        """Build from plain data, checking it."""
        if data.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported graph schema: {data.get('schema')!r}")
        graph = cls(data["documents"])
        for raw in data["nodes"]:
            graph.add_node(Node(**{**raw, "spans": tuple(Span(*s) for s in raw["spans"])}))
        for raw in data["edges"]:
            graph.add_edge(Edge(**{**raw, "evidence": tuple(Span(*s) for s in raw["evidence"])}))
        return graph

    @classmethod
    def from_json(cls, text: str) -> ContractGraph:
        """Build from JSON text."""
        return cls.from_dict(json.loads(text))
