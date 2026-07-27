"""Immutable PRE-02 domain contracts; data definitions only."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import NewType, TypeAlias

NodeId = NewType("NodeId", str)
EventId = NewType("EventId", str)
RunId = NewType("RunId", str)
BranchId = NewType("BranchId", str)
Vector: TypeAlias = tuple[float, ...]
Matrix: TypeAlias = tuple[tuple[float, ...], ...]


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _finite(value: float | int, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _vector(value: tuple[float, ...], label: str) -> Vector:
    if not isinstance(value, tuple) or not value:
        raise ValueError(f"{label} must be a non-empty tuple")
    return tuple(_finite(item, label) for item in value)


def _matrix(value: tuple[tuple[float, ...], ...], dimension: int, label: str) -> Matrix:
    if not isinstance(value, tuple) or len(value) != dimension:
        raise ValueError(f"{label} must be square and match mean dimension")
    rows = tuple(_vector(row, label) for row in value)
    if any(len(row) != dimension for row in rows):
        raise ValueError(f"{label} must be square and match mean dimension")
    return rows


@dataclass(frozen=True, slots=True)
class NodeTime:
    """Revealed temporal metadata; emission and ingest remain independent."""

    emit_time: float | None = None
    ingest_time: float | None = None

    def __post_init__(self) -> None:
        if self.emit_time is not None:
            object.__setattr__(self, "emit_time", _finite(self.emit_time, "emit_time"))
        if self.ingest_time is not None:
            object.__setattr__(self, "ingest_time", _finite(self.ingest_time, "ingest_time"))


@dataclass(frozen=True, slots=True)
class MaterializedNode:
    node_id: NodeId
    observation: Vector
    time: NodeTime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        object.__setattr__(self, "observation", _vector(self.observation, "observation"))
        if self.time is not None and not isinstance(self.time, NodeTime):
            raise TypeError("time must be NodeTime or None")


@dataclass(frozen=True, slots=True)
class PlaceholderNode:
    node_id: NodeId
    time: NodeTime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        if self.time is not None and not isinstance(self.time, NodeTime):
            raise TypeError("time must be NodeTime or None")


@dataclass(frozen=True, slots=True)
class ObservedEdge:
    parent_id: NodeId
    child_id: NodeId

    def __post_init__(self) -> None:
        object.__setattr__(self, "parent_id", NodeId(_identifier(self.parent_id, "parent_id")))
        object.__setattr__(self, "child_id", NodeId(_identifier(self.child_id, "child_id")))


@dataclass(frozen=True, slots=True)
class EventMetadata:
    event_id: EventId
    replay_step: int
    ingest_time: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", EventId(_identifier(self.event_id, "event_id")))
        if isinstance(self.replay_step, bool) or not isinstance(self.replay_step, int) or self.replay_step < 0:
            raise ValueError("replay_step must be a non-negative integer")
        if self.ingest_time is not None:
            object.__setattr__(self, "ingest_time", _finite(self.ingest_time, "ingest_time"))


@dataclass(frozen=True, slots=True)
class CreateMaterializedNode:
    metadata: EventMetadata
    node: MaterializedNode

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, EventMetadata) or not isinstance(self.node, MaterializedNode):
            raise TypeError("invalid create-materialized event payload")


@dataclass(frozen=True, slots=True)
class CreatePlaceholder:
    metadata: EventMetadata
    node: PlaceholderNode

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, EventMetadata) or not isinstance(self.node, PlaceholderNode):
            raise TypeError("invalid create-placeholder event payload")


@dataclass(frozen=True, slots=True)
class MaterializePlaceholder:
    metadata: EventMetadata
    node: MaterializedNode

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, EventMetadata) or not isinstance(self.node, MaterializedNode):
            raise TypeError("invalid materialize-placeholder event payload")


@dataclass(frozen=True, slots=True)
class RevealObservedEdge:
    metadata: EventMetadata
    edge: ObservedEdge

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, EventMetadata) or not isinstance(self.edge, ObservedEdge):
            raise TypeError("invalid reveal-edge event payload")


@dataclass(frozen=True, slots=True)
class RevealObservation:
    metadata: EventMetadata
    node_id: NodeId
    observation: Vector
    time: NodeTime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, EventMetadata):
            raise TypeError("metadata must be EventMetadata")
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        object.__setattr__(self, "observation", _vector(self.observation, "observation"))
        if self.time is not None and not isinstance(self.time, NodeTime):
            raise TypeError("time must be NodeTime or None")


IngestEvent: TypeAlias = (
    CreateMaterializedNode | CreatePlaceholder | MaterializePlaceholder |
    RevealObservedEdge | RevealObservation
)


def _canonical(items: tuple[object, ...], key: object, label: str) -> tuple[object, ...]:
    ordered = tuple(sorted(items, key=key))
    if len({key(item) for item in ordered}) != len(ordered):
        raise ValueError(f"duplicate {label}")
    return ordered


@dataclass(frozen=True, slots=True)
class ObservedSnapshot:
    materialized_nodes: tuple[MaterializedNode, ...] = ()
    placeholder_nodes: tuple[PlaceholderNode, ...] = ()
    observed_edges: tuple[ObservedEdge, ...] = ()

    def __post_init__(self) -> None:
        materialized = _canonical(self.materialized_nodes, lambda node: node.node_id, "materialized node_id")
        placeholders = _canonical(self.placeholder_nodes, lambda node: node.node_id, "placeholder node_id")
        if not all(isinstance(node, MaterializedNode) for node in materialized):
            raise TypeError("materialized_nodes must contain MaterializedNode")
        if not all(isinstance(node, PlaceholderNode) for node in placeholders):
            raise TypeError("placeholder_nodes must contain PlaceholderNode")
        materialized_ids = {node.node_id for node in materialized}
        placeholder_ids = {node.node_id for node in placeholders}
        if materialized_ids & placeholder_ids:
            raise ValueError("materialized and placeholder node IDs must be disjoint")
        edges = _canonical(self.observed_edges, lambda edge: (edge.parent_id, edge.child_id), "observed edge")
        if not all(isinstance(edge, ObservedEdge) for edge in edges):
            raise TypeError("observed_edges must contain ObservedEdge")
        known = materialized_ids | placeholder_ids
        if any(edge.parent_id not in known or edge.child_id not in known for edge in edges):
            raise ValueError("observed edge endpoint is unknown")
        object.__setattr__(self, "materialized_nodes", materialized)
        object.__setattr__(self, "placeholder_nodes", placeholders)
        object.__setattr__(self, "observed_edges", edges)

    def node(self, node_id: NodeId) -> MaterializedNode | PlaceholderNode | None:
        for node in self.materialized_nodes + self.placeholder_nodes:
            if node.node_id == node_id:
                return node
        return None


@dataclass(frozen=True, slots=True)
class LatentNodeTruth:
    """Generator/audit-only realized latent value."""

    node_id: NodeId
    latent_vector: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        object.__setattr__(self, "latent_vector", _vector(self.latent_vector, "latent_vector"))


@dataclass(frozen=True, slots=True)
class AuditMetadata:
    run_id: RunId
    seed: int
    branch_id: BranchId | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", RunId(_identifier(self.run_id, "run_id")))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.branch_id is not None:
            object.__setattr__(self, "branch_id", BranchId(_identifier(self.branch_id, "branch_id")))


@dataclass(frozen=True, slots=True)
class NodeGaussianState:
    node_id: NodeId
    mean: Vector
    covariance: Matrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        mean = _vector(self.mean, "mean")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", _matrix(self.covariance, len(mean), "covariance"))


def _state_entries(entries: tuple[NodeGaussianState, ...]) -> tuple[NodeGaussianState, ...]:
    if not all(isinstance(entry, NodeGaussianState) for entry in entries):
        raise TypeError("entries must contain NodeGaussianState")
    return _canonical(entries, lambda entry: entry.node_id, "state node_id")  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class OracleState:
    entries: tuple[NodeGaussianState, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _state_entries(self.entries))

    def node(self, node_id: NodeId) -> NodeGaussianState | None:
        return next((entry for entry in self.entries if entry.node_id == node_id), None)


@dataclass(frozen=True, slots=True)
class FullModelState:
    entries: tuple[NodeGaussianState, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _state_entries(self.entries))

    def node(self, node_id: NodeId) -> NodeGaussianState | None:
        return next((entry for entry in self.entries if entry.node_id == node_id), None)


@dataclass(frozen=True, slots=True)
class IncrementalModelState:
    entries: tuple[NodeGaussianState, ...]
    memory_slots: tuple[Vector, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _state_entries(self.entries))
        object.__setattr__(self, "memory_slots", tuple(_vector(slot, "memory slot") for slot in self.memory_slots))

    def node(self, node_id: NodeId) -> NodeGaussianState | None:
        return next((entry for entry in self.entries if entry.node_id == node_id), None)


@dataclass(frozen=True, slots=True)
class RevisionEntry:
    node_id: NodeId
    mean_delta: Vector
    covariance_delta: Matrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", NodeId(_identifier(self.node_id, "node_id")))
        delta = _vector(self.mean_delta, "mean_delta")
        object.__setattr__(self, "mean_delta", delta)
        object.__setattr__(self, "covariance_delta", _matrix(self.covariance_delta, len(delta), "covariance_delta"))


@dataclass(frozen=True, slots=True)
class RevisionField:
    entries: tuple[RevisionEntry, ...]

    def __post_init__(self) -> None:
        if not all(isinstance(entry, RevisionEntry) for entry in self.entries):
            raise TypeError("entries must contain RevisionEntry")
        object.__setattr__(self, "entries", _canonical(self.entries, lambda entry: entry.node_id, "revision node_id"))

    def node(self, node_id: NodeId) -> RevisionEntry | None:
        return next((entry for entry in self.entries if entry.node_id == node_id), None)
