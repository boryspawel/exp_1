"""Exact retrospective oracle revisions for PRE-07 replay traces."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from experiments_lab.pretest.contracts import (
    FullModelState,
    IncrementalModelState,
    NodeId,
    ObservedSnapshot,
    OracleState,
    RevisionEntry,
    RevisionField,
)
from experiments_lab.pretest.contracts import to_json as contract_to_json
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config
from experiments_lab.pretest.generators.topology_g1 import GeneratedTopology
from experiments_lab.pretest.replay import ReplayTrace
from experiments_lab.pretest.reproducibility import derive_content_id


def _snapshot_ids(snapshot: ObservedSnapshot) -> tuple[str, ...]:
    if not isinstance(snapshot, ObservedSnapshot):
        raise TypeError("snapshot must be ObservedSnapshot")
    return tuple(
        sorted(
            str(node.node_id)
            for node in snapshot.materialized_nodes + snapshot.placeholder_nodes
        )
    )


GaussianState = OracleState | FullModelState | IncrementalModelState

def _state_entries(state: GaussianState) -> tuple:
    if not isinstance(state, (OracleState, FullModelState, IncrementalModelState)):
        raise TypeError("state must be OracleState, FullModelState, or IncrementalModelState")
    return state.entries

def _validate_state_domain(snapshot: ObservedSnapshot, state: GaussianState) -> None:
    if tuple(str(entry.node_id) for entry in _state_entries(state)) != _snapshot_ids(snapshot):
        raise ValueError("snapshot/state domain mismatch")


def compute_revision_field(
    previous_snapshot: ObservedSnapshot,
    previous_state: GaussianState,
    current_snapshot: ObservedSnapshot,
    current_state: GaussianState,
    event_id: str | None = None,
) -> RevisionField:
    """Subtract consecutive aligned states from one PRE-02 Gaussian family."""
    if event_id is not None and (not isinstance(event_id, str) or not event_id):
        raise ValueError("event_id must be a non-empty string")
    _validate_state_domain(previous_snapshot, previous_state)
    _validate_state_domain(current_snapshot, current_state)
    if type(previous_state) is not type(current_state):
        raise TypeError("previous and current states must have the same concrete state family")
    previous = {str(entry.node_id): entry for entry in _state_entries(previous_state)}
    current = {str(entry.node_id): entry for entry in _state_entries(current_state)}
    entries = []
    for node_id in sorted(previous.keys() & current.keys()):
        before = previous[node_id]
        after = current[node_id]
        if len(before.mean) != len(after.mean):
            raise ValueError("mean dimension mismatch")
        dimension = len(before.mean)
        if (
            len(before.covariance) != dimension
            or len(after.covariance) != dimension
            or any(len(row) != dimension for row in before.covariance)
            or any(len(row) != dimension for row in after.covariance)
        ):
            raise ValueError("covariance dimension mismatch")
        mean_delta = tuple(
            after.mean[index] - before.mean[index] for index in range(dimension)
        )
        covariance_delta = tuple(
            tuple(
                after.covariance[row][column] - before.covariance[row][column]
                for column in range(dimension)
            )
            for row in range(dimension)
        )
        if any(not isfinite(value) for value in mean_delta) or any(
            not isfinite(value) for row in covariance_delta for value in row
        ):
            raise ValueError("revision values must be finite")
        entries.append(RevisionEntry(NodeId(node_id), mean_delta, covariance_delta))
    return RevisionField(tuple(entries))


@dataclass(frozen=True, slots=True)
class OracleRevisionTrace:
    """Oracle states and exact revisions aligned with a PRE-07 event trace."""

    replay_trace_id: str
    initial_state: OracleState
    states: tuple[OracleState, ...]
    event_ids: tuple[str, ...]
    replay_steps: tuple[int, ...]
    revisions: tuple[RevisionField, ...]
    trace_id: str

    def __post_init__(self) -> None:
        count = len(self.states)
        if (
            len(self.event_ids) != count
            or len(self.replay_steps) != count
            or len(self.revisions) != count
        ):
            raise ValueError("one oracle state and revision per replay event is required")
        if not isinstance(self.replay_trace_id, str) or not self.replay_trace_id:
            raise ValueError("replay_trace_id must be a non-empty string")
        if not isinstance(self.trace_id, str) or not self.trace_id:
            raise ValueError("trace_id must be a non-empty string")
        if not isinstance(self.initial_state, OracleState):
            raise TypeError("initial_state must be OracleState")
        if any(not isinstance(state, OracleState) for state in self.states):
            raise TypeError("states must contain OracleState")
        if any(not isinstance(field, RevisionField) for field in self.revisions):
            raise TypeError("revisions must contain RevisionField")
        if any(
            not isinstance(event_id, str) or not event_id
            for event_id in self.event_ids
        ):
            raise ValueError("event_ids must be non-empty strings")
        if any(
            isinstance(step, bool) or not isinstance(step, int) or step < 0
            for step in self.replay_steps
        ):
            raise ValueError("replay_steps must be non-negative integers")


def compute_replay_revisions(
    replay_trace: ReplayTrace,
    topology: GeneratedTopology,
    config: LinearGaussianG1Config,
) -> OracleRevisionTrace:
    """Compute one current-snapshot oracle and retrospective field per event."""
    if not isinstance(replay_trace, ReplayTrace):
        raise TypeError("replay_trace must be ReplayTrace")
    if len(replay_trace.events) != len(replay_trace.snapshots):
        raise ValueError("misaligned replay event/snapshot counts")

    from .linear_gaussian import build_snapshot_prior, compute_exact_posterior

    initial_prior = build_snapshot_prior(
        replay_trace.initial_snapshot, topology, config
    )
    initial_state = compute_exact_posterior(
        replay_trace.initial_snapshot, initial_prior
    )
    previous_snapshot = replay_trace.initial_snapshot
    previous_state = initial_state
    states = []
    revisions = []
    event_ids = []
    replay_steps = []
    config_reference = initial_prior.config_reference
    for event, snapshot in zip(replay_trace.events, replay_trace.snapshots):
        prior = build_snapshot_prior(snapshot, topology, config)
        if prior.config_reference != config_reference:
            raise ValueError("inconsistent process configuration reference")
        state = compute_exact_posterior(snapshot, prior)
        event_id = str(event.metadata.event_id)
        revisions.append(
            compute_revision_field(
                previous_snapshot,
                previous_state,
                snapshot,
                state,
                event_id,
            )
        )
        states.append(state)
        event_ids.append(event_id)
        replay_steps.append(event.metadata.replay_step)
        previous_snapshot = snapshot
        previous_state = state
    identity = derive_content_id(
        "oracle-revision-trace",
        {
            "replay_trace_id": replay_trace.trace_id,
            "topology_id": topology.topology_id,
            "config_reference": config_reference,
            "event_ids": event_ids,
            "replay_steps": replay_steps,
            "states": [contract_to_json(state) for state in states],
            "revisions": [contract_to_json(field) for field in revisions],
        },
    )
    return OracleRevisionTrace(
        replay_trace.trace_id,
        initial_state,
        tuple(states),
        tuple(event_ids),
        tuple(replay_steps),
        tuple(revisions),
        identity,
    )