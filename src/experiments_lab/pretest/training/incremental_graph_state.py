"""PRE-14A deterministic sequential training for the PRE-13 model."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from typing import Sequence

import torch
from torch.nn import functional as F

from experiments_lab.pretest.contracts import (
    CreateMaterializedNode, CreatePlaceholder, IngestEvent, MaterializePlaceholder,
    OracleState, RevealObservation, RevealObservedEdge, RevisionField,
)
from experiments_lab.pretest.contracts import to_json as contract_to_json
from experiments_lab.pretest.models.incremental_graph_state import (
    IncrementalGraphStateModel, IncrementalTensorPredictions,
    IncrementalTensorRuntime, forward_incremental_event_sequence,
)
from experiments_lab.pretest.oracle.revision import OracleRevisionTrace
from experiments_lab.pretest.replay import ReplayTrace
from experiments_lab.pretest.reproducibility import (
    canonical_digest, derive_content_id, derive_seed,
)

_EVENT_TYPES = (
    CreateMaterializedNode, CreatePlaceholder, MaterializePlaceholder,
    RevealObservedEdge, RevealObservation,
)
_TRAINING_NAMESPACE = "model.incremental_graph_state.training"
_OFF_DIAGONAL_TOLERANCE = 1e-12


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _digest(value: object, label: str) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _weight(value: object, label: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(value) or value < 0 or (positive and value <= 0)
    ):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{label} must be finite and {qualifier}")
    return float(value)


def _inner_weights(mean_weight: object, variance_weight: object) -> tuple[float, float]:
    mean = _weight(mean_weight, "mean_weight")
    variance = _weight(variance_weight, "variance_weight")
    if mean + variance <= 0:
        raise ValueError("at least one mean/variance weight must be positive")
    return mean, variance


def _component_inner_weights(
    component_weight: float,
    mean_weight: object,
    variance_weight: object,
    label: str,
) -> tuple[float, float]:
    mean = _weight(mean_weight, f"{label}_mean_weight")
    variance = _weight(variance_weight, f"{label}_variance_weight")
    if component_weight > 0 and mean + variance <= 0:
        raise ValueError(f"enabled {label} loss needs a positive inner weight")
    return (mean, variance) if mean + variance > 0 else (1.0, 1.0)


@dataclass(frozen=True, slots=True)
class IncrementalTrainingStep:
    event: IngestEvent
    oracle_state: OracleState
    oracle_revision_field: RevisionField
    event_id: str
    step_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.event, _EVENT_TYPES):
            raise TypeError("event must be a PRE-07 atomic ingest event")
        if not isinstance(self.oracle_state, OracleState):
            raise TypeError("oracle_state must be OracleState")
        if not isinstance(self.oracle_revision_field, RevisionField):
            raise TypeError("oracle_revision_field must be RevisionField")
        event_id = _nonempty(self.event_id, "event_id")
        if event_id != str(self.event.metadata.event_id):
            raise ValueError("training step event ID mismatch")
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError("step_index must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class IncrementalTrainingSequence:
    events: tuple[IngestEvent, ...]
    steps: tuple[IncrementalTrainingStep, ...]
    replay_trace_id: str
    oracle_trace_id: str
    final_snapshot_identity: str

    def __post_init__(self) -> None:
        if not self.events or len(self.events) != len(self.steps):
            raise ValueError("one training step per non-empty event sequence is required")
        if not all(isinstance(event, _EVENT_TYPES) for event in self.events):
            raise TypeError("events must contain PRE-07 atomic ingest events")
        if not all(isinstance(step, IncrementalTrainingStep) for step in self.steps):
            raise TypeError("steps must contain IncrementalTrainingStep")
        if tuple(step.event for step in self.steps) != self.events:
            raise ValueError("training step/event order mismatch")
        if tuple(step.step_index for step in self.steps) != tuple(range(len(self.steps))):
            raise ValueError("training step indices must be contiguous")
        event_ids = tuple(str(event.metadata.event_id) for event in self.events)
        if tuple(step.event_id for step in self.steps) != event_ids:
            raise ValueError("training event ID alignment mismatch")
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("duplicate training event ID")
        _nonempty(self.replay_trace_id, "replay_trace_id")
        _nonempty(self.oracle_trace_id, "oracle_trace_id")
        _digest(self.final_snapshot_identity, "final_snapshot_identity")


@dataclass(frozen=True, slots=True)
class IncrementalPathPair:
    left_name: str
    left_sequence: IncrementalTrainingSequence
    right_name: str
    right_sequence: IncrementalTrainingSequence

    def __post_init__(self) -> None:
        left_name = _nonempty(self.left_name, "left_name")
        right_name = _nonempty(self.right_name, "right_name")
        if left_name == right_name:
            raise ValueError("path names must be distinct")
        if not isinstance(self.left_sequence, IncrementalTrainingSequence) or not isinstance(
            self.right_sequence, IncrementalTrainingSequence
        ):
            raise TypeError("path sequences must be IncrementalTrainingSequence")
        if self.left_sequence.final_snapshot_identity != self.right_sequence.final_snapshot_identity:
            raise ValueError("path final snapshot identities do not match")


def _snapshot_ids(snapshot: object) -> tuple[str, ...]:
    return tuple(sorted(
        str(node.node_id)
        for node in snapshot.materialized_nodes + snapshot.placeholder_nodes
    ))


def build_incremental_training_sequence(
    replay_trace: ReplayTrace,
    oracle_revision_trace: OracleRevisionTrace,
) -> IncrementalTrainingSequence:
    if not isinstance(replay_trace, ReplayTrace):
        raise TypeError("replay_trace must be ReplayTrace")
    if not isinstance(oracle_revision_trace, OracleRevisionTrace):
        raise TypeError("oracle_revision_trace must be OracleRevisionTrace")
    count = len(replay_trace.events)
    if count == 0:
        raise ValueError("training sequence must contain at least one event")
    if (
        len(replay_trace.snapshots) != count
        or len(oracle_revision_trace.states) != count
        or len(oracle_revision_trace.revisions) != count
        or len(oracle_revision_trace.event_ids) != count
    ):
        raise ValueError("event, snapshot, oracle-state, or revision count mismatch")
    if oracle_revision_trace.replay_trace_id != replay_trace.trace_id:
        raise ValueError("oracle trace does not belong to replay trace")
    event_ids = tuple(str(event.metadata.event_id) for event in replay_trace.events)
    if len(set(event_ids)) != count:
        raise ValueError("duplicate event IDs are not valid training supervision")
    if event_ids != oracle_revision_trace.event_ids:
        raise ValueError("event/oracle ID order alignment mismatch")

    previous_ids = _snapshot_ids(replay_trace.initial_snapshot)
    steps = []
    for index, (event, snapshot, state, revision) in enumerate(zip(
        replay_trace.events, replay_trace.snapshots,
        oracle_revision_trace.states, oracle_revision_trace.revisions,
    )):
        current_ids = _snapshot_ids(snapshot)
        state_ids = tuple(str(entry.node_id) for entry in state.entries)
        revision_ids = tuple(str(entry.node_id) for entry in revision.entries)
        if state_ids != current_ids:
            raise ValueError("oracle state target domain mismatch")
        expected_revision_ids = tuple(sorted(set(previous_ids) & set(current_ids)))
        if revision_ids != expected_revision_ids:
            raise ValueError("oracle revision target violates PRE-08 domain semantics")
        new_ids = set(current_ids) - set(previous_ids)
        if new_ids & set(revision_ids):
            raise ValueError("new node IDs must be absent from their first revision")
        steps.append(IncrementalTrainingStep(
            event, state, revision, event_ids[index], index
        ))
        previous_ids = current_ids
    final_identity = canonical_digest({
        "observed_snapshot": contract_to_json(replay_trace.final_snapshot)
    })
    return IncrementalTrainingSequence(
        tuple(replay_trace.events), tuple(steps), replay_trace.trace_id,
        oracle_revision_trace.trace_id, final_identity,
    )


@dataclass(frozen=True, slots=True)
class IncrementalStateLoss:
    total: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor


@dataclass(frozen=True, slots=True)
class IncrementalRevisionLoss:
    total: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor


@dataclass(frozen=True, slots=True)
class IncrementalPathLoss:
    total: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor


def _prediction_map(
    predictions: IncrementalTensorPredictions,
) -> dict[str, object]:
    if not isinstance(predictions, IncrementalTensorPredictions):
        raise TypeError("predictions must be IncrementalTensorPredictions")
    return {node.node_id: node for node in predictions.nodes}


def _oracle_diagonal(entry: object, dimension: int, label: str) -> tuple[float, ...]:
    vector = entry.mean_delta if hasattr(entry, "mean_delta") else entry.mean
    matrix = (
        entry.covariance_delta
        if hasattr(entry, "covariance_delta") else entry.covariance
    )
    if len(vector) != dimension or len(matrix) != dimension:
        raise ValueError(f"{label} dimension mismatch")
    diagonal = []
    for row in range(dimension):
        if len(matrix[row]) != dimension:
            raise ValueError(f"{label} covariance dimension mismatch")
        for column in range(dimension):
            value = matrix[row][column]
            if row != column and abs(value) > _OFF_DIAGONAL_TOLERANCE:
                raise ValueError(f"{label} has materially non-zero off-diagonal covariance")
        diagonal.append(matrix[row][row])
    return tuple(diagonal)


def compute_incremental_state_loss(
    predicted_state: IncrementalTensorPredictions,
    oracle_state: OracleState,
    *,
    mean_weight: float = 1.0,
    variance_weight: float = 1.0,
) -> IncrementalStateLoss:
    mean_weight, variance_weight = _inner_weights(mean_weight, variance_weight)
    predicted = _prediction_map(predicted_state)
    if not isinstance(oracle_state, OracleState):
        raise TypeError("oracle_state must be OracleState")
    oracle = {str(entry.node_id): entry for entry in oracle_state.entries}
    if not predicted or tuple(predicted) != tuple(oracle):
        raise ValueError("predicted/oracle state domains must align exactly")
    mean_terms, variance_terms = [], []
    for node_id in predicted:
        node, target = predicted[node_id], oracle[node_id]
        diagonal = _oracle_diagonal(target, predicted_state.latent_dim, "oracle state")
        if any(not isfinite(value) or value <= 0 for value in diagonal):
            raise ValueError("oracle diagonal variance must be finite and positive")
        target_mean = torch.tensor(
            target.mean, dtype=node.mean.dtype, device="cpu"
        )
        target_variance = torch.tensor(
            diagonal, dtype=node.diagonal_variance.dtype, device="cpu"
        )
        mean_terms.append((node.mean - target_mean).square())
        variance_terms.append(
            (node.diagonal_variance.log() - target_variance.log()).square()
        )
    mean = torch.cat(mean_terms).mean()
    variance = torch.cat(variance_terms).mean()
    return IncrementalStateLoss(
        mean_weight * mean + variance_weight * variance, mean, variance
    )


def _graph_zero(
    previous: IncrementalTensorPredictions,
    current: IncrementalTensorPredictions,
) -> torch.Tensor:
    tensors = [
        node.mean.sum() + node.diagonal_variance.sum()
        for predictions in (previous, current) for node in predictions.nodes
    ]
    if tensors:
        return sum(tensors) * 0.0
    return torch.zeros((), dtype=torch.float32, requires_grad=True)


def compute_incremental_revision_loss(
    previous_predictions: IncrementalTensorPredictions,
    current_predictions: IncrementalTensorPredictions,
    oracle_revision_field: RevisionField,
    *,
    mean_weight: float = 1.0,
    variance_weight: float = 1.0,
) -> IncrementalRevisionLoss:
    mean_weight, variance_weight = _inner_weights(mean_weight, variance_weight)
    previous = _prediction_map(previous_predictions)
    current = _prediction_map(current_predictions)
    if previous_predictions.latent_dim != current_predictions.latent_dim:
        raise ValueError("consecutive prediction dimensions do not match")
    if not isinstance(oracle_revision_field, RevisionField):
        raise TypeError("oracle_revision_field must be RevisionField")
    revision = {str(entry.node_id): entry for entry in oracle_revision_field.entries}
    if any(node_id not in previous or node_id not in current for node_id in revision):
        raise ValueError("oracle revision domain must exist in both prediction states")
    if not revision:
        zero = _graph_zero(previous_predictions, current_predictions)
        return IncrementalRevisionLoss(
            (mean_weight + variance_weight) * zero, zero, zero
        )
    mean_terms, variance_terms = [], []
    dimension = current_predictions.latent_dim
    for node_id in revision:
        before, after, target = previous[node_id], current[node_id], revision[node_id]
        diagonal = _oracle_diagonal(target, dimension, "oracle revision")
        if any(not isfinite(value) for value in (*target.mean_delta, *diagonal)):
            raise ValueError("oracle revision values must be finite")
        target_mean = torch.tensor(
            target.mean_delta, dtype=after.mean.dtype, device="cpu"
        )
        target_variance = torch.tensor(
            diagonal, dtype=after.diagonal_variance.dtype, device="cpu"
        )
        mean_terms.append(
            ((after.mean - before.mean) - target_mean).square()
        )
        variance_terms.append(
            ((after.diagonal_variance - before.diagonal_variance) - target_variance).square()
        )
    mean = torch.cat(mean_terms).mean()
    variance = torch.cat(variance_terms).mean()
    return IncrementalRevisionLoss(
        mean_weight * mean + variance_weight * variance, mean, variance
    )


def compute_incremental_path_loss(
    left_final: IncrementalTensorPredictions,
    right_final: IncrementalTensorPredictions,
    *,
    mean_weight: float = 1.0,
    variance_weight: float = 1.0,
) -> IncrementalPathLoss:
    mean_weight, variance_weight = _inner_weights(mean_weight, variance_weight)
    left, right = _prediction_map(left_final), _prediction_map(right_final)
    if (
        not left or tuple(left) != tuple(right)
        or left_final.latent_dim != right_final.latent_dim
    ):
        raise ValueError("final prediction domains and dimensions must match exactly")
    mean = F.mse_loss(
        torch.stack([left[node_id].mean for node_id in left]),
        torch.stack([right[node_id].mean for node_id in left]),
    )
    variance = F.mse_loss(
        torch.stack([left[node_id].diagonal_variance.log() for node_id in left]),
        torch.stack([right[node_id].diagonal_variance.log() for node_id in left]),
    )
    return IncrementalPathLoss(
        mean_weight * mean + variance_weight * variance, mean, variance
    )


@dataclass(frozen=True, slots=True)
class IncrementalSequenceLoss:
    state: torch.Tensor
    state_mean: torch.Tensor
    state_variance: torch.Tensor
    revision: torch.Tensor
    revision_mean: torch.Tensor
    revision_variance: torch.Tensor
    valid_state_step_count: int
    nonempty_revision_step_count: int
    final_predictions: IncrementalTensorPredictions
    final_runtime: IncrementalTensorRuntime


def _mean_tensors(values: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(tuple(values)).mean()


def compute_incremental_sequence_loss(
    model: IncrementalGraphStateModel,
    training_sequence: IncrementalTrainingSequence,
    *,
    num_slots: int,
    state_mean_weight: float = 1.0,
    state_variance_weight: float = 1.0,
    revision_mean_weight: float = 1.0,
    revision_variance_weight: float = 1.0,
) -> IncrementalSequenceLoss:
    if not isinstance(training_sequence, IncrementalTrainingSequence):
        raise TypeError("training_sequence must be IncrementalTrainingSequence")
    _positive_int(num_slots, "num_slots")
    _inner_weights(state_mean_weight, state_variance_weight)
    _inner_weights(revision_mean_weight, revision_variance_weight)
    trace = forward_incremental_event_sequence(
        model, training_sequence.events, num_slots=num_slots
    )
    if len(trace.predictions) != len(training_sequence.steps):
        raise ValueError("tensor trace/training-step alignment mismatch")
    state_losses = [
        compute_incremental_state_loss(
            predictions, step.oracle_state,
            mean_weight=state_mean_weight, variance_weight=state_variance_weight,
        )
        for predictions, step in zip(trace.predictions, training_sequence.steps)
    ]
    initial_predictions = model.query(trace.initial_runtime)
    previous_predictions = (initial_predictions, *trace.predictions[:-1])
    revision_losses = [
        compute_incremental_revision_loss(
            previous, current, step.oracle_revision_field,
            mean_weight=revision_mean_weight,
            variance_weight=revision_variance_weight,
        )
        for previous, current, step in zip(
            previous_predictions, trace.predictions, training_sequence.steps
        )
    ]
    nonempty = [
        loss for loss, step in zip(revision_losses, training_sequence.steps)
        if step.oracle_revision_field.entries
    ]
    if nonempty:
        revision = _mean_tensors([loss.total for loss in nonempty])
        revision_mean = _mean_tensors([loss.mean for loss in nonempty])
        revision_variance = _mean_tensors([loss.variance for loss in nonempty])
    else:
        zero = _graph_zero(initial_predictions, trace.predictions[-1])
        revision = revision_mean = revision_variance = zero
    return IncrementalSequenceLoss(
        _mean_tensors([loss.total for loss in state_losses]),
        _mean_tensors([loss.mean for loss in state_losses]),
        _mean_tensors([loss.variance for loss in state_losses]),
        revision, revision_mean, revision_variance,
        len(state_losses), len(nonempty), trace.predictions[-1], trace.final_runtime,
    )


@dataclass(frozen=True, slots=True)
class IncrementalPairedLoss:
    total: torch.Tensor
    state: torch.Tensor
    state_mean: torch.Tensor
    state_variance: torch.Tensor
    revision: torch.Tensor
    revision_mean: torch.Tensor
    revision_variance: torch.Tensor
    path: torch.Tensor
    path_mean: torch.Tensor
    path_variance: torch.Tensor
    left_sequence: IncrementalSequenceLoss
    right_sequence: IncrementalSequenceLoss
    left_final_predictions: IncrementalTensorPredictions
    right_final_predictions: IncrementalTensorPredictions
    left_final_runtime: IncrementalTensorRuntime
    right_final_runtime: IncrementalTensorRuntime


def compute_incremental_paired_loss(
    model: IncrementalGraphStateModel,
    path_pair: IncrementalPathPair,
    *,
    num_slots: int,
    state_weight: float,
    revision_weight: float,
    path_weight: float,
    state_mean_weight: float = 1.0,
    state_variance_weight: float = 1.0,
    revision_mean_weight: float = 1.0,
    revision_variance_weight: float = 1.0,
    path_mean_weight: float = 1.0,
    path_variance_weight: float = 1.0,
) -> IncrementalPairedLoss:
    if not isinstance(path_pair, IncrementalPathPair):
        raise TypeError("path_pair must be IncrementalPathPair")
    if path_pair.left_sequence.final_snapshot_identity != path_pair.right_sequence.final_snapshot_identity:
        raise ValueError("path final snapshot identities do not match")
    weights = tuple(_weight(value, name) for value, name in (
        (state_weight, "state_weight"), (revision_weight, "revision_weight"),
        (path_weight, "path_weight"),
    ))
    if sum(weights) <= 0:
        raise ValueError("at least one top-level loss weight must be positive")
    state_inner = _component_inner_weights(
        weights[0], state_mean_weight, state_variance_weight, "state"
    )
    revision_inner = _component_inner_weights(
        weights[1], revision_mean_weight, revision_variance_weight, "revision"
    )
    path_inner = _component_inner_weights(
        weights[2], path_mean_weight, path_variance_weight, "path"
    )
    left = compute_incremental_sequence_loss(
        model, path_pair.left_sequence, num_slots=num_slots,
        state_mean_weight=state_inner[0],
        state_variance_weight=state_inner[1],
        revision_mean_weight=revision_inner[0],
        revision_variance_weight=revision_inner[1],
    )
    right = compute_incremental_sequence_loss(
        model, path_pair.right_sequence, num_slots=num_slots,
        state_mean_weight=state_inner[0],
        state_variance_weight=state_inner[1],
        revision_mean_weight=revision_inner[0],
        revision_variance_weight=revision_inner[1],
    )
    path = compute_incremental_path_loss(
        left.final_predictions, right.final_predictions,
        mean_weight=path_inner[0], variance_weight=path_inner[1],
    )
    state = (left.state + right.state) / 2
    state_mean = (left.state_mean + right.state_mean) / 2
    state_variance = (left.state_variance + right.state_variance) / 2
    revision = (left.revision + right.revision) / 2
    revision_mean = (left.revision_mean + right.revision_mean) / 2
    revision_variance = (left.revision_variance + right.revision_variance) / 2
    total = weights[0] * state + weights[1] * revision + weights[2] * path.total
    return IncrementalPairedLoss(
        total, state, state_mean, state_variance, revision, revision_mean,
        revision_variance, path.total, path.mean, path.variance, left, right,
        left.final_predictions, right.final_predictions,
        left.final_runtime, right.final_runtime,
    )


@dataclass(frozen=True, slots=True)
class IncrementalTrainingConfig:
    epochs: int = 200
    learning_rate: float = 0.01
    gradient_clip_norm: float = 1.0
    num_slots: int = 4
    state_weight: float = 1.0
    revision_weight: float = 1.0
    path_weight: float = 0.25
    state_mean_weight: float = 1.0
    state_variance_weight: float = 1.0
    revision_mean_weight: float = 1.0
    revision_variance_weight: float = 1.0
    path_mean_weight: float = 1.0
    path_variance_weight: float = 1.0

    def __post_init__(self) -> None:
        _positive_int(self.epochs, "epochs")
        _positive_int(self.num_slots, "num_slots")
        _weight(self.learning_rate, "learning_rate", positive=True)
        _weight(self.gradient_clip_norm, "gradient_clip_norm", positive=True)
        top = {
            "state": _weight(self.state_weight, "state_weight"),
            "revision": _weight(self.revision_weight, "revision_weight"),
            "path": _weight(self.path_weight, "path_weight"),
        }
        if sum(top.values()) <= 0:
            raise ValueError("at least one top-level loss weight must be positive")
        inner = {
            "state": (self.state_mean_weight, self.state_variance_weight),
            "revision": (self.revision_mean_weight, self.revision_variance_weight),
            "path": (self.path_mean_weight, self.path_variance_weight),
        }
        for name, values in inner.items():
            checked = tuple(_weight(value, f"{name} inner weight") for value in values)
            if top[name] > 0 and sum(checked) <= 0:
                raise ValueError(f"enabled {name} loss needs a positive inner weight")


@dataclass(frozen=True, slots=True)
class IncrementalGradientNormSummary:
    before_clipping: float
    after_clipping: float
    clip_norm: float
    clipped: bool


@dataclass(frozen=True, slots=True)
class IncrementalTrainingResult:
    initial_total: float
    final_total: float
    initial_state: float
    final_state: float
    initial_revision: float
    final_revision: float
    initial_path: float
    final_path: float
    epoch_losses: tuple[float, ...]
    epoch_count: int
    training_seed: int
    final_gradient_norm: IncrementalGradientNormSummary
    model_digest: str
    result_id: str


@dataclass(frozen=True, slots=True)
class _Objective:
    total: torch.Tensor
    state: torch.Tensor
    revision: torch.Tensor
    path: torch.Tensor


def _sequence_objective(
    model: IncrementalGraphStateModel,
    sequence: IncrementalTrainingSequence,
    config: IncrementalTrainingConfig,
) -> _Objective:
    state_inner = _component_inner_weights(
        config.state_weight, config.state_mean_weight,
        config.state_variance_weight, "state",
    )
    revision_inner = _component_inner_weights(
        config.revision_weight, config.revision_mean_weight,
        config.revision_variance_weight, "revision",
    )
    loss = compute_incremental_sequence_loss(
        model, sequence, num_slots=config.num_slots,
        state_mean_weight=state_inner[0],
        state_variance_weight=state_inner[1],
        revision_mean_weight=revision_inner[0],
        revision_variance_weight=revision_inner[1],
    )
    zero = loss.state * 0.0
    return _Objective(
        config.state_weight * loss.state + config.revision_weight * loss.revision,
        loss.state, loss.revision, zero,
    )


def _pair_objective(
    model: IncrementalGraphStateModel,
    pair: IncrementalPathPair,
    config: IncrementalTrainingConfig,
) -> _Objective:
    loss = compute_incremental_paired_loss(
        model, pair, num_slots=config.num_slots,
        state_weight=config.state_weight, revision_weight=config.revision_weight,
        path_weight=config.path_weight,
        state_mean_weight=config.state_mean_weight,
        state_variance_weight=config.state_variance_weight,
        revision_mean_weight=config.revision_mean_weight,
        revision_variance_weight=config.revision_variance_weight,
        path_mean_weight=config.path_mean_weight,
        path_variance_weight=config.path_variance_weight,
    )
    return _Objective(loss.total, loss.state, loss.revision, loss.path)


def _item_key(item: object) -> tuple[str, ...]:
    if isinstance(item, IncrementalTrainingSequence):
        return ("sequence", item.final_snapshot_identity, item.replay_trace_id, item.oracle_trace_id)
    if isinstance(item, IncrementalPathPair):
        return (
            "pair", item.left_name, item.right_name,
            item.left_sequence.replay_trace_id, item.right_sequence.replay_trace_id,
        )
    raise TypeError("training items must be IncrementalTrainingSequence or IncrementalPathPair")


def _objective(
    model: IncrementalGraphStateModel,
    items: tuple[IncrementalTrainingSequence | IncrementalPathPair, ...],
    config: IncrementalTrainingConfig,
) -> _Objective:
    losses = [
        _sequence_objective(model, item, config)
        if isinstance(item, IncrementalTrainingSequence)
        else _pair_objective(model, item, config)
        for item in items
    ]
    return _Objective(
        _mean_tensors([loss.total for loss in losses]),
        _mean_tensors([loss.state for loss in losses]),
        _mean_tensors([loss.revision for loss in losses]),
        _mean_tensors([loss.path for loss in losses]),
    )


def _model_digest(model: IncrementalGraphStateModel) -> str:
    return canonical_digest([
        {
            "name": name, "dtype": str(value.dtype), "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
        for name, value in sorted(model.state_dict().items())
    ])


def _floats(loss: _Objective) -> tuple[float, float, float, float]:
    values = tuple(float(value.detach().cpu()) for value in (
        loss.total, loss.state, loss.revision, loss.path,
    ))
    if any(not isfinite(value) for value in values):
        raise ValueError("non-finite training loss")
    return values


def _gradient_norm(model: IncrementalGraphStateModel) -> float:
    squares = [
        float(parameter.grad.detach().square().sum())
        for parameter in model.parameters() if parameter.grad is not None
    ]
    return sqrt(sum(squares))


def fit_incremental_graph_tiny(
    model: IncrementalGraphStateModel,
    training_items: Sequence[IncrementalTrainingSequence | IncrementalPathPair],
    *,
    master_seed: int,
    repetition_index: int = 0,
    config: IncrementalTrainingConfig = IncrementalTrainingConfig(),
) -> IncrementalTrainingResult:
    if not isinstance(model, IncrementalGraphStateModel):
        raise TypeError("model must be IncrementalGraphStateModel")
    if not isinstance(config, IncrementalTrainingConfig):
        raise TypeError("config must be IncrementalTrainingConfig")
    if any(
        parameter.device.type != "cpu" or parameter.dtype != torch.float32
        for parameter in model.parameters()
    ):
        raise ValueError("PRE-14A supports CPU float32 model parameters only")
    items = tuple(sorted(tuple(training_items), key=_item_key))
    if not items:
        raise ValueError("training_items must not be empty")
    if config.path_weight > 0 and not any(isinstance(item, IncrementalPathPair) for item in items):
        # A path term is simply unavailable for individual sequences; state/revision remain valid.
        if config.state_weight + config.revision_weight <= 0:
            raise ValueError("path-only training requires an IncrementalPathPair")
    training_seed = derive_seed(master_seed, _TRAINING_NAMESPACE, repetition_index)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    epoch_losses = []
    norm_summary = IncrementalGradientNormSummary(
        0.0, 0.0, float(config.gradient_clip_norm), False
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(training_seed)
        initial_values = _floats(_objective(model, items, config))
        for _ in range(config.epochs):
            optimizer.zero_grad(set_to_none=True)
            objective = _objective(model, items, config)
            values = _floats(objective)
            objective.total.backward()
            gradients = [
                parameter.grad for parameter in model.parameters()
                if parameter.grad is not None
            ]
            if not gradients or any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise ValueError("missing or non-finite gradients")
            before = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip_norm
            ))
            after = _gradient_norm(model)
            if not isfinite(before) or not isfinite(after):
                raise ValueError("non-finite gradient norm")
            norm_summary = IncrementalGradientNormSummary(
                before, after, float(config.gradient_clip_norm),
                before > config.gradient_clip_norm,
            )
            optimizer.step()
            epoch_losses.append(values[0])
        final_values = _floats(_objective(model, items, config))
    model_digest = _model_digest(model)
    payload = {
        "schema_version": 1, "config": asdict(config),
        "training_seed": training_seed, "initial": list(initial_values),
        "final": list(final_values), "epoch_losses": epoch_losses,
        "gradient_norm": asdict(norm_summary), "model_digest": model_digest,
        "items": [_item_key(item) for item in items],
    }
    return IncrementalTrainingResult(
        initial_values[0], final_values[0],
        initial_values[1], final_values[1],
        initial_values[2], final_values[2],
        initial_values[3], final_values[3],
        tuple(epoch_losses), config.epochs, training_seed, norm_summary,
        model_digest, derive_content_id("incremental-training", payload),
    )


__all__ = [
    "IncrementalGradientNormSummary", "IncrementalPairedLoss",
    "IncrementalPathLoss", "IncrementalPathPair", "IncrementalRevisionLoss",
    "IncrementalSequenceLoss", "IncrementalStateLoss",
    "IncrementalTrainingConfig", "IncrementalTrainingResult",
    "IncrementalTrainingSequence", "IncrementalTrainingStep",
    "build_incremental_training_sequence", "compute_incremental_paired_loss",
    "compute_incremental_path_loss", "compute_incremental_revision_loss",
    "compute_incremental_sequence_loss", "compute_incremental_state_loss",
    "fit_incremental_graph_tiny",
]
