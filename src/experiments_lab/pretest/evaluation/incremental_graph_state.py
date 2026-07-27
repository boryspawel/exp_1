"""PRE-14B diagnostic case and evaluation for the PRE-13 incremental model."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from experiments_lab.pretest.evaluation.metrics import (
    StateMetrics, evaluate_gaussian_state, evaluate_revision_field,
    evaluate_state_trace,
)
from experiments_lab.pretest.generators.linear_gaussian_g1 import (
    GeneratedLinearGaussianSample, LinearGaussianG1Config,
    generate_linear_gaussian,
)
from experiments_lab.pretest.generators.topology_g1 import (
    EmissionOrderPolicy, GeneratedTopology, IngestOrderPolicy,
    TopologyG1Config, generate_topology,
)
from experiments_lab.pretest.models.incremental_graph_state import IncrementalGraphTrace
from experiments_lab.pretest.oracle import OracleRevisionTrace, compute_replay_revisions
from experiments_lab.pretest.replay import ReplayTrace, build_replay_events, replay_events
from experiments_lab.pretest.training.full_context_graph import (
    GraphTrainingSequence, build_graph_training_sequence,
)
from experiments_lab.pretest.training.incremental_graph_state import (
    IncrementalPathPair, IncrementalTrainingSequence,
    build_incremental_training_sequence,
)

MASTER_SEED = 161803
REPETITION_INDEX = 0


@dataclass(frozen=True, slots=True)
class IncrementalGraphDiagnosticCase:
    master_seed: int
    repetition_index: int
    topology_config: TopologyG1Config
    process_config: LinearGaussianG1Config
    topology: GeneratedTopology
    sample: GeneratedLinearGaussianSample
    topological_replay: ReplayTrace
    reverse_replay: ReplayTrace
    topological_oracle: OracleRevisionTrace
    reverse_oracle: OracleRevisionTrace
    topological_sequence: IncrementalTrainingSequence
    reverse_sequence: IncrementalTrainingSequence
    path_pair: IncrementalPathPair
    teacher_training_sequence: GraphTrainingSequence


def build_incremental_graph_diagnostic_case() -> IncrementalGraphDiagnosticCase:
    topology_config = TopologyG1Config(
        1, 8, 2, 1, 1,
        EmissionOrderPolicy.TOPOLOGICAL,
        IngestOrderPolicy.TOPOLOGICAL,
    )
    process_config = LinearGaussianG1Config(
        1, 2, 0.4, 0.2, 0.7, 0.3, 1.0, 1.0, 0.5, 1.2, 0.25
    )
    topology = generate_topology(
        topology_config, MASTER_SEED, REPETITION_INDEX
    )
    sample = generate_linear_gaussian(
        topology, process_config, MASTER_SEED, REPETITION_INDEX
    )
    topological_order = tuple(
        node.node_id for node in sorted(
            topology.nodes, key=lambda node: node.topological_rank
        )
    )
    reverse_order = tuple(reversed(topological_order))
    topological_replay = replay_events(build_replay_events(
        topology, sample, topological_order
    ))
    reverse_replay = replay_events(build_replay_events(
        topology, sample, reverse_order
    ))
    if topological_replay.final_snapshot != reverse_replay.final_snapshot:
        raise ValueError("diagnostic replay paths do not reach the same snapshot")
    topological_oracle = compute_replay_revisions(
        topological_replay, topology, process_config
    )
    reverse_oracle = compute_replay_revisions(
        reverse_replay, topology, process_config
    )
    topological_sequence = build_incremental_training_sequence(
        topological_replay, topological_oracle
    )
    reverse_sequence = build_incremental_training_sequence(
        reverse_replay, reverse_oracle
    )
    path_pair = IncrementalPathPair(
        "topological", topological_sequence,
        "reverse", reverse_sequence,
    )
    return IncrementalGraphDiagnosticCase(
        MASTER_SEED, REPETITION_INDEX, topology_config, process_config,
        topology, sample, topological_replay, reverse_replay,
        topological_oracle, reverse_oracle, topological_sequence,
        reverse_sequence, path_pair,
        build_graph_training_sequence(topological_replay, topological_oracle),
    )


@dataclass(frozen=True, slots=True)
class RevisionAggregate:
    mean_mean_delta_rmse: float
    maximum_mean_delta_rmse: float
    mean_covariance_delta_rmse: float
    mean_cosine_similarity: float
    mean_spearman_correlation: float
    mean_top_k_overlap: float
    mean_oracle_recall: float
    mean_predicted_effective_range: float
    mean_oracle_effective_range: float
    mean_effective_range_absolute_error: float
    evaluated_revision_step_count: int

    def __post_init__(self) -> None:
        if self.evaluated_revision_step_count <= 0:
            raise ValueError("at least one non-empty revision step is required")
        for name in self.__dataclass_fields__:
            if name != "evaluated_revision_step_count" and not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")


def evaluate_revision_trace(
    predicted_fields: tuple,
    target_fields: tuple,
) -> RevisionAggregate:
    if len(predicted_fields) != len(target_fields):
        raise ValueError("revision trace counts must match")
    metrics = []
    for predicted, target in zip(predicted_fields, target_fields):
        if bool(predicted.entries) != bool(target.entries):
            raise ValueError("revision empty-domain alignment mismatch")
        if target.entries:
            metrics.append(evaluate_revision_field(predicted, target))
    if not metrics:
        raise ValueError("revision trace has no non-empty domains")
    top_k = [item for metric in metrics for item in metric.top_k]
    return RevisionAggregate(
        sum(metric.mean_delta_rmse for metric in metrics) / len(metrics),
        max(metric.mean_delta_rmse for metric in metrics),
        sum(metric.covariance_delta_rmse for metric in metrics) / len(metrics),
        sum(metric.mean_delta_cosine_similarity for metric in metrics) / len(metrics),
        sum(metric.magnitude_spearman_correlation for metric in metrics) / len(metrics),
        sum(item.overlap_fraction for item in top_k) / len(top_k),
        sum(item.oracle_recall for item in top_k) / len(top_k),
        sum(metric.predicted_effective_range for metric in metrics) / len(metrics),
        sum(metric.oracle_effective_range for metric in metrics) / len(metrics),
        sum(metric.effective_range_absolute_error for metric in metrics) / len(metrics),
        len(metrics),
    )


@dataclass(frozen=True, slots=True)
class IncrementalGraphEvaluation:
    mean_per_step_mean_rmse: float
    maximum_per_step_mean_rmse: float
    final_mean_rmse: float
    final_covariance_rmse: float
    final_covariance_mae: float
    final_gaussian_nll: float | None
    revisions: RevisionAggregate
    total_event_count: int
    semantic_update_count: int
    no_op_event_count: int
    final_node_count: int
    slot_count: int
    accumulated_event_token_count: int
    accumulated_touched_node_count: int
    accumulated_queried_node_count: int
    peak_node_memory_element_count: int

    def __post_init__(self) -> None:
        numeric = (
            self.mean_per_step_mean_rmse, self.maximum_per_step_mean_rmse,
            self.final_mean_rmse, self.final_covariance_rmse,
            self.final_covariance_mae,
        )
        if any(not isfinite(value) for value in numeric):
            raise ValueError("state metrics must be finite")
        if self.final_gaussian_nll is not None and not isfinite(self.final_gaussian_nll):
            raise ValueError("final_gaussian_nll must be finite or None")


def evaluate_incremental_graph_trace(
    predicted_trace: IncrementalGraphTrace,
    oracle_revision_trace: OracleRevisionTrace,
) -> IncrementalGraphEvaluation:
    if not isinstance(predicted_trace, IncrementalGraphTrace):
        raise TypeError("predicted_trace must be IncrementalGraphTrace")
    if not isinstance(oracle_revision_trace, OracleRevisionTrace):
        raise TypeError("oracle_revision_trace must be OracleRevisionTrace")
    count = len(predicted_trace.states)
    if (
        count == 0
        or len(predicted_trace.revisions) != count
        or len(oracle_revision_trace.states) != count
        or len(oracle_revision_trace.revisions) != count
        or predicted_trace.event_ids != oracle_revision_trace.event_ids
    ):
        raise ValueError("incremental/oracle event, state, or revision alignment mismatch")
    for predicted, oracle in zip(
        predicted_trace.states, oracle_revision_trace.states
    ):
        if tuple(str(entry.node_id) for entry in predicted.entries) != tuple(
            str(entry.node_id) for entry in oracle.entries
        ):
            raise ValueError("per-step state domain mismatch")
    state_trace = evaluate_state_trace(
        predicted_trace.states, oracle_revision_trace.states
    )
    final = evaluate_gaussian_state(
        predicted_trace.states[-1], oracle_revision_trace.states[-1]
    )
    revisions = evaluate_revision_trace(
        predicted_trace.revisions, oracle_revision_trace.revisions
    )
    semantic = sum(predicted_trace.semantic_update_flags)
    return IncrementalGraphEvaluation(
        state_trace.mean_per_step_state_rmse,
        state_trace.maximum_per_step_state_rmse,
        final.mean_rmse, final.covariance_rmse,
        final.mean_absolute_covariance_error, final.mean_nll,
        revisions, count, semantic, count - semantic,
        len(predicted_trace.states[-1].entries),
        predicted_trace.final_tensor_runtime.slots.shape[0],
        sum(cost.event_token_count for cost in predicted_trace.costs),
        sum(cost.touched_node_count for cost in predicted_trace.costs),
        sum(cost.queried_node_count for cost in predicted_trace.costs),
        max(cost.node_memory_element_count for cost in predicted_trace.costs),
    )


def compare_final_states(predicted, target) -> StateMetrics:
    """Strict PRE-09 final-state comparison; the caller determines target role."""
    return evaluate_gaussian_state(predicted, target)


__all__ = [
    "MASTER_SEED", "REPETITION_INDEX", "IncrementalGraphDiagnosticCase",
    "IncrementalGraphEvaluation", "RevisionAggregate",
    "build_incremental_graph_diagnostic_case", "compare_final_states",
    "evaluate_incremental_graph_trace", "evaluate_revision_trace",
]
