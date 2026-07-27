"""Canonical PRE-14B incremental graph-state diagnostic smoke payload."""
from __future__ import annotations

from dataclasses import asdict
import json

import torch

from experiments_lab.pretest.evaluation import (
    build_incremental_graph_diagnostic_case, compare_final_states,
    evaluate_incremental_graph_trace, evaluate_revision_trace,
)
from experiments_lab.pretest.models import (
    FullContextGraphConfig, IncrementalGraphConfig,
    initialize_incremental_graph_model, run_full_context_graph_model,
    run_incremental_graph_model,
)
from experiments_lab.pretest.training import (
    GraphTrainingConfig, IncrementalTrainingConfig,
    fit_full_context_graph_tiny, fit_incremental_graph_tiny,
    initialize_full_context_graph_model,
)


INCREMENTAL_CONFIG = IncrementalGraphConfig()
INCREMENTAL_TRAINING_CONFIG = IncrementalTrainingConfig(
    epochs=50,
    learning_rate=0.01,
    gradient_clip_norm=1.0,
    num_slots=4,
    state_weight=1.0,
    revision_weight=1.0,
    path_weight=0.25,
)
TEACHER_CONFIG = FullContextGraphConfig()
TEACHER_TRAINING_CONFIG = GraphTrainingConfig(
    epochs=200,
    learning_rate=0.02,
    gradient_clip_norm=1.0,
    mean_weight=1.0,
    variance_weight=1.0,
)


def _path_payload(replay, evaluation) -> dict[str, object]:
    revision = evaluation.revisions
    return {
        "replay_trace_id": replay.trace_id,
        "final_mean_rmse": evaluation.final_mean_rmse,
        "final_covariance_rmse": evaluation.final_covariance_rmse,
        "final_covariance_mae": evaluation.final_covariance_mae,
        "final_gaussian_nll": evaluation.final_gaussian_nll,
        "mean_revision_rmse": revision.mean_mean_delta_rmse,
        "maximum_revision_rmse": revision.maximum_mean_delta_rmse,
        "mean_revision_covariance_rmse": revision.mean_covariance_delta_rmse,
        "revision_cosine": revision.mean_cosine_similarity,
        "revision_spearman": revision.mean_spearman_correlation,
        "revision_top_k_overlap": revision.mean_top_k_overlap,
        "revision_oracle_recall": revision.mean_oracle_recall,
        "effective_revision_range": revision.mean_predicted_effective_range,
        "effective_revision_range_error": revision.mean_effective_range_absolute_error,
        "evaluated_revision_step_count": revision.evaluated_revision_step_count,
        "total_event_count": evaluation.total_event_count,
    }


def _comparison_payload(metrics) -> dict[str, float]:
    return {
        "mean_rmse": metrics.mean_rmse,
        "covariance_rmse": metrics.covariance_rmse,
        "covariance_mae": metrics.mean_absolute_covariance_error,
    }


def _revision_payload(metrics) -> dict[str, float | int]:
    return {
        "mean_delta_rmse": metrics.mean_mean_delta_rmse,
        "covariance_delta_rmse": metrics.mean_covariance_delta_rmse,
        "cosine_similarity": metrics.mean_cosine_similarity,
        "spearman_correlation": metrics.mean_spearman_correlation,
        "effective_range_difference": metrics.mean_effective_range_absolute_error,
        "evaluated_revision_step_count": metrics.evaluated_revision_step_count,
    }


def _ratio(after: float, before: float) -> float | None:
    return None if before == 0.0 else after / before


def build_incremental_graph_state_smoke_payload() -> dict[str, object]:
    case = build_incremental_graph_diagnostic_case()

    teacher = initialize_full_context_graph_model(
        TEACHER_CONFIG,
        master_seed=case.master_seed,
        repetition_index=case.repetition_index,
    )
    teacher_training = fit_full_context_graph_tiny(
        teacher,
        (case.teacher_training_sequence,),
        master_seed=case.master_seed,
        repetition_index=case.repetition_index,
        config=TEACHER_TRAINING_CONFIG,
    )
    teacher_topological = run_full_context_graph_model(
        teacher, case.topological_replay
    )
    teacher_reverse = run_full_context_graph_model(
        teacher, case.reverse_replay
    )
    teacher_topological_oracle = compare_final_states(
        teacher_topological.states[-1], case.topological_oracle.states[-1]
    )
    teacher_reverse_oracle = compare_final_states(
        teacher_reverse.states[-1], case.reverse_oracle.states[-1]
    )
    teacher_cross_path = compare_final_states(
        teacher_topological.states[-1], teacher_reverse.states[-1]
    )
    if (
        teacher_cross_path.mean_rmse > 1e-12
        or teacher_cross_path.covariance_rmse > 1e-12
    ):
        raise RuntimeError("PRE-12 teacher is not snapshot-functional")

    incremental = initialize_incremental_graph_model(
        INCREMENTAL_CONFIG,
        master_seed=case.master_seed,
        repetition_index=case.repetition_index,
    )
    pre_topological_trace = run_incremental_graph_model(
        incremental, case.topological_sequence.events, num_slots=4
    )
    pre_reverse_trace = run_incremental_graph_model(
        incremental, case.reverse_sequence.events, num_slots=4
    )
    pre_topological = evaluate_incremental_graph_trace(
        pre_topological_trace, case.topological_oracle
    )
    pre_reverse = evaluate_incremental_graph_trace(
        pre_reverse_trace, case.reverse_oracle
    )
    pre_path = compare_final_states(
        pre_topological_trace.states[-1], pre_reverse_trace.states[-1]
    )

    incremental_training = fit_incremental_graph_tiny(
        incremental,
        (case.path_pair,),
        master_seed=case.master_seed,
        repetition_index=case.repetition_index,
        config=INCREMENTAL_TRAINING_CONFIG,
    )
    topological_trace = run_incremental_graph_model(
        incremental, case.topological_sequence.events, num_slots=4
    )
    reverse_trace = run_incremental_graph_model(
        incremental, case.reverse_sequence.events, num_slots=4
    )
    topological = evaluate_incremental_graph_trace(
        topological_trace, case.topological_oracle
    )
    reverse = evaluate_incremental_graph_trace(
        reverse_trace, case.reverse_oracle
    )
    post_path = compare_final_states(
        topological_trace.states[-1], reverse_trace.states[-1]
    )
    loss_ratio = (
        incremental_training.final_total / incremental_training.initial_total
    )
    if loss_ratio >= 0.25:
        raise RuntimeError("incremental total-loss threshold was not met")
    if topological.final_mean_rmse >= pre_topological.final_mean_rmse:
        raise RuntimeError("incremental final state RMSE did not improve")
    if (
        topological.revisions.mean_mean_delta_rmse
        >= pre_topological.revisions.mean_mean_delta_rmse
    ):
        raise RuntimeError("incremental revision RMSE did not improve")
    if post_path.mean_rmse > pre_path.mean_rmse + 1e-9:
        raise RuntimeError("incremental final mean path discrepancy increased")

    topological_vs_teacher = compare_final_states(
        topological_trace.states[-1], teacher_topological.states[-1]
    )
    reverse_vs_teacher = compare_final_states(
        reverse_trace.states[-1], teacher_reverse.states[-1]
    )
    revision_comparison = {
        "topological": {
            "oracle": _revision_payload(topological.revisions),
            "teacher": _revision_payload(evaluate_revision_trace(
                topological_trace.revisions, teacher_topological.revisions
            )),
        },
        "reverse": {
            "oracle": _revision_payload(reverse.revisions),
            "teacher": _revision_payload(evaluate_revision_trace(
                reverse_trace.revisions, teacher_reverse.revisions
            )),
        },
    }

    slot_budget_probe = {}
    for slot_count in (1, 4, 8):
        top_trace = run_incremental_graph_model(
            incremental, case.topological_sequence.events, num_slots=slot_count
        )
        reverse_slot_trace = run_incremental_graph_model(
            incremental, case.reverse_sequence.events, num_slots=slot_count
        )
        top_evaluation = evaluate_incremental_graph_trace(
            top_trace, case.topological_oracle
        )
        reverse_evaluation = evaluate_incremental_graph_trace(
            reverse_slot_trace, case.reverse_oracle
        )
        cross = compare_final_states(
            top_trace.states[-1], reverse_slot_trace.states[-1]
        )
        slot_budget_probe[str(slot_count)] = {
            "topological_final_mean_rmse": top_evaluation.final_mean_rmse,
            "reverse_final_mean_rmse": reverse_evaluation.final_mean_rmse,
            "cross_path_mean_rmse": cross.mean_rmse,
            "cross_path_covariance_rmse": cross.covariance_rmse,
            "slot_element_count": top_trace.costs[-1].slot_element_count,
            "peak_node_memory_element_count": max(
                top_evaluation.peak_node_memory_element_count,
                reverse_evaluation.peak_node_memory_element_count,
            ),
        }

    payload = {
        "metadata": {
            "master_seed": case.master_seed,
            "repetition_index": case.repetition_index,
            "torch_version": torch.__version__,
            "device": "cpu",
            "topology_id": case.topology.topology_id,
            "generated_sample_id": case.sample.sample_id,
            "node_count": len(case.topology.nodes),
            "edge_count": len(case.topology.edges),
            "latent_dimension": case.process_config.latent_dim,
            "incremental_model_config": asdict(INCREMENTAL_CONFIG),
            "incremental_training_config": asdict(INCREMENTAL_TRAINING_CONFIG),
            "teacher_model_config": asdict(TEACHER_CONFIG),
            "teacher_training_config": asdict(TEACHER_TRAINING_CONFIG),
        },
        "incremental_training": {
            "initial_total_loss": incremental_training.initial_total,
            "final_total_loss": incremental_training.final_total,
            "initial_state_loss": incremental_training.initial_state,
            "final_state_loss": incremental_training.final_state,
            "initial_revision_loss": incremental_training.initial_revision,
            "final_revision_loss": incremental_training.final_revision,
            "initial_path_loss": incremental_training.initial_path,
            "final_path_loss": incremental_training.final_path,
            "total_loss_ratio": loss_ratio,
            "epoch_count": incremental_training.epoch_count,
            "first_five_epoch_losses": list(
                incremental_training.epoch_losses[:5]
            ),
            "last_five_epoch_losses": list(
                incremental_training.epoch_losses[-5:]
            ),
            "training_result_id": incremental_training.result_id,
            "model_digest": incremental_training.model_digest,
        },
        "incremental_topological": {
            **_path_payload(case.topological_replay, topological),
            "pre_training_final_mean_rmse": pre_topological.final_mean_rmse,
            "pre_training_mean_revision_rmse": (
                pre_topological.revisions.mean_mean_delta_rmse
            ),
        },
        "incremental_reverse": {
            **_path_payload(case.reverse_replay, reverse),
            "pre_training_final_mean_rmse": pre_reverse.final_mean_rmse,
            "pre_training_mean_revision_rmse": (
                pre_reverse.revisions.mean_mean_delta_rmse
            ),
        },
        "path_convergence": {
            "pre_training_final_mean_rmse": pre_path.mean_rmse,
            "pre_training_final_covariance_rmse": pre_path.covariance_rmse,
            "post_training_final_mean_rmse": post_path.mean_rmse,
            "post_training_final_covariance_rmse": post_path.covariance_rmse,
            "post_to_pre_mean_ratio": _ratio(
                post_path.mean_rmse, pre_path.mean_rmse
            ),
            "post_to_pre_covariance_ratio": _ratio(
                post_path.covariance_rmse, pre_path.covariance_rmse
            ),
            "final_mean_discrepancy_decreased": (
                post_path.mean_rmse < pre_path.mean_rmse
            ),
            "intermediate_traces_differ": (
                topological_trace.states[:-1] != reverse_trace.states[:-1]
            ),
        },
        "teacher": {
            "initial_training_loss": teacher_training["initial_total"],
            "final_training_loss": teacher_training["final_total"],
            "topological_to_oracle": _comparison_payload(
                teacher_topological_oracle
            ),
            "reverse_to_oracle": _comparison_payload(teacher_reverse_oracle),
            "cross_path_final_mean_rmse": teacher_cross_path.mean_rmse,
            "cross_path_final_covariance_rmse": teacher_cross_path.covariance_rmse,
            "final_means_equal": teacher_cross_path.mean_rmse <= 1e-12,
            "final_covariances_equal": (
                teacher_cross_path.covariance_rmse <= 1e-12
            ),
        },
        "incremental_vs_teacher": {
            "topological": _comparison_payload(topological_vs_teacher),
            "reverse": _comparison_payload(reverse_vs_teacher),
        },
        "revision_comparison": revision_comparison,
        "slot_budget_probe": slot_budget_probe,
        "cost": {
            "total_event_token_count": (
                topological.accumulated_event_token_count
                + reverse.accumulated_event_token_count
            ),
            "total_touched_node_count": (
                topological.accumulated_touched_node_count
                + reverse.accumulated_touched_node_count
            ),
            "total_queried_node_count": (
                topological.accumulated_queried_node_count
                + reverse.accumulated_queried_node_count
            ),
            "peak_node_memory_element_count": max(
                topological.peak_node_memory_element_count,
                reverse.peak_node_memory_element_count,
            ),
            "slot_element_count": topological_trace.costs[-1].slot_element_count,
        },
        "limitations": {
            "generated_component_count": 1,
            "master_seed_count": 1,
            "diagnostic_overfit_only": True,
            "train_validation_test_split_used": False,
            "generalization_claim": False,
            "scalability_claim": False,
            "language_or_text_data_used": False,
        },
        "safety": {
            "device": "cpu",
            "gpu_used": False,
            "device_autodetection_used": False,
            "incremental_model_received_full_snapshot": False,
            "retrieval_used": False,
            "retrieval_budget": 0,
            "raw_history_retained": False,
            "latent_truth_used_for_training": False,
            "teacher_predictions_used_as_training_targets": False,
            "oracle_used_only_as_supervision": True,
            "future_information_used": False,
            "branch_ids_used": False,
            "generator_only_edge_types_used": False,
            "node_id_embeddings_used": False,
        },
    }
    return payload


def main() -> None:
    print(json.dumps(
        build_incremental_graph_state_smoke_payload(),
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ))


if __name__ == "__main__":
    main()
