"""Deterministic, smoke-only execution of frozen PRE-15 non-aggregation tasks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from experiments_lab.pretest.baselines import (
    BaselineConfig, BaselineKind, run_baseline,
)
from experiments_lab.pretest.contracts import to_json as contract_to_json
from experiments_lab.pretest.evaluation import (
    evaluate_final_state_convergence, evaluate_gaussian_state,
    evaluate_revision_field,
)
from experiments_lab.pretest.generators.linear_gaussian_g1 import (
    LinearGaussianG1Config, generate_linear_gaussian,
)
from experiments_lab.pretest.generators.topology_g1 import (
    EdgeKind, EmissionOrderPolicy, IngestOrderPolicy, TopologyG1Config,
    generate_topology,
)
from experiments_lab.pretest.models import (
    FullContextGraphConfig, GRUBaselineConfig, IncrementalGraphConfig,
    initialize_incremental_graph_model, run_full_context_graph_model,
    run_gru_baseline, run_incremental_graph_model,
)
from experiments_lab.pretest.oracle import compute_replay_revisions
from experiments_lab.pretest.replay import build_replay_events, replay_events
from experiments_lab.pretest.reproducibility import (
    canonical_digest, derive_content_id,
)
from experiments_lab.pretest.training import (
    GRUTrainingConfig, GraphTrainingConfig, IncrementalPathPair,
    IncrementalTrainingConfig, build_graph_training_sequence,
    build_gru_training_sequence, build_incremental_training_sequence,
    fit_full_context_graph_tiny, fit_gru_tiny,
    fit_incremental_graph_tiny, initialize_full_context_graph_model,
    initialize_gru_baseline,
)

from .protocol import (
    BASELINE_MODELS, LEARNED_MODELS, PROTOCOL_NAME, PROTOCOL_VERSION,
    ExperimentPlan, ExperimentRunSpec, build_experiment_plan,
)


_ROOT = Path(__file__).resolve().parents[4]
_FROZEN_SMOKE_CONFIG = _ROOT / "configs/pretest/pre15_smoke.json"
_ALLOWED_ROLES = frozenset({
    "component_generation", "model_training", "model_evaluation",
    "deterministic_baseline", "slot_budget_probe", "aggregation",
})
_NON_AGGREGATION_ROLES = _ALLOWED_ROLES - {"aggregation"}
_COMPLETED = "COMPLETED"
_DEFERRED = "DEFERRED_TO_PRE15B2"
_MAX_ARTIFACT_BYTES = 5_000_000


def _unavailable(reason: str) -> dict[str, object]:
    if not isinstance(reason, str) or not reason:
        raise ValueError("unavailable reason must be non-empty")
    return {"available": False, "reason": reason}


def _compact_history(values: Sequence[float]) -> dict[str, list[float]]:
    checked = tuple(float(value) for value in values)
    if any(not isfinite(value) for value in checked):
        raise ValueError("loss history must be finite")
    return {
        "first_five": list(checked[:5]),
        "last_five": list(checked[-5:]),
    }


def _finite_tree(value: object) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _finite_tree(item)
            for key, item in value.items()
        )
    if isinstance(value, (tuple, list)):
        return all(_finite_tree(item) for item in value)
    return False


@dataclass(frozen=True, slots=True)
class SmokeTaskResult:
    run_id: str
    run_kind: str
    status: str
    dependency_run_ids: tuple[str, ...]
    split: str | None
    stratum: str | None
    component_id: str | None
    path: str | None
    model: str | None
    repetition: int | None
    payload: dict[str, object]
    task_result_digest: str

    def __post_init__(self) -> None:
        if self.status not in (_COMPLETED, _DEFERRED):
            raise ValueError("unsupported smoke task status")
        if not self.run_id or self.run_kind not in _ALLOWED_ROLES:
            raise ValueError("invalid smoke task identity")
        if not _finite_tree(self.payload):
            raise ValueError("task payload is not finite canonical data")
        expected = canonical_digest(self._digest_payload())
        if self.task_result_digest != expected:
            raise ValueError("task result digest mismatch")

    def _digest_payload(self) -> dict[str, object]:
        return {
            "run_id": self.run_id, "run_kind": self.run_kind,
            "status": self.status,
            "dependency_run_ids": list(self.dependency_run_ids),
            "split": self.split, "stratum": self.stratum,
            "component_id": self.component_id, "path": self.path,
            "model": self.model, "repetition": self.repetition,
            "payload": self.payload,
        }

    def to_payload(self) -> dict[str, object]:
        return {**self._digest_payload(), "task_result_digest": self.task_result_digest}


@dataclass(frozen=True, slots=True)
class SmokeExecutionSummary:
    planned_total_tasks: int
    planned_non_aggregation_tasks: int
    completed_component_tasks: int
    completed_learned_training_tasks: int
    completed_learned_evaluation_tasks: int
    completed_deterministic_baseline_tasks: int
    completed_slot_probe_tasks: int
    deferred_aggregation_tasks: int
    completed_total: int
    unexpected_or_unexecuted_task_count: int
    unique_generated_component_count: int
    unique_trained_model_count: int
    total_metric_record_count: int


@dataclass(frozen=True, slots=True)
class SmokeExecution:
    protocol: dict[str, object]
    plan: dict[str, object]
    execution_summary: SmokeExecutionSummary
    task_results: tuple[SmokeTaskResult, ...]
    safety: dict[str, object]
    limitations: dict[str, object]
    execution_id: str

    def to_payload(self) -> dict[str, object]:
        payload = {
            "protocol": self.protocol,
            "plan": self.plan,
            "execution_summary": asdict(self.execution_summary),
            "task_results": [
                result.to_payload() for result in sorted(
                    self.task_results, key=lambda item: item.run_id
                )
            ],
            "safety": self.safety,
            "limitations": self.limitations,
        }
        return {**payload, "execution_id": self.execution_id}


@dataclass(slots=True)
class _ComponentBundle:
    component_id: str
    topology: object
    sample: object
    replays: dict[str, object]
    oracles: dict[str, object]
    final_snapshot_identity: str
    result_payload: dict[str, object]


@dataclass(slots=True)
class _TrainedBundle:
    model_name: str
    model: object
    model_digest: str
    source_run_id: str


def _model_spec(plan: ExperimentPlan, name: str):
    return next(model for model in plan.protocol.models if model.name == name)


def _stratum(plan: ExperimentPlan, name: str):
    return next(stratum for stratum in plan.protocol.strata if stratum.name == name)


def _component_record(plan: ExperimentPlan, run: ExperimentRunSpec) -> dict[str, object]:
    candidates = [
        item for item in plan.components
        if item["component_id"] == run.component_id
    ]
    if len(candidates) != 1:
        raise ValueError("component run does not resolve one planned component")
    return candidates[0]


def _make_task_result(
    run: ExperimentRunSpec,
    *,
    status: str,
    payload: dict[str, object],
) -> SmokeTaskResult:
    base = {
        "run_id": run.run_id, "run_kind": run.role, "status": status,
        "dependency_run_ids": list(run.dependencies),
        "split": run.split, "stratum": run.stratum,
        "component_id": run.component_id, "path": run.path,
        "model": run.model, "repetition": run.model_repetition,
        "payload": payload,
    }
    return SmokeTaskResult(
        run.run_id, run.role, status, run.dependencies, run.split, run.stratum,
        run.component_id, run.path, run.model, run.model_repetition, payload,
        canonical_digest(base),
    )


def _frozen_smoke_digest() -> str:
    payload = json.loads(_FROZEN_SMOKE_CONFIG.read_text(encoding="utf-8"))
    return canonical_digest(payload)


def validate_pre15_smoke_plan(plan: ExperimentPlan) -> tuple[ExperimentRunSpec, ...]:
    """Validate the smoke-only guard and return deterministic dependency order."""
    if not isinstance(plan, ExperimentPlan):
        raise TypeError("plan must be ExperimentPlan")
    protocol = plan.protocol
    if (
        protocol.profile != "smoke"
        or protocol.protocol_name != PROTOCOL_NAME
        or protocol.protocol_version != PROTOCOL_VERSION
        or protocol.scientific_claim_permitted
    ):
        raise ValueError("only the frozen PRE-15 smoke profile is executable")
    if (
        protocol.configuration_digest != canonical_digest(
            protocol.validated_configuration
        )
        or protocol.configuration_digest != _frozen_smoke_digest()
    ):
        raise ValueError("smoke configuration digest mismatch")
    if (
        tuple(split.component_count for split in protocol.splits) != (6, 1, 6)
        or protocol.learned_model_repetitions != 1
    ):
        raise ValueError("smoke component or repetition counts are not frozen")
    runs = tuple(plan.runs)
    run_ids = [run.run_id for run in runs]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate smoke run ID")
    if any(run.role not in _ALLOWED_ROLES for run in runs):
        raise ValueError("unknown smoke run kind")
    known = set(run_ids)
    if any(
        dependency not in known
        for run in runs for dependency in run.dependencies
    ):
        raise ValueError("smoke run dependency is missing")
    by_id = {run.run_id: run for run in runs}
    remaining = set(run_ids)
    completed: set[str] = set()
    order = []
    while remaining:
        ready = sorted(
            run_id for run_id in remaining
            if set(by_id[run_id].dependencies) <= completed
        )
        if not ready:
            raise ValueError("smoke run dependency cycle")
        run_id = ready[0]
        order.append(by_id[run_id])
        completed.add(run_id)
        remaining.remove(run_id)
    if {run.role for run in order if run.role != "aggregation"} != _NON_AGGREGATION_ROLES:
        raise ValueError("not every smoke run kind has an executor")
    return tuple(order)


def _build_component(
    plan: ExperimentPlan, run: ExperimentRunSpec,
    *,
    path_names: tuple[str, ...] = (
        "topological", "reverse_topological", "random_0", "random_1",
    ),
) -> _ComponentBundle:
    allowed_paths = {
        "topological", "reverse_topological", "random_0", "random_1",
    }
    if not path_names or len(path_names) != len(set(path_names)) or not set(
        path_names
    ) <= allowed_paths:
        raise ValueError("component path_names must be unique frozen paths")
    component = _component_record(plan, run)
    stratum = _stratum(plan, run.stratum)
    generator = plan.protocol.validated_configuration["generator"]
    topology_base = generator["topology_base"]
    process_values = generator["process"]
    topology_config = TopologyG1Config(
        topology_base["schema_version"], stratum.node_count,
        topology_base["branch_count"], topology_base["root_count"],
        stratum.cross_branch_edge_count,
        EmissionOrderPolicy(topology_base["emission_order_policy"]),
        IngestOrderPolicy(topology_base["ingest_order_policy"]),
    )
    process_config = LinearGaussianG1Config(**process_values)
    topology = generate_topology(topology_config, run.component_seed, 0)
    sample = generate_linear_gaussian(topology, process_config, run.component_seed, 0)
    topological = tuple(
        node.node_id for node in sorted(
            topology.nodes, key=lambda item: item.topological_rank
        )
    )
    all_orders: dict[str, tuple[str, ...]] = {
        "topological": topological,
        "reverse_topological": tuple(reversed(topological)),
    }
    for index in (0, 1):
        name = f"random_{index}"
        values = list(topological)
        random.Random(component["random_path_seeds"][name]).shuffle(values)
        all_orders[name] = tuple(values)
    orders = {name: all_orders[name] for name in path_names}
    replays = {
        name: replay_events(build_replay_events(topology, sample, order))
        for name, order in sorted(orders.items())
    }
    oracles = {
        name: compute_replay_revisions(replay, topology, process_config)
        for name, replay in sorted(replays.items())
    }
    identities = {
        canonical_digest({
            "observed_snapshot": contract_to_json(replay.final_snapshot)
        })
        for replay in replays.values()
    }
    if len(identities) != 1:
        raise ValueError("smoke paths do not reach identical final content")
    cross_count = sum(
        edge.edge_kind is EdgeKind.CROSS_BRANCH for edge in topology.edges
    )
    if len(topology.nodes) != stratum.node_count:
        raise ValueError("generated node count does not match stratum")
    if cross_count != stratum.cross_branch_edge_count:
        raise ValueError("generated cross-relation count does not match stratum")
    final_identity = next(iter(identities))
    compact = {
        "run_id": run.run_id, "split": run.split, "stratum": run.stratum,
        "component_index": run.component_index,
        "component_seed": run.component_seed,
        "topology_id": topology.topology_id,
        "generated_sample_id": sample.sample_id,
        "node_count": len(topology.nodes),
        "total_visible_edge_count": len(topology.edges),
        "cross_relation_count": cross_count,
        "paths": {
            name: {"replay_trace_id": replay.trace_id}
            for name, replay in sorted(replays.items())
        },
        "final_snapshot_identity": final_identity,
    }
    payload = {
        **compact,
        "component_result_digest": canonical_digest(compact),
        "metric_record_count": 0,
    }
    return _ComponentBundle(
        run.component_id, topology, sample, replays, oracles,
        final_identity, payload
    )


def _training_sequences(
    model_name: str, components: Sequence[_ComponentBundle],
) -> tuple[object, ...]:
    items = []
    for component in components:
        if model_name == "gru_non_graph":
            items.extend(
                build_gru_training_sequence(
                    component.replays[path], component.oracles[path]
                )
                for path in ("topological", "reverse_topological")
            )
        elif model_name == "full_context_graph":
            items.extend(
                build_graph_training_sequence(
                    component.replays[path], component.oracles[path]
                )
                for path in ("topological", "reverse_topological")
            )
        else:
            left = build_incremental_training_sequence(
                component.replays["topological"],
                component.oracles["topological"],
            )
            right = build_incremental_training_sequence(
                component.replays["reverse_topological"],
                component.oracles["reverse_topological"],
            )
            items.append(IncrementalPathPair(
                "topological", left, "reverse_topological", right
            ))
    return tuple(items)


def _train_model(
    plan: ExperimentPlan,
    run: ExperimentRunSpec,
    components_by_run: Mapping[str, _ComponentBundle],
) -> tuple[_TrainedBundle, dict[str, object]]:
    if run.model not in LEARNED_MODELS:
        raise ValueError("unknown learned model dispatch")
    dependencies = [components_by_run[item] for item in run.dependencies]
    run_lookup = {item.run_id: item for item in plan.runs}
    if len(dependencies) != 6 or any(
        run_lookup[item].split != "train" for item in run.dependencies
    ):
        raise ValueError("learned training must use exactly smoke train components")
    spec = _model_spec(plan, run.model)
    model_values = dict(spec.model_settings)
    training_values = dict(spec.training.settings)
    initialization_seed = run.model_initialization_seed
    training_seed = run.training_seed
    if initialization_seed is None or training_seed is None:
        raise ValueError("learned training task is missing planned seeds")
    items = _training_sequences(run.model, dependencies)
    unavailable = _unavailable("TRAINER_DOES_NOT_REPORT_COMPONENT")
    if run.model == "gru_non_graph":
        model = initialize_gru_baseline(
            GRUBaselineConfig(**model_values),
            master_seed=initialization_seed,
            repetition_index=0,
        )
        config = GRUTrainingConfig(**training_values)
        result = fit_gru_tiny(
            model, items, master_seed=training_seed,
            repetition_index=0, config=config,
        )
        model_digest = result.model_digest
        result_id = result.result_id
        initial = {"total": result.initial_total, "mean": unavailable, "variance": unavailable}
        final = {"total": result.final_total, "mean": unavailable, "variance": unavailable}
        gradient = {
            "available": True, "final_norm_before_clipping": result.gradient_norm,
            "clip_norm": config.gradient_clip_norm,
        }
        history = result.epoch_losses
        trainer_seed = result.seed
    elif run.model == "full_context_graph":
        model = initialize_full_context_graph_model(
            FullContextGraphConfig(**model_values),
            master_seed=initialization_seed,
            repetition_index=0,
        )
        config = GraphTrainingConfig(**training_values)
        result = fit_full_context_graph_tiny(
            model, items, master_seed=training_seed,
            repetition_index=0, config=config,
        )
        model_digest = result["digest"]
        initial = {"total": result["initial_total"], "mean": unavailable, "variance": unavailable}
        final = {"total": result["final_total"], "mean": unavailable, "variance": unavailable}
        gradient = _unavailable("TRAINER_DOES_NOT_REPORT_GRADIENT_NORM")
        history = result["epoch_losses"]
        trainer_seed = _unavailable("TRAINER_DOES_NOT_REPORT_DERIVED_SEED")
        result_id = derive_content_id("graph-training", {
            "model_digest": model_digest, "history": list(history),
        })
    else:
        model = initialize_incremental_graph_model(
            IncrementalGraphConfig(**model_values),
            master_seed=initialization_seed,
            repetition_index=0,
        )
        config = IncrementalTrainingConfig(**training_values)
        result = fit_incremental_graph_tiny(
            model, items, master_seed=training_seed,
            repetition_index=0, config=config,
        )
        model_digest = result.model_digest
        result_id = result.result_id
        initial = {
            "total": result.initial_total, "state": result.initial_state,
            "revision": result.initial_revision, "path": result.initial_path,
        }
        final = {
            "total": result.final_total, "state": result.final_state,
            "revision": result.final_revision, "path": result.final_path,
        }
        gradient = asdict(result.final_gradient_norm)
        history = result.epoch_losses
        trainer_seed = result.training_seed
    compact = {
        "run_id": run.run_id, "model_name": run.model,
        "repetition": run.model_repetition,
        "planned_initialization_seed": initialization_seed,
        "planned_training_seed": training_seed,
        "trainer_derived_training_seed": trainer_seed,
        "dependency_run_ids": list(run.dependencies),
        "training_component_count": len(dependencies),
        "training_path_names": ["topological", "reverse_topological"],
        "epoch_count": training_values["epochs"],
        "initial_loss": initial, "final_loss": final,
        "loss_history": _compact_history(history),
        "gradient_norm_summary": gradient,
        "final_model_digest": model_digest,
        "training_result_id": result_id,
        "finite_result_flag": _finite_tree({
            "initial": initial, "final": final, "history": list(history),
            "gradient": gradient,
        }),
        "metric_record_count": 0,
    }
    payload = {
        **compact,
        "training_result_digest": canonical_digest(compact),
    }
    return _TrainedBundle(run.model, model, model_digest, run.run_id), payload


def _revision_metrics(predicted_fields, target_fields) -> dict[str, object]:
    metrics = []
    for predicted, target in zip(predicted_fields, target_fields):
        if bool(predicted.entries) != bool(target.entries):
            raise ValueError("revision empty-domain mismatch")
        if target.entries:
            metrics.append(evaluate_revision_field(predicted, target))
    if not metrics:
        return {
            name: _unavailable("NO_NONEMPTY_REVISION_DOMAIN")
            for name in (
                "mean_delta_rmse", "covariance_delta_rmse",
                "cosine_similarity", "spearman_correlation",
                "top_k_overlap", "oracle_recall",
                "effective_revision_range",
            )
        } | {"valid_revision_step_count": 0}
    top_k = [item for metric in metrics for item in metric.top_k]
    return {
        "mean_delta_rmse": sum(item.mean_delta_rmse for item in metrics) / len(metrics),
        "covariance_delta_rmse": sum(item.covariance_delta_rmse for item in metrics) / len(metrics),
        "cosine_similarity": sum(item.mean_delta_cosine_similarity for item in metrics) / len(metrics),
        "spearman_correlation": sum(item.magnitude_spearman_correlation for item in metrics) / len(metrics),
        "top_k_overlap": sum(item.overlap_fraction for item in top_k) / len(top_k),
        "oracle_recall": sum(item.oracle_recall for item in top_k) / len(top_k),
        "effective_revision_range": {
            "predicted": sum(item.predicted_effective_range for item in metrics) / len(metrics),
            "oracle": sum(item.oracle_effective_range for item in metrics) / len(metrics),
            "absolute_error": sum(item.effective_range_absolute_error for item in metrics) / len(metrics),
        },
        "valid_revision_step_count": len(metrics),
    }


def _path_metrics(
    trace: object,
    component: _ComponentBundle,
    path: str,
    *,
    incremental: bool,
) -> dict[str, object]:
    replay = component.replays[path]
    oracle = component.oracles[path]
    if tuple(trace.event_ids) != tuple(oracle.event_ids):
        raise ValueError("predicted/oracle event alignment mismatch")
    final = evaluate_gaussian_state(
        trace.states[-1], oracle.states[-1], component.sample.node_latents
    )
    coverage = {
        str(item.level): item.empirical_coverage for item in final.coverage
    }
    if set(coverage) != {"0.5", "0.9", "0.95"}:
        raise ValueError("required PRE-09 coverage levels are unavailable")
    state = {
        "final_mean_rmse": final.mean_rmse,
        "final_covariance_rmse": final.covariance_rmse,
        "final_covariance_mae": final.mean_absolute_covariance_error,
        "gaussian_nll": (
            final.mean_nll if final.mean_nll is not None
            else _unavailable("LATENT_TRUTH_NOT_AVAILABLE")
        ),
        "marginal_coverage": coverage,
        "calibration_error": (
            final.mean_absolute_calibration_error
            if final.mean_absolute_calibration_error is not None
            else _unavailable("LATENT_TRUTH_NOT_AVAILABLE")
        ),
    }
    revision = _revision_metrics(trace.revisions, oracle.revisions)
    local = {
        "component_id": component.component_id,
        "path_name": path, "replay_trace_id": replay.trace_id,
        "event_count": len(replay.events),
        "final_node_count": len(trace.states[-1].entries),
    }
    if incremental:
        costs = trace.costs
        cost = {
            "slot_count": trace.final_tensor_runtime.slots.shape[0],
            "slot_element_count": trace.final_tensor_runtime.slots.numel(),
            "peak_node_memory_element_count": max(
                item.node_memory_element_count for item in costs
            ),
            "total_event_token_count": sum(item.event_token_count for item in costs),
            "total_touched_node_count": sum(item.touched_node_count for item in costs),
            "total_queried_node_count": sum(item.queried_node_count for item in costs),
        }
    else:
        cost = _unavailable("NOT_INCREMENTAL_MODEL")
    payload = {
        "state": state, "revision": revision,
        "path_local": local, "incremental_cost": cost,
    }
    if not _finite_tree(payload):
        raise ValueError("metric payload contains non-finite values")
    return payload


def _evaluate_model_task(
    plan: ExperimentPlan,
    run: ExperimentRunSpec,
    component: _ComponentBundle,
    trained: _TrainedBundle | None,
) -> dict[str, object]:
    path_records = {}
    final_states = {}
    incremental = run.model.startswith("incremental_")
    for path in ("topological", "reverse_topological", "random_0", "random_1"):
        replay = component.replays[path]
        if run.role == "deterministic_baseline":
            spec = _model_spec(plan, run.model)
            trace = run_baseline(
                replay,
                LinearGaussianG1Config(
                    **plan.protocol.validated_configuration["generator"]["process"]
                ),
                BaselineKind(run.model),
                BaselineConfig(**dict(spec.model_settings)),
            )
        elif trained.model_name == "gru_non_graph":
            trace = run_gru_baseline(trained.model, replay)
        elif trained.model_name == "full_context_graph":
            trace = run_full_context_graph_model(trained.model, replay)
        else:
            trace = run_incremental_graph_model(
                trained.model, replay.events, num_slots=4
            )
        path_records[path] = _path_metrics(
            trace, component, path, incremental=incremental
        )
        final_states[path] = trace.states[-1]
    convergence = evaluate_final_state_convergence({
        "topological": final_states["topological"],
        "reverse_topological": final_states["reverse_topological"],
    })
    payload = {
        "model_name": run.model,
        "source_training_run_id": None if trained is None else trained.source_run_id,
        "source_model_digest": None if trained is None else trained.model_digest,
        "paths": path_records,
        "topological_reverse_path_convergence": {
            "final_mean_rmse": convergence.mean_pairwise_mean_rmse,
            "final_covariance_rmse": convergence.mean_pairwise_covariance_rmse,
        },
        "metric_record_count": len(path_records),
    }
    return payload


def _slot_probe(
    run: ExperimentRunSpec,
    component: _ComponentBundle,
    trained: _TrainedBundle,
) -> dict[str, object]:
    if (
        run.model != "incremental_full_k4"
        or trained.model_name != "incremental_full_k4"
        or run.slot_budgets != (1, 4, 8)
    ):
        raise ValueError("slot probe must reuse primary incremental parameters")
    probes = {}
    for slot_count in run.slot_budgets:
        paths = {}
        final_states = {}
        for path in ("topological", "reverse_topological", "random_0", "random_1"):
            replay = component.replays[path]
            trace = run_incremental_graph_model(
                trained.model, replay.events, num_slots=slot_count
            )
            paths[path] = _path_metrics(
                trace, component, path, incremental=True
            )
            final_states[path] = trace.states[-1]
        convergence = evaluate_final_state_convergence({
            "topological": final_states["topological"],
            "reverse_topological": final_states["reverse_topological"],
        })
        probes[str(slot_count)] = {
            "source_model_digest": trained.model_digest,
            "paths": paths,
            "topological_reverse_path_convergence": {
                "final_mean_rmse": convergence.mean_pairwise_mean_rmse,
                "final_covariance_rmse": convergence.mean_pairwise_covariance_rmse,
            },
        }
    return {
        "source_training_run_id": trained.source_run_id,
        "source_model_digest": trained.model_digest,
        "slot_budgets": probes,
        "capacity_claim_permitted": False,
        "metric_record_count": len(run.slot_budgets) * 4,
    }


def _execution_summary(
    plan: ExperimentPlan, results: Sequence[SmokeTaskResult],
) -> SmokeExecutionSummary:
    completed = [item for item in results if item.status == _COMPLETED]
    deferred = [item for item in results if item.status == _DEFERRED]
    result_ids = {item.run_id for item in results}
    non_aggregation_ids = {
        run.run_id for run in plan.runs if run.role != "aggregation"
    }
    unexpected = len(non_aggregation_ids - result_ids) + len(
        result_ids - {run.run_id for run in plan.runs}
    )
    return SmokeExecutionSummary(
        len(plan.runs), len(non_aggregation_ids),
        sum(item.run_kind == "component_generation" for item in completed),
        sum(item.run_kind == "model_training" for item in completed),
        sum(item.run_kind == "model_evaluation" for item in completed),
        sum(item.run_kind == "deterministic_baseline" for item in completed),
        sum(item.run_kind == "slot_budget_probe" for item in completed),
        len(deferred), len(completed), unexpected,
        len({
            item.component_id for item in completed
            if item.run_kind == "component_generation"
        }),
        len({
            item.run_id for item in completed
            if item.run_kind == "model_training"
        }),
        sum(int(item.payload.get("metric_record_count", 0)) for item in completed),
    )


def _safety() -> dict[str, object]:
    return {
        "profile": "smoke", "scientific_claim_permitted": False,
        "synthetic_vectors_only": True, "text_data_used": False,
        "latent_truth_used_for_training": False,
        "oracle_used_only_as_supervision_or_evaluation": True,
        "teacher_predictions_used_as_training_targets": False,
        "test_components_used_for_training": False,
        "validation_components_used_for_training": False,
        "incremental_model_received_full_snapshot": False,
        "incremental_retrieval_used": False,
        "incremental_retrieval_budget": 0,
        "raw_history_retained_by_incremental_model": False,
        "future_information_used": False,
        "branch_ids_used_as_model_features": False,
        "generator_only_edge_types_used_as_model_features": False,
        "node_id_embeddings_used": False, "gpu_used": False, "device": "cpu",
    }


def _limitations() -> dict[str, object]:
    return {
        "smoke_execution_only": True, "reduced_component_counts": True,
        "learned_model_repetitions": 1, "hypothesis_decision": False,
        "confidence_intervals": False, "bootstrap": False,
        "generalization_claim": False, "model_selection": False,
        "confirmatory_results": False, "language_or_text_data": False,
    }


def _execute_plan(plan: ExperimentPlan) -> SmokeExecution:
    order = validate_pre15_smoke_plan(plan)
    results = []
    completed: set[str] = set()
    components: dict[str, _ComponentBundle] = {}
    trained_models: dict[str, _TrainedBundle] = {}
    for run in order:
        if not set(run.dependencies) <= completed:
            raise RuntimeError("task started before its dependencies completed")
        if run.role == "aggregation":
            result = _make_task_result(
                run, status=_DEFERRED,
                payload={
                    "reason": "PRE15B2_AGGREGATION_ONLY",
                    "metric_record_count": 0,
                },
            )
        elif run.role == "component_generation":
            bundle = _build_component(plan, run)
            components[run.run_id] = bundle
            result = _make_task_result(
                run, status=_COMPLETED, payload=bundle.result_payload
            )
        elif run.role == "model_training":
            bundle, payload = _train_model(plan, run, components)
            trained_models[run.run_id] = bundle
            result = _make_task_result(run, status=_COMPLETED, payload=payload)
        elif run.role in ("model_evaluation", "deterministic_baseline"):
            component_ids = [
                item for item in run.dependencies if item in components
            ]
            training_ids = [
                item for item in run.dependencies if item in trained_models
            ]
            if len(component_ids) != 1 or (
                run.role == "model_evaluation" and len(training_ids) != 1
            ):
                raise ValueError("evaluation dependency mapping is ambiguous")
            trained = None if not training_ids else trained_models[training_ids[0]]
            payload = _evaluate_model_task(
                plan, run, components[component_ids[0]], trained
            )
            result = _make_task_result(run, status=_COMPLETED, payload=payload)
        elif run.role == "slot_budget_probe":
            component_ids = [item for item in run.dependencies if item in components]
            training_ids = [item for item in run.dependencies if item in trained_models]
            if len(component_ids) != 1 or len(training_ids) != 1:
                raise ValueError("slot-probe dependency mapping is ambiguous")
            payload = _slot_probe(
                run, components[component_ids[0]], trained_models[training_ids[0]]
            )
            result = _make_task_result(run, status=_COMPLETED, payload=payload)
        else:
            raise ValueError("unknown smoke run kind")
        results.append(result)
        completed.add(run.run_id)
    summary = _execution_summary(plan, results)
    if (
        summary.unexpected_or_unexecuted_task_count != 0
        or summary.completed_total != summary.planned_non_aggregation_tasks
    ):
        raise RuntimeError("not every planned non-aggregation task completed")
    protocol_payload = {
        "protocol_name": plan.protocol.protocol_name,
        "protocol_version": plan.protocol.protocol_version,
        "protocol_id": plan.protocol.protocol_id,
        "protocol_digest": plan.protocol.protocol_digest,
        "configuration_digest": plan.protocol.configuration_digest,
        "profile": plan.protocol.profile,
    }
    plan_payload = {
        "plan_id": derive_content_id("pre15-smoke-plan", {
            "protocol_id": plan.protocol.protocol_id,
            "run_ids": sorted(run.run_id for run in plan.runs),
        }),
        "planned_run_count": len(plan.runs),
        "non_aggregation_run_count": summary.planned_non_aggregation_tasks,
    }
    base = {
        "protocol": protocol_payload, "plan": plan_payload,
        "execution_summary": asdict(summary),
        "task_results": [
            item.to_payload() for item in sorted(results, key=lambda item: item.run_id)
        ],
        "safety": _safety(), "limitations": _limitations(),
    }
    execution = SmokeExecution(
        protocol_payload, plan_payload, summary,
        tuple(sorted(results, key=lambda item: item.run_id)),
        _safety(), _limitations(),
        derive_content_id("pre15-smoke-execution", base),
    )
    canonical_smoke_execution_json(execution)
    return execution


def execute_pre15_smoke(config_path: str | Path | ExperimentPlan) -> SmokeExecution:
    """Execute the exact frozen smoke plan; confirmatory plans are rejected."""
    if isinstance(config_path, ExperimentPlan):
        plan = config_path
    else:
        path = Path(config_path)
        plan = build_experiment_plan(path, source_root=_ROOT)
    return _execute_plan(plan)


def canonical_smoke_execution_json(
    execution: SmokeExecution, *, max_bytes: int = _MAX_ARTIFACT_BYTES,
) -> str:
    if not isinstance(execution, SmokeExecution):
        raise TypeError("execution must be SmokeExecution")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    text = json.dumps(
        execution.to_payload(), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )
    if len(text.encode("utf-8")) >= max_bytes:
        raise ValueError("PRE-15 smoke artifact exceeds size limit")
    return text


__all__ = [
    "SmokeExecution", "SmokeExecutionSummary", "SmokeTaskResult",
    "canonical_smoke_execution_json", "execute_pre15_smoke",
    "validate_pre15_smoke_plan",
]
