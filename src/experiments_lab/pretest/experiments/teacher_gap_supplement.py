"""Narrow deterministic PRE-15 smoke teacher-gap supplement."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Any, Mapping

from experiments_lab.pretest.evaluation.incremental_graph_state import (
    compare_final_states,
    evaluate_revision_trace,
)
from experiments_lab.pretest.models import (
    run_full_context_graph_model,
    run_incremental_graph_model,
)
from experiments_lab.pretest.reproducibility import (
    canonical_digest,
    derive_content_id,
)

from .protocol import (
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    ExperimentPlan,
    ExperimentRunSpec,
    _parse_config,
    compile_experiment_plan,
)
from .smoke_executor import (
    SmokeTaskResult,
    _ComponentBundle,
    _TrainedBundle,
    _build_component,
    _train_model,
)


_ROOT = Path(__file__).resolve().parents[4]
_FROZEN_PROTOCOL_ID = "protocol-cefc7a84fac396d773288e47"
_FROZEN_PLAN_ID = "pre15-smoke-plan-9017317a5084d034531819d8"
_FROZEN_SOURCE_FINGERPRINT = (
    "8a665ee8b1ab18b380cb0f4643a48d70ad34400109b62fa7f55844054a4b6b3b"
)
_AGGREGATION_RUN_ID = "pre15-run-97206fa7d8e3acdd5b2b5a6a"
_SOURCE_ARTIFACT = "artifacts/pretest/pre15_smoke_raw_results.json"
_PATHS = ("topological", "reverse_topological", "random_0", "random_1")
_MODELS = ("full_context_graph", "incremental_full_k4")
_MAX_ARTIFACT_BYTES = 250_000


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _exact_keys(
    value: object, expected: set[str], label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid or unknown {label} fields")
    return value


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


@dataclass(frozen=True, slots=True)
class DirectStateComparison:
    final_mean_rmse: float
    final_covariance_rmse: float
    final_covariance_mae: float

    def __post_init__(self) -> None:
        for field in self.__dataclass_fields__:
            _finite_float(getattr(self, field), field)


@dataclass(frozen=True, slots=True)
class DirectRevisionComparison:
    revision_mean_delta_rmse: float
    valid_revision_step_count: int

    def __post_init__(self) -> None:
        _finite_float(self.revision_mean_delta_rmse, "revision_mean_delta_rmse")
        _positive_int(self.valid_revision_step_count, "valid_revision_step_count")


@dataclass(frozen=True, slots=True)
class TeacherGapComparisonRecord:
    comparison_id: str
    aggregation_run_id: str
    component_id: str
    component_generation_run_id: str
    stratum: str
    node_count: int
    cross_relation_regime: str
    path_name: str
    repetition: int
    incremental_training_run_id: str
    teacher_training_run_id: str
    incremental_evaluation_run_id: str
    teacher_evaluation_run_id: str
    incremental_model_digest: str
    teacher_model_digest: str
    incremental_replay_trace_id: str
    teacher_replay_trace_id: str
    final_snapshot_identity: str
    final_mean_rmse: float
    final_covariance_rmse: float
    final_covariance_mae: float
    revision_mean_delta_rmse: float
    valid_revision_step_count: int
    comparison_digest: str

    def __post_init__(self) -> None:
        if self.aggregation_run_id != _AGGREGATION_RUN_ID:
            raise ValueError("comparison aggregation run ID is not frozen")
        if self.path_name not in _PATHS:
            raise ValueError("comparison path is not frozen")
        if self.repetition != 0:
            raise ValueError("smoke comparison repetition must be zero")
        _positive_int(self.node_count, "node_count")
        _positive_int(
            self.valid_revision_step_count, "valid_revision_step_count"
        )
        for name in (
            "comparison_id", "component_id", "component_generation_run_id",
            "stratum", "cross_relation_regime",
            "incremental_training_run_id", "teacher_training_run_id",
            "incremental_evaluation_run_id", "teacher_evaluation_run_id",
            "incremental_model_digest", "teacher_model_digest",
            "incremental_replay_trace_id", "teacher_replay_trace_id",
            "final_snapshot_identity", "comparison_digest",
        ):
            _name(getattr(self, name), name)
        for name in (
            "final_mean_rmse", "final_covariance_rmse",
            "final_covariance_mae", "revision_mean_delta_rmse",
        ):
            _finite_float(getattr(self, name), name)
        if self.comparison_digest != canonical_digest(self._digest_payload()):
            raise ValueError("comparison digest mismatch")
        expected_id = derive_content_id(
            "pre15-teacher-gap-comparison",
            {
                "aggregation_run_id": self.aggregation_run_id,
                "component_id": self.component_id,
                "path_name": self.path_name,
                "repetition": self.repetition,
            },
        )
        if self.comparison_id != expected_id:
            raise ValueError("comparison ID mismatch")

    def _digest_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload.pop("comparison_digest")
        return payload

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TeacherGapExecutionSummary:
    train_component_count: int
    test_component_count: int
    models_trained: int
    training_task_count: int
    evaluation_task_count: int
    comparison_record_count: int
    comparison_metric_count: int
    covered_path_count: int
    covered_test_component_count: int
    missing_comparison_count: int
    unexpected_comparison_count: int
    source_model_digest_mismatch_count: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _nonnegative_int(getattr(self, name), name)
        expected = {
            "train_component_count": 6,
            "test_component_count": 6,
            "models_trained": 2,
            "training_task_count": 2,
            "evaluation_task_count": 48,
            "comparison_record_count": 24,
            "comparison_metric_count": 96,
            "covered_path_count": 4,
            "covered_test_component_count": 6,
            "missing_comparison_count": 0,
            "unexpected_comparison_count": 0,
            "source_model_digest_mismatch_count": 0,
        }
        if asdict(self) != expected:
            raise ValueError("teacher-gap execution summary is not complete")


@dataclass(frozen=True, slots=True)
class TeacherGapSupplement:
    schema: dict[str, object]
    source: dict[str, object]
    execution_summary: TeacherGapExecutionSummary
    training_validation: dict[str, object]
    comparisons: tuple[TeacherGapComparisonRecord, ...]
    safety: dict[str, object]
    limitations: dict[str, object]

    def __post_init__(self) -> None:
        if len(self.comparisons) != 24:
            raise ValueError("teacher-gap supplement requires 24 comparisons")
        ids = [item.comparison_id for item in self.comparisons]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate teacher-gap comparison ID")

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "source": self.source,
            "execution_summary": asdict(self.execution_summary),
            "training_validation": self.training_validation,
            "comparisons": [
                item.to_payload()
                for item in sorted(
                    self.comparisons, key=lambda item: item.comparison_id
                )
            ],
            "safety": self.safety,
            "limitations": self.limitations,
        }


@dataclass(frozen=True, slots=True)
class _SupplementSelection:
    plan: ExperimentPlan
    raw_payload: dict[str, object]
    raw_by_run_id: dict[str, dict[str, object]]
    train_generation_runs: tuple[ExperimentRunSpec, ...]
    test_generation_runs: tuple[ExperimentRunSpec, ...]
    training_runs: tuple[ExperimentRunSpec, ...]
    evaluation_runs: tuple[ExperimentRunSpec, ...]
    aggregation_run: ExperimentRunSpec
    source_sha256: str


def _schema() -> dict[str, object]:
    return {
        "schema_name": "pre15-smoke-teacher-gap-supplement",
        "schema_version": "pre15b1s-v1",
        "comparison_registry_version": "teacher-gap-v1",
    }


def _safety() -> dict[str, object]:
    return {
        "profile": "smoke",
        "scientific_claim_permitted": False,
        "aggregation_performed": False,
        "bootstrap_performed": False,
        "hypothesis_decision_performed": False,
        "complete_smoke_plan_reexecuted": False,
        "only_teacher_gap_dependencies_executed": True,
        "models_trained": [
            "full_context_graph", "incremental_full_k4",
        ],
        "other_learned_models_trained": False,
        "deterministic_baselines_executed": False,
        "slot_probes_executed": False,
        "validation_evaluation_executed": False,
        "cross_model_metrics_computed_directly": True,
        "cross_model_metrics_reconstructed_from_oracle_distances": False,
        "teacher_predictions_used_as_training_targets": False,
        "incremental_model_received_full_snapshot": False,
        "incremental_retrieval_used": False,
        "incremental_retrieval_budget": 0,
        "latent_truth_used_for_training": False,
        "future_information_used": False,
        "branch_ids_used_as_model_features": False,
        "generator_only_edge_types_used_as_model_features": False,
        "node_id_embeddings_used": False,
        "gpu_used": False,
        "device": "cpu",
    }


def _limitations() -> dict[str, object]:
    return {
        "smoke_supplement_only": True,
        "test_component_count": 6,
        "learned_repetition_count": 1,
        "only_e_teacher_gap_sufficient_statistics": True,
        "aggregation": False,
        "bootstrap": False,
        "confirmatory_conclusion": False,
        "generalization_claim": False,
        "model_selection_claim": False,
        "language_or_text_data": False,
    }


def _load_raw_payload(path: Path) -> tuple[dict[str, object], bytes]:
    raw_bytes = path.read_bytes()
    try:
        payload = json.loads(
            raw_bytes.decode("utf-8"), object_pairs_hook=_strict_object
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid source raw-results JSON") from exc
    return _exact_keys(
        payload,
        {
            "protocol", "plan", "execution_summary", "task_results",
            "safety", "limitations", "execution_id",
        },
        "source raw-results",
    ), raw_bytes


def _frozen_plan(config_path: Path) -> ExperimentPlan:
    try:
        config = json.loads(
            config_path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("invalid protocol JSON") from exc
    protocol = _parse_config(config, _FROZEN_SOURCE_FINGERPRINT)
    if (
        protocol.protocol_name != PROTOCOL_NAME
        or protocol.protocol_version != PROTOCOL_VERSION
        or protocol.profile != "smoke"
        or protocol.scientific_claim_permitted
        or protocol.protocol_id != _FROZEN_PROTOCOL_ID
    ):
        raise ValueError("only the frozen PRE-15 smoke protocol is accepted")
    return compile_experiment_plan(protocol)


def _task_from_payload(value: object) -> SmokeTaskResult:
    item = _exact_keys(
        value,
        {
            "run_id", "run_kind", "status", "dependency_run_ids",
            "split", "stratum", "component_id", "path", "model",
            "repetition", "payload", "task_result_digest",
        },
        "source task result",
    )
    dependencies = item["dependency_run_ids"]
    if not isinstance(dependencies, list) or any(
        not isinstance(value, str) or not value for value in dependencies
    ):
        raise ValueError("invalid source task dependencies")
    payload = item["payload"]
    if not isinstance(payload, dict):
        raise ValueError("invalid source task payload")
    return SmokeTaskResult(
        _name(item["run_id"], "run_id"),
        _name(item["run_kind"], "run_kind"),
        _name(item["status"], "status"),
        tuple(dependencies),
        item["split"],
        item["stratum"],
        item["component_id"],
        item["path"],
        item["model"],
        item["repetition"],
        payload,
        _name(item["task_result_digest"], "task_result_digest"),
    )


def _validate_source(
    config_path: Path, raw_results_path: Path,
) -> _SupplementSelection:
    plan = _frozen_plan(config_path)
    raw, raw_bytes = _load_raw_payload(raw_results_path)
    protocol = _exact_keys(
        raw["protocol"],
        {
            "protocol_name", "protocol_version", "protocol_id",
            "protocol_digest", "configuration_digest", "profile",
        },
        "source protocol",
    )
    expected_protocol = {
        "protocol_name": plan.protocol.protocol_name,
        "protocol_version": plan.protocol.protocol_version,
        "protocol_id": plan.protocol.protocol_id,
        "protocol_digest": plan.protocol.protocol_digest,
        "configuration_digest": plan.protocol.configuration_digest,
        "profile": plan.protocol.profile,
    }
    if protocol != expected_protocol:
        raise ValueError("source protocol identity mismatch")
    plan_payload = _exact_keys(
        raw["plan"],
        {"plan_id", "planned_run_count", "non_aggregation_run_count"},
        "source plan",
    )
    expected_plan_id = derive_content_id(
        "pre15-smoke-plan",
        {
            "protocol_id": plan.protocol.protocol_id,
            "run_ids": sorted(run.run_id for run in plan.runs),
        },
    )
    if (
        plan_payload["plan_id"] != _FROZEN_PLAN_ID
        or plan_payload["plan_id"] != expected_plan_id
        or plan_payload["planned_run_count"] != 106
        or plan_payload["non_aggregation_run_count"] != 101
    ):
        raise ValueError("source plan identity mismatch")
    rows = raw["task_results"]
    if not isinstance(rows, list) or len(rows) != 106:
        raise ValueError("source raw ledger must contain exactly 106 tasks")
    tasks = tuple(_task_from_payload(value) for value in rows)
    if len({item.run_id for item in tasks}) != len(tasks):
        raise ValueError("source raw ledger contains duplicate run IDs")
    expected_runs = {run.run_id: run for run in plan.runs}
    if {item.run_id for item in tasks} != set(expected_runs):
        raise ValueError("source raw ledger run IDs do not match the frozen plan")
    completed = sum(item.status == "COMPLETED" for item in tasks)
    deferred = sum(item.status == "DEFERRED_TO_PRE15B2" for item in tasks)
    if completed != 101 or deferred != 5:
        raise ValueError("source raw ledger status counts are not frozen")
    raw_by_run_id = {
        item.run_id: item.to_payload() for item in tasks
    }
    for item in tasks:
        run = expected_runs[item.run_id]
        if (
            item.run_kind != run.role
            or item.dependency_run_ids != run.dependencies
            or item.split != run.split
            or item.stratum != run.stratum
            or item.component_id != run.component_id
            or item.path != run.path
            or item.model != run.model
            or item.repetition != run.model_repetition
        ):
            raise ValueError("source task does not match its frozen run spec")
        if (
            run.role == "aggregation"
            and item.status != "DEFERRED_TO_PRE15B2"
        ) or (
            run.role != "aggregation" and item.status != "COMPLETED"
        ):
            raise ValueError("source task has an invalid status for its role")
    train_generation = tuple(sorted(
        (
            run for run in plan.runs
            if run.role == "component_generation" and run.split == "train"
        ),
        key=lambda run: run.run_id,
    ))
    test_generation = tuple(sorted(
        (
            run for run in plan.runs
            if run.role == "component_generation" and run.split == "test"
        ),
        key=lambda run: run.run_id,
    ))
    training = tuple(sorted(
        (
            run for run in plan.runs
            if run.role == "model_training" and run.model in _MODELS
        ),
        key=lambda run: run.run_id,
    ))
    evaluations = tuple(sorted(
        (
            run for run in plan.runs
            if run.role == "model_evaluation"
            and run.split == "test"
            and run.model in _MODELS
        ),
        key=lambda run: run.run_id,
    ))
    aggregations = [
        run for run in plan.runs
        if run.role == "aggregation" and run.model == "E_TEACHER_GAP"
    ]
    if (
        len(train_generation) != 6
        or len(test_generation) != 6
        or len(training) != 2
        or len(evaluations) != 12
        or len(aggregations) != 1
        or aggregations[0].run_id != _AGGREGATION_RUN_ID
        or set(aggregations[0].dependencies)
        != {run.run_id for run in evaluations}
    ):
        raise ValueError("teacher-gap source selection is incomplete")
    for run in training:
        if len(run.dependencies) != 6 or set(run.dependencies) != {
            item.run_id for item in train_generation
        }:
            raise ValueError("teacher-gap training dependencies are not frozen")
    for run in evaluations:
        source = raw_by_run_id[run.run_id]["payload"]
        if (
            not isinstance(source, dict)
            or set(source.get("paths", {})) != set(_PATHS)
            or source.get("source_training_run_id")
            not in {item.run_id for item in training}
        ):
            raise ValueError("teacher-gap evaluation payload is incomplete")
    return _SupplementSelection(
        plan, raw, raw_by_run_id, train_generation, test_generation,
        training, evaluations, aggregations[0], _sha256_bytes(raw_bytes),
    )


def compare_teacher_gap_states(
    incremental_state: object, teacher_state: object,
) -> DirectStateComparison:
    """Compare aligned model states directly, without oracle-relative values."""
    incremental_ids = tuple(
        str(entry.node_id) for entry in incremental_state.entries
    )
    teacher_ids = tuple(str(entry.node_id) for entry in teacher_state.entries)
    if incremental_ids != teacher_ids:
        raise ValueError("teacher-gap final node domains do not align")
    metrics = compare_final_states(incremental_state, teacher_state)
    return DirectStateComparison(
        metrics.mean_rmse,
        metrics.covariance_rmse,
        metrics.mean_absolute_covariance_error,
    )


def compare_teacher_gap_revisions(
    incremental_revisions: tuple,
    teacher_revisions: tuple,
) -> DirectRevisionComparison:
    """Compare two predicted revision traces with PRE-09 mathematics."""
    metrics = evaluate_revision_trace(
        incremental_revisions, teacher_revisions
    )
    return DirectRevisionComparison(
        metrics.mean_mean_delta_rmse,
        metrics.evaluated_revision_step_count,
    )


def _validate_regenerated_component(
    bundle: _ComponentBundle,
    run: ExperimentRunSpec,
    source: dict[str, object],
    path_names: tuple[str, ...],
) -> None:
    payload = source["payload"]
    if not isinstance(payload, dict):
        raise ValueError("source component payload is invalid")
    actual = bundle.result_payload
    for key in (
        "run_id", "split", "stratum", "component_index", "component_seed",
        "topology_id", "generated_sample_id", "node_count",
        "total_visible_edge_count", "cross_relation_count",
        "final_snapshot_identity",
    ):
        if actual.get(key) != payload.get(key):
            raise ValueError(
                f"regenerated component identity mismatch for {key}"
            )
    if bundle.component_id != run.component_id:
        raise ValueError("regenerated component stable identity mismatch")
    source_paths = payload.get("paths")
    actual_paths = actual.get("paths")
    if not isinstance(source_paths, dict) or not isinstance(actual_paths, dict):
        raise ValueError("source component path payload is invalid")
    for path in path_names:
        if actual_paths.get(path) != source_paths.get(path):
            raise ValueError("regenerated replay trace identity mismatch")


def _regenerate_components(
    selection: _SupplementSelection,
) -> tuple[
    dict[str, _ComponentBundle],
    dict[str, _ComponentBundle],
]:
    train: dict[str, _ComponentBundle] = {}
    test: dict[str, _ComponentBundle] = {}
    for run in selection.train_generation_runs:
        bundle = _build_component(
            selection.plan, run,
            path_names=("topological", "reverse_topological"),
        )
        _validate_regenerated_component(
            bundle, run, selection.raw_by_run_id[run.run_id],
            ("topological", "reverse_topological"),
        )
        train[run.run_id] = bundle
    for run in selection.test_generation_runs:
        bundle = _build_component(
            selection.plan, run, path_names=_PATHS
        )
        _validate_regenerated_component(
            bundle, run, selection.raw_by_run_id[run.run_id], _PATHS
        )
        test[run.run_id] = bundle
    return train, test


def _train_required_models(
    selection: _SupplementSelection,
    train_components: Mapping[str, _ComponentBundle],
) -> tuple[
    dict[str, _TrainedBundle],
    dict[str, object],
]:
    trained: dict[str, _TrainedBundle] = {}
    validation: dict[str, object] = {}
    for run in selection.training_runs:
        bundle, result = _train_model(
            selection.plan, run, train_components
        )
        source = selection.raw_by_run_id[run.run_id]["payload"]
        if not isinstance(source, dict):
            raise ValueError("source training payload is invalid")
        expected_digest = _name(
            source.get("final_model_digest"), "expected model digest"
        )
        actual_digest = bundle.model_digest
        digest_match = actual_digest == expected_digest
        if not digest_match:
            raise RuntimeError(
                f"model digest mismatch for {run.run_id}: "
                f"expected {expected_digest}, actual {actual_digest}"
            )
        if result.get("training_result_id") != source.get("training_result_id"):
            raise RuntimeError("retrained training-result ID mismatch")
        validation[run.model] = {
            "model_name": run.model,
            "source_training_run_id": run.run_id,
            "initialization_seed": run.model_initialization_seed,
            "training_seed": run.training_seed,
            "expected_model_digest": expected_digest,
            "actual_retrained_model_digest": actual_digest,
            "digest_match": True,
            "training_result_id": result["training_result_id"],
            "initial_loss": result["initial_loss"],
            "final_loss": result["final_loss"],
            "epoch_count": result["epoch_count"],
        }
        trained[run.model] = bundle
    if set(trained) != set(_MODELS):
        raise RuntimeError("exactly two teacher-gap models must be trained")
    return trained, validation


def _evaluation_by_component_model(
    selection: _SupplementSelection,
) -> dict[tuple[str, str], ExperimentRunSpec]:
    result: dict[tuple[str, str], ExperimentRunSpec] = {}
    for run in selection.evaluation_runs:
        key = (run.component_id, run.model)
        if key in result:
            raise ValueError("duplicate source teacher-gap evaluation pair")
        result[key] = run
    expected = {
        (run.component_id, model)
        for run in selection.test_generation_runs for model in _MODELS
    }
    if set(result) != expected:
        raise ValueError("missing source teacher-gap evaluation pair")
    return result


def _comparison_record(
    selection: _SupplementSelection,
    component_run: ExperimentRunSpec,
    component: _ComponentBundle,
    path: str,
    incremental: _TrainedBundle,
    teacher: _TrainedBundle,
    incremental_evaluation: ExperimentRunSpec,
    teacher_evaluation: ExperimentRunSpec,
) -> TeacherGapComparisonRecord:
    replay = component.replays[path]
    teacher_trace = run_full_context_graph_model(teacher.model, replay)
    incremental_trace = run_incremental_graph_model(
        incremental.model, replay.events, num_slots=4
    )
    if (
        tuple(incremental_trace.event_ids)
        != tuple(teacher_trace.event_ids)
        or tuple(incremental_trace.event_ids)
        != tuple(str(event.metadata.event_id) for event in replay.events)
    ):
        raise ValueError("teacher-gap event identities or order do not align")
    state = compare_teacher_gap_states(
        incremental_trace.states[-1], teacher_trace.states[-1]
    )
    revision = compare_teacher_gap_revisions(
        incremental_trace.revisions, teacher_trace.revisions
    )
    incremental_source = selection.raw_by_run_id[
        incremental_evaluation.run_id
    ]["payload"]
    teacher_source = selection.raw_by_run_id[
        teacher_evaluation.run_id
    ]["payload"]
    for source, expected_model, expected_digest in (
        (incremental_source, "incremental_full_k4", incremental.model_digest),
        (teacher_source, "full_context_graph", teacher.model_digest),
    ):
        if (
            not isinstance(source, dict)
            or source.get("model_name") != expected_model
            or source.get("source_model_digest") != expected_digest
        ):
            raise ValueError("source evaluation model digest mismatch")
        path_payload = source.get("paths", {}).get(path, {})
        if (
            not isinstance(path_payload, dict)
            or path_payload.get("path_local", {}).get("replay_trace_id")
            != replay.trace_id
        ):
            raise ValueError("source evaluation replay trace ID mismatch")
    stratum = next(
        item for item in selection.plan.protocol.strata
        if item.name == component_run.stratum
    )
    comparison_id = derive_content_id(
        "pre15-teacher-gap-comparison",
        {
            "aggregation_run_id": _AGGREGATION_RUN_ID,
            "component_id": component_run.component_id,
            "path_name": path,
            "repetition": 0,
        },
    )
    base = {
        "comparison_id": comparison_id,
        "aggregation_run_id": _AGGREGATION_RUN_ID,
        "component_id": component_run.component_id,
        "component_generation_run_id": component_run.run_id,
        "stratum": component_run.stratum,
        "node_count": stratum.node_count,
        "cross_relation_regime": stratum.cross_relation_regime,
        "path_name": path,
        "repetition": 0,
        "incremental_training_run_id": incremental.source_run_id,
        "teacher_training_run_id": teacher.source_run_id,
        "incremental_evaluation_run_id": incremental_evaluation.run_id,
        "teacher_evaluation_run_id": teacher_evaluation.run_id,
        "incremental_model_digest": incremental.model_digest,
        "teacher_model_digest": teacher.model_digest,
        "incremental_replay_trace_id": replay.trace_id,
        "teacher_replay_trace_id": replay.trace_id,
        "final_snapshot_identity": component.final_snapshot_identity,
        "final_mean_rmse": state.final_mean_rmse,
        "final_covariance_rmse": state.final_covariance_rmse,
        "final_covariance_mae": state.final_covariance_mae,
        "revision_mean_delta_rmse": revision.revision_mean_delta_rmse,
        "valid_revision_step_count": revision.valid_revision_step_count,
    }
    return TeacherGapComparisonRecord(
        **base, comparison_digest=canonical_digest(base)
    )


def build_pre15_teacher_gap_supplement(
    *,
    config_path: str,
    raw_results_path: str,
) -> TeacherGapSupplement:
    """Execute only the frozen E_TEACHER_GAP dependencies once."""
    if not isinstance(config_path, str) or not config_path:
        raise TypeError("config_path must be a non-empty string")
    if not isinstance(raw_results_path, str) or not raw_results_path:
        raise TypeError("raw_results_path must be a non-empty string")
    raw_path = Path(raw_results_path)
    selection = _validate_source(Path(config_path), raw_path)
    train_components, test_components = _regenerate_components(selection)
    trained, training_validation = _train_required_models(
        selection, train_components
    )
    evaluations = _evaluation_by_component_model(selection)
    records = []
    for component_run in selection.test_generation_runs:
        component = test_components[component_run.run_id]
        incremental_evaluation = evaluations[
            (component_run.component_id, "incremental_full_k4")
        ]
        teacher_evaluation = evaluations[
            (component_run.component_id, "full_context_graph")
        ]
        for path in _PATHS:
            records.append(_comparison_record(
                selection, component_run, component, path,
                trained["incremental_full_k4"],
                trained["full_context_graph"],
                incremental_evaluation, teacher_evaluation,
            ))
    expected_keys = {
        (run.component_id, path, 0)
        for run in selection.test_generation_runs for path in _PATHS
    }
    actual_keys = {
        (item.component_id, item.path_name, item.repetition)
        for item in records
    }
    missing = len(expected_keys - actual_keys)
    unexpected = len(actual_keys - expected_keys)
    summary = TeacherGapExecutionSummary(
        len(train_components), len(test_components), len(trained),
        len(selection.training_runs), len(records) * 2, len(records),
        len(records) * 4, len({item.path_name for item in records}),
        len({item.component_id for item in records}), missing, unexpected,
        sum(
            not value["digest_match"]
            for value in training_validation.values()
        ),
    )
    after_sha256 = _sha256_bytes(raw_path.read_bytes())
    if after_sha256 != selection.source_sha256:
        raise RuntimeError("source raw-results artifact changed during execution")
    source = {
        "protocol_id": selection.plan.protocol.protocol_id,
        "protocol_digest": selection.plan.protocol.protocol_digest,
        "plan_id": _FROZEN_PLAN_ID,
        "source_raw_results_sha256": selection.source_sha256,
        "source_hash_unchanged_after_execution": True,
        "source_task_counts": {
            "total": 106, "completed": 101,
            "deferred_to_pre15b2": 5,
        },
        "aggregation_run_id": selection.aggregation_run.run_id,
        "source_training_run_ids": {
            model: next(
                run.run_id for run in selection.training_runs
                if run.model == model
            )
            for model in _MODELS
        },
        "source_artifact_path": _SOURCE_ARTIFACT,
    }
    supplement = TeacherGapSupplement(
        _schema(), source, summary, training_validation,
        tuple(sorted(records, key=lambda item: item.comparison_id)),
        _safety(), _limitations(),
    )
    canonical_teacher_gap_supplement_json(supplement)
    return supplement


def _comparison_from_payload(
    value: object,
) -> TeacherGapComparisonRecord:
    fields = set(TeacherGapComparisonRecord.__dataclass_fields__)
    item = _exact_keys(value, fields, "teacher-gap comparison")
    return TeacherGapComparisonRecord(**item)


def teacher_gap_supplement_from_payload(
    value: object,
) -> TeacherGapSupplement:
    """Strictly validate a parsed supplement without executing any model."""
    payload = _exact_keys(
        value,
        {
            "schema", "source", "execution_summary",
            "training_validation", "comparisons", "safety", "limitations",
        },
        "teacher-gap supplement",
    )
    if payload["schema"] != _schema():
        raise ValueError("teacher-gap supplement schema mismatch")
    source = _exact_keys(
        payload["source"],
        {
            "protocol_id", "protocol_digest", "plan_id",
            "source_raw_results_sha256",
            "source_hash_unchanged_after_execution",
            "source_task_counts", "aggregation_run_id",
            "source_training_run_ids", "source_artifact_path",
        },
        "teacher-gap source",
    )
    if (
        source["protocol_id"] != _FROZEN_PROTOCOL_ID
        or source["plan_id"] != _FROZEN_PLAN_ID
        or source["aggregation_run_id"] != _AGGREGATION_RUN_ID
        or source["source_artifact_path"] != _SOURCE_ARTIFACT
        or source["source_hash_unchanged_after_execution"] is not True
        or source["source_task_counts"] != {
            "total": 106, "completed": 101,
            "deferred_to_pre15b2": 5,
        }
        or set(source["source_training_run_ids"]) != set(_MODELS)
    ):
        raise ValueError("teacher-gap source identity mismatch")
    digest = _name(
        source["source_raw_results_sha256"],
        "source_raw_results_sha256",
    )
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("source SHA-256 is malformed")
    summary_payload = _exact_keys(
        payload["execution_summary"],
        set(TeacherGapExecutionSummary.__dataclass_fields__),
        "teacher-gap execution summary",
    )
    summary = TeacherGapExecutionSummary(**summary_payload)
    training = _exact_keys(
        payload["training_validation"], set(_MODELS),
        "teacher-gap training validation",
    )
    expected_training_fields = {
        "model_name", "source_training_run_id", "initialization_seed",
        "training_seed", "expected_model_digest",
        "actual_retrained_model_digest", "digest_match",
        "training_result_id", "initial_loss", "final_loss", "epoch_count",
    }
    for model, record in training.items():
        checked = _exact_keys(
            record, expected_training_fields,
            "teacher-gap model training validation",
        )
        if (
            checked["model_name"] != model
            or checked["source_training_run_id"]
            != source["source_training_run_ids"][model]
            or checked["digest_match"] is not True
            or checked["expected_model_digest"]
            != checked["actual_retrained_model_digest"]
        ):
            raise ValueError("teacher-gap model digest validation mismatch")
        _positive_int(checked["epoch_count"], "epoch_count")
        _nonnegative_int(checked["initialization_seed"], "initialization_seed")
        _nonnegative_int(checked["training_seed"], "training_seed")
    comparisons_payload = payload["comparisons"]
    if not isinstance(comparisons_payload, list):
        raise ValueError("teacher-gap comparisons must be a list")
    comparisons = tuple(
        _comparison_from_payload(item) for item in comparisons_payload
    )
    if payload["safety"] != _safety():
        raise ValueError("teacher-gap safety declarations mismatch")
    if payload["limitations"] != _limitations():
        raise ValueError("teacher-gap limitations mismatch")
    supplement = TeacherGapSupplement(
        payload["schema"], source, summary, training, comparisons,
        payload["safety"], payload["limitations"],
    )
    expected_keys = {
        (item.component_id, item.path_name, item.repetition)
        for item in comparisons
    }
    if (
        len(expected_keys) != 24
        or len({item.component_id for item in comparisons}) != 6
        or {item.path_name for item in comparisons} != set(_PATHS)
    ):
        raise ValueError("teacher-gap comparison coverage is incomplete")
    return supplement


def load_teacher_gap_supplement(path: str | Path) -> TeacherGapSupplement:
    raw = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw, object_pairs_hook=_strict_object)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid teacher-gap supplement JSON") from exc
    return teacher_gap_supplement_from_payload(payload)


def canonical_teacher_gap_supplement_json(
    supplement: TeacherGapSupplement,
    *,
    max_bytes: int = _MAX_ARTIFACT_BYTES,
) -> str:
    if not isinstance(supplement, TeacherGapSupplement):
        raise TypeError("supplement must be TeacherGapSupplement")
    _positive_int(max_bytes, "max_bytes")
    text = json.dumps(
        supplement.to_payload(), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )
    if len(text.encode("utf-8")) >= max_bytes:
        raise ValueError("PRE-15 teacher-gap supplement exceeds size limit")
    return text


__all__ = [
    "DirectRevisionComparison", "DirectStateComparison",
    "TeacherGapComparisonRecord", "TeacherGapExecutionSummary",
    "TeacherGapSupplement", "build_pre15_teacher_gap_supplement",
    "canonical_teacher_gap_supplement_json",
    "compare_teacher_gap_revisions", "compare_teacher_gap_states",
    "load_teacher_gap_supplement",
    "teacher_gap_supplement_from_payload",
]
