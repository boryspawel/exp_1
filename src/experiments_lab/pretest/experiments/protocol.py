"""PRE-15A immutable revision-validation protocol and run-plan compiler."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from experiments_lab.pretest.baselines import BaselineConfig, BaselineKind
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config
from experiments_lab.pretest.generators.topology_g1 import (
    EmissionOrderPolicy, IngestOrderPolicy, TopologyG1Config,
)
from experiments_lab.pretest.models.full_context_graph import FullContextGraphConfig
from experiments_lab.pretest.models.gru_baseline import GRUBaselineConfig
from experiments_lab.pretest.models.incremental_graph_state import IncrementalGraphConfig
from experiments_lab.pretest.reproducibility import (
    canonical_digest, derive_content_id, derive_seed, fingerprint_source,
)
from experiments_lab.pretest.training.full_context_graph import GraphTrainingConfig
from experiments_lab.pretest.training.gru_baseline import GRUTrainingConfig
from experiments_lab.pretest.training.incremental_graph_state import IncrementalTrainingConfig

PROTOCOL_NAME = "pre15-revision-validation"
PROTOCOL_VERSION = "pre15a-v1"
SAFETY_PROFILE = "protocol.safety"
SPLITS = ("train", "validation", "test")
LEARNED_MODELS = (
    "gru_non_graph", "full_context_graph", "incremental_full_k4",
    "incremental_no_revision_k4", "incremental_no_path_k4",
)
BASELINE_MODELS = tuple(kind.value for kind in BaselineKind)
MODEL_NAMES = BASELINE_MODELS + LEARNED_MODELS


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _keys(value: object, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid or unknown {label} fields")
    return value


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class GeneratorStratumSpec:
    name: str
    node_count: int
    cross_relation_regime: str
    cross_branch_edge_count: int


@dataclass(frozen=True, slots=True)
class DatasetSplitSpec:
    name: str
    counts_by_stratum: tuple[tuple[str, int], ...]

    @property
    def component_count(self) -> int:
        return sum(count for _, count in self.counts_by_stratum)


@dataclass(frozen=True, slots=True)
class PathSpec:
    name: str
    role: str
    members: tuple[str, ...]
    random_index: int | None


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    name: str
    settings: tuple[tuple[str, object], ...]
    digest: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    family: str
    input_contract: str
    retrieval_budget: int | None
    learned: bool
    model_settings: tuple[tuple[str, object], ...]
    model_digest: str
    training: TrainingSpec | None
    training_paths: tuple[str, ...]
    primary: bool
    exploratory_slot_budgets: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    category: str
    direction: str
    implementation: str


@dataclass(frozen=True, slots=True)
class HypothesisSpec:
    name: str
    kind: str
    models: tuple[str, ...]
    metric: str
    direction: str
    paths: tuple[str, ...]
    success_rule: str | None


@dataclass(frozen=True, slots=True)
class ExperimentProtocol:
    protocol_name: str
    protocol_version: str
    profile: str
    master_seed: int
    learned_model_repetitions: int
    scientific_claim_permitted: bool
    strata: tuple[GeneratorStratumSpec, ...]
    splits: tuple[DatasetSplitSpec, ...]
    paths: tuple[PathSpec, ...]
    models: tuple[ModelSpec, ...]
    metrics: tuple[MetricSpec, ...]
    hypotheses: tuple[HypothesisSpec, ...]
    aggregation: dict[str, object]
    bootstrap: dict[str, object]
    validation_policy: dict[str, object]
    safety: dict[str, object]
    validated_configuration: dict[str, object]
    configuration_digest: str
    source_fingerprint: str
    protocol_digest: str
    protocol_id: str


@dataclass(frozen=True, slots=True)
class ExperimentRunSpec:
    run_id: str
    protocol_id: str
    profile: str
    role: str
    split: str | None
    stratum: str | None
    component_index: int | None
    component_seed: int | None
    component_id: str | None
    path: str | None
    model: str | None
    model_repetition: int | None
    model_repetitions: tuple[int, ...]
    model_initialization_seed: int | None
    model_initialization_seeds: tuple[int, ...]
    training_seed: int | None
    training_seeds: tuple[int, ...]
    slot_budgets: tuple[int, ...]
    dependencies: tuple[str, ...]
    expected_metrics: tuple[str, ...]
    safety_profile: str


@dataclass(frozen=True, slots=True)
class ExperimentPlan:
    protocol: ExperimentProtocol
    components: tuple[dict[str, object], ...]
    runs: tuple[ExperimentRunSpec, ...]
    payload: dict[str, object]


def _freeze_mapping(value: dict[str, object]) -> tuple[tuple[str, object], ...]:
    return tuple(sorted((key, value[key]) for key in value))


def _validate_generator(payload: dict[str, Any], strata: tuple[GeneratorStratumSpec, ...]) -> None:
    generator = _keys(payload["generator"], {"topology_base", "process"}, "generator")
    topology = _keys(
        generator["topology_base"],
        {"schema_version", "branch_count", "root_count", "emission_order_policy", "ingest_order_policy"},
        "topology base",
    )
    process = _keys(
        generator["process"],
        {
            "schema_version", "latent_dim", "parent_weight", "cross_weight",
            "resource_weight", "branch_weight", "resource_std", "branch_std",
            "latent_noise_std", "observation_scale", "observation_noise_std",
        },
        "process",
    )
    LinearGaussianG1Config(**process)
    expected_topology = {
        "schema_version": 1, "branch_count": 2, "root_count": 1,
        "emission_order_policy": "TOPOLOGICAL",
        "ingest_order_policy": "TOPOLOGICAL",
    }
    expected_process = asdict(LinearGaussianG1Config(
        schema_version=1, latent_dim=2, parent_weight=0.4, cross_weight=0.2,
        resource_weight=0.7, branch_weight=0.3, resource_std=1.0,
        branch_std=1.0, latent_noise_std=0.5, observation_scale=1.2,
        observation_noise_std=0.25,
    ))
    if topology != expected_topology or process != expected_process:
        raise ValueError("generator defaults do not match the frozen PRE profile")
    if process["latent_dim"] != 2:
        raise ValueError("PRE-15 freezes latent_dim=2")
    for stratum in strata:
        TopologyG1Config(
            topology["schema_version"], stratum.node_count,
            topology["branch_count"], topology["root_count"],
            stratum.cross_branch_edge_count,
            EmissionOrderPolicy(topology["emission_order_policy"]),
            IngestOrderPolicy(topology["ingest_order_policy"]),
        )


def _validate_model_settings(name: str, family: str, model: dict[str, Any], training: dict[str, Any] | None) -> None:
    if family == "deterministic_baseline":
        BaselineConfig(**model)
        if training is not None:
            raise ValueError("deterministic baseline cannot have training settings")
    elif family == "gru_non_graph":
        GRUBaselineConfig(**model)
        GRUTrainingConfig(**(training or {}))
    elif family == "full_context_graph":
        FullContextGraphConfig(**model)
        GraphTrainingConfig(**(training or {}))
    elif family == "incremental_graph_state":
        IncrementalGraphConfig(**model)
        IncrementalTrainingConfig(**(training or {}))
    else:
        raise ValueError(f"unknown model family for {name}")


def _parse_config(payload: dict[str, Any], source_fingerprint: str) -> ExperimentProtocol:
    top_keys = {
        "schema_version", "protocol", "profile", "master_seed",
        "learned_model_repetitions", "scientific_claim_permitted", "strata",
        "splits", "paths", "generator", "models", "metrics", "hypotheses",
        "aggregation", "bootstrap", "validation_policy", "safety",
    }
    _keys(payload, top_keys, "protocol configuration")
    if payload["schema_version"] != 1:
        raise ValueError("unsupported PRE-15 configuration schema")
    protocol = _keys(payload["protocol"], {"name", "version"}, "protocol")
    if protocol != {"name": PROTOCOL_NAME, "version": PROTOCOL_VERSION}:
        raise ValueError("protocol name or version is not frozen PRE-15A")
    profile = _name(payload["profile"], "profile")
    if profile not in ("smoke", "confirmatory"):
        raise ValueError("unsupported PRE-15 profile")
    master_seed = payload["master_seed"]
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError("master_seed must be a non-negative integer")
    repetitions = _positive_int(
        payload["learned_model_repetitions"], "learned_model_repetitions"
    )
    if profile == "confirmatory" and repetitions != 3:
        raise ValueError("confirmatory learned-model repetitions must equal 3")
    if not isinstance(payload["scientific_claim_permitted"], bool):
        raise ValueError("scientific_claim_permitted must be boolean")
    if profile == "smoke" and payload["scientific_claim_permitted"]:
        raise ValueError("smoke profile cannot permit a scientific claim")

    strata = []
    for raw in payload["strata"]:
        item = _keys(
            raw,
            {"name", "node_count", "cross_relation_regime", "cross_branch_edge_count"},
            "stratum",
        )
        strata.append(GeneratorStratumSpec(
            _name(item["name"], "stratum name"),
            _positive_int(item["node_count"], "node_count"),
            _name(item["cross_relation_regime"], "cross_relation_regime"),
            item["cross_branch_edge_count"],
        ))
    strata = tuple(strata)
    expected_strata = {
        (node_count, regime)
        for node_count in (8, 16, 32)
        for regime in ("tree_only", "sparse_cross")
    }
    if (
        len(strata) != 6
        or {(item.node_count, item.cross_relation_regime) for item in strata} != expected_strata
        or any(
            item.cross_branch_edge_count
            != (0 if item.cross_relation_regime == "tree_only" else 1)
            for item in strata
        )
    ):
        raise ValueError("PRE-15 requires the exact six frozen generator strata")
    if len({item.name for item in strata}) != len(strata):
        raise ValueError("duplicate stratum name")
    _validate_generator(payload, strata)

    stratum_names = {item.name for item in strata}
    splits = []
    for raw in payload["splits"]:
        item = _keys(raw, {"name", "counts_by_stratum"}, "split")
        split_name = _name(item["name"], "split name")
        counts = item["counts_by_stratum"]
        if not isinstance(counts, dict) or set(counts) != stratum_names:
            raise ValueError("split must explicitly count every stratum")
        frozen_counts = tuple(sorted(
            (name, int(count)) for name, count in counts.items()
            if not isinstance(count, bool) and isinstance(count, int) and count >= 0
        ))
        if len(frozen_counts) != 6:
            raise ValueError("split counts must be non-negative integers")
        splits.append(DatasetSplitSpec(split_name, frozen_counts))
    splits = tuple(splits)
    if tuple(item.name for item in splits) != SPLITS:
        raise ValueError("split registry must be train, validation, test")
    expected_counts = (
        (24, 12, 24) if profile == "confirmatory" else (6, 1, 6)
    )
    if tuple(item.component_count for item in splits) != expected_counts:
        raise ValueError("profile split counts do not match frozen protocol")
    expected_by_stratum = (
        (4, 2, 4) if profile == "confirmatory" else None
    )
    if expected_by_stratum is not None and any(
        any(count != expected_by_stratum[split_index] for _, count in split.counts_by_stratum)
        for split_index, split in enumerate(splits)
    ):
        raise ValueError("confirmatory splits must be balanced across all six strata")

    paths = []
    for raw in payload["paths"]:
        item = _keys(raw, {"name", "role", "members", "random_index"}, "path")
        if not isinstance(item["members"], list) or not all(
            isinstance(member, str) and member for member in item["members"]
        ):
            raise ValueError("path members must be strings")
        random_index = item["random_index"]
        if random_index is not None and (
            isinstance(random_index, bool) or not isinstance(random_index, int) or random_index < 0
        ):
            raise ValueError("random_index must be non-negative or null")
        paths.append(PathSpec(
            _name(item["name"], "path name"), _name(item["role"], "path role"),
            tuple(item["members"]), random_index,
        ))
    paths = tuple(paths)
    required_paths = {
        "topological", "reverse_topological", "random_0", "random_1",
        "training_pair", "evaluation_all",
    }
    if {item.name for item in paths} != required_paths:
        raise ValueError("path registry does not match frozen PRE-15 paths")
    expected_paths = {
        "topological": ("training_and_evaluation", (), None),
        "reverse_topological": ("training_and_evaluation", (), None),
        "random_0": ("robustness_evaluation", (), 0),
        "random_1": ("robustness_evaluation", (), 1),
        "training_pair": ("training", ("topological", "reverse_topological"), None),
        "evaluation_all": (
            "evaluation",
            ("topological", "reverse_topological", "random_0", "random_1"),
            None,
        ),
    }
    if any(
        (item.role, item.members, item.random_index) != expected_paths[item.name]
        for item in paths
    ):
        raise ValueError("path definitions do not match frozen PRE-15 semantics")

    models = []
    for raw in payload["models"]:
        item = _keys(
            raw,
            {
                "name", "family", "learned", "model_config", "training_config",
                "training_paths", "primary", "exploratory_slot_budgets",
                "input_contract", "retrieval_budget",
            },
            "model",
        )
        name = _name(item["name"], "model name")
        family = _name(item["family"], "model family")
        input_contract = _name(item["input_contract"], "model input contract")
        retrieval_budget = item["retrieval_budget"]
        if retrieval_budget is not None and (
            isinstance(retrieval_budget, bool)
            or not isinstance(retrieval_budget, int)
            or retrieval_budget < 0
        ):
            raise ValueError("retrieval_budget must be non-negative or null")
        if not isinstance(item["learned"], bool) or not isinstance(item["primary"], bool):
            raise ValueError("model learned/primary flags must be booleans")
        if not isinstance(item["model_config"], dict):
            raise ValueError("model_config must be an object")
        training = item["training_config"]
        if training is not None and not isinstance(training, dict):
            raise ValueError("training_config must be an object or null")
        _validate_model_settings(name, family, item["model_config"], training)
        training_spec = None if training is None else TrainingSpec(
            f"{name}.training", _freeze_mapping(training), canonical_digest(training)
        )
        models.append(ModelSpec(
            name, family, input_contract, retrieval_budget, item["learned"],
            _freeze_mapping(item["model_config"]),
            canonical_digest(item["model_config"]), training_spec,
            tuple(item["training_paths"]), item["primary"],
            tuple(item["exploratory_slot_budgets"]),
        ))
    models = tuple(models)
    if tuple(item.name for item in models) != MODEL_NAMES:
        raise ValueError("model registry does not match frozen PRE-15 models")
    expected_model_configs = {
        **{name: asdict(BaselineConfig()) for name in BASELINE_MODELS},
        "gru_non_graph": asdict(GRUBaselineConfig()),
        "full_context_graph": asdict(FullContextGraphConfig()),
        **{
            name: asdict(IncrementalGraphConfig())
            for name in (
                "incremental_full_k4", "incremental_no_revision_k4",
                "incremental_no_path_k4",
            )
        },
    }
    expected_inputs = {
        **{
            name: ("observed_snapshot_non_graph", None)
            for name in BASELINE_MODELS
        },
        "gru_non_graph": ("observation_sequence_non_graph", None),
        "full_context_graph": ("observed_snapshot_full_context", None),
        "incremental_full_k4": ("previous_runtime_plus_current_event", 0),
        "incremental_no_revision_k4": (
            "previous_runtime_plus_current_event", 0
        ),
        "incremental_no_path_k4": ("previous_runtime_plus_current_event", 0),
    }
    if any(
        (model.input_contract, model.retrieval_budget)
        != expected_inputs[model.name]
        for model in models
    ):
        raise ValueError("model input visibility does not match frozen PRE-15")
    expected_training_configs = {
        "gru_non_graph": asdict(GRUTrainingConfig(
            epochs=200, learning_rate=0.02, gradient_clip_norm=1.0,
            mean_weight=1.0, variance_weight=1.0,
        )),
        "full_context_graph": asdict(GraphTrainingConfig(
            epochs=200, learning_rate=0.02, gradient_clip_norm=1.0,
            mean_weight=1.0, variance_weight=1.0,
        )),
        "incremental_full_k4": asdict(IncrementalTrainingConfig(
            epochs=50, learning_rate=0.01, gradient_clip_norm=1.0, num_slots=4,
            state_weight=1.0, revision_weight=1.0, path_weight=0.25,
        )),
    }
    if any(
        dict(model.model_settings) != expected_model_configs[model.name]
        for model in models
    ):
        raise ValueError("model configuration differs from the frozen passing profile")
    for model in models:
        if model.name in BASELINE_MODELS:
            if model.learned or model.training is not None or model.training_paths:
                raise ValueError("deterministic baseline registry is malformed")
        else:
            if not model.learned or model.training is None:
                raise ValueError("learned model registry is malformed")
            if model.training_paths != ("topological", "reverse_topological"):
                raise ValueError("learned models must train on both frozen paths")
    for name in ("gru_non_graph", "full_context_graph", "incremental_full_k4"):
        model = next(item for item in models if item.name == name)
        if dict(model.training.settings) != expected_training_configs[name]:
            raise ValueError("training configuration differs from the frozen passing profile")
    if sum(item.primary for item in models) != 1 or not next(
        item for item in models if item.primary
    ).name == "incremental_full_k4":
        raise ValueError("incremental_full_k4 must be the only primary model")
    full = next(item for item in payload["models"] if item["name"] == "incremental_full_k4")
    no_revision = next(item for item in payload["models"] if item["name"] == "incremental_no_revision_k4")
    no_path = next(item for item in payload["models"] if item["name"] == "incremental_no_path_k4")
    for ablation, changed in ((no_revision, "revision_weight"), (no_path, "path_weight")):
        if ablation["model_config"] != full["model_config"]:
            raise ValueError("incremental ablations must share model configuration")
        differences = {
            key for key in full["training_config"]
            if full["training_config"][key] != ablation["training_config"][key]
        }
        if differences != {changed} or ablation["training_config"][changed] != 0:
            raise ValueError(f"incremental ablation must differ only in {changed}")
    if tuple(full["exploratory_slot_budgets"]) != (1, 4, 8):
        raise ValueError("primary incremental slot probe must be K=1,4,8")

    metrics = []
    for raw in payload["metrics"]:
        item = _keys(raw, {"name", "category", "direction", "implementation"}, "metric")
        if item["direction"] not in ("lower", "higher", "descriptive"):
            raise ValueError("metric direction must be explicit")
        metrics.append(MetricSpec(
            _name(item["name"], "metric name"), _name(item["category"], "metric category"),
            item["direction"], _name(item["implementation"], "metric implementation"),
        ))
    metrics = tuple(metrics)
    if len({item.name for item in metrics}) != len(metrics):
        raise ValueError("duplicate metric name")
    metric_names = {item.name for item in metrics}
    required_metrics = {
        "final_oracle_mean_rmse", "final_covariance_rmse", "final_covariance_mae",
        "gaussian_nll", "marginal_coverage_50", "marginal_coverage_90",
        "marginal_coverage_95", "calibration_error",
        "oracle_revision_mean_delta_rmse", "revision_covariance_delta_rmse",
        "revision_cosine_similarity", "revision_spearman",
        "revision_top_k_overlap", "revision_oracle_recall",
        "effective_revision_range", "final_cross_path_mean_rmse",
        "final_cross_path_covariance_rmse", "slot_element_count",
        "peak_node_memory_element_count", "total_event_token_count",
        "total_touched_node_count", "total_queried_node_count",
        "incremental_teacher_final_mean_rmse",
        "incremental_teacher_final_covariance_rmse",
        "incremental_teacher_revision_mean_delta_rmse", "slot_quality_cost",
    }
    if metric_names != required_metrics:
        raise ValueError("metric registry does not match frozen PRE-15 metrics")

    hypotheses = []
    for raw in payload["hypotheses"]:
        item = _keys(
            raw, {"name", "kind", "models", "metric", "direction", "paths", "success_rule"},
            "hypothesis",
        )
        hypothesis = HypothesisSpec(
            _name(item["name"], "hypothesis name"), _name(item["kind"], "hypothesis kind"),
            tuple(item["models"]), item["metric"], item["direction"],
            tuple(item["paths"]), item["success_rule"],
        )
        if any(model not in MODEL_NAMES for model in hypothesis.models):
            raise ValueError("hypothesis references unknown model")
        if hypothesis.metric not in metric_names:
            raise ValueError("hypothesis references unknown metric")
        hypotheses.append(hypothesis)
    hypotheses = tuple(hypotheses)
    if tuple(item.name for item in hypotheses) != (
        "H_REV", "H_PATH", "H_GRAPH", "E_TEACHER_GAP", "E_SLOT"
    ):
        raise ValueError("hypothesis registry does not match frozen PRE-15 registry")
    primary = [item for item in hypotheses if item.kind == "primary"]
    if len(primary) != 1 or primary[0].name != "H_REV":
        raise ValueError("H_REV must be the single primary hypothesis")
    hypothesis_by_name = {item.name: item for item in hypotheses}
    if (
        hypothesis_by_name["H_REV"].models
        != ("incremental_full_k4", "incremental_no_revision_k4")
        or hypothesis_by_name["H_REV"].metric != "oracle_revision_mean_delta_rmse"
        or hypothesis_by_name["H_REV"].direction != "lower"
        or hypothesis_by_name["H_PATH"].models
        != ("incremental_full_k4", "incremental_no_path_k4")
        or hypothesis_by_name["H_PATH"].metric != "final_cross_path_mean_rmse"
        or hypothesis_by_name["H_PATH"].kind != "supportive"
    ):
        raise ValueError("confirmatory/supportive hypothesis definitions are not frozen")

    aggregation = _keys(
        payload["aggregation"],
        {
            "analysis_unit", "revision_event_aggregation", "repetition_aggregation",
            "path_macro_aggregation", "component_aggregation", "strata_reporting",
            "primary_endpoint", "primary_paths", "pseudo_replication_units",
        },
        "aggregation",
    )
    if aggregation["analysis_unit"] != "generated_component":
        raise ValueError("generated component must be the analysis unit")
    if aggregation != {
        "analysis_unit": "generated_component",
        "revision_event_aggregation": "mean_valid_events_within_component_path",
        "repetition_aggregation": "mean_within_component_model_path",
        "path_macro_aggregation": "equal_weight_required_paths_within_component",
        "component_aggregation": "equal_weight_test_components",
        "strata_reporting": True,
        "primary_endpoint": "oracle_revision_mean_delta_rmse",
        "primary_paths": ["topological", "reverse_topological"],
        "pseudo_replication_units": [
            "atoms", "coordinates", "events", "revision_entries",
        ],
    }:
        raise ValueError("aggregation hierarchy does not match frozen PRE-15 rules")
    bootstrap = _keys(
        payload["bootstrap"],
        {"resamples", "confidence_level", "method", "unit", "seed_namespace"},
        "bootstrap",
    )
    if (
        bootstrap["resamples"] != 5000 or bootstrap["confidence_level"] != 0.95
        or bootstrap["method"] != "percentile_paired_component"
        or bootstrap["unit"] != "generated_component"
        or bootstrap["seed_namespace"] != "pre15.bootstrap"
    ):
        raise ValueError("bootstrap convention is not frozen PRE-15")
    validation_policy = _keys(
        payload["validation_policy"],
        {
            "non_finite_checks_permitted",
            "catastrophic_failure_checks_permitted",
            "domain_path_support_checks_permitted",
            "separate_metric_reporting_required",
            "model_selection_permitted", "hyperparameter_search_permitted",
            "configuration_changes_permitted",
            "future_change_requires_new_protocol_version",
        },
        "validation policy",
    )
    expected_validation_policy = {
        "non_finite_checks_permitted": True,
        "catastrophic_failure_checks_permitted": True,
        "domain_path_support_checks_permitted": True,
        "separate_metric_reporting_required": True,
        "model_selection_permitted": False,
        "hyperparameter_search_permitted": False,
        "configuration_changes_permitted": False,
        "future_change_requires_new_protocol_version": True,
    }
    if validation_policy != expected_validation_policy:
        raise ValueError("validation policy does not match frozen PRE-15")
    safety = _keys(
        payload["safety"],
        {
            "synthetic_vectors_only", "text_data_used", "latent_truth_used_for_training",
            "oracle_used_only_as_supervision_or_evaluation",
            "teacher_predictions_used_as_training_targets",
            "test_components_used_for_training",
            "validation_components_used_for_training",
            "incremental_model_received_full_snapshot", "incremental_retrieval_used",
            "incremental_retrieval_budget",
            "raw_history_retained_by_incremental_model", "future_information_used",
            "branch_ids_used_as_model_features",
            "generator_only_edge_types_used_as_model_features",
            "node_id_embeddings_used", "gpu_used",
        },
        "safety",
    )
    expected_safety = {
        "synthetic_vectors_only": True, "text_data_used": False,
        "latent_truth_used_for_training": False,
        "oracle_used_only_as_supervision_or_evaluation": True,
        "teacher_predictions_used_as_training_targets": False,
        "test_components_used_for_training": False,
        "validation_components_used_for_training": False,
        "incremental_model_received_full_snapshot": False,
        "incremental_retrieval_used": False, "incremental_retrieval_budget": 0,
        "raw_history_retained_by_incremental_model": False,
        "future_information_used": False,
        "branch_ids_used_as_model_features": False,
        "generator_only_edge_types_used_as_model_features": False,
        "node_id_embeddings_used": False, "gpu_used": False,
    }
    if safety != expected_safety:
        raise ValueError("PRE-15 safety declarations must match exactly")

    configuration_digest = canonical_digest(payload)
    referenced = {
        model.name: {
            "model": model.model_digest,
            "training": None if model.training is None else model.training.digest,
        }
        for model in models
    }
    protocol_digest = canonical_digest({
        "protocol_version": PROTOCOL_VERSION,
        "configuration": payload,
        "source_fingerprint": source_fingerprint,
        "referenced_config_digests": referenced,
        "metric_registry": [asdict(item) for item in metrics],
        "hypothesis_registry": [asdict(item) for item in hypotheses],
    })
    return ExperimentProtocol(
        PROTOCOL_NAME, PROTOCOL_VERSION, profile, master_seed, repetitions,
        payload["scientific_claim_permitted"], strata, splits, paths, models,
        metrics, hypotheses, aggregation, bootstrap, validation_policy, safety,
        payload,
        configuration_digest, source_fingerprint, protocol_digest,
        derive_content_id("protocol", protocol_digest),
    )


def load_experiment_protocol(
    config_path: Path,
    *,
    source_root: Path = Path("."),
) -> ExperimentProtocol:
    if not isinstance(config_path, Path):
        raise TypeError("config_path must be Path")
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid protocol JSON") from exc
    root = source_root.resolve()
    source_files = (
        Path("pyproject.toml"),
        *(
            path.relative_to(root)
            for path in sorted(root.joinpath("src").rglob("*.py"))
        ),
    )
    source = fingerprint_source(root, source_files)
    return _parse_config(payload, source)


def _component_records(protocol: ExperimentProtocol) -> tuple[dict[str, object], ...]:
    records = []
    for split in protocol.splits:
        for stratum_name, count in split.counts_by_stratum:
            stratum = next(item for item in protocol.strata if item.name == stratum_name)
            for index in range(count):
                namespace = f"pre15.component.{split.name}.{stratum.name}"
                seed = derive_seed(protocol.master_seed, namespace, index)
                identity_inputs = {
                    "protocol_id": protocol.protocol_id, "split": split.name,
                    "stratum": stratum.name, "component_index": index,
                    "component_seed": seed, "node_count": stratum.node_count,
                    "cross_branch_edge_count": stratum.cross_branch_edge_count,
                }
                component_id = derive_content_id("pre15-component", identity_inputs)
                random_seeds = {
                    f"random_{random_index}": derive_seed(
                        protocol.master_seed,
                        f"pre15.path.random.{component_id}",
                        random_index,
                    )
                    for random_index in (0, 1)
                }
                records.append({
                    "component_id": component_id, "split": split.name,
                    "stratum": stratum.name, "component_index": index,
                    "component_seed": seed,
                    "expected_sample_identity": derive_content_id(
                        "pre15-sample", identity_inputs
                    ),
                    "random_path_seeds": random_seeds,
                    "identity_inputs": identity_inputs,
                })
    return tuple(sorted(
        records, key=lambda item: (
            SPLITS.index(item["split"]), item["stratum"], item["component_index"]
        )
    ))


def _run(protocol: ExperimentProtocol, **fields: object) -> ExperimentRunSpec:
    identity = {
        "protocol_id": protocol.protocol_id,
        **fields,
    }
    return ExperimentRunSpec(
        derive_content_id("pre15-run", identity), protocol.protocol_id,
        protocol.profile, fields["role"], fields.get("split"),
        fields.get("stratum"), fields.get("component_index"),
        fields.get("component_seed"), fields.get("component_id"),
        fields.get("path"), fields.get("model"),
        fields.get("model_repetition"),
        tuple(fields.get("model_repetitions", ())),
        fields.get("model_initialization_seed"),
        tuple(fields.get("model_initialization_seeds", ())),
        fields.get("training_seed"),
        tuple(fields.get("training_seeds", ())),
        tuple(fields.get("slot_budgets", ())),
        tuple(fields.get("dependencies", ())),
        tuple(fields.get("expected_metrics", ())), SAFETY_PROFILE,
    )


def _run_payload(run: ExperimentRunSpec) -> dict[str, object]:
    return asdict(run)


def compile_experiment_plan(protocol: ExperimentProtocol) -> ExperimentPlan:
    if not isinstance(protocol, ExperimentProtocol):
        raise TypeError("protocol must be ExperimentProtocol")
    components = _component_records(protocol)
    component_seeds = [item["component_seed"] for item in components]
    sample_identities = [item["expected_sample_identity"] for item in components]
    if (
        len(set(component_seeds)) != len(component_seeds)
        or len(set(sample_identities)) != len(sample_identities)
    ):
        raise ValueError("component seeds and sample identities must be disjoint")
    runs = []
    generation_by_component = {}
    for component in components:
        run = _run(
            protocol, role="component_generation", split=component["split"],
            stratum=component["stratum"], component_index=component["component_index"],
            component_seed=component["component_seed"],
            component_id=component["component_id"], path=None, model=None,
            model_repetition=None, model_initialization_seed=None,
            training_seed=None, dependencies=(), expected_metrics=(),
        )
        runs.append(run)
        generation_by_component[component["component_id"]] = run.run_id

    train_components = tuple(
        component for component in components if component["split"] == "train"
    )
    learned_training = {}
    for model_name in LEARNED_MODELS:
        for repetition in range(protocol.learned_model_repetitions):
            initialization_seed = derive_seed(
                protocol.master_seed,
                f"pre15.model_initialization.{model_name}",
                repetition,
            )
            training_seed = derive_seed(
                protocol.master_seed, f"pre15.training.{model_name}", repetition
            )
            run = _run(
                protocol, role="model_training", split="train", stratum="all",
                component_index=None, component_seed=None, component_id=None,
                path="training_pair", model=model_name,
                model_repetition=repetition,
                model_repetitions=(repetition,),
                model_initialization_seed=initialization_seed,
                model_initialization_seeds=(initialization_seed,),
                training_seed=training_seed,
                training_seeds=(training_seed,),
                dependencies=tuple(
                    generation_by_component[item["component_id"]]
                    for item in train_components
                ),
                expected_metrics=(),
            )
            runs.append(run)
            learned_training[(model_name, repetition)] = run.run_id

    evaluation_runs = []
    evaluation_components = tuple(
        component for component in components
        if component["split"] in ("validation", "test")
    )
    for component in evaluation_components:
        generation = generation_by_component[component["component_id"]]
        for model_name in BASELINE_MODELS:
            run = _run(
                protocol, role="deterministic_baseline", split=component["split"],
                stratum=component["stratum"],
                component_index=component["component_index"],
                component_seed=component["component_seed"],
                component_id=component["component_id"], path="evaluation_all",
                model=model_name, model_repetition=None,
                model_initialization_seed=None, training_seed=None,
                dependencies=(generation,), expected_metrics=("metric_registry",),
            )
            runs.append(run)
            evaluation_runs.append(run)
        for model_name in LEARNED_MODELS:
            repetitions = tuple(range(protocol.learned_model_repetitions))
            initialization_seeds = tuple(
                derive_seed(
                    protocol.master_seed,
                    f"pre15.model_initialization.{model_name}",
                    repetition,
                )
                for repetition in repetitions
            )
            training_seeds = tuple(
                derive_seed(
                    protocol.master_seed,
                    f"pre15.training.{model_name}",
                    repetition,
                )
                for repetition in repetitions
            )
            run = _run(
                protocol, role="model_evaluation", split=component["split"],
                stratum=component["stratum"],
                component_index=component["component_index"],
                component_seed=component["component_seed"],
                component_id=component["component_id"], path="evaluation_all",
                model=model_name, model_repetition=None,
                model_repetitions=repetitions,
                model_initialization_seed=None,
                model_initialization_seeds=initialization_seeds,
                training_seed=None, training_seeds=training_seeds,
                dependencies=(
                    generation,
                    *(learned_training[(model_name, repetition)]
                      for repetition in repetitions),
                ),
                expected_metrics=("metric_registry",),
            )
            runs.append(run)
            evaluation_runs.append(run)

    slot_runs = []
    for component in (item for item in components if item["split"] == "test"):
        repetitions = tuple(range(protocol.learned_model_repetitions))
        initialization_seeds = tuple(
            derive_seed(
                protocol.master_seed,
                "pre15.model_initialization.incremental_full_k4", repetition,
            )
            for repetition in repetitions
        )
        training_seeds = tuple(
            derive_seed(
                protocol.master_seed,
                "pre15.training.incremental_full_k4", repetition,
            )
            for repetition in repetitions
        )
        run = _run(
            protocol, role="slot_budget_probe", split="test",
            stratum=component["stratum"],
            component_index=component["component_index"],
            component_seed=component["component_seed"],
            component_id=component["component_id"], path="evaluation_all",
            model="incremental_full_k4", model_repetition=None,
            model_repetitions=repetitions,
            model_initialization_seed=None,
            model_initialization_seeds=initialization_seeds,
            training_seed=None, training_seeds=training_seeds,
            slot_budgets=(1, 4, 8),
            dependencies=(
                generation_by_component[component["component_id"]],
                *(learned_training[("incremental_full_k4", repetition)]
                  for repetition in repetitions),
            ),
            expected_metrics=("slot_probe_metric_registry",),
        )
        runs.append(run)
        slot_runs.append(run)

    for hypothesis in protocol.hypotheses:
        dependencies = tuple(
            run.run_id for run in evaluation_runs
            if run.split == "test" and (
                not hypothesis.models or run.model in hypothesis.models
            )
        )
        if hypothesis.name == "E_SLOT":
            dependencies = tuple(run.run_id for run in slot_runs)
        runs.append(_run(
            protocol, role="aggregation", split="test", stratum="all",
            component_index=None, component_seed=None, component_id=None,
            path=None, model=hypothesis.name, model_repetition=None,
            model_initialization_seed=None, training_seed=derive_seed(
                protocol.master_seed, "pre15.bootstrap",
                protocol.hypotheses.index(hypothesis),
            ),
            dependencies=dependencies, expected_metrics=(hypothesis.metric,),
        ))

    runs = tuple(runs)
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError("compiled run IDs are not unique")
    known = {run.run_id for run in runs}
    if any(dependency not in known for run in runs for dependency in run.dependencies):
        raise ValueError("compiled plan contains an unknown dependency")
    initialization_seeds = {
        seed for run in runs for seed in run.model_initialization_seeds
    }
    training_seeds = {seed for run in runs for seed in run.training_seeds}
    if (
        initialization_seeds & training_seeds
        or initialization_seeds & set(component_seeds)
        or training_seeds & set(component_seeds)
    ):
        raise ValueError("component, initialization, and training seeds must be disjoint")
    role_counts = {
        role: sum(run.role == role for run in runs)
        for role in (
            "component_generation", "model_training", "model_evaluation",
            "deterministic_baseline", "slot_budget_probe", "aggregation",
        )
    }
    split_counts = {
        split.name: split.component_count for split in protocol.splits
    }
    stratum_counts = {
        split.name: dict(split.counts_by_stratum) for split in protocol.splits
    }
    payload = {
        "protocol": {
            "protocol_name": protocol.protocol_name,
            "protocol_version": protocol.protocol_version,
            "protocol_id": protocol.protocol_id,
            "protocol_digest": protocol.protocol_digest,
            "configuration_digest": protocol.configuration_digest,
            "source_fingerprint": protocol.source_fingerprint,
            "profile": protocol.profile,
            "master_seed": protocol.master_seed,
            "creation_independent": True,
        },
        "dataset": {
            "splits": [asdict(item) for item in protocol.splits],
            "strata": [asdict(item) for item in protocol.strata],
            "components": list(components),
        },
        "paths": {item.name: asdict(item) for item in protocol.paths},
        "models": {
            item.name: {
                "family": item.family, "learned": item.learned,
                "input_contract": item.input_contract,
                "retrieval_budget": item.retrieval_budget,
                "model_config": dict(item.model_settings),
                "model_config_digest": item.model_digest,
                "training_config": (
                    None if item.training is None else dict(item.training.settings)
                ),
                "training_config_digest": (
                    None if item.training is None else item.training.digest
                ),
                "training_paths": list(item.training_paths),
                "primary": item.primary,
                "exploratory_slot_budgets": list(item.exploratory_slot_budgets),
            }
            for item in protocol.models
        },
        "metrics": {item.name: asdict(item) for item in protocol.metrics},
        "hypotheses": {item.name: asdict(item) for item in protocol.hypotheses},
        "aggregation": {
            **protocol.aggregation, "bootstrap": protocol.bootstrap,
        },
        "validation_policy": protocol.validation_policy,
        "run_summary": {
            "total_component_count": len(components),
            "components_per_split": split_counts,
            "components_per_split_and_stratum": stratum_counts,
            "learned_training_task_count": role_counts["model_training"],
            "evaluation_task_count": role_counts["model_evaluation"],
            "deterministic_baseline_task_count": role_counts["deterministic_baseline"],
            "slot_probe_task_count": role_counts["slot_budget_probe"],
            "aggregation_task_count": role_counts["aggregation"],
            "component_generation_task_count": role_counts["component_generation"],
            "total_run_spec_count": len(runs),
        },
        "runs": [_run_payload(run) for run in runs],
        "safety": protocol.safety,
    }
    return ExperimentPlan(protocol, components, runs, payload)


def build_experiment_plan(
    config_path: Path,
    *,
    source_root: Path = Path("."),
) -> ExperimentPlan:
    return compile_experiment_plan(
        load_experiment_protocol(config_path, source_root=source_root)
    )


def canonical_plan_json(plan: ExperimentPlan) -> str:
    if not isinstance(plan, ExperimentPlan):
        raise TypeError("plan must be ExperimentPlan")
    return json.dumps(
        plan.payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )


__all__ = [
    "PROTOCOL_NAME", "PROTOCOL_VERSION", "SAFETY_PROFILE",
    "DatasetSplitSpec", "ExperimentPlan", "ExperimentProtocol",
    "ExperimentRunSpec", "GeneratorStratumSpec", "HypothesisSpec",
    "MetricSpec", "ModelSpec", "PathSpec", "TrainingSpec",
    "build_experiment_plan", "canonical_plan_json", "compile_experiment_plan",
    "load_experiment_protocol",
]
