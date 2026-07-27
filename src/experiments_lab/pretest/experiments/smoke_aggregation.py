"""Deterministic, model-free aggregation for the frozen PRE-15 smoke ledger."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil, floor, isfinite
from pathlib import Path
import random
from statistics import median
from typing import Any, Callable, Mapping

from experiments_lab.pretest.reproducibility import canonical_digest, derive_seed
from experiments_lab.pretest.reproducibility.json import canonical_json
from .protocol import ExperimentPlan
from .teacher_gap_supplement import (
    _FROZEN_PLAN_ID, _FROZEN_PROTOCOL_ID, _validate_source,
    load_teacher_gap_supplement,
)

_PATHS = ("topological", "reverse_topological", "random_0", "random_1")
_PRIMARY = ("topological", "reverse_topological")
_AGG = {
    "H_REV": "pre15-run-06131921cb1f8cb726b77cce",
    "E_SLOT": "pre15-run-65a5a6304e9da113879719bf",
    "H_GRAPH": "pre15-run-add47eaa473dae3a39225586",
    "E_TEACHER_GAP": "pre15-run-97206fa7d8e3acdd5b2b5a6a",
    "H_PATH": "pre15-run-f4c5152bc7f445d4b50bedb2",
}
_RAW_SHA = "9260d9052b9b5fdd0b860fec97424c16d9de7d59ba6c6b57ce2ff006dc27c811"


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise ValueError(f"{label} must be a finite numeric value")
    return float(value)


def _mean(values: list[float], label: str = "values") -> float:
    if not values:
        raise ValueError(f"{label} is empty")
    return sum(values) / len(values)


def _metric(value: object, label: str) -> float:
    if isinstance(value, dict):
        if set(value) != {"available", "reason"} or value["available"] is not False or not isinstance(value["reason"], str):
            raise ValueError(f"malformed unavailable metric: {label}")
        raise ValueError(f"required metric unavailable: {value['reason']}")
    return _finite(value, label)


def _sha(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = floor(position), ceil(position)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def paired_bootstrap(deltas: list[float], *, seed: int, direction: str) -> dict[str, object]:
    if not deltas or direction not in {"lower_is_better", "higher_is_better"}:
        raise ValueError("invalid paired bootstrap input")
    rng = random.Random(seed)
    samples = [_mean([deltas[rng.randrange(len(deltas))] for _ in deltas]) for _ in range(5000)]
    favorable = (lambda value: value < 0.0) if direction == "lower_is_better" else (lambda value: value > 0.0)
    return {"component_count": len(deltas), "observed_mean_paired_difference": _mean(deltas),
            "median_paired_difference": float(median(deltas)), "bootstrap_mean": _mean(samples),
            "lower_percentile_bound": _percentile(samples, .025), "upper_percentile_bound": _percentile(samples, .975),
            "confidence_level": .95, "resample_count": 5000, "bootstrap_seed": seed,
            "metric_direction": direction, "favorable_proportion": _mean([1.0 if favorable(x) else 0.0 for x in samples])}


def _raw_selection(config_path: str, raw_path: str):
    selection = _validate_source(Path(config_path), Path(raw_path))
    if selection.plan.protocol.protocol_id != _FROZEN_PROTOCOL_ID:
        raise ValueError("frozen protocol or plan identity mismatch")
    if selection.source_sha256 != _RAW_SHA or _sha(raw_path) != _RAW_SHA:
        raise ValueError("raw ledger SHA-256 mismatch")
    return selection


def _eval_index(selection) -> dict[tuple[str, str], list[tuple[object, Mapping[str, object]]]]:
    indexed: dict[tuple[str, str], list[tuple[object, Mapping[str, object]]]] = {}
    for run in selection.plan.runs:
        if run.role not in {"model_evaluation", "deterministic_baseline"}:
            continue
        row = selection.raw_by_run_id[run.run_id]
        if row["status"] != "COMPLETED":
            raise ValueError("evaluation task not completed")
        indexed.setdefault((str(run.component_id), str(run.model)), []).append((run, row["payload"]))
    return indexed


def _component_meta(selection, split: str) -> dict[str, dict[str, object]]:
    result = {}
    for run in selection.plan.runs:
        if run.role == "component_generation" and run.split == split:
            payload = selection.raw_by_run_id[run.run_id]["payload"]
            result[str(run.component_id)] = {"component_id": run.component_id, "stratum": run.stratum,
                "node_count": payload["node_count"], "cross_relation_regime": run.stratum.split("/")[-1]}
    return result


def _path_values(index, component: str, model: str, extractor: Callable[[Mapping[str, object], str], float], paths: tuple[str, ...]) -> dict[str, float]:
    rows = index.get((component, model), [])
    if not rows:
        raise ValueError(f"missing evaluation {component}/{model}")
    result = {}
    for path in paths:
        result[path] = _mean([extractor(payload, path) for _, payload in rows], "repetition values")
    return result


def _state_mean(payload, path): return _metric(payload["paths"][path]["state"]["final_mean_rmse"], "final mean RMSE")
def _revision_mean(payload, path): return _metric(payload["paths"][path]["revision"]["mean_delta_rmse"], "revision mean RMSE")
def _path_convergence(payload, path):
    if path != "macro": raise ValueError("path convergence is not path-local")
    return _metric(payload["topological_reverse_path_convergence"]["final_mean_rmse"], "path convergence")


def _paired(selection, index, name: str, left: str, right: str, extractor, paths: tuple[str, ...], *, convergence: bool = False) -> dict[str, object]:
    meta = _component_meta(selection, "test")
    records = []
    for component in sorted(meta):
        if convergence:
            lv = _mean([_path_convergence(p, "macro") for _, p in index[(component, left)]])
            rv = _mean([_path_convergence(p, "macro") for _, p in index[(component, right)]])
            left_paths = right_paths = {"topological_reverse": lv if left == right else None}
        else:
            left_paths = _path_values(index, component, left, extractor, paths)
            right_paths = _path_values(index, component, right, extractor, paths)
            lv, rv = _mean(list(left_paths.values())), _mean(list(right_paths.values()))
        records.append({**meta[component], "left_model": left, "right_model": right,
                        "left_path_values": left_paths, "right_path_values": right_paths,
                        "left_value": lv, "right_value": rv, "paired_difference": lv-rv})
    deltas = [r["paired_difference"] for r in records]
    if name == "H_GRAPH":
        seed = derive_seed(selection.plan.protocol.master_seed, "pre15.bootstrap.h_graph", int(canonical_digest([left, right])[:12], 16))
    else:
        seed = derive_seed(selection.plan.protocol.master_seed, "pre15.bootstrap", list(_AGG).index(name))
    boot = paired_bootstrap(deltas, seed=seed, direction="lower_is_better")
    observed = boot["observed_mean_paired_difference"]
    diagnostic = "FAVORS_LEFT" if observed < 0 else "FAVORS_RIGHT" if observed > 0 else "NO_CLEAR_DIRECTION"
    strata = {s: {"left_mean": _mean([r["left_value"] for r in records if r["stratum"] == s]), "right_mean": _mean([r["right_value"] for r in records if r["stratum"] == s]), "paired_difference_mean": _mean([r["paired_difference"] for r in records if r["stratum"] == s])} for s in sorted({r["stratum"] for r in records})}
    return {"analysis_name": name, "left_model": left, "right_model": right, "metric_direction": "lower_is_better", "component_records": records,
            "left_component_mean": _mean([r["left_value"] for r in records]), "right_component_mean": _mean([r["right_value"] for r in records]),
            "paired_bootstrap": boot, "stratum_summary": strata, "diagnostic_direction": diagnostic,
            "diagnostic_ci_excludes_zero": bool(boot["upper_percentile_bound"] < 0 or boot["lower_percentile_bound"] > 0), "confirmatory_decision": "NOT_PERMITTED_FOR_SMOKE"}


def _teacher(supplement) -> dict[str, object]:
    records = [item.to_payload() for item in supplement.comparisons]
    metrics = ("final_mean_rmse", "final_covariance_rmse", "final_covariance_mae", "revision_mean_delta_rmse")
    output = {}
    for metric in metrics:
        values = {path: [float(r[metric]) for r in records if r["path_name"] == path] for path in _PATHS}
        component_macro = [_mean([float(r[metric]) for r in records if r["component_id"] == component and r["path_name"] in _PRIMARY]) for component in sorted({r["component_id"] for r in records})]
        output[metric] = {"overall_component_macro_mean": _mean(component_macro), "by_path": {p: _mean(v) for p,v in values.items()}, "minimum": min(x for v in values.values() for x in v), "maximum": max(x for v in values.values() for x in v), "contributing_record_count": len(records)}
    return {"metrics": output, "comparison_record_count": len(records), "comparison_ids_digest": canonical_digest(sorted(r["comparison_id"] for r in records)),
            "source_incremental_model_digest": records[0]["incremental_model_digest"], "source_teacher_model_digest": records[0]["teacher_model_digest"],
            "source_incremental_training_run_id": records[0]["incremental_training_run_id"], "source_teacher_training_run_id": records[0]["teacher_training_run_id"],
            "source_aggregation_run_id": records[0]["aggregation_run_id"], "oracle_is_primary_reference": True, "teacher_treated_as_ground_truth": False, "confirmatory_decision": "NOT_APPLICABLE_DESCRIPTIVE"}


def _slots(selection, index) -> dict[str, object]:
    rows = [selection.raw_by_run_id[r.run_id]["payload"] for r in selection.plan.runs if r.role == "slot_budget_probe" and r.split == "test"]
    result = {}
    source_digests, source_runs = set(), set()
    for k in ("1", "4", "8"):
        vals = [row["slot_budgets"][k] for row in rows]
        source_digests |= {v["source_model_digest"] for v in vals}; source_runs |= {row["source_training_run_id"] for row in rows}
        result[k] = {"topological_final_oracle_mean_rmse": _mean([_state_mean(v, "topological") for v in vals]), "reverse_final_oracle_mean_rmse": _mean([_state_mean(v, "reverse_topological") for v in vals]), "topological_reverse_macro_final_mean_rmse": _mean([_mean([_state_mean(v,p) for p in _PRIMARY]) for v in vals]), "final_cross_path_mean_rmse": _mean([_metric(v["topological_reverse_path_convergence"]["final_mean_rmse"], "slot convergence") for v in vals]), "final_cross_path_covariance_rmse": _mean([_metric(v["topological_reverse_path_convergence"]["final_covariance_rmse"], "slot convergence") for v in vals]), "revision_mean_delta_rmse": _mean([_mean([_revision_mean(v,p) for p in _PRIMARY]) for v in vals]), "slot_element_count": _mean([_metric(v["paths"]["topological"]["incremental_cost"]["slot_element_count"], "slot cost") for v in vals]), "peak_node_memory_element_count": _mean([_metric(v["paths"]["topological"]["incremental_cost"]["peak_node_memory_element_count"], "slot cost") for v in vals]), "total_event_token_count": _mean([_metric(v["paths"]["topological"]["incremental_cost"]["total_event_token_count"], "slot cost") for v in vals]), "total_touched_node_count": _mean([_metric(v["paths"]["topological"]["incremental_cost"]["total_touched_node_count"], "slot cost") for v in vals]), "total_queried_node_count": _mean([_metric(v["paths"]["topological"]["incremental_cost"]["total_queried_node_count"], "slot cost") for v in vals])}
    if len(source_digests) != 1 or len(source_runs) != 1: raise ValueError("slot probes do not reuse unchanged parameters")
    return {"by_slot_budget": result, "source_model_digest": next(iter(source_digests)), "source_training_run_id": next(iter(source_runs)), "capacity_claim_permitted": False, "winning_k_selected": False, "confirmatory_decision": "NOT_APPLICABLE_EXPLORATORY"}


def _descriptive(index, split: str, paths: tuple[str, ...]) -> dict[str, object]:
    records = []
    for (component, model), rows in sorted(index.items()):
        if rows[0][0].split != split: continue
        payloads = [p for _,p in rows]
        records.append({"model":model, "component_id":component, "state_final_mean_rmse": {p:_mean([_state_mean(x,p) for x in payloads]) for p in paths}, "revision_mean_delta_rmse": {p:_mean([_revision_mean(x,p) for x in payloads]) for p in paths}})
    return {"split":split, "paths":list(paths), "records":records}


def _task(run, payload):
    base = {"run_id":run.run_id, "run_kind":run.role, "analysis_name":run.model, "dependency_run_ids":list(run.dependencies), "status":"COMPLETED", "payload":payload}
    return {**base, "result_digest":canonical_digest(base)}


@dataclass(frozen=True)
class SmokeAggregation:
    payload: dict[str, object]
    def to_payload(self) -> dict[str, object]: return self.payload


def aggregate_pre15_smoke(*, config_path: str, raw_results_path: str, teacher_gap_supplement_path: str) -> SmokeAggregation:
    before_raw, before_sup = _sha(raw_results_path), _sha(teacher_gap_supplement_path)
    selection = _raw_selection(config_path, raw_results_path)
    supplement = load_teacher_gap_supplement(teacher_gap_supplement_path)
    if supplement.source["protocol_id"] != _FROZEN_PROTOCOL_ID or supplement.source["plan_id"] != _FROZEN_PLAN_ID or supplement.source["source_raw_results_sha256"] != before_raw: raise ValueError("teacher-gap supplement source mismatch")
    index = _eval_index(selection)
    hrev = _paired(selection,index,"H_REV","incremental_full_k4","incremental_no_revision_k4",_revision_mean,_PRIMARY)
    hpath = _paired(selection,index,"H_PATH","incremental_full_k4","incremental_no_path_k4",_state_mean,_PRIMARY,convergence=True)
    pairs = [("full_context_graph","gru_non_graph"),("full_context_graph","independent_gaussian"),("gru_non_graph","independent_gaussian")]
    hgraph = {"confirmatory_decision":"NOT_APPLICABLE_BENCHMARK","comparisons":[_paired(selection,index,"H_GRAPH",l,r,_state_mean,_PRIMARY) for l,r in pairs]}
    teacher, slots = _teacher(supplement), _slots(selection,index)
    validation, random_paths = _descriptive(index,"validation",_PRIMARY), _descriptive(index,"test",("random_0","random_1"))
    runs = {r.run_id:r for r in selection.plan.runs}; analysis = {"H_REV":hrev,"H_PATH":hpath,"H_GRAPH":hgraph,"E_TEACHER_GAP":teacher,"E_SLOT":slots}
    deferred = [r for r in runs.values() if r.role=="aggregation"]
    if {r.model for r in deferred} != set(_AGG) or len(deferred)!=5: raise ValueError("deferred aggregation mapping mismatch")
    task_results = [_task(runs[_AGG[name]], analysis[name]) for name in sorted(_AGG, key=lambda n:_AGG[n])]
    payload = {"protocol":{"protocol_id":_FROZEN_PROTOCOL_ID,"plan_id":_FROZEN_PLAN_ID,"protocol_name":"pre15-revision-validation","protocol_version":"pre15a-v1"}, "source":{"raw_results_sha256":before_raw,"teacher_gap_supplement_sha256":before_sup,"raw_task_count":106,"completed_raw_task_count":101,"deferred_raw_aggregation_count":5,"supplement_comparison_count":24}, "aggregation_summary":{"completed_aggregation_task_count":5,"primary_hypothesis_count":1,"supportive_hypothesis_count":1,"benchmark_comparison_count":3,"descriptive_analysis_count":4,"test_component_count":6,"validation_component_count":1,"stratum_count":6,"paired_bootstrap_execution_count":5,"bootstrap_resamples_per_execution":5000,"unavailable_metric_counts_by_reason":{},"unexpected_source_task_count":0,"missing_required_metric_count":0,"unconsumed_required_metric_record_count":0}, "hypotheses":{"H_REV":hrev,"H_PATH":hpath}, "benchmarks":{"H_GRAPH":hgraph}, "descriptive":{"E_TEACHER_GAP":teacher,"E_SLOT":slots,"validation":validation,"random_paths":random_paths}, "aggregation_task_results":task_results, "metric_availability":{"unavailable_counts_by_reason":{}}, "safety":_safety(), "limitations":_limitations()}
    if _sha(raw_results_path)!=before_raw or _sha(teacher_gap_supplement_path)!=before_sup: raise ValueError("source artifact modified during aggregation")
    text = canonical_json(payload)
    if len(text.encode()) >= 1_000_000: raise ValueError("aggregation artifact exceeds size limit")
    return SmokeAggregation(payload)


def _safety():
    return {"profile":"smoke","scientific_claim_permitted":False,"confirmatory_decision_permitted":False,"model_initialization_performed":False,"model_training_performed":False,"model_inference_performed":False,"generator_execution_performed":False,"oracle_execution_performed":False,"raw_results_modified":False,"teacher_gap_supplement_modified":False,"cross_model_metrics_reconstructed_from_oracle_distances":False,"synthetic_vectors_only":True,"text_data_used":False,"latent_truth_used_for_training":False,"teacher_predictions_used_as_training_targets":False,"test_components_used_for_training":False,"validation_components_used_for_training":False,"incremental_model_received_full_snapshot":False,"incremental_retrieval_used":False,"incremental_retrieval_budget":0,"future_information_used":False,"branch_ids_used_as_model_features":False,"generator_only_edge_types_used_as_model_features":False,"node_id_embeddings_used":False,"gpu_used":False,"device":"cpu"}
def _limitations():
    return {"smoke_profile_only":True,"test_component_count":6,"one_test_component_per_stratum":True,"learned_model_repetition_count":1,"bootstrap_intervals_pipeline_diagnostics_only":True,"no_confirmatory_decision":True,"no_generalization_claim":True,"no_model_selection_claim":True,"no_capacity_claim":True,"no_multiple_comparison_claim":True,"no_language_or_text_data":True,"no_confirmatory_results":True}
def canonical_smoke_aggregation_json(result: SmokeAggregation) -> str: return canonical_json(result.to_payload())
def smoke_aggregation_from_payload(payload: object) -> SmokeAggregation:
    if not isinstance(payload,dict) or set(payload)!={"protocol","source","aggregation_summary","hypotheses","benchmarks","descriptive","aggregation_task_results","metric_availability","safety","limitations"}: raise ValueError("invalid aggregation payload schema")
    if payload["protocol"].get("protocol_id")!=_FROZEN_PROTOCOL_ID or len(payload["aggregation_task_results"])!=5: raise ValueError("invalid aggregation identity")
    return SmokeAggregation(payload)
def load_smoke_aggregation(path: str|Path)->SmokeAggregation:
    return smoke_aggregation_from_payload(json.loads(Path(path).read_text()))

__all__=["SmokeAggregation","aggregate_pre15_smoke","canonical_smoke_aggregation_json","load_smoke_aggregation","paired_bootstrap","smoke_aggregation_from_payload"]
