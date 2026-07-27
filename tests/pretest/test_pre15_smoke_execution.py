from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import unittest

import torch

from experiments_lab.pretest.experiments.protocol import (
    BASELINE_MODELS, LEARNED_MODELS, build_experiment_plan,
)
from experiments_lab.pretest.experiments.smoke_executor import (
    SmokeExecution, SmokeExecutionSummary, _COMPLETED, _DEFERRED,
    _MAX_ARTIFACT_BYTES, _NON_AGGREGATION_ROLES, _TrainedBundle,
    _build_component, _evaluate_model_task, _execution_summary,
    _make_task_result, _safety, _slot_probe,
    canonical_smoke_execution_json, execute_pre15_smoke,
    validate_pre15_smoke_plan,
)
from experiments_lab.pretest.models import (
    IncrementalGraphConfig, initialize_incremental_graph_model,
)
from experiments_lab.pretest.reproducibility import canonical_digest


ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs/pretest/pre15_smoke.json"
CONFIRMATORY = ROOT / "configs/pretest/pre15_confirmatory.json"


class Pre15SmokeExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = build_experiment_plan(SMOKE, source_root=ROOT)
        cls.order = validate_pre15_smoke_plan(cls.plan)
        cls.by_id = {run.run_id: run for run in cls.plan.runs}
        cls.component_run = min(
            (
                run for run in cls.plan.runs
                if run.role == "component_generation"
                and run.stratum == "n08_tree_only"
            ),
            key=lambda run: run.run_id,
        )
        cls.component = _build_component(cls.plan, cls.component_run)

    def test_confirmatory_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            execute_pre15_smoke(CONFIRMATORY)

    def test_smoke_plan_is_accepted(self) -> None:
        self.assertEqual(len(self.order), len(self.plan.runs))
        self.assertEqual(self.plan.protocol.profile, "smoke")
        self.assertFalse(self.plan.protocol.scientific_claim_permitted)

    def test_unknown_run_kind_is_rejected(self) -> None:
        changed = replace(self.plan.runs[0], role="unknown")
        plan = replace(self.plan, runs=(changed, *self.plan.runs[1:]))
        with self.assertRaisesRegex(ValueError, "unknown"):
            validate_pre15_smoke_plan(plan)

    def test_missing_dependency_is_rejected(self) -> None:
        changed = replace(
            self.plan.runs[0], dependencies=("missing-run-id",)
        )
        plan = replace(self.plan, runs=(changed, *self.plan.runs[1:]))
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_pre15_smoke_plan(plan)

    def test_dependency_cycle_is_rejected(self) -> None:
        left, right = [
            run for run in self.plan.runs if run.role == "component_generation"
        ][:2]
        replacements = {
            left.run_id: replace(left, dependencies=(right.run_id,)),
            right.run_id: replace(right, dependencies=(left.run_id,)),
        }
        plan = replace(
            self.plan,
            runs=tuple(replacements.get(run.run_id, run) for run in self.plan.runs),
        )
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate_pre15_smoke_plan(plan)

    def test_ready_tasks_use_canonical_run_id_ordering(self) -> None:
        remaining = {run.run_id for run in self.plan.runs}
        completed = set()
        expected = []
        while remaining:
            ready = sorted(
                run_id for run_id in remaining
                if set(self.by_id[run_id].dependencies) <= completed
            )
            expected.append(ready[0])
            completed.add(ready[0])
            remaining.remove(ready[0])
        self.assertEqual([run.run_id for run in self.order], expected)

    def test_every_non_aggregation_kind_has_an_executor(self) -> None:
        self.assertEqual(
            {run.role for run in self.plan.runs if run.role != "aggregation"},
            _NON_AGGREGATION_ROLES,
        )

    def test_aggregation_tasks_are_deferred(self) -> None:
        run = next(run for run in self.plan.runs if run.role == "aggregation")
        result = _make_task_result(
            run, status=_DEFERRED,
            payload={"reason": "PRE15B2_AGGREGATION_ONLY", "metric_record_count": 0},
        )
        self.assertEqual(result.status, "DEFERRED_TO_PRE15B2")

    def test_component_generation_matches_planned_stratum(self) -> None:
        payload = self.component.result_payload
        self.assertEqual(payload["node_count"], 8)
        self.assertEqual(payload["cross_relation_count"], 0)
        self.assertEqual(payload["stratum"], "n08_tree_only")

    def test_all_component_paths_reach_identical_final_content(self) -> None:
        identities = {
            canonical_digest({
                "materialized": tuple(
                    str(node.node_id)
                    for node in replay.final_snapshot.materialized_nodes
                ),
                "edges": tuple(
                    (str(edge.parent_id), str(edge.child_id))
                    for edge in replay.final_snapshot.observed_edges
                ),
            })
            for replay in self.component.replays.values()
        }
        self.assertEqual(len(identities), 1)
        self.assertEqual(
            set(self.component.replays),
            {"topological", "reverse_topological", "random_0", "random_1"},
        )

    def test_train_components_are_only_training_dependencies(self) -> None:
        for run in self.plan.runs:
            if run.role == "model_training":
                self.assertEqual(
                    {self.by_id[item].split for item in run.dependencies},
                    {"train"},
                )
                self.assertEqual(len(run.dependencies), 6)

    def test_validation_and_test_never_enter_training(self) -> None:
        training = {
            dependency for run in self.plan.runs if run.role == "model_training"
            for dependency in run.dependencies
        }
        forbidden = {
            run.run_id for run in self.plan.runs
            if run.role == "component_generation"
            and run.split in {"validation", "test"}
        }
        self.assertFalse(training & forbidden)

    def test_learned_dispatch_resolves_all_five_models(self) -> None:
        self.assertEqual(
            {
                run.model for run in self.plan.runs
                if run.role == "model_training"
            },
            set(LEARNED_MODELS),
        )

    def test_incremental_ablations_change_only_authorized_weight(self) -> None:
        models = {model.name: model for model in self.plan.protocol.models}
        full = dict(models["incremental_full_k4"].training.settings)
        no_revision = dict(
            models["incremental_no_revision_k4"].training.settings
        )
        no_path = dict(models["incremental_no_path_k4"].training.settings)
        self.assertEqual(
            {key for key in full if full[key] != no_revision[key]},
            {"revision_weight"},
        )
        self.assertEqual(
            {key for key in full if full[key] != no_path[key]},
            {"path_weight"},
        )

    def test_baseline_dispatch_resolves_all_six_models(self) -> None:
        self.assertEqual(
            {
                run.model for run in self.plan.runs
                if run.role == "deterministic_baseline"
            },
            set(BASELINE_MODELS),
        )

    def test_one_training_dependency_is_reused_by_evaluations(self) -> None:
        training = next(
            run for run in self.plan.runs
            if run.role == "model_training" and run.model == "gru_non_graph"
        )
        consumers = [
            run for run in self.plan.runs
            if run.role == "model_evaluation"
            and run.model == "gru_non_graph"
            and training.run_id in run.dependencies
        ]
        self.assertEqual(len(consumers), 7)

    def test_slot_probes_reuse_primary_model_digest(self) -> None:
        run = next(
            run for run in self.plan.runs
            if run.role == "slot_budget_probe"
            and run.component_id == self.component_run.component_id
        ) if any(
            run.role == "slot_budget_probe"
            and run.component_id == self.component_run.component_id
            for run in self.plan.runs
        ) else next(
            run for run in self.plan.runs if run.role == "slot_budget_probe"
        )
        component_run_id = next(
            dependency for dependency in run.dependencies
            if self.by_id[dependency].role == "component_generation"
        )
        component = _build_component(self.plan, self.by_id[component_run_id])
        model = initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=123, repetition_index=0
        )
        trained = _TrainedBundle(
            "incremental_full_k4", model, "same-model-digest", "training-run"
        )
        payload = _slot_probe(run, component, trained)
        self.assertEqual(
            {
                item["source_model_digest"]
                for item in payload["slot_budgets"].values()
            },
            {"same-model-digest"},
        )

    def test_required_metrics_are_finite_or_unavailable(self) -> None:
        run = next(
            run for run in self.plan.runs
            if run.role == "deterministic_baseline"
            and run.component_id == self.component_run.component_id
            and run.model == "independent_gaussian"
        )
        payload = _evaluate_model_task(
            self.plan, run, self.component, trained=None
        )
        encoded = json.dumps(payload, allow_nan=False)
        self.assertNotIn("NaN", encoded)
        self.assertNotIn("Infinity", encoded)
        for path in payload["paths"].values():
            self.assertIsInstance(path["state"]["gaussian_nll"], float)
            self.assertEqual(
                set(path["state"]["marginal_coverage"]),
                {"0.5", "0.9", "0.95"},
            )

    def test_task_result_ids_and_digests_are_deterministic(self) -> None:
        first = _make_task_result(
            self.component_run, status=_COMPLETED,
            payload=self.component.result_payload,
        )
        second_bundle = _build_component(self.plan, self.component_run)
        second = _make_task_result(
            self.component_run, status=_COMPLETED,
            payload=second_bundle.result_payload,
        )
        self.assertEqual(first.run_id, second.run_id)
        self.assertEqual(first.task_result_digest, second.task_result_digest)

    def test_repeated_small_execution_bytes_are_identical(self) -> None:
        first = json.dumps(
            self.component.result_payload, sort_keys=True, separators=(",", ":")
        )
        second = json.dumps(
            _build_component(self.plan, self.component_run).result_payload,
            sort_keys=True, separators=(",", ":"),
        )
        self.assertEqual(first.encode(), second.encode())

    def test_no_latent_truth_enters_component_payload(self) -> None:
        encoded = json.dumps(self.component.result_payload, sort_keys=True)
        self.assertNotIn("latent", encoded)
        self.assertNotIn("observation", encoded)

    def test_no_model_parameters_enter_evaluation_payload(self) -> None:
        run = next(
            run for run in self.plan.runs
            if run.role == "deterministic_baseline"
            and run.component_id == self.component_run.component_id
        )
        encoded = json.dumps(
            _evaluate_model_task(self.plan, run, self.component, None),
            sort_keys=True,
        )
        self.assertNotIn("state_dict", encoded)
        self.assertNotIn("parameters", encoded)
        self.assertNotIn("slot_vectors", encoded)

    def test_safety_declarations_are_complete(self) -> None:
        safety = _safety()
        self.assertEqual(len(safety), 19)
        self.assertEqual(safety["profile"], "smoke")
        self.assertFalse(safety["scientific_claim_permitted"])
        self.assertFalse(safety["gpu_used"])
        self.assertEqual(safety["device"], "cpu")
        self.assertEqual(safety["incremental_retrieval_budget"], 0)

    def test_no_hypothesis_or_bootstrap_computation_occurs(self) -> None:
        result = _make_task_result(
            self.component_run, status=_COMPLETED,
            payload=self.component.result_payload,
        )
        encoded = json.dumps(result.to_payload(), sort_keys=True)
        self.assertNotIn("confidence_interval", encoded)
        self.assertNotIn("hypothesis_decision", encoded)
        self.assertNotIn("bootstrap_resamples", encoded)

    def test_summary_counts_are_derived_from_result_records(self) -> None:
        completed = _make_task_result(
            self.component_run, status=_COMPLETED,
            payload=self.component.result_payload,
        )
        aggregation = next(
            run for run in self.plan.runs if run.role == "aggregation"
        )
        deferred = _make_task_result(
            aggregation, status=_DEFERRED,
            payload={"reason": "PRE15B2_AGGREGATION_ONLY", "metric_record_count": 0},
        )
        summary = _execution_summary(self.plan, (completed, deferred))
        self.assertEqual(summary.completed_component_tasks, 1)
        self.assertEqual(summary.deferred_aggregation_tasks, 1)
        self.assertGreater(summary.unexpected_or_unexecuted_task_count, 0)

    def test_all_planned_non_aggregation_roles_are_present(self) -> None:
        counts = Counter(run.role for run in self.plan.runs)
        self.assertEqual(counts["component_generation"], 13)
        self.assertEqual(counts["model_training"], 5)
        self.assertEqual(counts["model_evaluation"], 35)
        self.assertEqual(counts["deterministic_baseline"], 42)
        self.assertEqual(counts["slot_budget_probe"], 6)
        self.assertEqual(counts["aggregation"], 5)

    def test_cpu_only_torch_build(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        self.assertFalse(_safety()["gpu_used"])

    def test_artifact_size_guard_rejects_oversized_output(self) -> None:
        summary = SmokeExecutionSummary(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        )
        base = {
            "protocol": {}, "plan": {},
            "execution_summary": summary, "task_results": (),
            "safety": _safety(), "limitations": {},
        }
        execution = SmokeExecution(
            {}, {}, summary, (), _safety(), {}, "execution-test"
        )
        with self.assertRaisesRegex(ValueError, "size"):
            canonical_smoke_execution_json(execution, max_bytes=1)
        self.assertLess(_MAX_ARTIFACT_BYTES, 5_000_001)


if __name__ == "__main__":
    unittest.main()
