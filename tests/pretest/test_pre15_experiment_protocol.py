from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments_lab.pretest.experiments.protocol import (
    BASELINE_MODELS,
    LEARNED_MODELS,
    MODEL_NAMES,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    build_experiment_plan,
    canonical_plan_json,
    compile_experiment_plan,
    load_experiment_protocol,
)
from experiments_lab.pretest.reproducibility import fingerprint_source


ROOT = Path(__file__).resolve().parents[2]
CONFIRMATORY = ROOT / "configs/pretest/pre15_confirmatory.json"
SMOKE = ROOT / "configs/pretest/pre15_smoke.json"


class Pre15ExperimentProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.confirmatory = load_experiment_protocol(CONFIRMATORY, source_root=ROOT)
        cls.smoke = load_experiment_protocol(SMOKE, source_root=ROOT)
        cls.plan = compile_experiment_plan(cls.confirmatory)
        cls.smoke_plan = compile_experiment_plan(cls.smoke)

    def _mutated_config(self, mutation) -> Path:
        payload = json.loads(CONFIRMATORY.read_text(encoding="utf-8"))
        mutation(payload)
        temporary = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        )
        with temporary:
            json.dump(payload, temporary)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return Path(temporary.name)

    def test_strict_protocol_identity_and_version(self) -> None:
        self.assertEqual(self.confirmatory.protocol_name, PROTOCOL_NAME)
        self.assertEqual(self.confirmatory.protocol_version, PROTOCOL_VERSION)
        self.assertTrue(self.confirmatory.protocol_id.startswith("protocol-"))
        self.assertEqual(len(self.confirmatory.protocol_digest), 64)

    def test_source_fingerprint_excludes_generated_bytecode(self) -> None:
        includes = (
            Path("pyproject.toml"),
            *(
                path.relative_to(ROOT)
                for path in sorted(ROOT.joinpath("src").rglob("*.py"))
            ),
        )
        self.assertEqual(
            self.confirmatory.source_fingerprint,
            fingerprint_source(ROOT, includes),
        )

    def test_unknown_top_level_fields_are_rejected(self) -> None:
        path = self._mutated_config(lambda payload: payload.update({"unknown": 1}))
        with self.assertRaises(ValueError):
            load_experiment_protocol(path, source_root=ROOT)

    def test_unknown_nested_fields_are_rejected(self) -> None:
        path = self._mutated_config(
            lambda payload: payload["strata"][0].update({"unknown": 1})
        )
        with self.assertRaises(ValueError):
            load_experiment_protocol(path, source_root=ROOT)

    def test_duplicate_json_fields_are_rejected(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        ) as temporary:
            temporary.write('{"schema_version":1,"schema_version":1}')
            path = Path(temporary.name)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaises(ValueError):
            load_experiment_protocol(path, source_root=ROOT)

    def test_confirmatory_split_counts_are_frozen(self) -> None:
        counts = {item.name: item.component_count for item in self.confirmatory.splits}
        self.assertEqual(counts, {"train": 24, "validation": 12, "test": 24})
        self.assertEqual(sum(counts.values()), 60)

    def test_confirmatory_splits_are_balanced_across_six_strata(self) -> None:
        expected = {"train": 4, "validation": 2, "test": 4}
        for split in self.confirmatory.splits:
            self.assertEqual(len(split.counts_by_stratum), 6)
            self.assertEqual(
                {count for _, count in split.counts_by_stratum},
                {expected[split.name]},
            )

    def test_imbalanced_confirmatory_split_is_rejected(self) -> None:
        def mutate(payload):
            payload["splits"][0]["counts_by_stratum"]["n08_tree_only"] = 3
            payload["splits"][0]["counts_by_stratum"]["n08_sparse_cross"] = 5
        with self.assertRaises(ValueError):
            load_experiment_protocol(
                self._mutated_config(mutate), source_root=ROOT
            )

    def test_component_seeds_are_disjoint_across_all_splits(self) -> None:
        seeds = [item["component_seed"] for item in self.plan.components]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_generated_sample_identities_are_disjoint(self) -> None:
        identities = [
            item["expected_sample_identity"] for item in self.plan.components
        ]
        self.assertEqual(len(identities), len(set(identities)))

    def test_component_identities_are_execution_order_independent(self) -> None:
        repeated = compile_experiment_plan(self.confirmatory)
        first = {
            (
                item["split"], item["stratum"], item["component_index"]
            ): item["component_id"]
            for item in self.plan.components
        }
        second = {
            (
                item["split"], item["stratum"], item["component_index"]
            ): item["component_id"]
            for item in reversed(repeated.components)
        }
        self.assertEqual(first, second)

    def test_exact_node_count_and_cross_relation_strata(self) -> None:
        self.assertEqual(
            {
                (
                    item.node_count, item.cross_relation_regime,
                    item.cross_branch_edge_count,
                )
                for item in self.confirmatory.strata
            },
            {
                (8, "tree_only", 0), (8, "sparse_cross", 1),
                (16, "tree_only", 0), (16, "sparse_cross", 1),
                (32, "tree_only", 0), (32, "sparse_cross", 1),
            },
        )

    def test_generator_regimes_map_to_public_configuration_fields(self) -> None:
        generator = self.confirmatory.validated_configuration["generator"]
        self.assertEqual(generator["topology_base"]["branch_count"], 2)
        self.assertEqual(generator["process"]["latent_dim"], 2)
        self.assertEqual(
            {
                item.cross_relation_regime: item.cross_branch_edge_count
                for item in self.confirmatory.strata
            },
            {"tree_only": 0, "sparse_cross": 1},
        )

    def test_random_path_seeds_are_deterministic_and_separate(self) -> None:
        repeated = compile_experiment_plan(self.confirmatory)
        first = {
            item["component_id"]: item["random_path_seeds"]
            for item in self.plan.components
        }
        second = {
            item["component_id"]: item["random_path_seeds"]
            for item in repeated.components
        }
        self.assertEqual(first, second)
        self.assertTrue(all(
            seeds["random_0"] != seeds["random_1"] for seeds in first.values()
        ))

    def test_training_and_evaluation_path_registries_are_exact(self) -> None:
        paths = {item.name: item for item in self.confirmatory.paths}
        self.assertEqual(
            paths["training_pair"].members,
            ("topological", "reverse_topological"),
        )
        self.assertEqual(
            paths["evaluation_all"].members,
            ("topological", "reverse_topological", "random_0", "random_1"),
        )

    def test_model_registry_is_exact(self) -> None:
        self.assertEqual(
            tuple(model.name for model in self.confirmatory.models), MODEL_NAMES
        )
        self.assertEqual(len(BASELINE_MODELS), 6)
        self.assertEqual(len(LEARNED_MODELS), 5)

    def test_incremental_input_contract_is_event_only_with_b_zero(self) -> None:
        incremental = [
            model for model in self.confirmatory.models
            if model.family == "incremental_graph_state"
        ]
        self.assertEqual(len(incremental), 3)
        self.assertTrue(all(
            model.input_contract == "previous_runtime_plus_current_event"
            and model.retrieval_budget == 0
            for model in incremental
        ))

    def test_full_context_input_is_confined_to_full_context_family(self) -> None:
        snapshot_models = [
            model for model in self.confirmatory.models
            if model.input_contract == "observed_snapshot_full_context"
        ]
        self.assertEqual(
            [(model.name, model.family) for model in snapshot_models],
            [("full_context_graph", "full_context_graph")],
        )

    def test_primary_deterministic_comparator_is_registered(self) -> None:
        self.assertIn("independent_gaussian", BASELINE_MODELS)
        hypothesis = next(
            item for item in self.confirmatory.hypotheses
            if item.name == "H_GRAPH"
        )
        self.assertIn("independent_gaussian", hypothesis.models)

    def test_no_revision_ablation_differs_only_in_revision_weight(self) -> None:
        models = {item.name: item for item in self.confirmatory.models}
        full = dict(models["incremental_full_k4"].training.settings)
        ablation = dict(models["incremental_no_revision_k4"].training.settings)
        self.assertEqual(
            {key for key in full if full[key] != ablation[key]},
            {"revision_weight"},
        )
        self.assertEqual(ablation["revision_weight"], 0.0)

    def test_no_path_ablation_differs_only_in_path_weight(self) -> None:
        models = {item.name: item for item in self.confirmatory.models}
        full = dict(models["incremental_full_k4"].training.settings)
        ablation = dict(models["incremental_no_path_k4"].training.settings)
        self.assertEqual(
            {key for key in full if full[key] != ablation[key]},
            {"path_weight"},
        )
        self.assertEqual(ablation["path_weight"], 0.0)

    def test_slot_probe_reuses_primary_training_tasks(self) -> None:
        primary_training = {
            run.run_id for run in self.plan.runs
            if run.role == "model_training"
            and run.model == "incremental_full_k4"
        }
        probes = [run for run in self.plan.runs if run.role == "slot_budget_probe"]
        self.assertTrue(probes)
        self.assertTrue(all(run.slot_budgets == (1, 4, 8) for run in probes))
        self.assertTrue(all(
            primary_training.issubset(set(run.dependencies)) for run in probes
        ))

    def test_learned_model_repetition_count_is_three(self) -> None:
        self.assertEqual(self.confirmatory.learned_model_repetitions, 3)
        training = [run for run in self.plan.runs if run.role == "model_training"]
        self.assertEqual(len(training), len(LEARNED_MODELS) * 3)
        self.assertEqual(
            {
                run.model: {candidate.model_repetition for candidate in training
                            if candidate.model == run.model}
                for run in training
            },
            {name: {0, 1, 2} for name in LEARNED_MODELS},
        )

    def test_seed_namespaces_are_disjoint(self) -> None:
        component = {item["component_seed"] for item in self.plan.components}
        initialization = {
            seed for run in self.plan.runs
            for seed in run.model_initialization_seeds
        }
        training = {
            seed for run in self.plan.runs for seed in run.training_seeds
        }
        self.assertFalse(component & initialization)
        self.assertFalse(component & training)
        self.assertFalse(initialization & training)

    def test_primary_endpoint_and_direction_are_frozen(self) -> None:
        primary = next(
            item for item in self.confirmatory.hypotheses
            if item.kind == "primary"
        )
        self.assertEqual(primary.name, "H_REV")
        self.assertEqual(primary.metric, "oracle_revision_mean_delta_rmse")
        self.assertEqual(primary.direction, "lower")

    def test_h_rev_model_and_metric_references_resolve(self) -> None:
        models = {item.name for item in self.confirmatory.models}
        metrics = {item.name for item in self.confirmatory.metrics}
        hypothesis = next(
            item for item in self.confirmatory.hypotheses if item.name == "H_REV"
        )
        self.assertTrue(set(hypothesis.models) <= models)
        self.assertIn(hypothesis.metric, metrics)

    def test_h_path_is_supportive_and_resolves(self) -> None:
        hypothesis = next(
            item for item in self.confirmatory.hypotheses
            if item.name == "H_PATH"
        )
        self.assertEqual(hypothesis.kind, "supportive")
        self.assertEqual(
            hypothesis.models,
            ("incremental_full_k4", "incremental_no_path_k4"),
        )

    def test_bootstrap_convention_is_component_paired(self) -> None:
        self.assertEqual(self.confirmatory.bootstrap["resamples"], 5000)
        self.assertEqual(
            self.confirmatory.bootstrap["method"],
            "percentile_paired_component",
        )
        self.assertEqual(
            self.confirmatory.bootstrap["unit"], "generated_component"
        )

    def test_validation_policy_forbids_configuration_selection(self) -> None:
        policy = self.confirmatory.validation_policy
        self.assertTrue(policy["non_finite_checks_permitted"])
        self.assertTrue(policy["separate_metric_reporting_required"])
        self.assertFalse(policy["model_selection_permitted"])
        self.assertFalse(policy["hyperparameter_search_permitted"])
        self.assertFalse(policy["configuration_changes_permitted"])
        self.assertTrue(policy["future_change_requires_new_protocol_version"])

    def test_component_aggregation_prevents_event_pseudoreplication(self) -> None:
        aggregation = self.confirmatory.aggregation
        self.assertEqual(aggregation["analysis_unit"], "generated_component")
        self.assertEqual(
            set(aggregation["pseudo_replication_units"]),
            {"atoms", "coordinates", "events", "revision_entries"},
        )
        self.assertEqual(
            aggregation["revision_event_aggregation"],
            "mean_valid_events_within_component_path",
        )

    def test_test_components_never_appear_in_training_dependencies(self) -> None:
        generation = {
            run.run_id: run.split for run in self.plan.runs
            if run.role == "component_generation"
        }
        for run in self.plan.runs:
            if run.role == "model_training":
                self.assertEqual(
                    {generation[dependency] for dependency in run.dependencies},
                    {"train"},
                )

    def test_validation_components_never_appear_in_training_dependencies(self) -> None:
        training_dependencies = {
            dependency for run in self.plan.runs
            if run.role == "model_training" for dependency in run.dependencies
        }
        validation_generation = {
            run.run_id for run in self.plan.runs
            if run.role == "component_generation" and run.split == "validation"
        }
        self.assertFalse(training_dependencies & validation_generation)

    def test_run_ids_are_unique_and_deterministic(self) -> None:
        ids = [run.run_id for run in self.plan.runs]
        repeated = [run.run_id for run in compile_experiment_plan(
            self.confirmatory
        ).runs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, repeated)

    def test_all_dependencies_reference_existing_run_ids(self) -> None:
        known = {run.run_id for run in self.plan.runs}
        self.assertTrue(all(
            dependency in known
            for run in self.plan.runs for dependency in run.dependencies
        ))

    def test_safety_declarations_are_complete_and_frozen(self) -> None:
        safety = self.confirmatory.safety
        self.assertEqual(len(safety), 16)
        self.assertTrue(safety["synthetic_vectors_only"])
        self.assertTrue(safety["oracle_used_only_as_supervision_or_evaluation"])
        self.assertEqual(safety["incremental_retrieval_budget"], 0)
        prohibited = [
            key for key, value in safety.items()
            if key not in {
                "synthetic_vectors_only",
                "oracle_used_only_as_supervision_or_evaluation",
                "incremental_retrieval_budget",
            } and value
        ]
        self.assertEqual(prohibited, [])

    def test_canonical_plan_bytes_repeat_exactly(self) -> None:
        first = canonical_plan_json(self.plan).encode("utf-8")
        second = canonical_plan_json(
            compile_experiment_plan(self.confirmatory)
        ).encode("utf-8")
        self.assertEqual(first, second)

    def test_smoke_and_confirmatory_share_scientific_definitions(self) -> None:
        for field in (
            "strata", "paths", "models", "metrics", "hypotheses",
            "aggregation", "bootstrap", "validation_policy", "safety",
        ):
            self.assertEqual(
                getattr(self.smoke, field), getattr(self.confirmatory, field)
            )
        self.assertFalse(self.smoke.scientific_claim_permitted)
        self.assertEqual(
            {item.name: item.component_count for item in self.smoke.splits},
            {"train": 6, "validation": 1, "test": 6},
        )

    def test_confirmatory_plan_size_is_below_500_kb(self) -> None:
        self.assertLess(len(canonical_plan_json(self.plan).encode("utf-8")), 500_000)

    def test_plan_compilation_does_not_train_or_infer_models(self) -> None:
        targets = (
            "experiments_lab.pretest.training.gru_baseline.fit_gru_tiny",
            "experiments_lab.pretest.training.full_context_graph.fit_full_context_graph_tiny",
            "experiments_lab.pretest.training.incremental_graph_state.fit_incremental_graph_tiny",
        )
        with patch(targets[0], side_effect=AssertionError("trainer called")), \
             patch(targets[1], side_effect=AssertionError("trainer called")), \
             patch(targets[2], side_effect=AssertionError("trainer called")):
            plan = build_experiment_plan(SMOKE, source_root=ROOT)
        self.assertGreater(len(plan.runs), 0)

    def test_protocol_and_run_contracts_are_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.confirmatory.profile = "changed"
        with self.assertRaises(FrozenInstanceError):
            self.plan.runs[0].role = "changed"

    def test_metric_registry_has_explicit_directions(self) -> None:
        self.assertTrue(all(
            metric.direction in {"lower", "higher", "descriptive"}
            for metric in self.confirmatory.metrics
        ))
        self.assertEqual(
            next(metric for metric in self.confirmatory.metrics
                 if metric.name == "revision_cosine_similarity").direction,
            "higher",
        )

    def test_plan_contains_no_experimental_metric_results(self) -> None:
        payload = self.plan.payload
        self.assertNotIn("results", payload)
        self.assertNotIn("observations", payload)
        self.assertNotIn('"latent_truth":', canonical_plan_json(self.plan))

    def test_cpu_only_existing_torch_build(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        self.assertFalse(self.confirmatory.safety["gpu_used"])


if __name__ == "__main__":
    unittest.main()
