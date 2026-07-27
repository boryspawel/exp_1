"""Focused PRE-14B diagnostic integration tests."""
from __future__ import annotations

from dataclasses import fields
import inspect
import json
from math import isfinite
import unittest

import torch

from experiments_lab.pretest.contracts import MaterializePlaceholder
from experiments_lab.pretest.evaluation import (
    build_incremental_graph_diagnostic_case,
    evaluate_incremental_graph_trace,
)
from experiments_lab.pretest.models import (
    IncrementalGraphConfig, forward_incremental_event_sequence,
    initialize_incremental_graph_model, run_incremental_graph_model,
)
from experiments_lab.pretest.training import (
    IncrementalTrainingConfig, fit_incremental_graph_tiny,
)
from scripts.run_incremental_graph_state_smoke import (
    build_incremental_graph_state_smoke_payload,
)


def _canonical(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _numeric_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numeric_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numeric_values(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield value
    elif value is not None and not isinstance(value, (str, bool)):
        raise AssertionError(f"unsupported smoke value: {type(value)!r}")


class IncrementalGraphDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = build_incremental_graph_diagnostic_case()
        cls.payload = build_incremental_graph_state_smoke_payload()
        cls.repeated_payload = build_incremental_graph_state_smoke_payload()
        cls.canonical = _canonical(cls.payload)
        cls.repeated_canonical = _canonical(cls.repeated_payload)

    def test_diagnostic_case_is_deterministic(self) -> None:
        repeated = build_incremental_graph_diagnostic_case()
        self.assertEqual(self.case, repeated)
        self.assertEqual(len(self.case.topology.nodes), 8)
        self.assertEqual(self.case.process_config.latent_dim, 2)

    def test_paths_reach_identical_final_snapshot(self) -> None:
        self.assertEqual(
            self.case.topological_replay.final_snapshot,
            self.case.reverse_replay.final_snapshot,
        )
        self.assertEqual(
            self.case.topological_oracle.states[-1],
            self.case.reverse_oracle.states[-1],
        )

    def test_reverse_path_materializes_placeholders(self) -> None:
        materializations = [
            event for event in self.case.reverse_replay.events
            if isinstance(event, MaterializePlaceholder)
        ]
        self.assertTrue(materializations)
        for event in materializations:
            node_id = str(event.node.node_id)
            index = self.case.reverse_replay.events.index(event)
            self.assertTrue(any(
                str(node.node_id) == node_id
                for snapshot in self.case.reverse_replay.snapshots[:index]
                for node in snapshot.placeholder_nodes
            ))

    def test_path_pair_identity_is_validated(self) -> None:
        pair = self.case.path_pair
        self.assertEqual(
            pair.left_sequence.final_snapshot_identity,
            pair.right_sequence.final_snapshot_identity,
        )
        self.assertEqual(pair.left_name, "topological")
        self.assertEqual(pair.right_name, "reverse")

    def test_untrained_incremental_evaluations_are_finite(self) -> None:
        model = initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=self.case.master_seed
        )
        for sequence, oracle in (
            (self.case.topological_sequence, self.case.topological_oracle),
            (self.case.reverse_sequence, self.case.reverse_oracle),
        ):
            evaluation = evaluate_incremental_graph_trace(
                run_incremental_graph_model(
                    model, sequence.events, num_slots=4
                ),
                oracle,
            )
            self.assertTrue(isfinite(evaluation.final_mean_rmse))
            self.assertTrue(isfinite(
                evaluation.revisions.mean_mean_delta_rmse
            ))

    def test_deterministic_training_repeats_history_and_digest(self) -> None:
        first = self.payload["incremental_training"]
        second = self.repeated_payload["incremental_training"]
        self.assertEqual(
            first["first_five_epoch_losses"],
            second["first_five_epoch_losses"],
        )
        self.assertEqual(
            first["last_five_epoch_losses"],
            second["last_five_epoch_losses"],
        )
        self.assertEqual(first["model_digest"], second["model_digest"])
        self.assertEqual(
            first["training_result_id"], second["training_result_id"]
        )

    def test_adam_changes_at_least_one_parameter(self) -> None:
        model = initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=self.case.master_seed
        )
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        fit_incremental_graph_tiny(
            model, (self.case.path_pair,),
            master_seed=self.case.master_seed,
            config=IncrementalTrainingConfig(epochs=1),
        )
        self.assertTrue(any(
            not torch.equal(before[name], value)
            for name, value in model.state_dict().items()
        ))

    def test_total_loss_falls_below_quarter_threshold(self) -> None:
        training = self.payload["incremental_training"]
        self.assertLess(training["total_loss_ratio"], 0.25)
        self.assertLess(
            training["final_total_loss"],
            0.25 * training["initial_total_loss"],
        )

    def test_final_topological_mean_rmse_improves(self) -> None:
        metrics = self.payload["incremental_topological"]
        self.assertLess(
            metrics["final_mean_rmse"],
            metrics["pre_training_final_mean_rmse"],
        )

    def test_topological_revision_rmse_improves(self) -> None:
        metrics = self.payload["incremental_topological"]
        self.assertLess(
            metrics["mean_revision_rmse"],
            metrics["pre_training_mean_revision_rmse"],
        )

    def test_one_trained_parameterization_serves_both_paths(self) -> None:
        self.assertIn(
            "model_digest", self.payload["incremental_training"]
        )
        self.assertNotIn(
            "model_digest", self.payload["incremental_topological"]
        )
        self.assertNotIn(
            "model_digest", self.payload["incremental_reverse"]
        )
        self.assertEqual(
            self.payload["metadata"]["incremental_model_config"],
            self.repeated_payload["metadata"]["incremental_model_config"],
        )

    def test_path_discrepancy_is_finite_and_decreases(self) -> None:
        path = self.payload["path_convergence"]
        for key in (
            "pre_training_final_mean_rmse",
            "pre_training_final_covariance_rmse",
            "post_training_final_mean_rmse",
            "post_training_final_covariance_rmse",
        ):
            self.assertTrue(isfinite(path[key]))
        self.assertLessEqual(
            path["post_training_final_mean_rmse"],
            path["pre_training_final_mean_rmse"] + 1e-9,
        )
        self.assertTrue(path["final_mean_discrepancy_decreased"])
        self.assertTrue(path["intermediate_traces_differ"])

    def test_teacher_is_snapshot_functional_across_paths(self) -> None:
        teacher = self.payload["teacher"]
        self.assertEqual(teacher["cross_path_final_mean_rmse"], 0.0)
        self.assertEqual(teacher["cross_path_final_covariance_rmse"], 0.0)
        self.assertTrue(teacher["final_means_equal"])
        self.assertTrue(teacher["final_covariances_equal"])

    def test_incremental_teacher_comparisons_are_domain_aligned(self) -> None:
        comparisons = self.payload["incremental_vs_teacher"]
        self.assertEqual(set(comparisons), {"topological", "reverse"})
        for comparison in comparisons.values():
            self.assertEqual(
                set(comparison),
                {"mean_rmse", "covariance_rmse", "covariance_mae"},
            )
            self.assertTrue(all(isfinite(value) for value in comparison.values()))

    def test_oracle_remains_primary_evaluation_reference(self) -> None:
        self.assertIn("final_mean_rmse", self.payload["incremental_topological"])
        self.assertIn("final_mean_rmse", self.payload["incremental_reverse"])
        revisions = self.payload["revision_comparison"]
        for path in ("topological", "reverse"):
            self.assertEqual(set(revisions[path]), {"oracle", "teacher"})
        self.assertTrue(
            self.payload["safety"]["oracle_used_only_as_supervision"]
        )
        self.assertFalse(
            self.payload["safety"]["teacher_predictions_used_as_training_targets"]
        )

    def test_slot_budget_probe_uses_unchanged_parameter_shapes(self) -> None:
        probe = self.payload["slot_budget_probe"]
        self.assertEqual(set(probe), {"1", "4", "8"})
        self.assertEqual(
            [probe[key]["slot_element_count"] for key in ("1", "4", "8")],
            [16, 64, 128],
        )
        for metrics in probe.values():
            self.assertTrue(isfinite(metrics["topological_final_mean_rmse"]))
            self.assertTrue(isfinite(metrics["reverse_final_mean_rmse"]))
            self.assertTrue(isfinite(metrics["cross_path_mean_rmse"]))
            self.assertTrue(isfinite(metrics["cross_path_covariance_rmse"]))

    def test_incremental_api_remains_event_only(self) -> None:
        parameters = inspect.signature(
            forward_incremental_event_sequence
        ).parameters
        self.assertIn("events", parameters)
        self.assertNotIn("snapshot", parameters)
        self.assertNotIn("oracle", parameters)
        self.assertNotIn("teacher", parameters)
        sequence_fields = {
            field.name for field in fields(type(self.case.topological_sequence))
        }
        self.assertNotIn("snapshots", sequence_fields)
        self.assertNotIn("teacher_predictions", sequence_fields)

    def test_forbidden_information_never_enters_incremental_features(self) -> None:
        safety = self.payload["safety"]
        self.assertFalse(safety["incremental_model_received_full_snapshot"])
        self.assertFalse(safety["retrieval_used"])
        self.assertEqual(safety["retrieval_budget"], 0)
        self.assertFalse(safety["raw_history_retained"])
        self.assertFalse(safety["latent_truth_used_for_training"])
        self.assertFalse(safety["teacher_predictions_used_as_training_targets"])
        self.assertFalse(safety["future_information_used"])
        self.assertFalse(safety["branch_ids_used"])
        self.assertFalse(safety["generator_only_edge_types_used"])
        self.assertFalse(safety["node_id_embeddings_used"])

    def test_smoke_payload_and_canonical_json_are_deterministic(self) -> None:
        self.assertEqual(self.payload, self.repeated_payload)
        self.assertEqual(self.canonical, self.repeated_canonical)
        self.assertLess(len(self.canonical) + 1, 20_000)

    def test_every_exported_numeric_metric_is_finite_or_unavailable(self) -> None:
        self.assertTrue(all(
            isfinite(float(value)) for value in _numeric_values(self.payload)
        ))
        self.assertIsNone(
            self.payload["incremental_topological"]["final_gaussian_nll"]
        )
        self.assertIsNone(
            self.payload["incremental_reverse"]["final_gaussian_nll"]
        )

    def test_cpu_version_and_exact_safety_declarations(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        self.assertEqual(self.payload["metadata"]["device"], "cpu")
        self.assertEqual(self.payload["safety"], {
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
        })


if __name__ == "__main__":
    unittest.main()
