"""Focused PRE-15B1S teacher-gap supplement tests."""
from __future__ import annotations

from dataclasses import asdict, replace
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments_lab.pretest.contracts import (
    FullModelState,
    IncrementalModelState,
    NodeGaussianState,
    RevisionEntry,
    RevisionField,
)
from experiments_lab.pretest.evaluation import (
    build_incremental_graph_diagnostic_case,
)
from experiments_lab.pretest.experiments import teacher_gap_supplement as subject
from experiments_lab.pretest.models import (
    FullContextGraphConfig,
    IncrementalGraphConfig,
    initialize_incremental_graph_model,
    run_full_context_graph_model,
    run_incremental_graph_model,
)
from experiments_lab.pretest.reproducibility import (
    canonical_digest,
    derive_content_id,
)
from experiments_lab.pretest.training import (
    GraphTrainingConfig,
    IncrementalTrainingConfig,
    build_graph_training_sequence,
    fit_full_context_graph_tiny,
    fit_incremental_graph_tiny,
    initialize_full_context_graph_model,
)


_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _ROOT / "configs/pretest/pre15_smoke.json"
_CONFIRMATORY = _ROOT / "configs/pretest/pre15_confirmatory.json"
_RAW = _ROOT / "artifacts/pretest/pre15_smoke_raw_results.json"


def _state(kind, means, covariances):
    entries = tuple(
        NodeGaussianState(
            f"n{index}", tuple(mean), tuple(tuple(row) for row in covariance)
        )
        for index, (mean, covariance) in enumerate(
            zip(means, covariances)
        )
    )
    return kind(entries)


def _revision(values):
    return RevisionField(tuple(
        RevisionEntry(
            f"n{index}", tuple(mean), tuple(tuple(row) for row in covariance)
        )
        for index, (mean, covariance) in enumerate(values)
    ))


def _record(component_index: int, path: str):
    component_id = f"component-{component_index}"
    comparison_id = derive_content_id(
        "pre15-teacher-gap-comparison",
        {
            "aggregation_run_id": subject._AGGREGATION_RUN_ID,
            "component_id": component_id,
            "path_name": path,
            "repetition": 0,
        },
    )
    base = {
        "comparison_id": comparison_id,
        "aggregation_run_id": subject._AGGREGATION_RUN_ID,
        "component_id": component_id,
        "component_generation_run_id": f"generation-{component_index}",
        "stratum": f"stratum-{component_index}",
        "node_count": 8,
        "cross_relation_regime": "tree_only",
        "path_name": path,
        "repetition": 0,
        "incremental_training_run_id": "incremental-training",
        "teacher_training_run_id": "teacher-training",
        "incremental_evaluation_run_id": f"incremental-eval-{component_index}",
        "teacher_evaluation_run_id": f"teacher-eval-{component_index}",
        "incremental_model_digest": "i" * 64,
        "teacher_model_digest": "t" * 64,
        "incremental_replay_trace_id": f"replay-{component_index}-{path}",
        "teacher_replay_trace_id": f"replay-{component_index}-{path}",
        "final_snapshot_identity": f"snapshot-{component_index}",
        "final_mean_rmse": 0.1,
        "final_covariance_rmse": 0.2,
        "final_covariance_mae": 0.15,
        "revision_mean_delta_rmse": 0.3,
        "valid_revision_step_count": 2,
    }
    return subject.TeacherGapComparisonRecord(
        **base, comparison_digest=canonical_digest(base)
    )


def _synthetic_supplement():
    comparisons = tuple(
        _record(component, path)
        for component in range(6) for path in subject._PATHS
    )
    source = {
        "protocol_id": subject._FROZEN_PROTOCOL_ID,
        "protocol_digest": "p" * 64,
        "plan_id": subject._FROZEN_PLAN_ID,
        "source_raw_results_sha256": "a" * 64,
        "source_hash_unchanged_after_execution": True,
        "source_task_counts": {
            "total": 106, "completed": 101,
            "deferred_to_pre15b2": 5,
        },
        "aggregation_run_id": subject._AGGREGATION_RUN_ID,
        "source_training_run_ids": {
            "full_context_graph": "teacher-training",
            "incremental_full_k4": "incremental-training",
        },
        "source_artifact_path": subject._SOURCE_ARTIFACT,
    }
    training = {}
    for model, run_id, digest in (
        ("full_context_graph", "teacher-training", "t" * 64),
        ("incremental_full_k4", "incremental-training", "i" * 64),
    ):
        training[model] = {
            "model_name": model,
            "source_training_run_id": run_id,
            "initialization_seed": 1,
            "training_seed": 2,
            "expected_model_digest": digest,
            "actual_retrained_model_digest": digest,
            "digest_match": True,
            "training_result_id": f"result-{model}",
            "initial_loss": {"total": 1.0},
            "final_loss": {"total": 0.5},
            "epoch_count": 1,
        }
    return subject.TeacherGapSupplement(
        subject._schema(), source,
        subject.TeacherGapExecutionSummary(
            6, 6, 2, 2, 48, 24, 96, 4, 6, 0, 0, 0
        ),
        training, comparisons, subject._safety(), subject._limitations(),
    )


class Pre15TeacherGapSupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_before = _RAW.read_bytes()
        cls.selection = subject._validate_source(_CONFIG, _RAW)
        cls.train_components, cls.test_components = (
            subject._regenerate_components(cls.selection)
        )

    def _mutated_source(self, mutate) -> Path:
        payload = json.loads(self.raw_before)
        mutate(payload)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "raw.json"
        path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        return path

    def test_valid_frozen_smoke_source_is_accepted(self) -> None:
        self.assertEqual(
            self.selection.plan.protocol.protocol_id,
            subject._FROZEN_PROTOCOL_ID,
        )
        self.assertEqual(len(self.selection.raw_by_run_id), 106)

    def test_confirmatory_configuration_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "smoke"):
            subject._validate_source(_CONFIRMATORY, _RAW)

    def test_source_protocol_mismatch_is_rejected(self) -> None:
        path = self._mutated_source(
            lambda value: value["protocol"].__setitem__(
                "protocol_id", "wrong-protocol"
            )
        )
        with self.assertRaisesRegex(ValueError, "protocol"):
            subject._validate_source(_CONFIG, path)

    def test_source_plan_mismatch_is_rejected(self) -> None:
        path = self._mutated_source(
            lambda value: value["plan"].__setitem__("plan_id", "wrong-plan")
        )
        with self.assertRaisesRegex(ValueError, "plan"):
            subject._validate_source(_CONFIG, path)

    def test_source_raw_artifact_remains_unchanged(self) -> None:
        self.assertEqual(_RAW.read_bytes(), self.raw_before)
        self.assertEqual(
            subject._sha256_bytes(self.raw_before),
            self.selection.source_sha256,
        )

    def test_only_two_training_specs_are_selected(self) -> None:
        self.assertEqual(
            {run.model for run in self.selection.training_runs},
            {"full_context_graph", "incremental_full_k4"},
        )
        self.assertEqual(len(self.selection.training_runs), 2)

    def test_no_unrelated_work_is_selected(self) -> None:
        selected = {
            run.role for run in (
                *self.selection.train_generation_runs,
                *self.selection.test_generation_runs,
                *self.selection.training_runs,
                *self.selection.evaluation_runs,
            )
        }
        self.assertEqual(
            selected,
            {"component_generation", "model_training", "model_evaluation"},
        )
        self.assertFalse(any(
            run.model in {
                "gru_non_graph", "incremental_no_revision_k4",
                "incremental_no_path_k4",
            }
            for run in self.selection.training_runs
        ))

    def test_only_train_and_test_components_are_regenerated(self) -> None:
        self.assertEqual(len(self.train_components), 6)
        self.assertEqual(len(self.test_components), 6)
        selected = (
            *self.selection.train_generation_runs,
            *self.selection.test_generation_runs,
        )
        self.assertEqual({run.split for run in selected}, {"train", "test"})

    def test_regenerated_identities_match_source_ledger(self) -> None:
        for run in self.selection.test_generation_runs:
            bundle = self.test_components[run.run_id]
            source = self.selection.raw_by_run_id[run.run_id]["payload"]
            self.assertEqual(
                bundle.result_payload["topology_id"], source["topology_id"]
            )
            self.assertEqual(
                bundle.result_payload["generated_sample_id"],
                source["generated_sample_id"],
            )
            self.assertEqual(
                bundle.result_payload["paths"], source["paths"]
            )

    def test_expected_training_digests_are_frozen(self) -> None:
        expected = {
            run.model: self.selection.raw_by_run_id[run.run_id]["payload"][
                "final_model_digest"
            ]
            for run in self.selection.training_runs
        }
        self.assertEqual(
            expected["full_context_graph"],
            "30c2b736ced6db0d0b3a37fb49730fe374d47e99e554425ed279756a4e1ab37a",
        )
        self.assertEqual(
            expected["incremental_full_k4"],
            "43435d6386a9a0e9b064bcb177289026307a6f9afb29ed32582aeba95a736e7c",
        )

    def test_missing_source_evaluation_pair_is_rejected(self) -> None:
        broken = replace(
            self.selection,
            evaluation_runs=self.selection.evaluation_runs[:-1],
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            subject._evaluation_by_component_model(broken)

    def test_pairing_uses_component_model_identity(self) -> None:
        pairs = subject._evaluation_by_component_model(self.selection)
        self.assertEqual(len(pairs), 12)
        for run in self.selection.test_generation_runs:
            for model in subject._MODELS:
                self.assertEqual(
                    pairs[(run.component_id, model)].component_id,
                    run.component_id,
                )

    def test_real_pair_uses_metadata_event_ids(self) -> None:
        run = self.selection.test_generation_runs[0]
        component = self.test_components[run.run_id]
        evaluations = subject._evaluation_by_component_model(self.selection)
        training_runs = {
            item.model: item for item in self.selection.training_runs
        }
        teacher_source = self.selection.raw_by_run_id[
            training_runs["full_context_graph"].run_id
        ]["payload"]
        incremental_source = self.selection.raw_by_run_id[
            training_runs["incremental_full_k4"].run_id
        ]["payload"]
        teacher_spec = next(
            item for item in self.selection.plan.protocol.models
            if item.name == "full_context_graph"
        )
        incremental_spec = next(
            item for item in self.selection.plan.protocol.models
            if item.name == "incremental_full_k4"
        )
        teacher = initialize_full_context_graph_model(
            FullContextGraphConfig(**dict(teacher_spec.model_settings)),
            master_seed=1,
        )
        incremental = initialize_incremental_graph_model(
            IncrementalGraphConfig(**dict(incremental_spec.model_settings)),
            master_seed=2,
        )
        record = subject._comparison_record(
            self.selection, run, component, "topological",
            subject._TrainedBundle(
                "incremental_full_k4", incremental,
                incremental_source["final_model_digest"],
                training_runs["incremental_full_k4"].run_id,
            ),
            subject._TrainedBundle(
                "full_context_graph", teacher,
                teacher_source["final_model_digest"],
                training_runs["full_context_graph"].run_id,
            ),
            evaluations[(run.component_id, "incremental_full_k4")],
            evaluations[(run.component_id, "full_context_graph")],
        )
        self.assertEqual(record.path_name, "topological")
        self.assertGreater(record.valid_revision_step_count, 0)

    def test_final_node_domain_mismatch_is_rejected(self) -> None:
        incremental = _state(
            IncrementalModelState, ((0.0, 0.0),),
            (((1.0, 0.0), (0.0, 1.0)),),
        )
        teacher = FullModelState((
            NodeGaussianState(
                "different", (0.0, 0.0),
                ((1.0, 0.0), (0.0, 1.0)),
            ),
        ))
        with self.assertRaisesRegex(ValueError, "domains"):
            subject.compare_teacher_gap_states(incremental, teacher)

    def test_final_snapshot_mismatch_is_rejected(self) -> None:
        run = self.selection.test_generation_runs[0]
        source = json.loads(json.dumps(
            self.selection.raw_by_run_id[run.run_id]
        ))
        source["payload"]["final_snapshot_identity"] = "wrong"
        with self.assertRaisesRegex(ValueError, "final_snapshot_identity"):
            subject._validate_regenerated_component(
                self.test_components[run.run_id], run, source,
                subject._PATHS,
            )

    def test_direct_mean_rmse_matches_hand_calculation(self) -> None:
        incremental = _state(
            IncrementalModelState, ((0.0, 0.0),),
            (((1.0, 0.0), (0.0, 1.0)),),
        )
        teacher = _state(
            FullModelState, ((3.0, 4.0),),
            (((1.0, 0.0), (0.0, 1.0)),),
        )
        result = subject.compare_teacher_gap_states(incremental, teacher)
        self.assertAlmostEqual(result.final_mean_rmse, (25.0 / 2.0) ** 0.5)

    def test_direct_covariance_metrics_match_hand_calculation(self) -> None:
        incremental = _state(
            IncrementalModelState, ((0.0, 0.0),),
            (((1.0, 0.0), (0.0, 1.0)),),
        )
        teacher = _state(
            FullModelState, ((0.0, 0.0),),
            (((3.0, 0.0), (0.0, 5.0)),),
        )
        result = subject.compare_teacher_gap_states(incremental, teacher)
        self.assertAlmostEqual(
            result.final_covariance_rmse, (20.0 / 4.0) ** 0.5
        )
        self.assertAlmostEqual(result.final_covariance_mae, 1.5)

    def test_direct_revision_rmse_matches_hand_calculation(self) -> None:
        incremental = (
            RevisionField(()),
            _revision((((0.0, 0.0), ((0.0, 0.0), (0.0, 0.0))),)),
        )
        teacher = (
            RevisionField(()),
            _revision((((3.0, 4.0), ((0.0, 0.0), (0.0, 0.0))),)),
        )
        result = subject.compare_teacher_gap_revisions(
            incremental, teacher
        )
        self.assertAlmostEqual(
            result.revision_mean_delta_rmse, (25.0 / 2.0) ** 0.5
        )
        self.assertEqual(result.valid_revision_step_count, 1)

    def test_oracle_relative_metrics_are_not_used(self) -> None:
        source = inspect.getsource(subject._comparison_record)
        self.assertNotIn("oracle", source.lower())
        self.assertIn("compare_teacher_gap_states", source)
        self.assertIn("compare_teacher_gap_revisions", source)

    def test_exact_comparison_coverage_is_frozen(self) -> None:
        expected = {
            (run.component_id, path, 0)
            for run in self.selection.test_generation_runs
            for path in subject._PATHS
        }
        self.assertEqual(len(expected), 24)

    def test_comparison_ids_and_digests_are_deterministic(self) -> None:
        first = _record(0, "topological")
        second = _record(0, "topological")
        self.assertEqual(first, second)

    def test_canonical_reserialization_repeats_bytes(self) -> None:
        supplement = _synthetic_supplement()
        first = subject.canonical_teacher_gap_supplement_json(supplement)
        parsed = subject.teacher_gap_supplement_from_payload(
            json.loads(first)
        )
        second = subject.canonical_teacher_gap_supplement_json(parsed)
        self.assertEqual(first.encode(), second.encode())

    def test_full_supplement_is_not_invoked_by_unit_tests(self) -> None:
        with patch.object(
            subject, "build_pre15_teacher_gap_supplement",
            side_effect=AssertionError("full supplement must not run"),
        ):
            subject.teacher_gap_supplement_from_payload(
                _synthetic_supplement().to_payload()
            )

    def test_no_parameters_or_traces_are_serialized(self) -> None:
        text = subject.canonical_teacher_gap_supplement_json(
            _synthetic_supplement()
        )
        self.assertNotIn("state_dict", text)
        self.assertNotIn("memory_slots", text)
        self.assertNotIn("runtime", text)
        self.assertNotIn("optimizer", text)

    def test_safety_and_limitations_are_complete(self) -> None:
        self.assertFalse(subject._safety()["scientific_claim_permitted"])
        self.assertFalse(subject._safety()["aggregation_performed"])
        self.assertTrue(
            subject._safety()["cross_model_metrics_computed_directly"]
        )
        self.assertFalse(subject._limitations()["confirmatory_conclusion"])

    def test_cpu_only_torch_build(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        self.assertEqual(subject._safety()["device"], "cpu")

    def test_artifact_size_guard_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            subject.canonical_teacher_gap_supplement_json(
                _synthetic_supplement(), max_bytes=10
            )


class CompactTeacherGapDeterminismProbe(unittest.TestCase):
    def _run_probe(self):
        case = build_incremental_graph_diagnostic_case()
        teacher = initialize_full_context_graph_model(
            FullContextGraphConfig(), master_seed=401, repetition_index=0
        )
        teacher_sequences = (
            build_graph_training_sequence(
                case.topological_replay, case.topological_oracle
            ),
            build_graph_training_sequence(
                case.reverse_replay, case.reverse_oracle
            ),
        )
        teacher_result = fit_full_context_graph_tiny(
            teacher, teacher_sequences, master_seed=402,
            config=GraphTrainingConfig(epochs=1),
        )
        incremental = initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=403, repetition_index=0
        )
        incremental_result = fit_incremental_graph_tiny(
            incremental, (case.path_pair,), master_seed=404,
            config=IncrementalTrainingConfig(epochs=1),
        )
        teacher_trace = run_full_context_graph_model(
            teacher, case.topological_replay
        )
        incremental_trace = run_incremental_graph_model(
            incremental, case.topological_replay.events, num_slots=4
        )
        state = subject.compare_teacher_gap_states(
            incremental_trace.states[-1], teacher_trace.states[-1]
        )
        revision = subject.compare_teacher_gap_revisions(
            incremental_trace.revisions, teacher_trace.revisions
        )
        payload = {
            "teacher_digest": teacher_result["digest"],
            "incremental_digest": incremental_result.model_digest,
            "state": asdict(state),
            "revision": asdict(revision),
        }
        return payload, canonical_digest(payload)

    def test_compact_one_pair_probe_repeats_identically(self) -> None:
        first = self._run_probe()
        second = self._run_probe()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
