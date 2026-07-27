"""Focused PRE-14A sequential training tests."""
from __future__ import annotations

from dataclasses import fields, replace
from math import log
from pathlib import Path
import inspect
import random
import unittest

import torch

from experiments_lab.pretest.contracts import (
    NodeGaussianState, NodeId, OracleState, RevisionEntry, RevisionField,
)
from experiments_lab.pretest.generators import (
    LinearGaussianG1Config, TopologyG1Config, generate_linear_gaussian,
    generate_topology,
)
from experiments_lab.pretest.models.incremental_graph_state import (
    IncrementalGraphConfig, IncrementalTensorNodePrediction,
    IncrementalTensorPredictions, forward_incremental_event_sequence,
    initialize_incremental_graph_model,
)
from experiments_lab.pretest.oracle import compute_replay_revisions
from experiments_lab.pretest.replay import build_replay_events, replay_events
from experiments_lab.pretest.reproducibility import read_json
from experiments_lab.pretest.training.incremental_graph_state import (
    IncrementalPathPair, IncrementalTrainingConfig,
    build_incremental_training_sequence, compute_incremental_paired_loss,
    compute_incremental_path_loss, compute_incremental_revision_loss,
    compute_incremental_sequence_loss, compute_incremental_state_loss,
    fit_incremental_graph_tiny,
)


def predictions(
    values: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...],
    *,
    requires_grad: bool = True,
) -> IncrementalTensorPredictions:
    dimension = len(values[0][1])
    return IncrementalTensorPredictions(tuple(
        IncrementalTensorNodePrediction(
            node_id,
            torch.tensor(mean, dtype=torch.float32, requires_grad=requires_grad),
            torch.tensor(variance, dtype=torch.float32, requires_grad=requires_grad),
        )
        for node_id, mean, variance in values
    ), dimension)


def oracle_state(
    values: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...],
) -> OracleState:
    return OracleState(tuple(
        NodeGaussianState(
            NodeId(node_id), mean,
            tuple(tuple(
                diagonal[row] if row == column else 0.0
                for column in range(len(mean))
            ) for row in range(len(mean))),
        )
        for node_id, mean, diagonal in values
    ))


def revision_field(
    values: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...],
) -> RevisionField:
    return RevisionField(tuple(
        RevisionEntry(
            NodeId(node_id), mean,
            tuple(tuple(
                diagonal[row] if row == column else 0.0
                for column in range(len(mean))
            ) for row in range(len(mean))),
        )
        for node_id, mean, diagonal in values
    ))


class IncrementalGraphTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        experiment = read_json(Path("configs/pretest/tiny.json"))
        sections = {section.name: section for section in experiment.sections}
        topology_config = TopologyG1Config.from_section(
            sections["generator.topology.g1"]
        )
        state_config = LinearGaussianG1Config.from_section(
            sections["generator.state.g1"]
        )
        topology = generate_topology(topology_config, 42)
        sample = generate_linear_gaussian(topology, state_config, 7)
        default_order = tuple(
            node.node_id for node in sorted(
                topology.nodes, key=lambda node: node.ingest_rank
            )
        )
        reverse_order = tuple(reversed(default_order))
        replay_left = replay_events(build_replay_events(
            topology, sample, default_order
        ))
        replay_right = replay_events(build_replay_events(
            topology, sample, reverse_order
        ))
        oracle_left = compute_replay_revisions(
            replay_left, topology, state_config
        )
        oracle_right = compute_replay_revisions(
            replay_right, topology, state_config
        )
        cls.observation_dim = len(sample.observations[0].observation)
        cls.latent_dim = len(next(
            state.entries[0].mean for state in oracle_left.states if state.entries
        ))
        cls.replay_left = replay_left
        cls.oracle_left = oracle_left
        cls.left = build_incremental_training_sequence(
            replay_left, oracle_left
        )
        cls.right = build_incremental_training_sequence(
            replay_right, oracle_right
        )
        cls.pair = IncrementalPathPair("ingest", cls.left, "reverse", cls.right)

    def model(self, seed: int = 71):
        return initialize_incremental_graph_model(
            IncrementalGraphConfig(
                observation_dim=self.observation_dim,
                latent_dim=self.latent_dim,
            ),
            master_seed=seed,
        )

    def test_training_sequence_replay_oracle_alignment(self) -> None:
        sequence = self.left
        self.assertEqual(sequence.events, self.replay_left.events)
        self.assertEqual(len(sequence.steps), len(self.replay_left.events))
        self.assertEqual(
            tuple(step.event_id for step in sequence.steps),
            self.oracle_left.event_ids,
        )
        self.assertEqual(
            tuple(step.oracle_state for step in sequence.steps),
            self.oracle_left.states,
        )
        self.assertEqual(
            tuple(step.oracle_revision_field for step in sequence.steps),
            self.oracle_left.revisions,
        )
        for index, step in enumerate(sequence.steps):
            self.assertEqual(step.step_index, index)

    def test_malformed_event_and_revision_alignment_is_rejected(self) -> None:
        bad_ids = replace(
            self.oracle_left,
            event_ids=("wrong", *self.oracle_left.event_ids[1:]),
        )
        with self.assertRaisesRegex(ValueError, "alignment"):
            build_incremental_training_sequence(self.replay_left, bad_ids)
        revision_index = next(
            index for index, field in enumerate(self.oracle_left.revisions)
            if field.entries
        )
        revisions = list(self.oracle_left.revisions)
        revisions[revision_index] = RevisionField(())
        bad_revision = replace(self.oracle_left, revisions=tuple(revisions))
        with self.assertRaisesRegex(ValueError, "PRE-08"):
            build_incremental_training_sequence(self.replay_left, bad_revision)

    def test_final_snapshot_identity_and_path_pair_validation(self) -> None:
        self.assertEqual(
            self.left.final_snapshot_identity,
            self.right.final_snapshot_identity,
        )
        self.assertEqual(len(self.left.final_snapshot_identity), 64)
        with self.assertRaisesRegex(ValueError, "distinct"):
            IncrementalPathPair("same", self.left, "same", self.right)
        mismatched = replace(self.right, final_snapshot_identity="a" * 64)
        with self.assertRaisesRegex(ValueError, "identities"):
            IncrementalPathPair("left", self.left, "right", mismatched)

    def test_state_loss_matches_hand_calculated_diagonal_example(self) -> None:
        predicted = predictions((("a", (2.0, 4.0), (4.0, 1.0)),))
        target = oracle_state((("a", (1.0, 2.0), (1.0, 4.0)),))
        loss = compute_incremental_state_loss(predicted, target)
        self.assertAlmostEqual(float(loss.mean), 2.5, places=6)
        self.assertAlmostEqual(float(loss.variance), log(4.0) ** 2, places=6)
        self.assertAlmostEqual(
            float(loss.total), 2.5 + log(4.0) ** 2, places=6
        )

    def test_state_loss_retains_autograd_and_rejects_invalid_targets(self) -> None:
        predicted = predictions((("a", (1.0, 2.0), (2.0, 3.0)),))
        target = oracle_state((("a", (0.0, 0.0), (1.0, 1.0)),))
        loss = compute_incremental_state_loss(predicted, target)
        loss.total.backward()
        self.assertIsNotNone(predicted.nodes[0].mean.grad)
        self.assertIsNotNone(predicted.nodes[0].diagonal_variance.grad)
        off_diagonal = OracleState((NodeGaussianState(
            NodeId("a"), (0.0, 0.0), ((1.0, 0.1), (0.1, 1.0))
        ),))
        with self.assertRaisesRegex(ValueError, "off-diagonal"):
            compute_incremental_state_loss(predictions((
                ("a", (0.0, 0.0), (1.0, 1.0)),
            )), off_diagonal)
        with self.assertRaises(ValueError):
            compute_incremental_state_loss(predictions((
                ("a", (0.0, 0.0), (1.0, 1.0)),
            )), target, mean_weight=0.0, variance_weight=0.0)

    def test_revision_loss_matches_hand_calculated_example(self) -> None:
        previous = predictions((("a", (1.0, 2.0), (2.0, 4.0)),))
        current = predictions((("a", (3.0, 1.0), (3.0, 1.0)),))
        target = revision_field((("a", (1.0, -2.0), (0.0, -1.0)),))
        loss = compute_incremental_revision_loss(previous, current, target)
        self.assertAlmostEqual(float(loss.mean), 1.0, places=6)
        self.assertAlmostEqual(float(loss.variance), 2.5, places=6)
        self.assertAlmostEqual(float(loss.total), 3.5, places=6)

    def test_revision_loss_uses_only_oracle_revision_domain(self) -> None:
        previous = predictions((
            ("a", (0.0,), (1.0,)), ("b", (100.0,), (50.0,)),
        ))
        current = predictions((
            ("a", (2.0,), (3.0,)), ("b", (-100.0,), (0.5,)),
        ))
        target = revision_field((("a", (2.0,), (2.0,)),))
        loss = compute_incremental_revision_loss(previous, current, target)
        self.assertEqual(float(loss.total), 0.0)

    def test_empty_revision_domain_is_valid_and_graph_connected(self) -> None:
        previous = predictions((("a", (0.0,), (1.0,)),))
        current = predictions((("a", (1.0,), (2.0,)),))
        loss = compute_incremental_revision_loss(
            previous, current, RevisionField(())
        )
        self.assertTrue(loss.total.requires_grad)
        self.assertEqual(float(loss.total), 0.0)
        loss.total.backward()
        self.assertIsNotNone(previous.nodes[0].mean.grad)
        self.assertIsNotNone(current.nodes[0].mean.grad)

    def test_revision_loss_backpropagates_through_both_states(self) -> None:
        previous = predictions((("a", (0.0, 1.0), (1.0, 2.0)),))
        current = predictions((("a", (2.0, 0.0), (4.0, 1.0)),))
        target = revision_field((("a", (0.0, 0.0), (0.0, 0.0)),))
        loss = compute_incremental_revision_loss(previous, current, target)
        loss.total.backward()
        for state in (previous, current):
            self.assertGreater(float(state.nodes[0].mean.grad.abs().sum()), 0.0)
            self.assertGreater(
                float(state.nodes[0].diagonal_variance.grad.abs().sum()), 0.0
            )

    def test_path_loss_matches_hand_calculation_and_dual_gradients(self) -> None:
        left = predictions((("a", (0.0, 2.0), (1.0, 4.0)),))
        right = predictions((("a", (2.0, 0.0), (4.0, 1.0)),))
        loss = compute_incremental_path_loss(left, right)
        self.assertAlmostEqual(float(loss.mean), 4.0, places=6)
        self.assertAlmostEqual(float(loss.variance), log(4.0) ** 2, places=6)
        loss.total.backward()
        for state in (left, right):
            self.assertGreater(float(state.nodes[0].mean.grad.abs().sum()), 0.0)
            self.assertGreater(
                float(state.nodes[0].diagonal_variance.grad.abs().sum()), 0.0
            )
        with self.assertRaisesRegex(ValueError, "domains"):
            compute_incremental_path_loss(
                left, predictions((("different", (0.0, 0.0), (1.0, 1.0)),))
            )

    def test_combined_sequence_loss_reaches_all_pre13_modules(self) -> None:
        model = self.model()
        loss = compute_incremental_sequence_loss(
            model, self.left, num_slots=4
        )
        self.assertEqual(loss.valid_state_step_count, len(self.left.steps))
        self.assertGreater(loss.nonempty_revision_step_count, 0)
        total = loss.state + loss.revision
        self.assertTrue(bool(torch.isfinite(total)))
        total.backward()
        parameters = dict(model.named_parameters())
        for name in (
            "observation_encoder.weight",
            "slot_update_layers.0.cross_attention.in_proj_weight",
            "touched_node_updater.weight_ih",
            "query_attention.in_proj_weight",
            "mean_decoder.weight",
            "variance_decoder.weight",
        ):
            gradient = parameters[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertGreater(float(gradient.abs().sum()), 0.0, name)
        self.assertTrue(loss.final_runtime.slots.requires_grad)

    def test_paired_objective_resets_paths_and_path_term_reaches_both(self) -> None:
        model = self.model()
        loss = compute_incremental_paired_loss(
            model, self.pair, num_slots=4, state_weight=1.0,
            revision_weight=1.0, path_weight=0.25,
        )
        self.assertIsNot(loss.left_final_runtime, loss.right_final_runtime)
        self.assertEqual(
            set(loss.left_final_runtime.processed_event_ids),
            {step.event_id for step in self.left.steps},
        )
        self.assertEqual(
            set(loss.right_final_runtime.processed_event_ids),
            {step.event_id for step in self.right.steps},
        )
        left_mean = loss.left_final_predictions.nodes[0].mean
        right_mean = loss.right_final_predictions.nodes[0].mean
        left_mean.retain_grad()
        right_mean.retain_grad()
        loss.path.backward()
        self.assertIsNotNone(left_mean.grad)
        self.assertIsNotNone(right_mean.grad)
        self.assertGreater(float(left_mean.grad.abs().sum()), 0.0)
        self.assertGreater(float(right_mean.grad.abs().sum()), 0.0)

    def test_training_configuration_is_strict(self) -> None:
        config = IncrementalTrainingConfig()
        self.assertEqual(config.epochs, 200)
        self.assertEqual(config.num_slots, 4)
        for name in ("epochs", "num_slots"):
            with self.assertRaises(ValueError):
                IncrementalTrainingConfig(**{name: True})
            with self.assertRaises(ValueError):
                IncrementalTrainingConfig(**{name: 0})
        for name in ("learning_rate", "gradient_clip_norm"):
            with self.assertRaises(ValueError):
                IncrementalTrainingConfig(**{name: 0.0})
            with self.assertRaises(ValueError):
                IncrementalTrainingConfig(**{name: float("nan")})
        with self.assertRaises(ValueError):
            IncrementalTrainingConfig(
                state_weight=0.0, revision_weight=0.0, path_weight=0.0
            )
        with self.assertRaises(ValueError):
            IncrementalTrainingConfig(
                state_weight=1.0, state_mean_weight=0.0,
                state_variance_weight=0.0,
            )
        IncrementalTrainingConfig(
            state_weight=0.0, revision_weight=1.0, path_weight=0.0,
            state_mean_weight=0.0, state_variance_weight=0.0,
            path_mean_weight=0.0, path_variance_weight=0.0,
        )
        with self.assertRaises(TypeError):
            IncrementalTrainingConfig(unknown=True)

    def test_deterministic_training_history_digest_and_rng_restoration(self) -> None:
        config = IncrementalTrainingConfig(epochs=2, learning_rate=0.001)
        first, second = self.model(91), self.model(91)
        random.seed(501)
        torch.manual_seed(502)
        python_state = random.getstate()
        torch_state = torch.random.get_rng_state().clone()
        result_one = fit_incremental_graph_tiny(
            first, (self.pair,), master_seed=123, config=config
        )
        self.assertEqual(python_state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        result_two = fit_incremental_graph_tiny(
            second, (self.pair,), master_seed=123, config=config
        )
        self.assertEqual(result_one, result_two)
        self.assertEqual(len(result_one.epoch_losses), 2)
        changed_seed_model = self.model(91)
        changed_seed = fit_incremental_graph_tiny(
            changed_seed_model, (self.pair,), master_seed=124, config=config
        )
        self.assertNotEqual(result_one.training_seed, changed_seed.training_seed)
        self.assertNotEqual(result_one.result_id, changed_seed.result_id)
        changed_initialization = fit_incremental_graph_tiny(
            self.model(92), (self.pair,), master_seed=123, config=config
        )
        self.assertNotEqual(result_one.model_digest, changed_initialization.model_digest)

    def test_adam_changes_parameters_and_clipping_is_reported(self) -> None:
        model = self.model(111)
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        config = IncrementalTrainingConfig(
            epochs=1, learning_rate=0.001, gradient_clip_norm=1e-6
        )
        result = fit_incremental_graph_tiny(
            model, (self.left,), master_seed=5, config=config
        )
        self.assertTrue(any(
            not torch.equal(before[name], value)
            for name, value in model.state_dict().items()
        ))
        self.assertTrue(result.final_gradient_norm.clipped)
        self.assertGreater(result.final_gradient_norm.before_clipping, 1e-6)
        self.assertLessEqual(
            result.final_gradient_norm.after_clipping,
            1e-6 + 1e-9,
        )

    def test_variable_slot_counts_preserve_parameter_shapes(self) -> None:
        model = self.model()
        shapes = {
            name: value.shape for name, value in model.state_dict().items()
        }
        for slot_count in (1, 4, 8):
            loss = compute_incremental_sequence_loss(
                model, self.left, num_slots=slot_count
            )
            self.assertEqual(loss.final_runtime.slots.shape[0], slot_count)
            self.assertTrue(bool(torch.isfinite(loss.state + loss.revision)))
            self.assertEqual(
                shapes,
                {name: value.shape for name, value in model.state_dict().items()},
            )

    def test_training_contracts_preserve_event_only_b_zero_cpu_boundary(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        sequence_fields = {field.name for field in fields(type(self.left))}
        self.assertNotIn("snapshots", sequence_fields)
        self.assertNotIn("replay_trace", sequence_fields)
        self.assertNotIn("latent_truth", sequence_fields)
        model_parameters = inspect.signature(
            forward_incremental_event_sequence
        ).parameters
        self.assertIn("events", model_parameters)
        self.assertNotIn("oracle_state", model_parameters)
        self.assertNotIn("snapshot", model_parameters)
        model = self.model()
        trace = forward_incremental_event_sequence(
            model, self.left.events[:3], num_slots=4
        )
        self.assertEqual(trace.final_runtime.slots.device.type, "cpu")
        forbidden = {
            "branch_id", "latent_truth", "edge_kind", "future",
            "node_id_embedding", "retrieved_context",
        }
        step_fields = {field.name for field in fields(type(self.left.steps[0]))}
        self.assertFalse(forbidden & sequence_fields)
        self.assertFalse(forbidden & step_fields)


if __name__ == "__main__":
    unittest.main()
