"""Focused PRE-13 incremental graph-state tests."""
from __future__ import annotations

from dataclasses import fields
import inspect
import json
import random
import unittest

import torch

from experiments_lab.pretest.contracts import (
    CreateMaterializedNode, CreatePlaceholder, EventId, EventMetadata,
    MaterializePlaceholder, MaterializedNode, NodeId, ObservedEdge,
    PlaceholderNode, RevealObservation, RevealObservedEdge,
)
from experiments_lab.pretest.models.incremental_graph_state import (
    IncrementalGraphConfig, IncrementalGraphStateModel, IncrementalNodeMemory,
    IncrementalTensorRuntime, deserialize_incremental_runtime,
    forward_incremental_event_sequence, incremental_graph_step,
    incremental_tensor_predictions_to_model_state,
    initialize_incremental_graph_model, initialize_incremental_runtime,
    run_incremental_graph_model, serialize_incremental_runtime,
)


def metadata(event_id: str, step: int = 0) -> EventMetadata:
    return EventMetadata(EventId(event_id), step)


def placeholder(event_id: str, node_id: str, step: int = 0) -> CreatePlaceholder:
    return CreatePlaceholder(metadata(event_id, step), PlaceholderNode(NodeId(node_id)))


def materialized(
    event_id: str, node_id: str, observation: tuple[float, float], step: int = 0,
) -> CreateMaterializedNode:
    return CreateMaterializedNode(
        metadata(event_id, step), MaterializedNode(NodeId(node_id), observation)
    )


def materialize(
    event_id: str, node_id: str, observation: tuple[float, float], step: int = 0,
) -> MaterializePlaceholder:
    return MaterializePlaceholder(
        metadata(event_id, step), MaterializedNode(NodeId(node_id), observation)
    )


def reveal_observation(
    event_id: str, node_id: str, observation: tuple[float, float], step: int = 0,
) -> RevealObservation:
    return RevealObservation(metadata(event_id, step), NodeId(node_id), observation)


def edge(
    event_id: str, parent: str, child: str, step: int = 0,
) -> RevealObservedEdge:
    return RevealObservedEdge(
        metadata(event_id, step), ObservedEdge(NodeId(parent), NodeId(child))
    )


def numerical(predictions):
    return {
        node.node_id: (node.mean.detach().clone(), node.diagonal_variance.detach().clone())
        for node in predictions.nodes
    }


def assert_predictions_equal(test, left, right):
    test.assertEqual(tuple(left), tuple(right))
    for node_id in left:
        test.assertTrue(torch.equal(left[node_id][0], right[node_id][0]))
        test.assertTrue(torch.equal(left[node_id][1], right[node_id][1]))


def assert_runtime_equal(test, left, right):
    test.assertTrue(torch.equal(left.slots, right.slots))
    test.assertEqual(left.seen_edges, right.seen_edges)
    test.assertEqual(left.processed_event_ids, right.processed_event_ids)
    test.assertEqual(left.model_digest, right.model_digest)
    test.assertEqual(
        [(node.node_id, node.is_materialized, node.is_placeholder, node.observation_digest)
         for node in left.nodes],
        [(node.node_id, node.is_materialized, node.is_placeholder, node.observation_digest)
         for node in right.nodes],
    )
    for first, second in zip(left.nodes, right.nodes):
        test.assertTrue(torch.equal(first.hidden, second.hidden))


class IncrementalGraphStateTest(unittest.TestCase):
    def model(self, seed: int = 17) -> IncrementalGraphStateModel:
        return initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=seed
        )

    def test_strict_configuration_validation(self) -> None:
        self.assertEqual(IncrementalGraphConfig(), IncrementalGraphConfig(
            observation_dim=2, latent_dim=2, hidden_dim=16, num_heads=2,
            num_update_layers=1, dropout=0.0, variance_floor=1e-4,
        ))
        for name in (
            "observation_dim", "latent_dim", "hidden_dim", "num_heads",
            "num_update_layers",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                IncrementalGraphConfig(**{name: True})
            with self.subTest(name=name), self.assertRaises(ValueError):
                IncrementalGraphConfig(**{name: 0})
        with self.assertRaises(ValueError):
            IncrementalGraphConfig(hidden_dim=15, num_heads=2)
        for value in (-0.1, 1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                IncrementalGraphConfig(dropout=value)
        for value in (0.0, -1.0, float("inf"), True):
            with self.assertRaises(ValueError):
                IncrementalGraphConfig(variance_floor=value)
        with self.assertRaises(TypeError):
            IncrementalGraphConfig(unknown=True)

    def test_deterministic_initialization_and_rng_restoration(self) -> None:
        random.seed(101)
        torch.manual_seed(202)
        python_state, torch_state = random.getstate(), torch.random.get_rng_state().clone()
        first = self.model(31)
        self.assertEqual(python_state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        second = self.model(31)
        changed_seed = self.model(32)
        changed_repetition = initialize_incremental_graph_model(
            IncrementalGraphConfig(), master_seed=31, repetition_index=1
        )
        for key in first.state_dict():
            self.assertTrue(torch.equal(first.state_dict()[key], second.state_dict()[key]))
        self.assertTrue(any(
            not torch.equal(first.state_dict()[key], changed_seed.state_dict()[key])
            for key in first.state_dict()
        ))
        self.assertTrue(any(
            not torch.equal(first.state_dict()[key], changed_repetition.state_dict()[key])
            for key in first.state_dict()
        ))

    def test_one_parameterization_supports_variable_k_and_noncollapsed_slots(self) -> None:
        model = self.model()
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        runtimes = [initialize_incremental_runtime(model, num_slots=count) for count in (1, 4, 8)]
        self.assertEqual([runtime.slots.shape for runtime in runtimes], [
            torch.Size((1, 16)), torch.Size((4, 16)), torch.Size((8, 16)),
        ])
        self.assertTrue(any(
            not torch.equal(runtimes[2].slots[0], runtimes[2].slots[index])
            for index in range(1, 8)
        ))
        repeated = initialize_incremental_runtime(model, num_slots=8)
        self.assertTrue(torch.equal(runtimes[2].slots, repeated.slots))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
            self.assertNotIn(8, value.shape[:1] if name == "learned_slot_seed" else ())
        with self.assertRaises(ValueError):
            initialize_incremental_runtime(model, num_slots=0)

    def test_empty_runtime_and_empty_prediction_state(self) -> None:
        model = self.model()
        runtime = initialize_incremental_runtime(model, num_slots=4)
        self.assertEqual(runtime.nodes, ())
        self.assertEqual(runtime.seen_edges, ())
        self.assertEqual(runtime.processed_event_ids, ())
        predictions = model.query(runtime)
        self.assertEqual(predictions.nodes, ())
        self.assertEqual(incremental_tensor_predictions_to_model_state(predictions).entries, ())
        trace = forward_incremental_event_sequence(model, (), num_slots=4)
        self.assertEqual(trace.predictions, ())
        self.assertIs(trace.initial_runtime, trace.final_runtime)

    def test_new_placeholder_creation_updates_only_placeholder_and_slots(self) -> None:
        model = self.model()
        initial = initialize_incremental_runtime(model, num_slots=4)
        result = incremental_graph_step(model, initial, placeholder("p", "node"))
        self.assertTrue(result.semantic_update)
        self.assertEqual(result.touched_node_ids, ("node",))
        self.assertFalse(torch.equal(initial.slots, result.runtime.slots))
        node = result.runtime.nodes[0]
        self.assertTrue(node.is_placeholder)
        self.assertFalse(node.is_materialized)
        self.assertIsNone(node.observation_digest)
        self.assertEqual(result.cost.event_token_count, 1)

    def test_materialized_observation_is_consumed_once_and_conflicts_rejected(self) -> None:
        model = self.model()
        first = incremental_graph_step(
            model, initialize_incremental_runtime(model, num_slots=4),
            materialized("m1", "a", (1.0, 2.0)),
        )
        duplicate = incremental_graph_step(
            model, first.runtime, materialized("m2", "a", (1.0, 2.0))
        )
        self.assertFalse(duplicate.semantic_update)
        self.assertTrue(torch.equal(first.runtime.slots, duplicate.runtime.slots))
        self.assertTrue(torch.equal(first.runtime.nodes[0].hidden, duplicate.runtime.nodes[0].hidden))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            incremental_graph_step(
                model, duplicate.runtime, materialized("m3", "a", (1.0, 3.0))
            )

    def test_placeholder_materialization_preserves_identity_for_both_contracts(self) -> None:
        for revealing in (materialize, reveal_observation):
            with self.subTest(variant=revealing.__name__):
                model = self.model()
                created = incremental_graph_step(
                    model, initialize_incremental_runtime(model, num_slots=4),
                    placeholder("p", "stable"),
                )
                old_hidden = created.runtime.nodes[0].hidden
                updated = incremental_graph_step(
                    model, created.runtime, revealing("o", "stable", (2.0, -1.0))
                )
                self.assertEqual(len(updated.runtime.nodes), 1)
                self.assertEqual(updated.runtime.nodes[0].node_id, "stable")
                self.assertTrue(updated.runtime.nodes[0].is_materialized)
                self.assertFalse(torch.equal(old_hidden, updated.runtime.nodes[0].hidden))
                self.assertIsNotNone(updated.runtime.nodes[0].observation_digest)

    def test_directed_edge_updates_roles_and_reversal_changes_output(self) -> None:
        events = (
            placeholder("a", "left", 0), placeholder("b", "right", 1),
        )
        model = self.model()
        base = forward_incremental_event_sequence(model, events, num_slots=4).final_runtime
        forward = incremental_graph_step(model, base, edge("e", "left", "right", 2))
        reverse = incremental_graph_step(model, base, edge("r", "right", "left", 2))
        self.assertEqual(forward.touched_node_ids, ("left", "right"))
        self.assertEqual(reverse.touched_node_ids, ("right", "left"))
        self.assertEqual(forward.runtime.seen_edges, (("left", "right"),))
        self.assertEqual(reverse.runtime.seen_edges, (("right", "left"),))
        left = numerical(forward.predictions)
        right = numerical(reverse.predictions)
        self.assertTrue(any(
            not torch.equal(left[node_id][0], right[node_id][0])
            or not torch.equal(left[node_id][1], right[node_id][1])
            for node_id in left
        ))

    def test_untouched_hidden_is_exactly_preserved_while_slots_can_revise_prediction(self) -> None:
        model = self.model()
        first = incremental_graph_step(
            model, initialize_incremental_runtime(model, num_slots=4),
            materialized("a", "a", (1.0, 0.0)),
        )
        before_hidden = first.runtime.nodes[0].hidden
        before_prediction = numerical(first.predictions)["a"]
        second = incremental_graph_step(
            model, first.runtime, placeholder("b", "unrelated")
        )
        after_node = next(node for node in second.runtime.nodes if node.node_id == "a")
        after_prediction = numerical(second.predictions)["a"]
        self.assertIs(before_hidden, after_node.hidden)
        self.assertTrue(torch.equal(before_hidden, after_node.hidden))
        self.assertFalse(torch.equal(first.runtime.slots, second.runtime.slots))
        self.assertTrue(
            not torch.equal(before_prediction[0], after_prediction[0])
            or not torch.equal(before_prediction[1], after_prediction[1])
        )

    def test_duplicate_event_and_edge_are_semantic_noops(self) -> None:
        model = self.model()
        initial = initialize_incremental_runtime(model, num_slots=4)
        first_event = placeholder("same", "a")
        first = incremental_graph_step(model, initial, first_event)
        exact = incremental_graph_step(model, first.runtime, first_event)
        self.assertFalse(exact.semantic_update)
        self.assertIs(exact.runtime, first.runtime)
        second = incremental_graph_step(model, exact.runtime, placeholder("b", "b"))
        revealed = incremental_graph_step(model, second.runtime, edge("edge1", "a", "b"))
        duplicate = incremental_graph_step(model, revealed.runtime, edge("edge2", "a", "b"))
        self.assertFalse(duplicate.semantic_update)
        self.assertTrue(torch.equal(revealed.runtime.slots, duplicate.runtime.slots))
        for left, right in zip(revealed.runtime.nodes, duplicate.runtime.nodes):
            self.assertTrue(torch.equal(left.hidden, right.hidden))

    def test_event_id_neutrality_and_node_id_renaming(self) -> None:
        model = self.model()
        left_events = (
            materialized("x1", "a", (1.0, 2.0)),
            placeholder("x2", "b"), edge("x3", "a", "b"),
        )
        changed_ids = (
            materialized("other1", "a", (1.0, 2.0)),
            placeholder("other2", "b"), edge("other3", "a", "b"),
        )
        renamed = (
            materialized("x1", "z", (1.0, 2.0)),
            placeholder("x2", "y"), edge("x3", "z", "y"),
        )
        left = numerical(forward_incremental_event_sequence(
            model, left_events, num_slots=4
        ).predictions[-1])
        changed = numerical(forward_incremental_event_sequence(
            model, changed_ids, num_slots=4
        ).predictions[-1])
        assert_predictions_equal(self, left, changed)
        renamed_values = numerical(forward_incremental_event_sequence(
            model, renamed, num_slots=4
        ).predictions[-1])
        for old, new in (("a", "z"), ("b", "y")):
            self.assertTrue(torch.equal(left[old][0], renamed_values[new][0]))
            self.assertTrue(torch.equal(left[old][1], renamed_values[new][1]))

    def test_tensor_autograd_crosses_three_events_and_all_model_components(self) -> None:
        model = self.model()
        events = (
            materialized("a", "a", (0.5, -0.5), 0),
            placeholder("b", "b", 1),
            edge("e", "a", "b", 2),
        )
        trace = forward_incremental_event_sequence(model, events, num_slots=4)
        final = trace.predictions[-1]
        self.assertTrue(all(node.mean.requires_grad for node in final.nodes))
        loss = sum(
            node.mean.square().sum() + node.diagonal_variance.sum()
            for node in final.nodes
        )
        loss.backward()
        names = (
            "observation_encoder.weight",
            "slot_update_layers.0.cross_attention.in_proj_weight",
            "touched_node_updater.weight_ih",
            "query_attention.in_proj_weight",
            "mean_decoder.weight",
            "variance_decoder.weight",
        )
        for name in names:
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertGreater(float(gradient.abs().sum()), 0.0, name)
        self.assertTrue(trace.final_runtime.slots.requires_grad)
        self.assertTrue(all(node.hidden.requires_grad for node in trace.final_runtime.nodes))

    def test_inference_matches_detached_differentiable_output(self) -> None:
        model = self.model()
        events = (
            materialized("a", "a", (1.0, 2.0)),
            placeholder("b", "b"), edge("e", "a", "b"),
        )
        differentiable = forward_incremental_event_sequence(model, events, num_slots=4)
        inference = run_incremental_graph_model(model, events, num_slots=4)
        expected = incremental_tensor_predictions_to_model_state(
            differentiable.predictions[-1]
        )
        self.assertEqual(expected, inference.states[-1])
        self.assertFalse(inference.final_tensor_runtime.slots.requires_grad)
        self.assertTrue(all(
            not node.hidden.requires_grad for node in inference.final_tensor_runtime.nodes
        ))

    def test_inference_alignment_revision_continuity_and_noop_zero(self) -> None:
        model = self.model()
        events = (
            placeholder("p", "a", 0),
            materialize("m", "a", (1.0, 2.0), 1),
            materialize("duplicate", "a", (1.0, 2.0), 2),
        )
        trace = run_incremental_graph_model(model, events, num_slots=4)
        self.assertEqual(len(trace.states), len(events))
        self.assertEqual(len(trace.revisions), len(events))
        self.assertEqual(trace.revisions[0].entries, ())
        self.assertEqual(tuple(str(entry.node_id) for entry in trace.revisions[1].entries), ("a",))
        self.assertFalse(trace.semantic_update_flags[2])
        revision = trace.revisions[2].entries[0]
        self.assertTrue(all(value == 0.0 for value in revision.mean_delta))
        self.assertTrue(all(value == 0.0 for row in revision.covariance_delta for value in row))

    def test_prefix_output_is_future_suffix_independent(self) -> None:
        model = self.model()
        prefix = (
            materialized("a", "a", (1.0, 0.0)),
            placeholder("b", "b"),
        )
        short = run_incremental_graph_model(model, prefix, num_slots=4)
        long = run_incremental_graph_model(
            model, prefix + (edge("e", "a", "b"),), num_slots=4
        )
        self.assertEqual(short.states, long.states[:len(prefix)])
        self.assertEqual(short.revisions, long.revisions[:len(prefix)])
        self.assertEqual(short.costs, long.costs[:len(prefix)])

    def test_canonical_node_cache_order_does_not_affect_predictions(self) -> None:
        model = self.model()
        runtime = forward_incremental_event_sequence(
            model, (placeholder("b", "b"), placeholder("a", "a")), num_slots=4
        ).final_runtime
        reordered = IncrementalTensorRuntime(
            runtime.slots, tuple(reversed(runtime.nodes)), runtime.seen_edges,
            runtime.processed_event_ids, runtime.model_digest,
        )
        self.assertEqual(tuple(node.node_id for node in reordered.nodes), ("a", "b"))
        assert_predictions_equal(
            self, numerical(model.query(runtime)), numerical(model.query(reordered))
        )

    def test_runtime_serialization_round_trip_is_strict_and_json_compatible(self) -> None:
        model = self.model()
        runtime = forward_incremental_event_sequence(
            model, (
                materialized("a", "a", (1.0, 2.0)),
                placeholder("b", "b"), edge("e", "a", "b"),
            ), num_slots=4,
        ).final_runtime
        payload = serialize_incremental_runtime(runtime)
        json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
        restored = deserialize_incremental_runtime(payload, model)
        assert_runtime_equal(self, _detached(runtime), restored)
        unknown = dict(payload)
        unknown["unknown"] = True
        with self.assertRaisesRegex(ValueError, "unknown"):
            deserialize_incremental_runtime(unknown, model)
        malformed = dict(payload)
        malformed["slots"] = [[float("nan")] * 16] * 4
        with self.assertRaisesRegex(ValueError, "finite"):
            deserialize_incremental_runtime(malformed, model)
        with self.assertRaisesRegex(ValueError, "digest"):
            deserialize_incremental_runtime(payload, self.model(999))

    def test_serialized_resume_equals_uninterrupted_inference(self) -> None:
        model = self.model()
        events = (
            materialized("a", "a", (1.0, 2.0)),
            placeholder("b", "b"),
            edge("e", "a", "b"),
            materialize("m", "b", (-1.0, 0.5)),
        )
        continuous = run_incremental_graph_model(model, events, num_slots=4)
        prefix = run_incremental_graph_model(model, events[:2], num_slots=4)
        resumed_runtime = deserialize_incremental_runtime(
            serialize_incremental_runtime(prefix.final_tensor_runtime), model
        )
        suffix = run_incremental_graph_model(
            model, events[2:], num_slots=4, initial_runtime=resumed_runtime
        )
        assert_runtime_equal(
            self, continuous.final_tensor_runtime, suffix.final_tensor_runtime
        )
        self.assertEqual(continuous.states[-1], suffix.states[-1])

    def test_public_signatures_are_event_only_and_b_zero_is_enforced(self) -> None:
        for function in (
            incremental_graph_step, forward_incremental_event_sequence,
            run_incremental_graph_model,
        ):
            parameters = inspect.signature(function).parameters
            self.assertNotIn("snapshot", parameters)
            self.assertNotIn("replay_trace", parameters)
        model = self.model()
        runtime = initialize_incremental_runtime(model, num_slots=4)
        with self.assertRaisesRegex(ValueError, "B=0"):
            incremental_graph_step(
                model, runtime, placeholder("p", "a"), retrieved_context=object()
            )
        runtime_fields = {field.name for field in fields(IncrementalTensorRuntime)}
        node_fields = {field.name for field in fields(IncrementalNodeMemory)}
        forbidden = {
            "observations", "snapshot", "adjacency", "oracle", "latent_truth",
            "branch_id", "rank", "future", "retrieved_context",
        }
        self.assertFalse(forbidden & runtime_fields)
        self.assertFalse(forbidden & node_fields)

    def test_costs_cpu_contracts_and_individually_deterministic_paths(self) -> None:
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        model = self.model()
        order_one = (
            placeholder("a", "a"), placeholder("b", "b"), edge("e", "a", "b"),
        )
        order_two = (
            placeholder("b", "b"), placeholder("a", "a"), edge("e", "a", "b"),
        )
        first = run_incremental_graph_model(model, order_one, num_slots=8)
        repeated = run_incremental_graph_model(model, order_one, num_slots=8)
        second = run_incremental_graph_model(model, order_two, num_slots=8)
        repeated_second = run_incremental_graph_model(model, order_two, num_slots=8)
        self.assertEqual(first.states, repeated.states)
        self.assertEqual(second.states, repeated_second.states)
        self.assertTrue(torch.equal(
            first.final_tensor_runtime.slots, repeated.final_tensor_runtime.slots
        ))
        self.assertEqual(first.costs[-1].event_token_count, 2)
        self.assertEqual(first.costs[-1].touched_node_count, 2)
        self.assertEqual(first.costs[-1].queried_node_count, 2)
        self.assertEqual(first.costs[-1].slot_count, 8)
        self.assertEqual(first.costs[-1].slot_element_count, 8 * 16)
        self.assertEqual(first.costs[-1].node_memory_element_count, 2 * 16)
        self.assertEqual(first.final_tensor_runtime.slots.device.type, "cpu")


def _detached(runtime: IncrementalTensorRuntime) -> IncrementalTensorRuntime:
    return IncrementalTensorRuntime(
        runtime.slots.detach().clone(),
        tuple(IncrementalNodeMemory(
            node.node_id, node.hidden.detach().clone(), node.is_materialized,
            node.is_placeholder, node.observation_digest,
        ) for node in runtime.nodes),
        runtime.seen_edges, runtime.processed_event_ids, runtime.model_digest,
    )


if __name__ == "__main__":
    unittest.main()
