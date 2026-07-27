"""Focused PRE-08 exact oracle-revision tests."""
from dataclasses import fields
from pathlib import Path
import unittest

from experiments_lab.pretest.contracts import (
    CreatePlaceholder,
    EventId,
    EventMetadata,
    MaterializePlaceholder,
    MaterializedNode,
    NodeGaussianState,
    NodeId,
    ObservedSnapshot,
    OracleState,
    PlaceholderNode,
    RevealObservation,
    RevealObservedEdge,
    from_json as contract_from_json,
    to_json as contract_to_json,
)
from experiments_lab.pretest.generators import (
    LinearGaussianG1Config,
    TopologyG1Config,
    generate_linear_gaussian,
    generate_topology,
)
from experiments_lab.pretest.oracle import (
    compute_replay_revisions,
    compute_revision_field,
)
from experiments_lab.pretest.replay import (
    build_replay_events,
    replay_batches,
    replay_events,
)
from experiments_lab.pretest.reproducibility import read_json


def _state(node_id: str, mean: tuple[float, ...], diagonal: tuple[float, ...]) -> NodeGaussianState:
    size = len(mean)
    covariance = tuple(
        tuple(diagonal[row] if row == column else 0.0 for column in range(size))
        for row in range(size)
    )
    return NodeGaussianState(NodeId(node_id), mean, covariance)


def _all_zero(field) -> bool:
    return all(
        value == 0.0
        for entry in field.entries
        for value in entry.mean_delta
        + tuple(value for row in entry.covariance_delta for value in row)
    )


class OracleRevisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        experiment = read_json(Path("configs/pretest/tiny.json"))
        sections = {section.name: section for section in experiment.sections}
        cls.state_config = LinearGaussianG1Config.from_section(
            sections["generator.state.g1"]
        )
        cls.topology_config = TopologyG1Config.from_section(
            sections["generator.topology.g1"]
        )
        cls.topology = generate_topology(cls.topology_config, 42)
        cls.sample = generate_linear_gaussian(cls.topology, cls.state_config, 7)
        cls.events = build_replay_events(cls.topology, cls.sample)
        cls.replay = replay_events(cls.events)
        cls.revisions = compute_replay_revisions(
            cls.replay, cls.topology, cls.state_config
        )

    def test_identical_states_produce_zero_field(self) -> None:
        snapshot = ObservedSnapshot(
            placeholder_nodes=(PlaceholderNode(NodeId("node-a")),)
        )
        state = OracleState((_state("node-a", (0.5, -0.25), (1.0, 2.0)),))
        field = compute_revision_field(snapshot, state, snapshot, state, "event")
        self.assertEqual(tuple(entry.node_id for entry in field.entries), ("node-a",))
        self.assertTrue(_all_zero(field))

    def test_new_node_is_excluded_until_it_has_a_prior_state(self) -> None:
        previous_snapshot = ObservedSnapshot(
            placeholder_nodes=(PlaceholderNode(NodeId("node-a")),)
        )
        current_snapshot = ObservedSnapshot(
            placeholder_nodes=(
                PlaceholderNode(NodeId("node-b")),
                PlaceholderNode(NodeId("node-a")),
            )
        )
        previous_state = OracleState((_state("node-a", (0.0,), (1.0,)),))
        current_state = OracleState(
            (_state("node-b", (0.0,), (2.0,)), _state("node-a", (0.0,), (1.0,)))
        )
        field = compute_revision_field(
            previous_snapshot, previous_state, current_snapshot, current_state
        )
        self.assertEqual(tuple(entry.node_id for entry in field.entries), ("node-a",))

    def test_direct_subtraction_alignment_order_and_json_round_trip(self) -> None:
        snapshot = ObservedSnapshot(
            placeholder_nodes=(
                PlaceholderNode(NodeId("node-b")),
                PlaceholderNode(NodeId("node-a")),
            )
        )
        previous = OracleState(
            (
                _state("node-b", (2.0, 4.0), (5.0, 7.0)),
                _state("node-a", (1.0, 3.0), (2.0, 4.0)),
            )
        )
        current = OracleState(
            (
                _state("node-a", (1.5, 2.0), (1.5, 5.0)),
                _state("node-b", (3.0, 1.0), (6.0, 6.5)),
            )
        )
        field = compute_revision_field(snapshot, previous, snapshot, current)
        self.assertEqual(tuple(entry.node_id for entry in field.entries), ("node-a", "node-b"))
        self.assertEqual(field.node(NodeId("node-a")).mean_delta, (0.5, -1.0))
        self.assertEqual(
            field.node(NodeId("node-b")).covariance_delta,
            ((1.0, 0.0), (0.0, -0.5)),
        )
        encoded = contract_to_json(field)
        self.assertEqual(contract_to_json(contract_from_json(encoded)), encoded)

    def test_placeholder_materialization_preserves_revision_continuity(self) -> None:
        index = next(
            index
            for index, event in enumerate(self.events)
            if isinstance(event, MaterializePlaceholder)
        )
        node_id = self.events[index].node.node_id
        self.assertIsInstance(
            self.replay.snapshots[index - 1].node(node_id), PlaceholderNode
        )
        self.assertIsInstance(
            self.replay.snapshots[index].node(node_id), MaterializedNode
        )
        self.assertIsNotNone(self.revisions.revisions[index].node(node_id))

    def test_revealed_observation_revises_existing_placeholder(self) -> None:
        node = min(self.topology.nodes, key=lambda item: item.topological_rank)
        observation = next(
            item.observation
            for item in self.sample.observations
            if item.node_id == node.node_id
        )
        events = (
            CreatePlaceholder(
                EventMetadata(EventId("placeholder"), 0),
                PlaceholderNode(NodeId(node.node_id)),
            ),
            RevealObservation(
                EventMetadata(EventId("observation"), 1),
                NodeId(node.node_id),
                observation,
            ),
        )
        result = compute_replay_revisions(
            replay_events(events), self.topology, self.state_config
        )
        entry = result.revisions[1].node(NodeId(node.node_id))
        self.assertIsNotNone(entry)
        self.assertTrue(
            any(value != 0.0 for value in entry.mean_delta)
            or any(value != 0.0 for row in entry.covariance_delta for value in row)
        )

    def test_revealed_edge_revises_existing_nodes(self) -> None:
        index = next(
            index
            for index, event in enumerate(self.events)
            if isinstance(event, RevealObservedEdge)
        )
        field = self.revisions.revisions[index]
        self.assertTrue(field.entries)
        self.assertFalse(_all_zero(field))

    def test_one_revision_per_event_batches_and_prefix_no_future_leakage(self) -> None:
        self.assertEqual(len(self.revisions.states), len(self.events))
        self.assertEqual(len(self.revisions.revisions), len(self.events))
        self.assertEqual(
            self.revisions.event_ids,
            tuple(str(event.metadata.event_id) for event in self.events),
        )
        midpoint = len(self.events) // 2
        batched = replay_batches((self.events[:midpoint], self.events[midpoint:]))
        self.assertEqual(
            compute_replay_revisions(batched, self.topology, self.state_config),
            self.revisions,
        )
        prefix = replay_events(self.events[:midpoint])
        prefix_result = compute_replay_revisions(
            prefix, self.topology, self.state_config
        )
        self.assertEqual(
            prefix_result.states, self.revisions.states[:midpoint]
        )
        self.assertEqual(
            prefix_result.revisions, self.revisions.revisions[:midpoint]
        )

    def test_telescoping_mean_and_covariance_deltas(self) -> None:
        states = (self.revisions.initial_state,) + self.revisions.states
        node_id = next(
            str(entry.node_id) for state in states for entry in state.entries
        )
        first = next(
            index for index, state in enumerate(states) if state.node(NodeId(node_id))
        )
        start = states[first].node(NodeId(node_id))
        final = states[-1].node(NodeId(node_id))
        mean_sum = [0.0] * len(start.mean)
        covariance_sum = [
            [0.0] * len(start.mean) for _ in range(len(start.mean))
        ]
        for transition in range(first, len(states) - 1):
            entry = self.revisions.revisions[transition].node(NodeId(node_id))
            self.assertIsNotNone(entry)
            for coordinate, value in enumerate(entry.mean_delta):
                mean_sum[coordinate] += value
            for row, values in enumerate(entry.covariance_delta):
                for column, value in enumerate(values):
                    covariance_sum[row][column] += value
        for coordinate, value in enumerate(mean_sum):
            self.assertAlmostEqual(
                value, final.mean[coordinate] - start.mean[coordinate], places=12
            )
        for row, values in enumerate(covariance_sum):
            for column, value in enumerate(values):
                self.assertAlmostEqual(
                    value,
                    final.covariance[row][column] - start.covariance[row][column],
                    places=12,
                )

    def test_idempotent_event_produces_zero_revision(self) -> None:
        trace = replay_events((self.events[0], self.events[0]))
        result = compute_replay_revisions(trace, self.topology, self.state_config)
        self.assertTrue(_all_zero(result.revisions[1]))

    def test_ingest_paths_have_distinct_intermediate_revisions_and_same_final_state(self) -> None:
        topological = [
            node.node_id
            for node in sorted(self.topology.nodes, key=lambda node: node.topological_rank)
        ]
        reverse = list(reversed(topological))
        results = []
        for order in (topological, reverse):
            trace = replay_events(
                build_replay_events(self.topology, self.sample, order)
            )
            results.append(
                compute_replay_revisions(trace, self.topology, self.state_config)
            )
        self.assertNotEqual(results[0].revisions, results[1].revisions)
        self.assertEqual(results[0].states[-1], results[1].states[-1])

    def test_validation_rejects_domain_and_dimension_mismatch(self) -> None:
        snapshot_a = ObservedSnapshot(
            placeholder_nodes=(PlaceholderNode(NodeId("node-a")),)
        )
        snapshot_b = ObservedSnapshot(
            placeholder_nodes=(PlaceholderNode(NodeId("node-b")),)
        )
        state_a = OracleState((_state("node-a", (0.0,), (1.0,)),))
        state_b = OracleState((_state("node-b", (0.0,), (1.0,)),))
        with self.assertRaisesRegex(ValueError, "domain mismatch"):
            compute_revision_field(snapshot_a, state_b, snapshot_b, state_b)
        wider = OracleState((_state("node-a", (0.0, 0.0), (1.0, 1.0)),))
        with self.assertRaisesRegex(ValueError, "mean dimension"):
            compute_revision_field(snapshot_a, state_a, snapshot_a, wider)

    def test_revision_visibility_and_deterministic_trace_identity(self) -> None:
        again = compute_replay_revisions(
            self.replay, self.topology, self.state_config
        )
        self.assertEqual(again, self.revisions)
        forbidden = {
            "branch_id",
            "latent",
            "latent_state",
            "latent_vector",
            "future_graph",
            "future_snapshot",
            "resource_latent",
        }
        self.assertFalse(
            forbidden & {field.name for field in fields(type(self.revisions))}
        )
        for field in self.revisions.revisions:
            self.assertFalse(
                forbidden & {item.name for item in fields(type(field))}
            )
            for entry in field.entries:
                self.assertFalse(
                    forbidden & {item.name for item in fields(type(entry))}
                )


if __name__ == "__main__":
    unittest.main()
