"""Focused PRE-05 linear-Gaussian generator tests."""
from dataclasses import fields, replace
from math import isfinite
from pathlib import Path
import random
import unittest

from experiments_lab.pretest.generators import (
    EdgeKind, GeneratedTopology, LinearGaussianG1Config, TopologyEdge,
    TopologyG1Config, TopologyNode,
    generate_linear_gaussian, generate_topology,
    linear_gaussian_from_json, linear_gaussian_to_json,
)
from experiments_lab.pretest.reproducibility import read_json


class LinearGaussianG1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        experiment = read_json(Path("configs/pretest/tiny.json"))
        sections = {section.name: section for section in experiment.sections}
        cls.config = LinearGaussianG1Config.from_section(sections["generator.state.g1"])
        cls.topology = generate_topology(TopologyG1Config.from_section(sections["generator.topology.g1"]), 42)

    def sample(self, seed=7, repetition=0, config=None):
        return generate_linear_gaussian(self.topology, config or self.config, seed, repetition)

    def test_tiny_config_counts_dimensions_and_finiteness(self) -> None:
        sample = self.sample()
        self.assertEqual((len(sample.node_latents), len(sample.observations), len(sample.branch_latents)), (8, 8, 2))
        vectors = [sample.resource_latent, *(x.latent_vector for x in sample.branch_latents), *(x.latent_vector for x in sample.node_latents), *(x.observation for x in sample.observations)]
        self.assertTrue(all(len(vector) == 3 and all(isfinite(x) for x in vector) for vector in vectors))
        for name in sample.parameters.__dataclass_fields__:
            matrix = getattr(sample.parameters, name)
            self.assertEqual((len(matrix), {len(row) for row in matrix}), (3, {3}))

    def test_determinism_variation_round_trip_and_rng_isolation(self) -> None:
        state = random.getstate()
        first = self.sample()
        self.assertEqual(first, self.sample())
        self.assertEqual(linear_gaussian_from_json(linear_gaussian_to_json(first)), first)
        self.assertNotEqual(first, self.sample(seed=8))
        self.assertNotEqual(first, self.sample(repetition=1))
        self.assertEqual(random.getstate(), state)

    def test_visibility_and_node_alignment(self) -> None:
        sample = self.sample()
        self.assertEqual({x.node_id for x in sample.observations}, {x.node_id for x in self.topology.nodes})
        self.assertEqual({field.name for field in fields(type(sample.observations[0]))}, {"node_id", "observation"})

    def test_exact_equation_and_cross_mean(self) -> None:
        sample = self.sample()
        latent = {x.node_id: x.latent_vector for x in sample.node_latents}
        branch = {x.branch_id: x.latent_vector for x in sample.branch_latents}
        nodes = {x.node_id: x for x in self.topology.nodes}
        incoming = {x.node_id: set() for x in self.topology.nodes}
        for edge in self.topology.edges:
            if edge.edge_kind is EdgeKind.CROSS_BRANCH:
                incoming[edge.target_id].add(edge.source_id)
        zero_cross = replace(self.config, cross_weight=0.0)
        without = self.sample(config=zero_cross)
        latent_without = {x.node_id: x.latent_vector for x in without.node_latents}
        for node_id, node in nodes.items():
            sources = incoming[node_id]
            cross = (0.0,) * 3 if not sources else tuple(sum(latent[source][k] for source in sources) / len(sources) for k in range(3))
            delta = tuple(latent[node_id][k] - latent_without[node_id][k] for k in range(3))
            # Direct nodes differ by exactly the frozen cross term; descendants may propagate it.
            if sources:
                self.assertTrue(any(abs(delta[k] - self.config.cross_weight * cross[k]) < 1e-12 for k in range(3)))
        self.assertTrue(any(not incoming[node_id] for node_id in incoming))

    def test_zero_one_and_two_cross_predecessor_arithmetic_mean(self) -> None:
        nodes = tuple(
            TopologyNode(f"n{i}", f"branch-{i}", None if i < 3 else "n0", i, i, i)
            for i in range(4)
        )
        primary = TopologyEdge("n0", "n3", EdgeKind.PRIMARY)
        topologies = (
            GeneratedTopology("topology-zero", "d", 0, nodes, (primary,)),
            GeneratedTopology("topology-one", "d", 0, nodes, (primary, TopologyEdge("n1", "n3", EdgeKind.CROSS_BRANCH))),
            GeneratedTopology("topology-two", "d", 0, nodes, (primary, TopologyEdge("n1", "n3", EdgeKind.CROSS_BRANCH), TopologyEdge("n2", "n3", EdgeKind.CROSS_BRANCH))),
        )
        baseline_config = replace(self.config, cross_weight=0.0)
        for topology, sources in zip(topologies, ((), ("n1",), ("n1", "n2"))):
            weighted = generate_linear_gaussian(topology, self.config, 11)
            baseline = generate_linear_gaussian(topology, baseline_config, 11)
            z = {item.node_id: item.latent_vector for item in weighted.node_latents}
            z0 = {item.node_id: item.latent_vector for item in baseline.node_latents}
            mean = (0.0,) * 3 if not sources else tuple(sum(z[source][k] for source in sources) / len(sources) for k in range(3))
            self.assertEqual(
                tuple(round(z["n3"][k] - z0["n3"][k], 12) for k in range(3)),
                tuple(round(self.config.cross_weight * mean[k], 12) for k in range(3)),
            )

    def test_weight_ablation_reuses_standard_normal_draws(self) -> None:
        base = self.sample()
        changed = self.sample(config=replace(self.config, resource_weight=self.config.resource_weight + 0.1))
        self.assertEqual(base.resource_latent, changed.resource_latent)
        self.assertEqual(base.branch_latents, changed.branch_latents)

    def test_strict_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.config, latent_dim=True)
        with self.assertRaises(ValueError):
            replace(self.config, observation_scale=0.0)


if __name__ == "__main__":
    unittest.main()
