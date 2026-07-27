"""Focused exact Gaussian oracle tests."""
from dataclasses import fields, replace
from pathlib import Path
import random
import unittest

from experiments_lab.pretest.contracts import MaterializedNode, NodeId, ObservedEdge, ObservedSnapshot, PlaceholderNode
from experiments_lab.pretest.generators import EdgeKind, GeneratedTopology, LinearGaussianG1Config, TopologyEdge, TopologyG1Config, TopologyNode, generate_topology
from experiments_lab.pretest.oracle import build_snapshot_prior, compute_exact_posterior
from experiments_lab.pretest.reproducibility import read_json


class LinearGaussianOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        experiment=read_json(Path("configs/pretest/tiny.json")); sections={x.name:x for x in experiment.sections}
        cls.config=LinearGaussianG1Config.from_section(sections["generator.state.g1"])
        cls.topology=generate_topology(TopologyG1Config.from_section(sections["generator.topology.g1"]),42)

    def test_empty_observations_return_prior_for_placeholders(self) -> None:
        placeholders=tuple(PlaceholderNode(NodeId(node.node_id)) for node in self.topology.nodes)
        edges=tuple(ObservedEdge(NodeId(edge.source_id),NodeId(edge.target_id)) for edge in self.topology.edges)
        snapshot=ObservedSnapshot((),placeholders,edges)
        prior=build_snapshot_prior(snapshot,self.topology,self.config)
        state=compute_exact_posterior(snapshot,prior)
        self.assertEqual(len(state.entries),len(placeholders))
        for index,entry in enumerate(state.entries):
            self.assertEqual(entry.mean,(0.0,)*self.config.latent_dim)
            self.assertAlmostEqual(entry.covariance[0][0],prior.node_covariance[index][index])

    def test_scalar_root_matches_closed_form(self) -> None:
        topology=GeneratedTopology("topology-root","d",0,(TopologyNode("r","branch-00",None,0,0,0),),())
        config=replace(self.config,latent_dim=1)
        snapshot=ObservedSnapshot((MaterializedNode(NodeId("r"),(2.0,)),),(),())
        prior=build_snapshot_prior(snapshot,topology,config)
        result=compute_exact_posterior(snapshot,prior).entries[0]
        k=config.resource_weight**2*config.resource_std**2+config.branch_weight**2*config.branch_std**2+config.latent_noise_std**2
        s=config.observation_scale**2*k+config.observation_noise_std**2
        self.assertAlmostEqual(result.mean[0],config.observation_scale*k*2.0/s)
        self.assertAlmostEqual(result.covariance[0][0],k-config.observation_scale**2*k*k/s)

    def test_primary_chain_placeholder_and_added_parent_observation(self) -> None:
        nodes=(TopologyNode("p","branch-00",None,0,0,0),TopologyNode("c","branch-00","p",1,1,1))
        topology=GeneratedTopology("topology-chain","d",0,nodes,(TopologyEdge("p","c",EdgeKind.PRIMARY),))
        config=replace(self.config,latent_dim=1)
        edge=ObservedEdge(NodeId("p"),NodeId("c"))
        child_only=ObservedSnapshot((MaterializedNode(NodeId("c"),(1.0,)),),(PlaceholderNode(NodeId("p")),),(edge,))
        prior=build_snapshot_prior(child_only,topology,config)
        first=compute_exact_posterior(child_only,prior)
        both=ObservedSnapshot((MaterializedNode(NodeId("c"),(1.0,)),MaterializedNode(NodeId("p"),(0.5,))),(),(edge,))
        second=compute_exact_posterior(both,build_snapshot_prior(both,topology,config))
        self.assertEqual({str(x.node_id) for x in first.entries},{"p","c"})
        for node_id in ("p","c"):
            self.assertLessEqual(second.node(NodeId(node_id)).covariance[0][0],first.node(NodeId(node_id)).covariance[0][0]+1e-12)

    def test_revealed_cross_edge_changes_prior_unrevealed_does_not(self) -> None:
        nodes=(TopologyNode("a","branch-00",None,0,0,0),TopologyNode("b","branch-01",None,1,1,1))
        topology=GeneratedTopology("topology-cross","d",0,nodes,(TopologyEdge("a","b",EdgeKind.CROSS_BRANCH),))
        base=ObservedSnapshot((),(PlaceholderNode(NodeId("a")),PlaceholderNode(NodeId("b"))),())
        revealed=ObservedSnapshot((),base.placeholder_nodes,(ObservedEdge(NodeId("a"),NodeId("b")),))
        self.assertNotEqual(build_snapshot_prior(base,topology,self.config).node_covariance,build_snapshot_prior(revealed,topology,self.config).node_covariance)
        future=GeneratedTopology("topology-future","d",0,nodes+(TopologyNode("future","branch-02",None,2,2,2),),(TopologyEdge("a","b",EdgeKind.CROSS_BRANCH),))
        self.assertEqual(build_snapshot_prior(base,topology,self.config),build_snapshot_prior(base,future,self.config))

    def test_ordering_determinism_and_visibility(self) -> None:
        first,second=self.topology.nodes[:2]
        snapshot=ObservedSnapshot((MaterializedNode(NodeId(first.node_id),(1.0,)*3),),(PlaceholderNode(NodeId(second.node_id)),),())
        prior=build_snapshot_prior(snapshot,self.topology,self.config)
        self.assertEqual(compute_exact_posterior(snapshot,prior),compute_exact_posterior(snapshot,prior))
        self.assertNotIn("branch_id",{field.name for field in fields(type(prior))})
        self.assertNotIn("latent",{field.name for field in fields(type(prior))})

    def test_scalar_monte_carlo_gain_and_residual_variance(self) -> None:
        rng=random.Random(123); k=1.7; r=0.4; count=12000
        pairs=[]
        for _ in range(count):
            z=rng.gauss(0,k**0.5); y=z+rng.gauss(0,r**0.5); pairs.append((z,y))
        gain=sum(z*y for z,y in pairs)/sum(y*y for _,y in pairs)
        residual=sum((z-gain*y)**2 for z,y in pairs)/count
        self.assertAlmostEqual(gain,k/(k+r),delta=0.03)
        self.assertAlmostEqual(residual,k*r/(k+r),delta=0.04)


if __name__=="__main__":
    unittest.main()
