"""Focused PRE-07 deterministic replay tests."""
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
import unittest
from experiments_lab.pretest.contracts import (
    CreateMaterializedNode,CreatePlaceholder,EventId,EventMetadata,MaterializedNode,
    NodeId,ObservedEdge,PlaceholderNode,RevealObservedEdge,
)
from experiments_lab.pretest.generators import LinearGaussianG1Config,TopologyG1Config,generate_linear_gaussian,generate_topology
from experiments_lab.pretest.oracle import build_snapshot_prior,compute_exact_posterior
from experiments_lab.pretest.replay import apply_event,build_replay_events,empty_snapshot,replay_batches,replay_events
from experiments_lab.pretest.reproducibility import read_json


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls)->None:
        experiment=read_json(Path("configs/pretest/tiny.json")); sections={x.name:x for x in experiment.sections}
        cls.state_config=LinearGaussianG1Config.from_section(sections["generator.state.g1"])
        cls.topology_config=TopologyG1Config.from_section(sections["generator.topology.g1"])
        cls.topology=generate_topology(cls.topology_config,42)
        cls.sample=generate_linear_gaussian(cls.topology,cls.state_config,7)
        cls.events=build_replay_events(cls.topology,cls.sample)

    def test_empty_replay(self)->None:
        trace=replay_events(())
        self.assertEqual(trace.initial_snapshot,empty_snapshot())
        self.assertEqual(trace.final_snapshot,empty_snapshot())
        self.assertEqual(trace.snapshots,())

    def test_materialized_creation_and_edge_revelation(self)->None:
        first=next(event for event in self.events if isinstance(event,CreateMaterializedNode))
        snapshot=apply_event(empty_snapshot(),first)
        self.assertIsInstance(snapshot.node(first.node.node_id),MaterializedNode)
        edge_event=next(event for event in self.events if isinstance(event,RevealObservedEdge))
        prefix=self.events[:self.events.index(edge_event)+1]
        snapshot=replay_events(prefix).final_snapshot
        self.assertIn(edge_event.edge,snapshot.observed_edges)

    def test_child_before_parent_placeholder_and_materialization(self)->None:
        trace=replay_events(self.events)
        placeholder_index=next(i for i,event in enumerate(self.events) if isinstance(event,CreatePlaceholder))
        placeholder_event=self.events[placeholder_index]
        self.assertIsInstance(trace.snapshots[placeholder_index].node(placeholder_event.node.node_id),PlaceholderNode)
        materialize_index=next(i for i,event in enumerate(self.events) if event.__class__.__name__=="MaterializePlaceholder" and event.node.node_id==placeholder_event.node.node_id)
        self.assertIsInstance(trace.snapshots[materialize_index].node(placeholder_event.node.node_id),MaterializedNode)
        self.assertTrue(set(trace.snapshots[placeholder_index].observed_edges)<=set(trace.snapshots[materialize_index].observed_edges))

    def test_idempotency_and_duplicate_event_id_conflict(self)->None:
        first=self.events[0]
        trace=replay_events((first,first))
        self.assertEqual(trace.snapshots[0],trace.snapshots[1])
        self.assertEqual(replay_events(self.events, replay_events(self.events).final_snapshot).final_snapshot,replay_events(self.events).final_snapshot)
        conflict=CreatePlaceholder(first.metadata,PlaceholderNode(NodeId("conflict")))
        with self.assertRaisesRegex(ValueError,"duplicate event_id"):
            replay_events((first,conflict))

    def test_conflicting_observation_and_missing_edge_endpoint(self)->None:
        event=next(event for event in self.events if isinstance(event,CreateMaterializedNode))
        snapshot=apply_event(empty_snapshot(),event)
        conflicting=CreateMaterializedNode(EventMetadata(EventId("different"),1),MaterializedNode(event.node.node_id,tuple(x+1 for x in event.node.observation)))
        with self.assertRaisesRegex(ValueError,"conflicting"):
            apply_event(snapshot,conflicting)
        edge=RevealObservedEdge(EventMetadata(EventId("edge"),2),ObservedEdge(NodeId("missing"),event.node.node_id))
        with self.assertRaisesRegex(ValueError,"endpoint"):
            apply_event(snapshot,edge)

    def test_immutable_append_only_prefixes_and_endpoint_invariant(self)->None:
        trace=replay_events(self.events); previous=trace.initial_snapshot
        for snapshot in trace.snapshots:
            self.assertLessEqual(set(previous.observed_edges),set(snapshot.observed_edges))
            known={node.node_id for node in snapshot.materialized_nodes+snapshot.placeholder_nodes}
            self.assertTrue(all(edge.parent_id in known and edge.child_id in known for edge in snapshot.observed_edges))
            previous=snapshot
        with self.assertRaises(FrozenInstanceError):
            trace.final_snapshot.materialized_nodes=()

    def test_no_future_leakage_in_prefixes(self)->None:
        trace=replay_events(self.events)
        for index,snapshot in enumerate(trace.snapshots):
            applied=self.events[:index+1]
            observed_ids={str(event.node.node_id) for event in applied if isinstance(event,CreateMaterializedNode)}
            observed_ids|={str(event.node.node_id) for event in applied if event.__class__.__name__=="MaterializePlaceholder"}
            self.assertEqual({str(node.node_id) for node in snapshot.materialized_nodes},observed_ids)
            revealed={event.edge for event in applied if isinstance(event,RevealObservedEdge)}
            self.assertEqual(set(snapshot.observed_edges),revealed)

    def test_paths_converge_but_intermediate_snapshots_can_differ(self)->None:
        topological=[node.node_id for node in sorted(self.topology.nodes,key=lambda node:node.topological_rank)]
        reverse=list(reversed(topological))
        shuffled=topological[::2]+topological[1::2]
        traces=[replay_events(build_replay_events(self.topology,self.sample,order)) for order in (topological,reverse,shuffled)]
        self.assertEqual(traces[0].final_snapshot,traces[1].final_snapshot)
        self.assertEqual(traces[1].final_snapshot,traces[2].final_snapshot)
        self.assertNotEqual(traces[0].snapshots[0],traces[1].snapshots[0])
        states=[]
        for trace in traces:
            prior=build_snapshot_prior(trace.final_snapshot,self.topology,self.state_config)
            states.append(compute_exact_posterior(trace.final_snapshot,prior))
        self.assertEqual(states[0],states[1]); self.assertEqual(states[1],states[2])

    def test_batches_prefix_reconstruction_and_oracle_every_step(self)->None:
        midpoint=len(self.events)//2
        batched=replay_batches((self.events[:midpoint],self.events[midpoint:]))
        flat=replay_events(self.events)
        self.assertEqual(batched,flat)
        for count,snapshot in enumerate(flat.snapshots,1):
            self.assertEqual(replay_events(self.events[:count]).final_snapshot,snapshot)
            prior=build_snapshot_prior(snapshot,self.topology,self.state_config)
            compute_exact_posterior(snapshot,prior)

    def test_builder_validation_and_visibility(self)->None:
        with self.assertRaisesRegex(ValueError,"permutation"):
            build_replay_events(self.topology,self.sample,("missing",))
        forbidden={"branch_id","latent_state","latent_vector","resource_latent","oracle_state"}
        for event in self.events:
            payload=event.node if hasattr(event,"node") else event.edge
            self.assertFalse(forbidden & {field.name for field in fields(type(payload))})


if __name__=="__main__":
    unittest.main()
