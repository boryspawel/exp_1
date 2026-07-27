"""Focused PRE-02 contract tests."""
import ast
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
import tempfile
import unittest

from experiments_lab.pretest.contracts import *


class ContractsTest(unittest.TestCase):
    def setUp(self):
        self.time = NodeTime(1, 2)
        self.mat = MaterializedNode(NodeId("a"), (1.0, 2), self.time)
        self.ph = PlaceholderNode(NodeId("b"))
        self.edge = ObservedEdge(NodeId("b"), NodeId("a"))
        self.meta = EventMetadata(EventId("e"), 0, 3)
        self.entry = NodeGaussianState(NodeId("a"), (0.0, 1), ((1, 0), (0, 1)))

    def test_nodes_snapshot_and_canonicality(self):
        first = ObservedSnapshot((self.mat,), (self.ph,), (self.edge,))
        second = ObservedSnapshot((self.mat,), (self.ph,), (self.edge,))
        self.assertEqual(first, second)
        self.assertEqual(first.node(NodeId("a")), self.mat)
        with self.assertRaises(FrozenInstanceError):
            self.mat.node_id = NodeId("x")
        with self.assertRaises(ValueError):
            MaterializedNode(NodeId(""), (1.0,))
        with self.assertRaises(ValueError):
            MaterializedNode(NodeId("x"), (float("nan"),))
        with self.assertRaises(ValueError):
            NodeGaussianState(NodeId("x"), (1,), ((1, 2),))
        with self.assertRaises(ValueError):
            ObservedSnapshot((self.mat,), (PlaceholderNode(NodeId("a")),))
        with self.assertRaises(ValueError):
            ObservedSnapshot((self.mat, self.mat))
        with self.assertRaises(ValueError):
            ObservedSnapshot((self.mat,), (), (ObservedEdge(NodeId("a"), NodeId("x")),))
        with self.assertRaises(ValueError):
            ObservedSnapshot((self.mat, MaterializedNode(NodeId("c"), (1,))), (), (ObservedEdge(NodeId("a"), NodeId("c")), ObservedEdge(NodeId("a"), NodeId("c"))))

    def test_events_states_revisions_and_json(self):
        events = (
            CreateMaterializedNode(self.meta, self.mat),
            CreatePlaceholder(self.meta, self.ph),
            MaterializePlaceholder(self.meta, self.mat),
            RevealObservedEdge(self.meta, self.edge),
            RevealObservation(self.meta, NodeId("a"), (1.0,), self.time),
        )
        state_entries = (self.entry, NodeGaussianState(NodeId("b"), (0,), ((1,),)))
        values = (
            self.time, self.mat, self.ph, self.edge, self.meta, *events,
            ObservedSnapshot((self.mat,), (self.ph,), (self.edge,)),
            LatentNodeTruth(NodeId("a"), (3,)), AuditMetadata(RunId("run"), 7, BranchId("branch")),
            self.entry, OracleState(state_entries), FullModelState(tuple(reversed(state_entries))),
            IncrementalModelState(state_entries, ((1,), (2, 3))), IncrementalModelState((), ()),
            RevisionEntry(NodeId("a"), (1,), ((2,),)),
            RevisionField((RevisionEntry(NodeId("b"), (0,), ((0,),)), RevisionEntry(NodeId("a"), (1,), ((2,),)))),
        )
        for value in values:
            self.assertEqual(from_json(to_json(value)), value)
        self.assertEqual(to_json(OracleState(state_entries)), to_json(OracleState(tuple(reversed(state_entries)))))
        self.assertEqual(IncrementalModelState((), ()).memory_slots, ())
        with self.assertRaises(ValueError):
            from_envelope({"schema_version": 2, "contract_type": "NodeTime", "payload": {}})
        with self.assertRaises(ValueError):
            from_envelope({"schema_version": 1, "contract_type": "Nope", "payload": {}})
        envelope = to_envelope(self.mat)
        del envelope["payload"]["node_id"]
        with self.assertRaises(ValueError):
            from_envelope(envelope)
        envelope = to_envelope(self.mat)
        envelope["payload"]["extra"] = 1
        with self.assertRaises(ValueError):
            from_envelope(envelope)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            write_json(self.mat, path)
            self.assertEqual(read_json(path), self.mat)

    def test_visibility_and_python_311_grammar(self):
        forbidden = {"latent_state", "latent", "z", "branch_id", "oracle_state", "posterior", "future_graph", "future_observations"}
        for cls in (MaterializedNode, PlaceholderNode, ObservedEdge, ObservedSnapshot,
                    EventMetadata, CreateMaterializedNode, CreatePlaceholder,
                    MaterializePlaceholder, RevealObservedEdge, RevealObservation):
            self.assertFalse(forbidden & {field.name for field in fields(cls)})
        root = Path(__file__).parents[2]
        for path in (*root.joinpath("src").rglob("*.py"), *root.joinpath("tests").rglob("*.py")):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 11))


if __name__ == "__main__":
    unittest.main()
