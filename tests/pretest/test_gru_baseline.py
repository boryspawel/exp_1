import unittest
import torch
from experiments_lab.pretest.models import (
    NonGraphGRUBaseline, GRUTensorState, tensor_state_to_full_model_state,
    run_gru_baseline, compute_gru_loss,
)
from experiments_lab.pretest.contracts import (
    CreateMaterializedNode, EventId, EventMetadata, MaterializedNode,
    NodeGaussianState, NodeId, ObservedSnapshot, OracleState, PlaceholderNode,
)
from experiments_lab.pretest.replay import replay_events

def event(step, node_id, value):
    return CreateMaterializedNode(EventMetadata(EventId(str(step)), step), MaterializedNode(NodeId(node_id), value))

class GRUTest(unittest.TestCase):
    def test_cpu_tensor_conversion_and_replay(self):
        self.assertEqual(torch.__version__, "2.5.1+cpu")
        model = NonGraphGRUBaseline()
        snapshot = ObservedSnapshot((MaterializedNode(NodeId("a"), (1.0, 2.0)),), (PlaceholderNode(NodeId("p")),))
        tensor_state = model.tensor_state(snapshot, model.initial_hidden())
        self.assertIsInstance(tensor_state, GRUTensorState)
        self.assertTrue(all(item.mean.requires_grad for item in tensor_state.nodes))
        state = tensor_state_to_full_model_state(tensor_state)
        self.assertEqual(tuple(str(item.node_id) for item in state.entries), ("a", "p"))
        trace = replay_events((event(0, "a", (1.0, 2.0)), event(1, "b", (3.0, 4.0))))
        result = run_gru_baseline(model, trace)
        self.assertEqual(len(result.states), 2)
        self.assertEqual(len(result.revisions), 2)
        self.assertEqual(result.revisions[0].entries, ())

    def test_loss_retains_gradients_and_rejects_off_diagonal_oracle(self):
        model = NonGraphGRUBaseline()
        snapshot = ObservedSnapshot(materialized_nodes=(MaterializedNode(NodeId("a"), (1.0, 2.0)),))
        predicted = model.tensor_state(snapshot, model.initial_hidden())
        oracle = OracleState((NodeGaussianState(NodeId("a"), (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),))
        loss = compute_gru_loss(predicted, oracle)
        self.assertIsNotNone(loss.total.grad_fn)
        loss.total.backward()
        self.assertIsNotNone(model.mean_head.weight.grad)
        bad = OracleState((NodeGaussianState(NodeId("a"), (0.0, 0.0), ((1.0, 0.1), (0.1, 1.0))),))
        with self.assertRaisesRegex(ValueError, "oracle covariance"):
            compute_gru_loss(predicted, bad)

if __name__ == "__main__":
    unittest.main()
