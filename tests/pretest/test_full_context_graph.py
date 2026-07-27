import unittest
from experiments_lab.pretest.models import *
from experiments_lab.pretest.contracts import *
class GraphTest(unittest.TestCase):
 def test_tensor_and_grad(self):
  s=ObservedSnapshot((MaterializedNode(NodeId("a"),(1.,2.)),),(PlaceholderNode(NodeId("b")),),(ObservedEdge(NodeId("a"),NodeId("b")),))
  m=FullContextGraphModel();x=build_graph_snapshot_input(s,2);y=m(x);self.assertEqual(tuple(n.node_id for n in y.nodes),("a","b"));z=sum(n.mean.sum()+n.diagonal_variance.sum() for n in y.nodes);z.backward();self.assertIsNotNone(m.mean.weight.grad)
  self.assertEqual(len(graph_tensor_state_to_full_model_state(y).entries),2)
 def test_empty(self):
  self.assertEqual(FullContextGraphModel()(build_graph_snapshot_input(ObservedSnapshot(),2)).nodes,())
if __name__=="__main__":unittest.main()
