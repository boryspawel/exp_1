import unittest
from experiments_lab.pretest.baselines import *
from experiments_lab.pretest.contracts import *
from experiments_lab.pretest.generators import LinearGaussianG1Config
from experiments_lab.pretest.replay import replay_events
C=LinearGaussianG1Config(1,1,9,8,2,3,5,7,11,4,6)
def ev(i,n,y): return CreateMaterializedNode(EventMetadata(EventId(str(i)),i),MaterializedNode(NodeId(n),(y,)))
class Test(unittest.TestCase):
 def test_rules_and_trace(self):
  s=ObservedSnapshot((MaterializedNode(NodeId("a"),(4.,)),),(PlaceholderNode(NodeId("p")),))
  v=4*25+9*49+121
  self.assertEqual(predict_snapshot(s,C,BaselineKind.ZERO_PRIOR).node(NodeId("p")).covariance,((v,),))
  self.assertEqual(predict_snapshot(s,C,BaselineKind.LAST_OBSERVATION).node(NodeId("a")).mean,(1.,))
  g=v*4/(16*v+36); self.assertAlmostEqual(predict_snapshot(s,C,BaselineKind.INDEPENDENT_GAUSSIAN).node(NodeId("a")).mean[0],g*4)
  t=replay_events((ev(0,"a",4.),ev(1,"b",12.)))
  p=run_baseline(t,C,BaselineKind.POOLED_MEAN); r=run_baseline(t,C,BaselineKind.RUNNING_MEAN)
  self.assertEqual(p.states,r.states); self.assertEqual(p.states[-1].node(NodeId("a")).mean,(2.,))
  e=run_baseline(t,C,BaselineKind.EXPONENTIAL_MOVING_AVERAGE,BaselineConfig(.5,1e-12))
  self.assertEqual(e.states[-1].node(NodeId("a")).mean,(2.,)); self.assertEqual(len(e.revisions),2)
 def test_edges_and_id(self):
  a=ObservedSnapshot((MaterializedNode(NodeId("a"),(4.,)),MaterializedNode(NodeId("b"),(8.,))))
  b=ObservedSnapshot(a.materialized_nodes,observed_edges=(ObservedEdge(NodeId("a"),NodeId("b")),))
  self.assertEqual(predict_snapshot(a,C,BaselineKind.POOLED_MEAN),predict_snapshot(b,C,BaselineKind.POOLED_MEAN))
if __name__=="__main__":unittest.main()
