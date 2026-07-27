import importlib.util, unittest
from pathlib import Path
P=Path(__file__).parents[1]/'scripts/compute_real_revision_operator.py'
spec=importlib.util.spec_from_file_location('op',P); op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
class OperatorTests(unittest.TestCase):
 def test_text_hash_deterministic_no_builtin_hash_and_digest(self):
  a=op.text_hash_v1('Hi @a https://x/y #Tag')[0]; b=op.text_hash_v1('Hi @a https://x/y #Tag')[0]
  self.assertEqual(a,b); self.assertEqual(op.vec_digest(a),op.vec_digest(b)); self.assertNotIn('hash(',P.read_text())
 def test_permutation_and_isolated_node(self):
  x=[op.text_hash_v1(s)[0] for s in ('alpha','beta','gamma')]
  a,_=op.graph_state(['a','b'],x[:2],[('a','b')]); b,_=op.graph_state(['b','a'],[x[1],x[0]],[('a','b')]); self.assertEqual(a[0],b[1]); self.assertEqual(a[1],b[0])
  old,_=op.graph_state(['a'],x[:1],[]); new,_=op.graph_state(['a','c'],[x[0],x[2]],[]); self.assertEqual(old[0],new[0])
 def test_quote_changes_old_target_and_manual_two_node_result(self):
  xa=op.text_hash_v1('alpha')[0]; xb=op.text_hash_v1('beta')[0]; old,_=op.graph_state(['a'],[xa],[]); new,_=op.graph_state(['a','b'],[xa,xb],[('a','b')])
  self.assertGreater(sum((u-v)**2 for u,v in zip(old[0],new[0])),0); self.assertAlmostEqual(new[0][0],(xa[0]+.75*(xa[0]+xb[0])/2)/1.75)
  self.assertEqual(len(old),1) # new node is never part of a prior-state revision
 def test_event_order_gap_is_explicit_error(self):
  with self.assertRaises(ValueError): op.ensure_contiguous([0,2])
if __name__=='__main__': unittest.main()
