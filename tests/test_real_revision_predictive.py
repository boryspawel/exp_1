import importlib.util,unittest
from pathlib import Path
p=Path(__file__).parents[1]/'scripts/run_real_revision_predictive.py';s=importlib.util.spec_from_file_location('m',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class T(unittest.TestCase):
 def test_ridge(self):
  a=[{'target_next_event_delay_log1p':'1','x':'0'},{'target_next_event_delay_log1p':'3','x':'1'}];self.assertEqual(m.pred(a,a,[]),[2,2]);self.assertEqual(m.pred(a,a,['x']),m.pred(a,a,['x']))
if __name__=='__main__':unittest.main()
