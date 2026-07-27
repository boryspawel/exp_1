import unittest
from scripts.export_pretest_component import build_payload
class ExportTest(unittest.TestCase):
 def test_payload_is_deterministic_and_separates_truth(self):
  a=build_payload(); b=build_payload(); self.assertEqual(a,b)
  visible=str(a["model_visible_view"]).lower()
  for token in ("branch_id","latent","resource_latent","branch_latents","node_latents"): self.assertNotIn(token,visible)
  ids={x["node_id"] for x in a["generator_view"]["nodes"]}
  self.assertEqual(ids,{x["node_id"] for x in a["model_visible_view"]["node_observations"]})
  self.assertEqual(ids,{x["node_id"] for x in a["oracle"]["final_state"]})
if __name__=="__main__":unittest.main()
