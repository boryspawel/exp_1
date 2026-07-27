"""Focused model-free checks for PRE-15B2 aggregation."""
from __future__ import annotations
import math
import unittest

from experiments_lab.pretest.experiments.smoke_aggregation import (
    _percentile, aggregate_pre15_smoke, canonical_smoke_aggregation_json,
    paired_bootstrap, smoke_aggregation_from_payload,
)

CONFIG = "configs/pretest/pre15_smoke.json"
RAW = "artifacts/pretest/pre15_smoke_raw_results.json"
SUPPLEMENT = "artifacts/pretest/pre15_smoke_teacher_gap_supplement.json"


class Pre15SmokeAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = aggregate_pre15_smoke(config_path=CONFIG, raw_results_path=RAW, teacher_gap_supplement_path=SUPPLEMENT)
        cls.payload = cls.result.to_payload()

    def test_valid_sources_resolve(self): self.assertEqual(self.payload["source"]["raw_task_count"], 106)
    def test_five_tasks_resolve(self): self.assertEqual(len(self.payload["aggregation_task_results"]), 5)
    def test_h_rev_endpoint(self): self.assertEqual(self.payload["hypotheses"]["H_REV"]["analysis_name"], "H_REV")
    def test_h_path_direct_endpoint(self): self.assertEqual(self.payload["hypotheses"]["H_PATH"]["analysis_name"], "H_PATH")
    def test_h_graph_has_three_comparisons(self): self.assertEqual(len(self.payload["benchmarks"]["H_GRAPH"]["comparisons"]), 3)
    def test_teacher_gap_uses_all_records(self): self.assertEqual(self.payload["descriptive"]["E_TEACHER_GAP"]["comparison_record_count"], 24)
    def test_slot_budgets_resolve(self): self.assertEqual(set(self.payload["descriptive"]["E_SLOT"]["by_slot_budget"]), {"1","4","8"})
    def test_bootstrap_is_repeatable(self): self.assertEqual(paired_bootstrap([-1.,2.], seed=3, direction="lower_is_better"), paired_bootstrap([-1.,2.], seed=3, direction="lower_is_better"))
    def test_percentile_interpolation(self): self.assertEqual(_percentile([0.,10.], .25), 2.5)
    def test_component_analysis_unit(self): self.assertEqual(self.payload["hypotheses"]["H_REV"]["paired_bootstrap"]["component_count"], 6)
    def test_canonical_serialization_stable(self): self.assertEqual(canonical_smoke_aggregation_json(self.result), canonical_smoke_aggregation_json(smoke_aggregation_from_payload(self.payload)))
    def test_no_confirmatory_decision(self): self.assertFalse(self.payload["safety"]["confirmatory_decision_permitted"])
    def test_numeric_bootstrap_values_are_finite(self): self.assertTrue(all(math.isfinite(float(x)) for x in self.payload["hypotheses"]["H_REV"]["paired_bootstrap"].values() if isinstance(x,(int,float))))

