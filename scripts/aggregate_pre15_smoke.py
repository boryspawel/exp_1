"""Emit the canonical, model-free PRE-15 smoke aggregation."""
from __future__ import annotations
import argparse
import sys
from experiments_lab.pretest.experiments.smoke_aggregation import aggregate_pre15_smoke, canonical_smoke_aggregation_json

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-results", required=True)
    parser.add_argument("--teacher-gap-supplement", required=True)
    args = parser.parse_args()
    result = aggregate_pre15_smoke(config_path=args.config, raw_results_path=args.raw_results, teacher_gap_supplement_path=args.teacher_gap_supplement)
    sys.stdout.write(canonical_smoke_aggregation_json(result))

if __name__ == "__main__": main()
