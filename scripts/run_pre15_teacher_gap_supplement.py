"""Emit the single frozen PRE-15 smoke teacher-gap supplement."""
from __future__ import annotations

import argparse

from experiments_lab.pretest.experiments import (
    build_pre15_teacher_gap_supplement,
    canonical_teacher_gap_supplement_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the narrow PRE-15 smoke teacher-gap supplement"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-results", required=True)
    arguments = parser.parse_args()
    supplement = build_pre15_teacher_gap_supplement(
        config_path=arguments.config,
        raw_results_path=arguments.raw_results,
    )
    print(canonical_teacher_gap_supplement_json(supplement))


if __name__ == "__main__":
    main()
