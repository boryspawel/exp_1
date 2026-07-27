#!/usr/bin/env python3
"""Execute the frozen PRE-15 smoke plan and emit canonical raw JSON."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from experiments_lab.pretest.experiments import (
    canonical_smoke_execution_json, execute_pre15_smoke,
)


def build_pre15_smoke_raw_results(config_path: str | Path) -> dict[str, object]:
    return execute_pre15_smoke(config_path).to_payload()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute only the frozen PRE-15 smoke plan."
    )
    parser.add_argument(
        "--config", type=Path, required=True,
        help="must be the frozen configs/pretest/pre15_smoke.json content",
    )
    args = parser.parse_args(argv)
    execution = execute_pre15_smoke(args.config)
    print(canonical_smoke_execution_json(execution))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
