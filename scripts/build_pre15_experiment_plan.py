#!/usr/bin/env python3
"""Compile a canonical PRE-15A run plan without executing experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from experiments_lab.pretest.experiments.protocol import build_experiment_plan


def build_pre15_experiment_plan(config_path: str | Path) -> dict[str, object]:
    """Validate ``config_path`` and return its creation-independent plan payload."""
    path = Path(config_path)
    return build_experiment_plan(path).payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile a PRE-15A protocol plan; no models are executed."
    )
    parser.add_argument(
        "--config", type=Path, required=True,
        help="strict PRE-15 smoke or confirmatory JSON configuration",
    )
    args = parser.parse_args(argv)
    payload = build_pre15_experiment_plan(args.config)
    print(json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
