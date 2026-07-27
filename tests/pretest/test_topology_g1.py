"""Focused PRE-04 G1 validation tests."""
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from experiments_lab.pretest.generators import (
    EdgeKind, EmissionOrderPolicy, IngestOrderPolicy, TopologyG1Config,
    from_json, generate_topology, to_json, validate_topology_against_config,
)
from experiments_lab.pretest.reproducibility import read_json


class G1Test(unittest.TestCase):
    def config(self) -> TopologyG1Config:
        experiment = read_json(Path("configs/pretest/tiny.json"))
        section = next(item for item in experiment.sections if item.name == "generator.topology.g1")
        return TopologyG1Config.from_section(section)

    def topology(self):
        return generate_topology(self.config(), 42)

    def test_tiny_invariants(self) -> None:
        value = self.topology()
        self.assertEqual(len(value.nodes), 8)
        self.assertEqual(len(value.edges), 8)
        self.assertEqual(sum(n.primary_parent_id is None for n in value.nodes), 1)
        self.assertEqual(sum(e.edge_kind is EdgeKind.PRIMARY for e in value.edges), 7)
        self.assertEqual(sum(e.edge_kind is EdgeKind.CROSS_BRANCH for e in value.edges), 1)
        self.assertEqual({n.topological_rank for n in value.nodes}, set(range(8)))
        self.assertEqual({n.emit_rank for n in value.nodes}, set(range(8)))
        self.assertEqual({n.ingest_rank for n in value.nodes}, set(range(8)))

    def test_determinism_and_global_random_isolation(self) -> None:
        state = random.getstate()
        first = generate_topology(self.config(), 7)
        self.assertEqual(first, generate_topology(self.config(), 7))
        self.assertEqual(state, random.getstate())
        self.assertNotEqual(first, generate_topology(self.config(), 8))
        self.assertNotEqual(first, generate_topology(self.config(), 7, 1))

    def test_json_round_trip_and_cross_process_stability(self) -> None:
        value = self.topology()
        self.assertEqual(from_json(to_json(value)), value)
        code = (
            "from pathlib import Path; from experiments_lab.pretest.reproducibility import read_json; "
            "from experiments_lab.pretest.generators import TopologyG1Config,generate_topology,to_json; "
            "e=read_json(Path('configs/pretest/tiny.json')); "
            "c=TopologyG1Config.from_section(next(s for s in e.sections if s.name=='generator.topology.g1')); "
            "x=generate_topology(c,42); print(x.topology_id); print(to_json(x))"
        )
        result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, encoding="utf-8", timeout=10)
        self.assertEqual(result.stdout.splitlines(), [value.topology_id, to_json(value)])

    def test_config_consistency_boundary(self) -> None:
        value = self.topology()
        self.assertIsNone(validate_topology_against_config(value, self.config()))
        wrong = TopologyG1Config(1, 8, 2, 2, 1, EmissionOrderPolicy.TOPOLOGICAL, IngestOrderPolicy.REVERSE_TOPOLOGICAL)
        with self.assertRaisesRegex(ValueError, "root count"):
            validate_topology_against_config(value, wrong)

    def test_negative_intrinsic_cases(self) -> None:
        # Intrinsic cases: duplicate/endpoints/self/parent/cross/rank.
        # Config-relative facts use validate_topology_against_config.
        base = json.loads(to_json(self.topology()))
        def rejected(change, message):
            value = json.loads(json.dumps(base))
            change(value["payload"])
            with self.assertRaisesRegex(ValueError, message):
                from_json(json.dumps(value))
        rejected(lambda p: p["nodes"].append(dict(p["nodes"][0])), "duplicate node")
        rejected(lambda p: p["edges"].append(dict(p["edges"][0])), "invalid edge")
        rejected(lambda p: p["edges"].__setitem__(0, {**p["edges"][0], "source_id": "missing"}), "invalid edge")
        rejected(lambda p: p["edges"].__setitem__(0, {**p["edges"][0], "target_id": p["edges"][0]["source_id"]}), "invalid edge")
        rejected(lambda p: p["nodes"].__setitem__(1, {**p["nodes"][1], "primary_parent_id": None}), "primary")
        rejected(lambda p: p["nodes"].__setitem__(1, {**p["nodes"][1], "topological_rank": 0}), "topological")
        rejected(lambda p: p["nodes"].__setitem__(1, {**p["nodes"][1], "emit_rank": 0}), "order")
        rejected(lambda p: p["nodes"].__setitem__(1, {**p["nodes"][1], "ingest_rank": 0}), "order")


if __name__ == "__main__":
    unittest.main()
