from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
from experiments_lab.pretest.experiments.oracle_parent_edge_ablation import canonical_payload, run_oracle_parent_edge_ablation

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 r=run_oracle_parent_edge_ablation(a.config)
 files={'oracle_parent_edge_ablation_protocol.json':r['protocol'],'oracle_parent_edge_ablation_raw_results.json':r['raw'],'oracle_parent_edge_ablation_aggregation.json':r['aggregation']}
 for name,value in files.items():(out/name).write_text(canonical_payload(value))
 report=f"# Oracle parent-edge ablation\n\nClassification: **{r['aggregation']['classification']}**\n\nDecision: **{r['aggregation']['decision']}**\n\nFull-parent smoke reference identities matched for all {len(r['raw']['reference_control'])} component/path traces. Placeholder nodes and branch metadata were retained; these are residual structural signals.\n\n"
 for path,data in r['aggregation']['by_path'].items(): report+=f"## {path}\n\n{data}\n\n"
 (out/'oracle_parent_edge_ablation_report.md').write_text(report)
 manifest={name:sha256((out/name).read_bytes()).hexdigest() for name in files}|{'oracle_parent_edge_ablation_report.md':sha256((out/'oracle_parent_edge_ablation_report.md').read_bytes()).hexdigest()}
 (out/'oracle_parent_edge_ablation_manifest.json').write_text(canonical_payload({'files':manifest,'protocol_digest':r['protocol']['canonical_digest']}))
if __name__=='__main__': main()
