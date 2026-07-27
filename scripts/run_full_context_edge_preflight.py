"""Two-snapshot, no-training preflight for current full-context graph edges."""
from __future__ import annotations
import json, os, tempfile
from math import isfinite
from pathlib import Path
import torch
from experiments_lab.pretest.experiments.teacher_gap_supplement import _frozen_plan
from experiments_lab.pretest.experiments.smoke_executor import _build_component
from experiments_lab.pretest.models.full_context_graph import FullContextGraphConfig,GraphSnapshotInput,build_graph_snapshot_input
from experiments_lab.pretest.training.full_context_graph import compute_graph_state_loss,initialize_full_context_graph_model

OUT=Path(os.environ.get('PREFLIGHT_OUT','artifacts/full_context_edge_use_diagnostic/preflight.json'))
def atomic(value):
 OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix('.json.tmp')
 with tmp.open('w') as f:json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,OUT)
def nrm(model,key):
 v=[(p.grad*p.grad).sum() for n,p in model.named_parameters() if key in n and p.grad is not None]
 return float(torch.sqrt(sum(v)).detach()) if v else 0.0
def main():
 plan=_frozen_plan(Path('configs/pretest/pre15_smoke.json'));run=sorted([r for r in plan.runs if r.role=='component_generation' and r.split=='test'],key=lambda r:r.component_id)[0];b=_build_component(plan,run,path_names=('topological','reverse_topological'))
 primary={(e.source_id,e.target_id) for e in b.topology.edges if e.edge_kind.value=='PRIMARY'};model=initialize_full_context_graph_model(FullContextGraphConfig(),master_seed=20240517);opt=torch.optim.Adam(model.parameters(),lr=.01);optids={id(p) for g in opt.param_groups for p in g['params']};rows=[];payload={'status':'RUNNING','component_id':run.component_id,'results':rows,'architectural_limitation':'ARCHITECTURAL_LIMITATION_UNTYPED_EDGES'};atomic(payload)
 for path in ('topological','reverse_topological'):
  selected=next((i for i,s in enumerate(b.replays[path].snapshots) if any((str(e.parent_id),str(e.child_id)) in primary for e in s.observed_edges)),None)
  if selected is None:rows.append({'path':path,'status':'NO_PRIMARY_EDGE_SNAPSHOT'});atomic(payload);continue
  s=b.replays[path].snapshots[selected];o=b.oracles[path].states[selected];true=build_graph_snapshot_input(s,2);keep=tuple((a,c) for a,c in true.edges if (true.node_ids[a],true.node_ids[c]) not in primary);masked=GraphSnapshotInput(true.node_ids,true.observations,true.materialized_mask,true.placeholder_mask,keep)
  aligned=true.node_ids==tuple(sorted(str(x.node_id) for x in o.entries));unchanged=(true.node_ids==masked.node_ids and torch.equal(true.observations,masked.observations) and torch.equal(true.placeholder_mask,masked.placeholder_mask));
  if not aligned or not unchanged:payload['status']='DATA_OR_TARGET_ALIGNMENT_BROKEN';atomic(payload);return
  with torch.no_grad():
   a=model(true);c=model(masked);la=compute_graph_state_loss(a,o);lc=compute_graph_state_loss(c,o);am={x.node_id:x.mean for x in a.nodes};cm={x.node_id:x.mean for x in c.nodes};delta=float(torch.sqrt(torch.cat([am[k]-cm[k] for k in sorted(am)]).square().mean()))
  model.zero_grad();z=model(true);loss=compute_graph_state_loss(z,o);loss.total.backward();gr={'inc_gradient_norm':nrm(model,'.inc.'),'out_gradient_norm':nrm(model,'.out.'),'node_projection_gradient_norm':nrm(model,'input.'),'output_head_gradient_norm':nrm(model,'mean.')+nrm(model,'var.'),'total_gradient_norm':nrm(model,''),'finite_loss':bool(torch.isfinite(loss.total)),'finite_gradients':all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),'inc_in_optimizer':all(id(p) in optids for n,p in model.named_parameters() if '.inc.' in n),'out_in_optimizer':all(id(p) in optids for n,p in model.named_parameters() if '.out.' in n)}
  rows.append({'path':path,'snapshot_index':selected,'event_id':str(b.replays[path].events[selected].metadata.event_id),'event_type':type(b.replays[path].events[selected]).__name__,'node_count':len(true.node_ids),'primary_edge_count':sum((str(e.parent_id),str(e.child_id)) in primary for e in s.observed_edges),'masked_primary_edge_count':0,'target_alignment':aligned,'invariants_unchanged':unchanged,'loss_true_edges':float(la.total),'loss_primary_edges_masked':float(lc.total),'prediction_delta_true_vs_masked':delta,**gr});atomic(payload);print(f'completed {path}',flush=True)
 if payload['status']=='RUNNING':
  active=all(r.get('inc_gradient_norm',0)>0 or r.get('out_gradient_norm',0)>0 for r in rows if r.get('status')!='NO_PRIMARY_EDGE_SNAPSHOT');deltas=[r.get('prediction_delta_true_vs_masked',0) for r in rows]
  payload['classification']='GRAPH_PATH_ACTIVE' if active and any(x>1e-12 for x in deltas) else 'GRAPH_PATH_ACTIVE_BUT_INITIAL_OUTPUT_EDGE_INVARIANT';payload['decision']='PROCEED_TO_TWO_SNAPSHOT_MICRO_OVERFIT' if payload['classification']=='GRAPH_PATH_ACTIVE' else 'PROCEED_TO_MICRO_OVERFIT_AND_RETEST_EDGE_MASKING';payload['status']='COMPLETED';atomic(payload)
if __name__=='__main__':main()
