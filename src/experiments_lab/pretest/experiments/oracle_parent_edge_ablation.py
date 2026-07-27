"""Oracle-only diagnostic of the marginal value of observed primary edges."""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
import json
from math import sqrt, isfinite
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

from experiments_lab.pretest.contracts import ObservedSnapshot, to_json as contract_json
from experiments_lab.pretest.generators.topology_g1 import EdgeKind
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config
from experiments_lab.pretest.oracle import build_snapshot_prior, compute_exact_posterior, compute_revision_field
from experiments_lab.pretest.reproducibility import canonical_digest
from .teacher_gap_supplement import _frozen_plan
from .smoke_executor import _build_component

_ROOT=Path(__file__).resolve().parents[4]
_PATHS=("topological","reverse_topological")
_NUMERIC_TOLERANCE=1e-12

def _rmse(v:list[float])->float: return sqrt(sum(x*x for x in v)/len(v)) if v else 0.0
def _state_rmse(state, truth, other=None):
    tm={str(x.node_id):x.latent_vector for x in truth}; om={} if other is None else {str(x.node_id):x for x in other.entries}; e=[]
    for x in state.entries:
        target=tm[str(x.node_id)] if other is None else om[str(x.node_id)].mean
        e.extend(a-b for a,b in zip(x.mean,target))
    return _rmse(e)
def _revision_rmse(left,right):
    a={str(x.node_id):x for x in left.entries}; b={str(x.node_id):x for x in right.entries}; e=[]
    for key in sorted(set(a)&set(b)): e.extend(x-y for x,y in zip(a[key].mean_delta,b[key].mean_delta))
    return None if not e else _rmse(e)
def _revision_norm(field):
    values=[sqrt(sum(x*x for x in entry.mean_delta)) for entry in field.entries]
    return mean(values) if values else 0.0

def parent_edges_masked(snapshot, topology):
    """Create a separate inference view; nodes, observations and placeholders are retained."""
    primary={(e.source_id,e.target_id) for e in topology.edges if e.edge_kind is EdgeKind.PRIMARY}
    masked=ObservedSnapshot(snapshot.materialized_nodes,snapshot.placeholder_nodes,tuple(e for e in snapshot.observed_edges if (str(e.parent_id),str(e.child_id)) not in primary))
    if tuple(snapshot.materialized_nodes)!=tuple(masked.materialized_nodes) or tuple(snapshot.placeholder_nodes)!=tuple(masked.placeholder_nodes): raise ValueError("mask changed node or placeholder information")
    return masked

def _event_type(event): return type(event).__name__
def _metrics(full,masked,truth,full_rev,masked_rev):
    ft=_state_rmse(full,truth); mt=_state_rmse(masked,truth); pd=_state_rmse(masked,truth,full)
    fr=_revision_norm(full_rev); mr=_revision_norm(masked_rev); rd=_revision_rmse(masked_rev,full_rev)
    return {"full_truth_mean_rmse":ft,"masked_truth_mean_rmse":mt,"truth_mean_rmse_delta":mt-ft,"posterior_mean_delta_rmse":pd,"revision_field_delta_rmse":rd,"full_revision_mean_norm":fr,"masked_revision_mean_norm":mr,"revision_norm_delta":mr-fr}

def _summary(values):
    if not values:return {"count":0,"mean":None,"median":None,"min":None,"max":None,"std":None,"positive":0,"zero":0,"negative":0}
    return {"count":len(values),"mean":mean(values),"median":median(values),"min":min(values),"max":max(values),"std":pstdev(values),"positive":sum(x>_NUMERIC_TOLERANCE for x in values),"zero":sum(abs(x)<=_NUMERIC_TOLERANCE for x in values),"negative":sum(x<-_NUMERIC_TOLERANCE for x in values)}

def _protocol(plan, component_runs):
    body={"protocol_name":"oracle-parent-edge-ablation","protocol_version":"v1","source_protocol_id":plan.protocol.protocol_id,"source_plan_id":"pre15-smoke-plan-9017317a5084d034531819d8","components":[{"component_id":r.component_id,"seed":r.component_seed,"stratum":r.stratum} for r in component_runs],"replay_paths":list(_PATHS),"conditions":["full_parent_edges","parent_edges_masked"],"ablation_seed":0,"metrics":["full_truth_mean_rmse","masked_truth_mean_rmse","truth_mean_rmse_delta","posterior_mean_delta_rmse","revision_field_delta_rmse","full_revision_mean_norm","masked_revision_mean_norm","revision_norm_delta"],"aggregation":"equal component summaries by path; no significance test","unavailable_ablations":["rewiring_not_in_scope","branch_ablation_not_in_scope","topology_permutation_not_in_scope"]}
    return {**body,"protocol_id":"oracle-parent-edge-ablation-v1","canonical_digest":canonical_digest(body)}

def run_oracle_parent_edge_ablation(config_path: str)->dict[str,object]:
    plan=_frozen_plan(Path(config_path)); runs=tuple(sorted((r for r in plan.runs if r.role=="component_generation" and r.split=="test"),key=lambda r:r.component_id))
    if len(runs)!=6: raise ValueError("frozen smoke must provide six test components")
    protocol=_protocol(plan,runs); records=[]; reference=[]
    for run in runs:
        bundle=_build_component(plan,run,path_names=_PATHS)
        for path in _PATHS:
            replay=bundle.replays[path]; full_trace=bundle.oracles[path]
            # Identity check is the available smoke oracle reference: same component and replay trace.
            if full_trace.replay_trace_id!=replay.trace_id: raise ValueError("full oracle smoke reference mismatch")
            previous_full=full_trace.initial_state
            cfg=LinearGaussianG1Config(**plan.protocol.validated_configuration['generator']['process'])
            empty=ObservedSnapshot(); previous_masked=compute_exact_posterior(empty,build_snapshot_prior(empty,bundle.topology,cfg))
            primary={(e.source_id,e.target_id) for e in bundle.topology.edges if e.edge_kind is EdgeKind.PRIMARY}
            for step,(event,snapshot,full) in enumerate(zip(replay.events,replay.snapshots,full_trace.states)):
                masked_snapshot=parent_edges_masked(snapshot,bundle.topology)
                if set(str(n.node_id) for n in snapshot.materialized_nodes+snapshot.placeholder_nodes)!=set(str(n.node_id) for n in masked_snapshot.materialized_nodes+masked_snapshot.placeholder_nodes): raise ValueError("node-domain invariant failed")
                if any((str(e.parent_id),str(e.child_id)) in primary for e in masked_snapshot.observed_edges): raise ValueError("primary edge survived mask")
                masked=compute_exact_posterior(masked_snapshot,build_snapshot_prior(masked_snapshot,bundle.topology,cfg))
                full_rev=compute_revision_field(replay.initial_snapshot if step==0 else replay.snapshots[step-1],previous_full,snapshot,full,str(event.metadata.event_id))
                masked_rev=compute_revision_field(empty if step==0 else parent_edges_masked(replay.snapshots[step-1],bundle.topology),previous_masked,masked_snapshot,masked,str(event.metadata.event_id))
                data={"component_id":run.component_id,"component_seed":run.component_seed,"stratum":run.stratum,"source_component_digest":bundle.result_payload['component_result_digest'],"replay_path":path,"replay_trace_id":replay.trace_id,"replay_step":step,"event_id":str(event.metadata.event_id),"event_type":_event_type(event),"ablation_type":"parent_edges_masked","ablation_seed":0,"ablated_graph_digest":canonical_digest({"masked_primary_edges":sorted(primary)}),"invariants":{"node_ids":True,"observations":tuple(snapshot.materialized_nodes)==tuple(masked_snapshot.materialized_nodes),"placeholders":tuple(snapshot.placeholder_nodes)==tuple(masked_snapshot.placeholder_nodes),"replay_sequence":True,"future_information":False,"masked_primary_edge_count":0},"known_node_count":len(masked.entries),"placeholder_count":len(snapshot.placeholder_nodes),"full_parent_edge_count":sum((str(e.parent_id),str(e.child_id)) in primary for e in snapshot.observed_edges),**_metrics(full,masked,bundle.sample.node_latents,full_rev,masked_rev)}
                data['result_digest']=canonical_digest({k:v for k,v in data.items() if k!='result_digest'}); records.append(data); previous_full,previous_masked=full,masked
            reference.append({"component_id":run.component_id,"path":path,"replay_trace_id":replay.trace_id,"full_oracle_trace_id":full_trace.trace_id,"matched":True})
    raw={"protocol":protocol,"reference_control":reference,"records":records}; raw['raw_result_digest']=canonical_digest(raw)
    groups={}
    for r in records: groups.setdefault((r['replay_path'],r['component_id']),[]).append(r)
    paired=[]
    for (path,component),items in sorted(groups.items()):
        vals=[x['truth_mean_rmse_delta'] for x in items]; paired.append({"path":path,"component_id":component,"truth_mean_rmse_delta":mean(vals),"posterior_mean_delta_rmse":mean(x['posterior_mean_delta_rmse'] for x in items),"revision_field_delta_rmse":mean([x['revision_field_delta_rmse'] for x in items if x['revision_field_delta_rmse'] is not None] or [0.0])})
    paths={p:{m:_summary([x[m] for x in paired if x['path']==p]) for m in ('truth_mean_rmse_delta','posterior_mean_delta_rmse','revision_field_delta_rmse')} for p in _PATHS}
    positives={p:paths[p]['truth_mean_rmse_delta']['positive'] for p in _PATHS}; classification="PARENT_EDGE_SIGNAL_PRESENT" if all(positives[p]>=4 for p in _PATHS) and any(paths[p]['posterior_mean_delta_rmse']['mean']>_NUMERIC_TOLERANCE for p in _PATHS) else "PARENT_EDGE_SIGNAL_PATH_SPECIFIC" if any(positives[p]>=4 for p in _PATHS) else "PARENT_EDGE_SIGNAL_NOT_DEMONSTRATED"
    agg={"protocol_id":protocol['protocol_id'],"paired_component_values":paired,"by_path":paths,"classification":classification,"decision":{"PARENT_EDGE_SIGNAL_PRESENT":"DIAGNOSE_GRAPH_MODEL_AND_TRAINING","PARENT_EDGE_SIGNAL_PATH_SPECIFIC":"DIAGNOSE_REPLAY_SENSITIVITY_BEFORE_MODEL_CHANGES","PARENT_EDGE_SIGNAL_NOT_DEMONSTRATED":"REVISE_G1_TO_REQUIRE_PARENT_INFORMATION"}[classification]}; agg['aggregation_digest']=canonical_digest(agg)
    return {"protocol":protocol,"raw":raw,"aggregation":agg}

def canonical_payload(value): return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
