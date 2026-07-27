"""Export one deterministic PRE-04--PRE-10 diagnostic component."""
from __future__ import annotations
import json
from experiments_lab.pretest.baselines import BaselineKind, run_baseline
from experiments_lab.pretest.contracts import to_json
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config, generate_linear_gaussian
from experiments_lab.pretest.generators.topology_g1 import TopologyG1Config, EmissionOrderPolicy, IngestOrderPolicy, generate_topology
from experiments_lab.pretest.oracle import compute_replay_revisions
from experiments_lab.pretest.replay import build_replay_events, replay_events
from experiments_lab.pretest.evaluation import evaluate_gaussian_state

MASTER_SEED=314159
def state(state):
 return [{"node_id":str(x.node_id),"mean":list(x.mean),"covariance":[list(r) for r in x.covariance]} for x in state.entries]
def build_payload():
 tc=TopologyG1Config(1,8,2,1,1,EmissionOrderPolicy.TOPOLOGICAL,IngestOrderPolicy.REVERSE_TOPOLOGICAL)
 pc=LinearGaussianG1Config(1,2,.4,.2,.7,.3,1.,1.,.5,1.2,.25)
 topology=generate_topology(tc,MASTER_SEED,0); sample=generate_linear_gaussian(topology,pc,MASTER_SEED,0)
 order=tuple(n.node_id for n in sorted(topology.nodes,key=lambda n:n.ingest_rank))
 replay=replay_events(build_replay_events(topology,sample,order)); oracle=compute_replay_revisions(replay,topology,pc)
 nodes=[{"node_id":n.node_id,"branch_id":n.branch_id,"primary_parent_id":n.primary_parent_id,"topological_rank":n.topological_rank,"emit_rank":n.emit_rank,"ingest_rank":n.ingest_rank} for n in topology.nodes]
 edges=[{"source_id":e.source_id,"target_id":e.target_id,"edge_kind":e.edge_kind.value} for e in topology.edges]
 visible={"node_observations":[{"node_id":str(n.node_id),"observation":list(n.observation)} for n in replay.final_snapshot.materialized_nodes],"final_materialized_nodes":[str(n.node_id) for n in replay.final_snapshot.materialized_nodes],"final_placeholders":[str(n.node_id) for n in replay.final_snapshot.placeholder_nodes],"final_revealed_edges":[{"parent_id":str(e.parent_id),"child_id":str(e.child_id)} for e in replay.final_snapshot.observed_edges]}
 summaries=[{"materialized_node_ids":[str(n.node_id) for n in s.materialized_nodes],"placeholder_node_ids":[str(n.node_id) for n in s.placeholder_nodes],"edge_count":len(s.observed_edges),"observation_count":len(s.materialized_nodes)} for s in replay.snapshots]
 baselines={}
 for kind in BaselineKind:
  trace=run_baseline(replay,pc,kind); metric=evaluate_gaussian_state(trace.states[-1],oracle.states[-1])
  baselines[kind.value]={"trace_id":trace.trace_id,"final_state":state(trace.states[-1]),"final_metrics":{"mean_rmse":metric.mean_rmse,"covariance_rmse":metric.covariance_rmse,"mean_absolute_covariance_error":metric.mean_absolute_covariance_error}}
 return {"metadata":{"master_seed":MASTER_SEED,"repetition_index":0,"topology_id":topology.topology_id,"generated_sample_id":sample.sample_id,"replay_trace_id":replay.trace_id,"node_count":len(topology.nodes),"edge_count":len(topology.edges),"latent_dimension":pc.latent_dim},"generator_view":{"audit_only":True,"nodes":nodes,"edges":edges,"resource_latent":list(sample.resource_latent),"branch_latents":[{"branch_id":x.branch_id,"latent_vector":list(x.latent_vector)} for x in sample.branch_latents],"node_latents":[{"node_id":str(x.node_id),"latent_vector":list(x.latent_vector)} for x in sample.node_latents]},"model_visible_view":visible,"replay":{"node_ingest_order":list(order),"events":[json.loads(to_json(e)) for e in replay.events],"snapshots":summaries},"oracle":{"final_state":state(oracle.states[-1])},"baselines":baselines}
def main(): print(json.dumps(build_payload(),sort_keys=True,separators=(",",":"),allow_nan=False))
if __name__=="__main__":main()
