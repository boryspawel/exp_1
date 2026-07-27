import argparse,json,os,hashlib,math,torch
from pathlib import Path
from experiments_lab.pretest.experiments.teacher_gap_supplement import _frozen_plan
from experiments_lab.pretest.experiments.smoke_executor import _build_component
from experiments_lab.pretest.models.full_context_graph import FullContextGraphConfig,GraphSnapshotInput,build_graph_snapshot_input
from experiments_lab.pretest.training.full_context_graph import initialize_full_context_graph_model,compute_graph_state_loss
def dig(m):return hashlib.sha256(repr(tuple((k,v.detach().tolist()) for k,v in m.state_dict().items())).encode()).hexdigest()
def put(p,x):
 t=Path(str(p)+'.tmp');t.parent.mkdir(parents=True,exist_ok=True)
 with t.open('w') as f:json.dump(x,f,sort_keys=True,separators=(',',':'));f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def main():
 a=argparse.ArgumentParser();a.add_argument('--condition',choices=('true_edges','primary_edges_masked'),required=True);a.add_argument('--steps',type=int,required=True);a.add_argument('--output',required=True);a.add_argument('--initial-state',required=True);z=a.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 plan=_frozen_plan(Path('configs/pretest/pre15_smoke.json'));r=sorted([x for x in plan.runs if x.role=='component_generation' and x.split=='test'],key=lambda x:x.component_id)[0];b=_build_component(plan,r,path_names=('topological','reverse_topological'));P={(e.source_id,e.target_id) for e in b.topology.edges if e.edge_kind.value=='PRIMARY'};D=[]
 for p in ('topological','reverse_topological'):
  i=next(i for i,s in enumerate(b.replays[p].snapshots) if i==2);D.append((p,b.replays[p].snapshots[i],b.oracles[p].states[i]))
 def inp(s):
  x=build_graph_snapshot_input(s,2);return x if z.condition=='true_edges' else GraphSnapshotInput(x.node_ids,x.observations,x.materialized_mask,x.placeholder_mask,tuple((u,v) for u,v in x.edges if (x.node_ids[u],x.node_ids[v]) not in P))
 m=initialize_full_context_graph_model(FullContextGraphConfig(),master_seed=20240517);ip=Path(z.initial_state)
 if ip.exists():m.load_state_dict(torch.load(ip,weights_only=True))
 else:ip.parent.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),ip)
 init=dig(m);o=torch.optim.Adam(m.parameters(),lr=.02);rows=[]
 for step in range(1,z.steps+1):
  p,s,t=D[(step-1)%2];o.zero_grad();q=compute_graph_state_loss(m(inp(s)),t);q.total.backward();g=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));old=[v.detach().clone() for v in m.parameters()];o.step();after=compute_graph_state_loss(m(inp(s)),t);u=math.sqrt(sum(float(((v-w)**2).sum()) for v,w in zip(m.parameters(),old)));rows.append({'step':step,'snapshot_path':p,'loss_before_step':float(q.total),'loss_after_step_same_snapshot':float(after.total),'rmse_before_step':float(q.mean.sqrt()),'rmse_after_step_same_snapshot':float(after.mean.sqrt()),'inc_gradient_norm':sum(float(v.grad.norm()) for n,v in m.named_parameters() if '.inc.' in n and v.grad is not None),'out_gradient_norm':sum(float(v.grad.norm()) for n,v in m.named_parameters() if '.out.' in n and v.grad is not None),'total_gradient_norm':g,'parameter_update_norm':u,'finite':bool(torch.isfinite(q.total))});put(Path(z.output),{'status':'RUNNING','condition':z.condition,'initial_digest':init,'rows':rows,'final_state_dict_digest':dig(m)})
 put(Path(z.output),{'status':'COMPLETED','condition':z.condition,'initial_digest':init,'rows':rows,'final_state_dict_digest':dig(m)})
if __name__=='__main__':main()
