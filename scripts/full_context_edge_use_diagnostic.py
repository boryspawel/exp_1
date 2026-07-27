import json,hashlib,math,torch
from pathlib import Path
from experiments_lab.pretest.experiments.teacher_gap_supplement import _frozen_plan
from experiments_lab.pretest.experiments.smoke_executor import _build_component
from experiments_lab.pretest.models.full_context_graph import FullContextGraphConfig,GraphSnapshotInput,build_graph_snapshot_input
from experiments_lab.pretest.training.full_context_graph import initialize_full_context_graph_model,compute_graph_state_loss
plan=_frozen_plan(Path('configs/pretest/pre15_smoke.json'));run=sorted([r for r in plan.runs if r.role=='component_generation' and r.split=='test'],key=lambda r:r.component_id)[0];b=_build_component(plan,run,path_names=('topological','reverse_topological'));paths=('topological','reverse_topological');primary={(e.source_id,e.target_id) for e in b.topology.edges if e.edge_kind.value=='PRIMARY'};cross={(e.source_id,e.target_id) for e in b.topology.edges if e.edge_kind.value=='CROSS_BRANCH'}
items=[(p,s,o) for p in paths for s,o in zip(b.replays[p].snapshots,b.oracles[p].states) if o.entries]
def x(s,mask):
 g=build_graph_snapshot_input(s,2);return g if not mask else GraphSnapshotInput(g.node_ids,g.observations,g.materialized_mask,g.placeholder_mask,tuple((a,c) for a,c in g.edges if (g.node_ids[a],g.node_ids[c]) not in primary))
def d(m):return hashlib.sha256(repr(tuple((k,v.detach().tolist()) for k,v in m.state_dict().items())).encode()).hexdigest()
def L(m,mask):
 z=[compute_graph_state_loss(m(x(s,mask)),o) for _,s,o in items];return sum(q.total for q in z)/len(z),sum(q.mean for q in z)/len(z),sum(q.variance for q in z)/len(z)
def norm(m,k):
 z=[(p.grad*p.grad).sum() for n,p in m.named_parameters() if k in n and p.grad is not None];return float(torch.sqrt(sum(z))) if z else 0.
base=initialize_full_context_graph_model(FullContextGraphConfig(),master_seed=20240517);init=d(base);first=next(s for _,s,_ in items if any((str(e.parent_id),str(e.child_id)) in primary for e in s.observed_edges))
with torch.no_grad():
 a=base(x(first,False));c=base(x(first,True));delta=float(torch.sqrt(torch.cat([u.mean-v.mean for u,v in zip(a.nodes,c.nodes)]).square().mean()));lt=float(L(base,False)[0]);lm=float(L(base,True)[0])
base.zero_grad();L(base,False)[0].backward();grad={"inc_gradient_norm":norm(base,'.inc.'),"out_gradient_norm":norm(base,'.out.'),"node_projection_gradient_norm":norm(base,'input.'),"output_head_gradient_norm":norm(base,'mean.')+norm(base,'var.')}
def train(mask):
 m=initialize_full_context_graph_model(FullContextGraphConfig(),master_seed=20240517);assert d(m)==init;o=torch.optim.Adam(m.parameters(),lr=.02);h=[]
 for i in range(100):
  o.zero_grad();t,me,va=L(m,mask);t.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));o.step()
  if i%10==0 or i==99:h.append([i+1,float(t.detach()),float(me.detach()),float(va.detach()),gn,norm(m,'.inc.'),norm(m,'.out.')])
 return m,h
def ev(m,mask):
 out={}
 with torch.no_grad():
  for p in paths:
   v=[]
   for q,s,o in items:
    if q!=p:continue
    z={n.node_id:n for n in m(x(s,mask)).nodes};e=[float(z[str(y.node_id)].mean[i])-y.mean[i] for y in o.entries for i in range(len(y.mean))];v.append(math.sqrt(sum(w*w for w in e)/len(e)))
   out[p]=sum(v)/len(v)
 return out
A,ha=train(False);B,hb=train(True);res={'component_id':run.component_id,'paths':paths,'matched_initialization':True,'tiny_dataset':{'snapshot_count':len(items),'primary_edge_count':len(primary),'cross_edge_count':len(cross),'other_edge_count':0},'pretraining':{'initial_prediction_delta_true_vs_masked':delta,'initial_loss_true_edges':lt,'initial_loss_primary_masked':lm},'gradient_audit':grad,'run_a':{'history':ha,'rmse_true_edges':ev(A,False),'rmse_masked_eval':ev(A,True)},'run_b':{'history':hb,'rmse_masked':ev(B,True),'rmse_true_edges_eval':ev(B,False)},'architectural_limitation':'ARCHITECTURAL_LIMITATION_UNTYPED_EDGES'};res['run_a']['edge_mask_degradation']={p:res['run_a']['rmse_masked_eval'][p]-res['run_a']['rmse_true_edges'][p] for p in paths};print(json.dumps(res,sort_keys=True,separators=(',',':')))
