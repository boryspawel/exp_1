from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import hashlib, torch
from torch import nn
from experiments_lab.pretest.contracts import ObservedSnapshot,FullModelState,NodeGaussianState,NodeId
from experiments_lab.pretest.oracle.revision import compute_revision_field
@dataclass(frozen=True,slots=True)
class FullContextGraphConfig:
 observation_dim:int=2;latent_dim:int=2;hidden_dim:int=16;num_layers:int=2;num_heads:int=2;dropout:float=0.;variance_floor:float=1e-4;use_global_context:bool=True
 def __post_init__(self):
  for n in ("observation_dim","latent_dim","hidden_dim","num_layers","num_heads"):
   v=getattr(self,n)
   if isinstance(v,bool) or not isinstance(v,int) or v<1:raise ValueError(n)
  if self.hidden_dim%self.num_heads:raise ValueError("hidden_dim")
  if isinstance(self.dropout,bool) or not isinstance(self.dropout,(int,float)) or not 0<=self.dropout<1:raise ValueError("dropout")
  if isinstance(self.variance_floor,bool) or not isinstance(self.variance_floor,(int,float)) or not isfinite(self.variance_floor) or self.variance_floor<=0:raise ValueError("variance_floor")
@dataclass(frozen=True,slots=True)
class GraphSnapshotInput:
 node_ids:tuple[str,...];observations:torch.Tensor;materialized_mask:torch.Tensor;placeholder_mask:torch.Tensor;edges:tuple[tuple[int,int],...]
@dataclass(frozen=True,slots=True)
class GraphTensorNodePrediction: node_id:str;mean:torch.Tensor;diagonal_variance:torch.Tensor
@dataclass(frozen=True,slots=True)
class GraphTensorState:
 nodes:tuple[GraphTensorNodePrediction,...];latent_dim:int
 def __post_init__(self):
  ns=tuple(sorted(self.nodes,key=lambda n:n.node_id))
  if len({n.node_id for n in ns})!=len(ns):raise ValueError("duplicates")
  for n in ns:
   if n.mean.device.type!="cpu" or n.mean.shape!=(self.latent_dim,) or n.diagonal_variance.shape!=(self.latent_dim,) or not bool(torch.isfinite(n.mean).all()) or not bool(torch.isfinite(n.diagonal_variance).all()) or not bool((n.diagonal_variance>0).all()):raise ValueError("tensor state")
  object.__setattr__(self,"nodes",ns)
def build_graph_snapshot_input(snapshot,observation_dim):
 if not isinstance(snapshot,ObservedSnapshot):raise TypeError("snapshot")
 nodes=tuple(sorted(snapshot.materialized_nodes+snapshot.placeholder_nodes,key=lambda n:str(n.node_id))); ids=tuple(str(n.node_id) for n in nodes);index={x:i for i,x in enumerate(ids)}
 obs=[];mat=[]
 for n in nodes:
  has=hasattr(n,"observation");v=n.observation if has else (0.,)*observation_dim
  if len(v)!=observation_dim or any(not isfinite(x) for x in v):raise ValueError("observation")
  obs.append(v);mat.append(float(has))
 edges=[]
 for e in snapshot.observed_edges:
  if str(e.parent_id) not in index or str(e.child_id) not in index:raise ValueError("edge endpoint")
  edges.append((index[str(e.parent_id)],index[str(e.child_id)]))
 return GraphSnapshotInput(ids,torch.tensor(obs,dtype=torch.float32).reshape(len(nodes),observation_dim),torch.tensor(mat).reshape(-1,1),torch.tensor([1-x for x in mat]).reshape(-1,1),tuple(sorted(edges)))
class Layer(nn.Module):
 def __init__(self,h,global_context):
  super().__init__();self.inc=nn.Linear(h,h,bias=False);self.out=nn.Linear(h,h,bias=False);self.self=nn.Linear(h,h);self.global_context=nn.Linear(h,h) if global_context else None;self.norm=nn.LayerNorm(h);self.ff=nn.Sequential(nn.Linear(h,h*2),nn.ReLU(),nn.Linear(h*2,h))
 def forward(self,x,edges):
  n=len(x);inc=torch.zeros_like(x);out=torch.zeros_like(x);ci=torch.zeros(n,1);co=torch.zeros(n,1)
  for a,b in edges: inc[b]=inc[b]+self.inc(x[a]);ci[b]+=1;out[a]=out[a]+self.out(x[b]);co[a]+=1
  y=self.self(x)+inc/ci.clamp_min(1)+out/co.clamp_min(1)
  if self.global_context is not None:y=y+self.global_context(x.mean(0)).expand_as(y)
  y=self.norm(x+y);return self.norm(y+self.ff(y))
class FullContextGraphModel(nn.Module):
 def __init__(self,config=FullContextGraphConfig()):
  super().__init__();self.config=config;self.input=nn.Linear(config.observation_dim+2,config.hidden_dim);self.layers=nn.ModuleList(Layer(config.hidden_dim,config.use_global_context) for _ in range(config.num_layers));self.mean=nn.Linear(config.hidden_dim,config.latent_dim);self.var=nn.Linear(config.hidden_dim,config.latent_dim)
 def forward(self,graph):
  if not graph.node_ids:return GraphTensorState((),self.config.latent_dim)
  x=self.input(torch.cat((graph.observations,graph.materialized_mask,graph.placeholder_mask),1))
  for layer in self.layers:x=layer(x,graph.edges)
  return GraphTensorState(tuple(GraphTensorNodePrediction(k,self.mean(x[i]),torch.nn.functional.softplus(self.var(x[i]))+self.config.variance_floor) for i,k in enumerate(graph.node_ids)),self.config.latent_dim)
def graph_tensor_state_to_full_model_state(state):
 return FullModelState(tuple(NodeGaussianState(NodeId(n.node_id),tuple(n.mean.detach().cpu().tolist()),tuple(tuple(float(n.diagonal_variance.detach().cpu()[i]) if i==j else 0. for j in range(state.latent_dim)) for i in range(state.latent_dim))) for n in state.nodes))
@dataclass(frozen=True,slots=True)
class FullContextGraphTrace: initial_state:FullModelState;states:tuple[FullModelState,...];revisions:tuple;event_ids:tuple[str,...];trace_id:str
def run_full_context_graph_model(model,replay_trace):
 with torch.no_grad():
  initial=graph_tensor_state_to_full_model_state(model(build_graph_snapshot_input(replay_trace.initial_snapshot,model.config.observation_dim)));prevs=replay_trace.initial_snapshot;prev=initial;states=[];revs=[];ids=[]
  for e,s in zip(replay_trace.events,replay_trace.snapshots):
   now=graph_tensor_state_to_full_model_state(model(build_graph_snapshot_input(s,model.config.observation_dim)));eid=str(e.metadata.event_id);revs.append(compute_revision_field(prevs,prev,s,now,eid));states.append(now);ids.append(eid);prevs,prev=s,now
 payload=str(model.config)+str(replay_trace.trace_id)+repr(tuple((k,v.detach().cpu().tolist()) for k,v in model.state_dict().items()))
 return FullContextGraphTrace(initial,tuple(states),tuple(revs),tuple(ids),"graph-trace-"+hashlib.sha256(payload.encode()).hexdigest()[:24])
