from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import hashlib, torch
from torch import nn
from experiments_lab.pretest.contracts import FullModelState,NodeGaussianState,NodeId,OracleState
from experiments_lab.pretest.oracle.revision import compute_revision_field
from experiments_lab.pretest.replay import ReplayTrace
@dataclass(frozen=True,slots=True)
class GRUBaselineConfig:
 observation_dim:int=2;latent_dim:int=2;hidden_dim:int=16;num_layers:int=1;dropout:float=0.;variance_floor:float=1e-4
 def __post_init__(self):
  for n in ("observation_dim","latent_dim","hidden_dim","num_layers"):
   v=getattr(self,n)
   if isinstance(v,bool) or not isinstance(v,int) or v<1:raise ValueError(n)
  for n in ("dropout","variance_floor"):
   v=getattr(self,n)
   if isinstance(v,bool) or not isinstance(v,(int,float)) or not isfinite(v):raise ValueError(n)
  if not 0<=self.dropout<1 or self.variance_floor<=0 or (self.num_layers==1 and self.dropout):raise ValueError("invalid dropout or variance_floor")
@dataclass(frozen=True,slots=True)
class GRUTensorNodePrediction: node_id:str;mean:torch.Tensor;diagonal_variance:torch.Tensor
@dataclass(frozen=True,slots=True)
class GRUTensorState:
 nodes:tuple[GRUTensorNodePrediction,...];latent_dim:int
 def __post_init__(self):
  ns=tuple(sorted(self.nodes,key=lambda n:n.node_id))
  if len({n.node_id for n in ns})!=len(ns):raise ValueError("duplicate node_id")
  for n in ns:
   if n.mean.device.type!="cpu" or n.diagonal_variance.device.type!="cpu" or n.mean.ndim!=1 or n.mean.shape!=n.diagonal_variance.shape or len(n.mean)!=self.latent_dim or not torch.isfinite(n.diagonal_variance).all() or not bool((n.diagonal_variance>0).all()):raise ValueError("invalid tensor prediction")
  object.__setattr__(self,"nodes",ns)
@dataclass(frozen=True,slots=True)
class GRUBaselineTrace:
 initial_state:FullModelState;states:tuple[FullModelState,...];revisions:tuple;event_ids:tuple[str,...];hidden_states:tuple[tuple[float,...],...];final_hidden:tuple[float,...];trace_id:str
@dataclass(frozen=True,slots=True)
class GRUTensorTrace: states:tuple[GRUTensorState,...];final_hidden:torch.Tensor
class NonGraphGRUBaseline(nn.Module):
 def __init__(self,config=GRUBaselineConfig()):
  super().__init__();self.config=config;self.project=nn.Linear(config.observation_dim,config.hidden_dim);self.gru=nn.GRU(config.hidden_dim,config.hidden_dim,config.num_layers,batch_first=True);self.decoder=nn.Sequential(nn.Linear(config.observation_dim+2+config.hidden_dim,config.hidden_dim),nn.Tanh());self.mean_head=nn.Linear(config.hidden_dim,config.latent_dim);self.variance_head=nn.Linear(config.hidden_dim,config.latent_dim)
 def initial_hidden(self):return torch.zeros(self.config.num_layers,1,self.config.hidden_dim)
 def update(self,obs,hidden):return self.gru(self.project(obs).reshape(1,1,-1),hidden)[1]
 def tensor_state(self,snapshot,hidden):
  nodes=[]
  for n in sorted(snapshot.materialized_nodes+snapshot.placeholder_nodes,key=lambda x:str(x.node_id)):
   material=hasattr(n,"observation");y=torch.tensor(n.observation if material else (0.,)*self.config.observation_dim,dtype=torch.float32);f=torch.cat((y,torch.tensor((float(material),float(not material))),hidden[-1,0]));z=self.decoder(f);nodes.append(GRUTensorNodePrediction(str(n.node_id),self.mean_head(z),torch.nn.functional.softplus(self.variance_head(z))+self.config.variance_floor))
  return GRUTensorState(tuple(nodes),self.config.latent_dim)
def tensor_state_to_full_model_state(s):
 return FullModelState(tuple(NodeGaussianState(NodeId(n.node_id),tuple(n.mean.detach().cpu().tolist()),tuple(tuple(float(n.diagonal_variance.detach().cpu()[i]) if i==j else 0. for j in range(s.latent_dim)) for i in range(s.latent_dim))) for n in s.nodes))
def _run(model,replay,grad,initial=None):
 h=model.initial_hidden() if initial is None else initial.clone();seen=set();prevs=replay.initial_snapshot;initial_state=model.tensor_state(prevs,h);ts=[];states=[];revs=[];hs=[];ids=[]
 for event,s in zip(replay.events,replay.snapshots):
  for n in s.materialized_nodes:
   if str(n.node_id) not in seen: seen.add(str(n.node_id));h=model.update(torch.tensor(n.observation,dtype=torch.float32),h)
  x=model.tensor_state(s,h);ts.append(x);ids.append(str(event.metadata.event_id));hs.append(tuple(h[-1,0].detach().tolist()))
  if not grad:
   f=tensor_state_to_full_model_state(x);before=tensor_state_to_full_model_state(initial_state) if not states else states[-1];revs.append(compute_revision_field(prevs,before,s,f,ids[-1]));states.append(f)
  prevs=s
 return initial_state,ts,states,revs,ids,h,hs
def run_gru_baseline(model,replay_trace,initial_hidden=None):
 with torch.no_grad(): initial,ts,states,revs,ids,h,hs=_run(model,replay_trace,False,initial_hidden)
 payload=str(model.config)+str(replay_trace.trace_id)+str([(k,tuple(v.detach().cpu().reshape(-1).tolist())) for k,v in model.state_dict().items()])+str(initial_hidden)
 tid="gru-trace-"+hashlib.sha256(payload.encode()).hexdigest()[:24]
 return GRUBaselineTrace(tensor_state_to_full_model_state(initial),tuple(states),tuple(revs),tuple(ids),tuple(hs),tuple(h[-1,0].tolist()),tid)
def forward_gru_training_sequence(model,sequence,initial_hidden=None):
 _,ts,_,_,_,h,_=_run(model,sequence.replay_trace,True,initial_hidden);return GRUTensorTrace(tuple(ts),h)
@dataclass(frozen=True,slots=True)
class GRULoss: total:torch.Tensor;mean:torch.Tensor;variance:torch.Tensor
def compute_gru_loss(predicted_state,oracle_state,mean_weight=1.,variance_weight=1.):
 if not all(isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) and x>=0 for x in (mean_weight,variance_weight)):raise ValueError("weights")
 p={n.node_id:n for n in predicted_state.nodes};o={str(n.node_id):n for n in oracle_state.entries}
 if p.keys()!=o.keys() or not p:raise ValueError("domains")
 ms=[];vs=[]
 for k in sorted(p):
  n=p[k];q=o[k]
  if len(q.mean)!=predicted_state.latent_dim or any(abs(q.covariance[i][j])>1e-12 for i in range(len(q.mean)) for j in range(len(q.mean)) if i!=j):raise ValueError("oracle covariance")
  d=torch.tensor(q.mean);v=torch.tensor([q.covariance[i][i] for i in range(len(q.mean))])
  if not bool((v>0).all()):raise ValueError("oracle variance")
  ms.append((n.mean-d).square());vs.append((n.diagonal_variance.log()-v.log()).square())
 m=torch.cat(ms).mean();v=torch.cat(vs).mean();return GRULoss(mean_weight*m+variance_weight*v,m,v)
