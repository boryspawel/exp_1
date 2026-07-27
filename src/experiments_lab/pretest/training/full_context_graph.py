from dataclasses import dataclass
from math import isfinite
import hashlib,torch
from experiments_lab.pretest.reproducibility import derive_seed
from experiments_lab.pretest.models.full_context_graph import build_graph_snapshot_input
@dataclass(frozen=True,slots=True)
class GraphTrainingSequence: replay_trace:object; oracle_states:tuple
def build_graph_training_sequence(replay,oracle):
 if len(replay.snapshots)!=len(oracle.states) or tuple(str(e.metadata.event_id) for e in replay.events)!=oracle.event_ids:raise ValueError("alignment")
 for s,o in zip(replay.snapshots,oracle.states):
  if {str(n.node_id) for n in s.materialized_nodes+s.placeholder_nodes}!={str(x.node_id) for x in o.entries}:raise ValueError("domain")
 return GraphTrainingSequence(replay,oracle.states)
@dataclass(frozen=True,slots=True)
class GraphStateLoss: total:object;mean:object;variance:object
def compute_graph_state_loss(p,o,mean_weight=1.,variance_weight=1.):
 if not all(isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) and x>=0 for x in (mean_weight,variance_weight)) or mean_weight+variance_weight<=0:raise ValueError("weights")
 a={x.node_id:x for x in p.nodes};b={str(x.node_id):x for x in o.entries}
 if not a or a.keys()!=b.keys():raise ValueError("domain")
 ms=[];vs=[]
 for k in sorted(a):
  x=a[k];y=b[k]
  if any(abs(y.covariance[i][j])>1e-12 for i in range(len(y.mean)) for j in range(len(y.mean)) if i!=j):raise ValueError("oracle covariance")
  m=torch.tensor(y.mean);v=torch.tensor([y.covariance[i][i] for i in range(len(y.mean))])
  if not bool((v>0).all()):raise ValueError("variance")
  ms.append((x.mean-m).square());vs.append((x.diagonal_variance.log()-v.log()).square())
 mean=torch.cat(ms).mean();var=torch.cat(vs).mean();return GraphStateLoss(mean_weight*mean+variance_weight*var,mean,var)
@dataclass(frozen=True,slots=True)
class GraphTrainingConfig:
 epochs:int=200;learning_rate:float=.01;gradient_clip_norm:float=1.;mean_weight:float=1.;variance_weight:float=1.
 def __post_init__(self):
  if isinstance(self.epochs,bool) or not isinstance(self.epochs,int) or self.epochs<1:raise ValueError("epochs")
  if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not isfinite(x) or x<0 for x in (self.learning_rate,self.gradient_clip_norm,self.mean_weight,self.variance_weight)) or self.learning_rate<=0 or self.gradient_clip_norm<=0 or self.mean_weight+self.variance_weight<=0:raise ValueError("config")
def initialize_full_context_graph_model(c,*,master_seed,repetition_index=0):
 from experiments_lab.pretest.models.full_context_graph import FullContextGraphModel
 with torch.random.fork_rng(devices=[]):torch.manual_seed(derive_seed(master_seed,"model.full_context_graph.initialization",repetition_index));return FullContextGraphModel(c)
def compute_graph_sequence_loss(model,seq):
 losses=[compute_graph_state_loss(model(build_graph_snapshot_input(s,model.config.observation_dim)),o).total for s,o in zip(seq.replay_trace.snapshots,seq.oracle_states) if o.entries]
 return sum(losses)/len(losses)
def fit_full_context_graph_tiny(model,seqs,*,master_seed,repetition_index=0,config=GraphTrainingConfig()):
 if not seqs:raise ValueError("empty")
 opt=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
 def loss():return sum(compute_graph_sequence_loss(model,x) for x in seqs)/len(seqs)
 initial=float(loss().detach());hist=[]
 for _ in range(config.epochs):
  opt.zero_grad();x=loss();x.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config.gradient_clip_norm);opt.step();hist.append(float(x.detach()))
 final=float(loss().detach());return {"initial_total":initial,"final_total":final,"epoch_losses":tuple(hist),"digest":hashlib.sha256(repr(tuple((k,v.detach().tolist()) for k,v in model.state_dict().items())).encode()).hexdigest()}
