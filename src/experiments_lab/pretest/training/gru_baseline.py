from dataclasses import dataclass
from experiments_lab.pretest.oracle.revision import OracleRevisionTrace
from experiments_lab.pretest.replay import ReplayTrace
from experiments_lab.pretest.models.gru_baseline import compute_gru_loss,GRULoss
@dataclass(frozen=True,slots=True)
class GRUTrainingSequence: replay_trace:ReplayTrace;oracle_states:tuple
def build_gru_training_sequence(replay_trace,oracle_revision_trace):
 if not isinstance(oracle_revision_trace,OracleRevisionTrace) or len(replay_trace.events)!=len(oracle_revision_trace.states) or tuple(str(e.metadata.event_id) for e in replay_trace.events)!=oracle_revision_trace.event_ids:raise ValueError("alignment")
 for s,o in zip(replay_trace.snapshots,oracle_revision_trace.states):
  if {str(n.node_id) for n in s.materialized_nodes+s.placeholder_nodes}!={str(n.node_id) for n in o.entries}:raise ValueError("domain")
 return GRUTrainingSequence(replay_trace,oracle_revision_trace.states)

@dataclass(frozen=True,slots=True)
class GRUTraceLoss:
 total: object; mean: object; variance: object
def compute_gru_trace_loss(predicted_trace, training_sequence):
 if len(predicted_trace.states)!=len(training_sequence.oracle_states): raise ValueError("alignment")
 losses=[compute_gru_loss(p,o) for p,o in zip(predicted_trace.states,training_sequence.oracle_states)]
 if not losses: raise ValueError("empty sequence")
 return GRUTraceLoss(sum(x.total for x in losses)/len(losses),sum(x.mean for x in losses)/len(losses),sum(x.variance for x in losses)/len(losses))

from math import isfinite
import hashlib, torch
from experiments_lab.pretest.models.gru_baseline import NonGraphGRUBaseline, GRUBaselineConfig, forward_gru_training_sequence, run_gru_baseline
from experiments_lab.pretest.reproducibility import derive_seed
from experiments_lab.pretest.evaluation import evaluate_state_trace, evaluate_gaussian_state, evaluate_revision_field
@dataclass(frozen=True,slots=True)
class GRUTrainingConfig:
 epochs:int=200; learning_rate:float=.01; gradient_clip_norm:float=1.; mean_weight:float=1.; variance_weight:float=1.
 def __post_init__(self):
  for n in ("epochs",):
   if isinstance(getattr(self,n),bool) or not isinstance(getattr(self,n),int) or getattr(self,n)<=0: raise ValueError(n)
  for n in ("learning_rate","gradient_clip_norm","mean_weight","variance_weight"):
   v=getattr(self,n)
   if isinstance(v,bool) or not isinstance(v,(int,float)) or not isfinite(v) or v<0: raise ValueError(n)
  if self.learning_rate<=0 or self.gradient_clip_norm<=0 or self.mean_weight+self.variance_weight<=0: raise ValueError("config")
@dataclass(frozen=True,slots=True)
class GRUTrainingResult:
 initial_total:float; final_total:float; epoch_losses:tuple[float,...]; seed:int; gradient_norm:float; model_digest:str; result_id:str
def initialize_gru_baseline(model_config,*,master_seed,repetition_index=0):
 seed=derive_seed(master_seed,"model.gru_baseline.initialization",repetition_index)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(seed); return NonGraphGRUBaseline(model_config)
def _digest(model): return hashlib.sha256(repr(tuple((k, v.detach().cpu().tolist()) for k, v in model.state_dict().items())).encode()).hexdigest()
def fit_gru_tiny(model,training_sequences,*,master_seed,repetition_index=0,config=GRUTrainingConfig()):
 seqs=tuple(training_sequences)
 if not seqs: raise ValueError("empty training sequences")
 seed=derive_seed(master_seed,"model.gru_baseline.training",repetition_index); opt=torch.optim.Adam(model.parameters(),lr=config.learning_rate); losses=[]
 def loss():
  values=[]
  for q in seqs:
   t=forward_gru_training_sequence(model,q); values.append(compute_gru_trace_loss(t,q).total)
  return sum(values)/len(values)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(seed); initial=float(loss().detach())
  for _ in range(config.epochs):
   opt.zero_grad(); value=loss(); value.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config.gradient_clip_norm)
   if not torch.isfinite(norm): raise ValueError("non-finite gradients")
   opt.step(); losses.append(float(value.detach()))
  final=float(loss().detach())
 digest=_digest(model); return GRUTrainingResult(initial,final,tuple(losses),seed,float(norm),digest,"gru-training-"+digest[:24])
@dataclass(frozen=True,slots=True)
class GRUTraceEvaluation:
 mean_state_rmse:float; maximum_state_rmse:float; final_state_rmse:float; final_covariance_rmse:float; final_covariance_mae:float; mean_revision_rmse:float; maximum_revision_rmse:float; revision_step_count:int; step_count:int
def evaluate_gru_trace(trace,oracle):
 st=evaluate_state_trace(trace.states,oracle.states); final=evaluate_gaussian_state(trace.states[-1],oracle.states[-1]); rs=[evaluate_revision_field(a,b).mean_delta_rmse for a,b in zip(trace.revisions,oracle.revisions) if a.entries and b.entries]
 return GRUTraceEvaluation(st.mean_per_step_state_rmse,st.maximum_per_step_state_rmse,st.final_step_state_rmse,final.covariance_rmse,final.mean_absolute_covariance_error,sum(rs)/len(rs) if rs else 0.,max(rs) if rs else 0.,len(rs),len(trace.states))
