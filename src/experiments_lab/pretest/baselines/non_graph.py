"""Deterministic graph-free PRE-10 Gaussian baselines."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Mapping
from experiments_lab.pretest.contracts import FullModelState, NodeGaussianState, NodeId, ObservedSnapshot, RevisionField
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config
from experiments_lab.pretest.replay import ReplayTrace
from experiments_lab.pretest.oracle.revision import OracleRevisionTrace, compute_revision_field
from experiments_lab.pretest.evaluation import evaluate_gaussian_state, evaluate_revision_field, evaluate_state_trace, evaluate_final_state_convergence, StateMetrics, TraceStateMetrics, PathConvergenceMetrics
from experiments_lab.pretest.reproducibility import derive_content_id

class BaselineKind(str, Enum):
    ZERO_PRIOR="zero_prior"; LAST_OBSERVATION="last_observation"; INDEPENDENT_GAUSSIAN="independent_gaussian"; POOLED_MEAN="pooled_mean"; RUNNING_MEAN="running_mean"; EXPONENTIAL_MOVING_AVERAGE="exponential_moving_average"

@dataclass(frozen=True, slots=True)
class BaselineConfig:
    ema_alpha: float=.5
    variance_floor: float=1e-12
    def __post_init__(self):
        for n in ("ema_alpha","variance_floor"):
            v=getattr(self,n)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not isfinite(v): raise ValueError(f"{n} must be finite")
            object.__setattr__(self,n,float(v))
        if not 0<self.ema_alpha<=1: raise ValueError("ema_alpha must be in (0, 1]")
        if self.variance_floor<=0: raise ValueError("variance_floor must be strictly positive")

@dataclass(frozen=True, slots=True)
class BaselineTrace:
    replay_trace_id:str; baseline_kind:BaselineKind; baseline_config:BaselineConfig; initial_state:FullModelState; states:tuple[FullModelState,...]; event_ids:tuple[str,...]; replay_steps:tuple[int,...]; revisions:tuple[RevisionField,...]; trace_id:str
    def __post_init__(self):
        n=len(self.states)
        if len(self.event_ids)!=n or len(self.replay_steps)!=n or len(self.revisions)!=n: raise ValueError("one state and revision per replay event is required")

@dataclass(frozen=True, slots=True)
class BaselineEvaluation:
    state_trace:TraceStateMetrics; final_state:StateMetrics; mean_revision_mean_rmse:float|None; evaluated_revision_step_count:int; final_path_convergence:PathConvergenceMetrics|None=None

def _cfg(c):
    if c is None:return BaselineConfig()
    if not isinstance(c,BaselineConfig):raise TypeError("baseline_config must be BaselineConfig or None")
    return c
def _prior(p,c):
    if not isinstance(p,LinearGaussianG1Config):raise TypeError("process_config must be LinearGaussianG1Config")
    return max(p.resource_weight**2*p.resource_std**2+p.branch_weight**2*p.branch_std**2+p.latent_noise_std**2,c.variance_floor)
def _nodes(s): return tuple(sorted(s.materialized_nodes+s.placeholder_nodes,key=lambda n:str(n.node_id)))
def _obs(s,d):
    out={}
    for n in s.materialized_nodes:
        if len(n.observation)!=d:raise ValueError("observation dimension must match process latent_dim")
        out[str(n.node_id)]=n.observation
    return out
def _cov(d,v):return tuple(tuple(v if i==j else 0. for j in range(d)) for i in range(d))
def _make(s,d,v,means=None,vars=None):
    means=means or {}; vars=vars or {}
    return FullModelState(tuple(NodeGaussianState(NodeId(str(n.node_id)),means.get(str(n.node_id),(0.,)*d),_cov(d,vars.get(str(n.node_id),v))) for n in _nodes(s)))
def _pooled(obs,p):
    return tuple(sum(x[i]/p.observation_scale for x in obs.values())/len(obs) for i in range(p.latent_dim))

def predict_snapshot(snapshot,process_config,baseline_kind,baseline_config=None):
    c=_cfg(baseline_config)
    if not isinstance(snapshot,ObservedSnapshot) or not isinstance(baseline_kind,BaselineKind):raise TypeError("invalid baseline input")
    v=_prior(process_config,c); d=process_config.latent_dim; obs=_obs(snapshot,d)
    if baseline_kind is BaselineKind.ZERO_PRIOR:return _make(snapshot,d,v)
    if baseline_kind is BaselineKind.LAST_OBSERVATION:
        means={k:tuple(x/process_config.observation_scale for x in y) for k,y in obs.items()}
        q=max(process_config.observation_noise_std**2/process_config.observation_scale**2,c.variance_floor)
        return _make(snapshot,d,v,means,{k:q for k in obs})
    if baseline_kind is BaselineKind.INDEPENDENT_GAUSSIAN:
        C=process_config.observation_scale; g=v*C/(C*C*v+process_config.observation_noise_std**2); q=v-g*C*v
        return _make(snapshot,d,v,{k:tuple(g*x for x in y) for k,y in obs.items()},{k:q for k in obs})
    mean={} if not obs else {str(n.node_id):_pooled(obs,process_config) for n in _nodes(snapshot)}
    return _make(snapshot,d,v,mean)

def run_baseline(replay_trace,process_config,baseline_kind,baseline_config=None):
    if not isinstance(replay_trace,ReplayTrace) or not isinstance(baseline_kind,BaselineKind):raise TypeError("invalid baseline input")
    c=_cfg(baseline_config); v=_prior(process_config,c); d=process_config.latent_dim
    online=baseline_kind in (BaselineKind.RUNNING_MEAN,BaselineKind.EXPONENTIAL_MOVING_AVERAGE)
    seen=_obs(replay_trace.initial_snapshot,d); ema=None
    if baseline_kind is BaselineKind.EXPONENTIAL_MOVING_AVERAGE:
        for y in seen.values():
            x=tuple(z/process_config.observation_scale for z in y); ema=x if ema is None else tuple(c.ema_alpha*x[i]+(1-c.ema_alpha)*ema[i] for i in range(d))
    def state(s):
        if not online:return predict_snapshot(s,process_config,baseline_kind,c)
        mean=ema if baseline_kind is BaselineKind.EXPONENTIAL_MOVING_AVERAGE else (None if not seen else _pooled(seen,process_config))
        return _make(s,d,v,{} if mean is None else {str(n.node_id):mean for n in _nodes(s)})
    initial=state(replay_trace.initial_snapshot); previous_snapshot=replay_trace.initial_snapshot; previous=initial; states=[]; revisions=[]; ids=[]; steps=[]
    for event,snapshot in zip(replay_trace.events,replay_trace.snapshots):
        if online:
            for k,y in _obs(snapshot,d).items():
                if k not in seen:
                    seen[k]=y
                    if baseline_kind is BaselineKind.EXPONENTIAL_MOVING_AVERAGE:
                        x=tuple(z/process_config.observation_scale for z in y); ema=x if ema is None else tuple(c.ema_alpha*x[i]+(1-c.ema_alpha)*ema[i] for i in range(d))
        current=state(snapshot); eid=str(event.metadata.event_id)
        revisions.append(compute_revision_field(previous_snapshot,previous,snapshot,current,eid)); states.append(current); ids.append(eid); steps.append(event.metadata.replay_step); previous_snapshot,previous=snapshot,current
    tid=derive_content_id("baseline-trace",{"replay":replay_trace.trace_id,"kind":baseline_kind.value,"config":(c.ema_alpha,c.variance_floor),"states":[(e.node_id,e.mean,e.covariance) for s in states for e in s.entries]})
    return BaselineTrace(replay_trace.trace_id,baseline_kind,c,initial,tuple(states),tuple(ids),tuple(steps),tuple(revisions),tid)

def evaluate_baseline_trace(baseline_trace,oracle_revision_trace,final_states_by_path:Mapping[str,FullModelState]|None=None):
    if baseline_trace.event_ids!=oracle_revision_trace.event_ids:raise ValueError("baseline and oracle traces must have identical event alignment")
    rev=[evaluate_revision_field(a,b).mean_delta_rmse for a,b in zip(baseline_trace.revisions,oracle_revision_trace.revisions) if a.entries and b.entries]
    return BaselineEvaluation(evaluate_state_trace(baseline_trace.states,oracle_revision_trace.states),evaluate_gaussian_state(baseline_trace.states[-1],oracle_revision_trace.states[-1]),None if not rev else sum(rev)/len(rev),len(rev),None if final_states_by_path is None else evaluate_final_state_convergence(final_states_by_path))
