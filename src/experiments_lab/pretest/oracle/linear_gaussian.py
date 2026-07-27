"""Exact standard-library Gaussian oracle for PRE-05."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, sqrt
from experiments_lab.pretest.contracts import NodeGaussianState, NodeId, ObservedSnapshot, OracleState
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config
from experiments_lab.pretest.generators.topology_g1 import EdgeKind, GeneratedTopology
from experiments_lab.pretest.reproducibility import derive_content_id

Matrix=tuple[tuple[float,...],...]
@dataclass(frozen=True,slots=True)
class SnapshotPrior:
    node_ids:tuple[str,...]
    latent_dim:int
    prior_mean:tuple[tuple[float,...],...]
    node_covariance:Matrix
    observation_scale:float
    observation_noise_variance:float
    config_reference:str
    def __post_init__(self)->None:
        n=len(self.node_ids)
        if len(set(self.node_ids))!=n or self.latent_dim<1 or len(self.prior_mean)!=n or len(self.node_covariance)!=n: raise ValueError("invalid prior dimensions")
        if any(len(row)!=n or any(not isfinite(x) for x in row) for row in self.node_covariance): raise ValueError("invalid prior covariance")
        if any(len(row)!=self.latent_dim or any(not isfinite(x) for x in row) for row in self.prior_mean): raise ValueError("invalid prior mean")
        if not isfinite(self.observation_scale) or self.observation_scale==0 or not isfinite(self.observation_noise_variance) or self.observation_noise_variance<=0: raise ValueError("invalid observation parameters")
def _config_payload(c:LinearGaussianG1Config)->dict[str,object]:
    return {name:getattr(c,name) for name in c.__dataclass_fields__}
def _add(target:dict[str,float],source:dict[str,float],scale:float)->None:
    for key,value in source.items(): target[key]=target.get(key,0.0)+scale*value
def build_snapshot_prior(snapshot:ObservedSnapshot,topology:GeneratedTopology,config:LinearGaussianG1Config)->SnapshotPrior:
    """Compile current-snapshot Gaussian structure without realized truth."""
    ids=tuple(sorted(str(node.node_id) for node in snapshot.materialized_nodes+snapshot.placeholder_nodes))
    topology_nodes={node.node_id:node for node in topology.nodes}
    if any(node_id not in topology_nodes for node_id in ids): raise ValueError("snapshot node absent from topology")
    observed={(str(edge.parent_id),str(edge.child_id)) for edge in snapshot.observed_edges}
    topology_edges={(edge.source_id,edge.target_id):edge.edge_kind for edge in topology.edges}
    if any(pair not in topology_edges for pair in observed): raise ValueError("unknown revealed edge")
    outgoing={node_id:[] for node_id in ids}; indegree={node_id:0 for node_id in ids}
    for source,target in observed:
        outgoing[source].append(target); indegree[target]+=1
    ready=sorted(node_id for node_id in ids if indegree[node_id]==0); order=[]
    while ready:
        node_id=ready.pop(0); order.append(node_id)
        for target in sorted(outgoing[node_id]):
            indegree[target]-=1
            if indegree[target]==0: ready.append(target); ready.sort()
    if len(order)!=len(ids): raise ValueError("revealed graph is cyclic")
    coefficients:dict[str,dict[str,float]]={}
    for node_id in order:
        meta=topology_nodes[node_id]; coeff={}
        parent=meta.primary_parent_id
        if parent is not None and (parent,node_id) in observed and topology_edges[(parent,node_id)] is EdgeKind.PRIMARY:
            _add(coeff,coefficients[parent],config.parent_weight)
        cross=sorted(source for source,target in observed if target==node_id and topology_edges[(source,target)] is EdgeKind.CROSS_BRANCH)
        if cross:
            for source in cross: _add(coeff,coefficients[source],config.cross_weight/len(cross))
        coeff["resource"]=coeff.get("resource",0.0)+config.resource_weight
        coeff[f"branch:{meta.branch_id}"]=coeff.get(f"branch:{meta.branch_id}",0.0)+config.branch_weight
        coeff[f"node:{node_id}"]=1.0
        coefficients[node_id]=coeff
    variance={"resource":config.resource_std**2}
    for node_id in ids:
        variance[f"branch:{topology_nodes[node_id].branch_id}"]=config.branch_std**2
        variance[f"node:{node_id}"]=config.latent_noise_std**2
    covariance=tuple(tuple(sum(a*coefficients[right].get(key,0.0)*variance[key] for key,a in coefficients[left].items()) for right in ids) for left in ids)
    reference=derive_content_id("state-config",_config_payload(config)).split("-",1)[1]
    return SnapshotPrior(ids,config.latent_dim,tuple((0.0,)*config.latent_dim for _ in ids),covariance,config.observation_scale,config.observation_noise_std**2,reference)
def _cholesky(matrix:list[list[float]])->list[list[float]]:
    n=len(matrix); lower=[[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            value=matrix[i][j]-sum(lower[i][k]*lower[j][k] for k in range(j))
            if i==j:
                if value<=0 or not isfinite(value): raise ValueError("observation covariance is not positive definite")
                lower[i][j]=sqrt(value)
            else: lower[i][j]=value/lower[j][j]
    return lower
def _solve(lower:list[list[float]],rhs:list[float])->list[float]:
    n=len(rhs); y=[0.0]*n
    for i in range(n): y[i]=(rhs[i]-sum(lower[i][j]*y[j] for j in range(i)))/lower[i][i]
    x=[0.0]*n
    for i in range(n-1,-1,-1): x[i]=(y[i]-sum(lower[j][i]*x[j] for j in range(i+1,n)))/lower[i][i]
    return x
def compute_exact_posterior(snapshot:ObservedSnapshot,prior:SnapshotPrior)->OracleState:
    """Condition the compiled prior using only snapshot observations."""
    snapshot_ids=tuple(sorted(str(node.node_id) for node in snapshot.materialized_nodes+snapshot.placeholder_nodes))
    if snapshot_ids!=prior.node_ids: raise ValueError("snapshot/prior domain mismatch")
    index={node_id:i for i,node_id in enumerate(prior.node_ids)}
    observed=tuple(sorted(snapshot.materialized_nodes,key=lambda node:str(node.node_id)))
    if any(len(node.observation)!=prior.latent_dim or any(not isfinite(x) for x in node.observation) for node in observed): raise ValueError("invalid observation dimension or value")
    n=len(prior.node_ids); dim=prior.latent_dim
    if not observed:
        return OracleState(tuple(NodeGaussianState(NodeId(node_id),(0.0,)*dim,tuple(tuple(prior.node_covariance[i][i] if r==c else 0.0 for c in range(dim)) for r in range(dim))) for i,node_id in enumerate(prior.node_ids)))
    oi=[index[str(node.node_id)] for node in observed]; scale=prior.observation_scale
    system=[[scale*scale*prior.node_covariance[i][j]+(prior.observation_noise_variance if a==b else 0.0) for b,j in enumerate(oi)] for a,i in enumerate(oi)]
    lower=_cholesky(system)
    means=[[0.0]*dim for _ in range(n)]
    for coordinate in range(dim):
        alpha=_solve(lower,[float(node.observation[coordinate]) for node in observed])
        for i in range(n): means[i][coordinate]=scale*sum(prior.node_covariance[i][j]*alpha[k] for k,j in enumerate(oi))
    variances=[]
    for i in range(n):
        solution=_solve(lower,[prior.node_covariance[j][i] for j in oi])
        value=prior.node_covariance[i][i]-scale*scale*sum(prior.node_covariance[i][j]*solution[k] for k,j in enumerate(oi))
        if value<0:
            if value>=-1e-12: value=0.0
            else: raise ValueError("negative posterior variance")
        variances.append(value)
    return OracleState(tuple(NodeGaussianState(NodeId(node_id),tuple(means[i]),tuple(tuple(variances[i] if r==c else 0.0 for c in range(dim)) for r in range(dim))) for i,node_id in enumerate(prior.node_ids)))
