"""Deterministic dependency-free linear-Gaussian G1 process."""
from __future__ import annotations
from dataclasses import dataclass
import json
from math import isfinite
from typing import Any
from experiments_lab.pretest.contracts import LatentNodeTruth
from experiments_lab.pretest.reproducibility import ConfigSection, derive_content_id, make_random
from .topology_g1 import EdgeKind, GeneratedTopology

Vector=tuple[float,...]
Matrix=tuple[tuple[float,...],...]
def _finite(value:Any,name:str)->float:
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not isfinite(value): raise ValueError(name)
    return float(value)
def _identity(size:int,scale:float)->Matrix:
    return tuple(tuple(scale if i==j else 0.0 for j in range(size)) for i in range(size))
@dataclass(frozen=True,slots=True)
class LinearGaussianG1Config:
    schema_version:int; latent_dim:int; parent_weight:float; cross_weight:float; resource_weight:float; branch_weight:float; resource_std:float; branch_std:float; latent_noise_std:float; observation_scale:float; observation_noise_std:float
    def __post_init__(self)->None:
        if self.schema_version!=1: raise ValueError("unsupported schema version")
        if isinstance(self.latent_dim,bool) or not isinstance(self.latent_dim,int) or not 1<=self.latent_dim<=64: raise ValueError("latent_dim")
        for name in ("parent_weight","cross_weight","resource_weight","branch_weight","resource_std","branch_std","latent_noise_std","observation_scale","observation_noise_std"):
            object.__setattr__(self,name,_finite(getattr(self,name),name))
        if min(self.resource_std,self.branch_std,self.latent_noise_std,self.observation_noise_std)<=0: raise ValueError("standard deviations must be positive")
        if self.observation_scale==0: raise ValueError("observation_scale")
    @classmethod
    def from_section(cls,section:ConfigSection)->"LinearGaussianG1Config":
        if section.name!="generator.state.g1" or section.schema_version!=1: raise ValueError("invalid state section")
        payload=dict(section.payload); keys={"schema_version","latent_dim","parent_weight","cross_weight","resource_weight","branch_weight","resource_std","branch_std","latent_noise_std","observation_scale","observation_noise_std"}
        if set(payload)!=keys: raise ValueError("invalid state fields")
        return cls(**payload)
@dataclass(frozen=True,slots=True)
class ProcessParameters:
    a_parent:Matrix; a_cross:Matrix; a_resource:Matrix; a_branch:Matrix; observation_operator:Matrix; sigma_resource:Matrix; sigma_branch:Matrix; latent_noise_covariance:Matrix; observation_noise_covariance:Matrix
@dataclass(frozen=True,slots=True)
class BranchLatentTruth:
    branch_id:str; latent_vector:Vector
@dataclass(frozen=True,slots=True)
class GeneratedObservation:
    node_id:str; observation:Vector
@dataclass(frozen=True,slots=True)
class GeneratedLinearGaussianSample:
    sample_id:str; topology_id:str; config_digest:str; repetition_index:int; parameters:ProcessParameters; resource_latent:Vector; branch_latents:tuple[BranchLatentTruth,...]; node_latents:tuple[LatentNodeTruth,...]; observations:tuple[GeneratedObservation,...]
    def __post_init__(self)->None:
        object.__setattr__(self,"branch_latents",tuple(sorted(self.branch_latents,key=lambda x:x.branch_id)))
        object.__setattr__(self,"node_latents",tuple(sorted(self.node_latents,key=lambda x:x.node_id)))
        object.__setattr__(self,"observations",tuple(sorted(self.observations,key=lambda x:x.node_id)))
def _payload(c:LinearGaussianG1Config)->dict[str,Any]:
    return {name:getattr(c,name) for name in c.__dataclass_fields__}
def _draw(rng:Any,size:int,std:float)->Vector:
    return tuple(rng.gauss(0.0,std) for _ in range(size))
def generate_linear_gaussian(topology:GeneratedTopology,config:LinearGaussianG1Config,master_seed:int,repetition_index:int=0)->GeneratedLinearGaussianSample:
    if isinstance(repetition_index,bool) or not isinstance(repetition_index,int) or repetition_index<0: raise ValueError("repetition_index")
    dim=config.latent_dim
    rr=make_random(master_seed,"generator.state.g1.resource",repetition_index); rb=make_random(master_seed,"generator.state.g1.branches",repetition_index)
    rn=make_random(master_seed,"generator.state.g1.nodes",repetition_index); ro=make_random(master_seed,"generator.state.g1.observations",repetition_index)
    resource=_draw(rr,dim,config.resource_std)
    branch_ids=sorted({n.branch_id for n in topology.nodes}); branches={b:_draw(rb,dim,config.branch_std) for b in branch_ids}
    nodes=sorted(topology.nodes,key=lambda n:n.topological_rank); latent:dict[str,Vector]={}
    incoming:dict[str,set[str]]={n.node_id:set() for n in nodes}
    for edge in topology.edges:
        if edge.edge_kind is EdgeKind.CROSS_BRANCH: incoming[edge.target_id].add(edge.source_id)
    observations=[]
    for node in nodes:
        parent=(0.0,)*dim if node.primary_parent_id is None else latent[node.primary_parent_id]
        sources=sorted(incoming[node.node_id]); cross=(0.0,)*dim if not sources else tuple(sum(latent[s][k] for s in sources)/len(sources) for k in range(dim))
        noise=_draw(rn,dim,config.latent_noise_std)
        z=tuple(config.parent_weight*parent[k]+config.cross_weight*cross[k]+config.resource_weight*resource[k]+config.branch_weight*branches[node.branch_id][k]+noise[k] for k in range(dim))
        latent[node.node_id]=z
        eta=_draw(ro,dim,config.observation_noise_std)
        observations.append(GeneratedObservation(node.node_id,tuple(config.observation_scale*z[k]+eta[k] for k in range(dim))))
    params=ProcessParameters(_identity(dim,config.parent_weight),_identity(dim,config.cross_weight),_identity(dim,config.resource_weight),_identity(dim,config.branch_weight),_identity(dim,config.observation_scale),_identity(dim,config.resource_std**2),_identity(dim,config.branch_std**2),_identity(dim,config.latent_noise_std**2),_identity(dim,config.observation_noise_std**2))
    digest=derive_content_id("state-config",_payload(config)).split("-",1)[1]
    sample_id=derive_content_id("sample",{"topology_id":topology.topology_id,"config":_payload(config),"master_seed":master_seed,"repetition_index":repetition_index})
    return GeneratedLinearGaussianSample(sample_id,topology.topology_id,digest,repetition_index,params,resource,tuple(BranchLatentTruth(k,v) for k,v in branches.items()),tuple(LatentNodeTruth(n,z) for n,z in latent.items()),tuple(observations))
def to_json(value:LinearGaussianG1Config|GeneratedLinearGaussianSample)->str:
    if isinstance(value,LinearGaussianG1Config): typ="linear_gaussian_g1_config"; payload=_payload(value)
    else:
        typ="linear_gaussian_g1_sample"
        payload={"sample_id":value.sample_id,"topology_id":value.topology_id,"config_digest":value.config_digest,"repetition_index":value.repetition_index,"parameters":{k:[list(r) for r in getattr(value.parameters,k)] for k in value.parameters.__dataclass_fields__},"resource_latent":list(value.resource_latent),"branch_latents":[{"branch_id":x.branch_id,"latent_vector":list(x.latent_vector)} for x in value.branch_latents],"node_latents":[{"node_id":x.node_id,"latent_vector":list(x.latent_vector)} for x in value.node_latents],"observations":[{"node_id":x.node_id,"observation":list(x.observation)} for x in value.observations]}
    return json.dumps({"schema_version":1,"record_type":typ,"payload":payload},sort_keys=True,separators=(",",":"),allow_nan=False)
def _pairs(items:list[tuple[str,Any]])->dict[str,Any]:
    result={}
    for k,v in items:
        if k in result: raise ValueError("duplicate JSON key")
        result[k]=v
    return result
def from_json(text:str)->LinearGaussianG1Config|GeneratedLinearGaussianSample:
    value=json.loads(text,object_pairs_hook=_pairs)
    if not isinstance(value,dict) or set(value)!={"schema_version","record_type","payload"} or value["schema_version"]!=1 or not isinstance(value["payload"],dict): raise ValueError("invalid envelope")
    p=value["payload"]
    if value["record_type"]=="linear_gaussian_g1_config":
        if set(p)!=set(LinearGaussianG1Config.__dataclass_fields__): raise ValueError("invalid config fields")
        return LinearGaussianG1Config(**p)
    if value["record_type"]!="linear_gaussian_g1_sample": raise ValueError("unknown record type")
    keys={"sample_id","topology_id","config_digest","repetition_index","parameters","resource_latent","branch_latents","node_latents","observations"}
    if set(p)!=keys or set(p["parameters"])!=set(ProcessParameters.__dataclass_fields__): raise ValueError("invalid sample fields")
    matrices={k:tuple(tuple(float(x) for x in row) for row in p["parameters"][k]) for k in ProcessParameters.__dataclass_fields__}
    return GeneratedLinearGaussianSample(p["sample_id"],p["topology_id"],p["config_digest"],p["repetition_index"],ProcessParameters(**matrices),tuple(p["resource_latent"]),tuple(BranchLatentTruth(x["branch_id"],tuple(x["latent_vector"])) for x in p["branch_latents"]),tuple(LatentNodeTruth(x["node_id"],tuple(x["latent_vector"])) for x in p["node_latents"]),tuple(GeneratedObservation(x["node_id"],tuple(x["observation"])) for x in p["observations"]))
