"""Immutable deterministic replay of PRE-02 atomic ingest events."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
from experiments_lab.pretest.contracts import (
    CreateMaterializedNode,CreatePlaceholder,EventId,EventMetadata,IngestEvent,
    MaterializePlaceholder,MaterializedNode,NodeId,NodeTime,ObservedEdge,
    ObservedSnapshot,PlaceholderNode,RevealObservation,RevealObservedEdge,
)
from experiments_lab.pretest.contracts import to_json as contract_to_json
from experiments_lab.pretest.generators.linear_gaussian_g1 import GeneratedLinearGaussianSample
from experiments_lab.pretest.generators.topology_g1 import GeneratedTopology
from experiments_lab.pretest.reproducibility import derive_content_id

_EVENT_CLASSES=(CreateMaterializedNode,CreatePlaceholder,MaterializePlaceholder,RevealObservedEdge,RevealObservation)
def empty_snapshot()->ObservedSnapshot:
    return ObservedSnapshot()
def _maps(snapshot:ObservedSnapshot):
    return ({str(n.node_id):n for n in snapshot.materialized_nodes},{str(n.node_id):n for n in snapshot.placeholder_nodes},{(str(e.parent_id),str(e.child_id)):e for e in snapshot.observed_edges})
def apply_event(snapshot:ObservedSnapshot,event:IngestEvent)->ObservedSnapshot:
    """Apply one atomic event without mutating the input snapshot."""
    if not isinstance(snapshot,ObservedSnapshot) or not isinstance(event,_EVENT_CLASSES): raise TypeError("unknown event variant")
    materialized,placeholders,edges=_maps(snapshot)
    if isinstance(event,CreatePlaceholder):
        node_id=str(event.node.node_id)
        if node_id not in materialized and node_id not in placeholders: placeholders[node_id]=event.node
    elif isinstance(event,CreateMaterializedNode):
        node_id=str(event.node.node_id)
        if node_id in placeholders: raise ValueError("placeholder requires materialization event")
        existing=materialized.get(node_id)
        if existing is not None and existing!=event.node: raise ValueError("conflicting materialized node")
        materialized[node_id]=event.node
    elif isinstance(event,MaterializePlaceholder):
        node_id=str(event.node.node_id); existing=materialized.get(node_id)
        if existing is not None:
            if existing.observation!=event.node.observation: raise ValueError("conflicting materialization")
        elif node_id not in placeholders: raise ValueError("materialization requires existing placeholder")
        else:
            del placeholders[node_id]; materialized[node_id]=event.node
    elif isinstance(event,RevealObservedEdge):
        key=(str(event.edge.parent_id),str(event.edge.child_id))
        if key[0] not in materialized and key[0] not in placeholders or key[1] not in materialized and key[1] not in placeholders: raise ValueError("edge endpoint is absent")
        edges.setdefault(key,event.edge)
    elif isinstance(event,RevealObservation):
        node_id=str(event.node_id); existing=materialized.get(node_id)
        if existing is not None:
            if existing.observation!=event.observation: raise ValueError("conflicting observation")
        elif node_id in placeholders:
            del placeholders[node_id]; materialized[node_id]=MaterializedNode(event.node_id,event.observation,event.time)
        else: raise ValueError("observation node is absent")
    return ObservedSnapshot(tuple(materialized.values()),tuple(placeholders.values()),tuple(edges.values()))
@dataclass(frozen=True,slots=True)
class ReplayTrace:
    initial_snapshot:ObservedSnapshot
    events:tuple[IngestEvent,...]
    snapshots:tuple[ObservedSnapshot,...]
    final_snapshot:ObservedSnapshot
    trace_id:str
    def __post_init__(self)->None:
        if len(self.events)!=len(self.snapshots): raise ValueError("one snapshot per event is required")
        expected=self.initial_snapshot if not self.snapshots else self.snapshots[-1]
        if self.final_snapshot!=expected: raise ValueError("invalid final snapshot")
def replay_events(events:Sequence[IngestEvent],initial_snapshot:ObservedSnapshot|None=None)->ReplayTrace:
    initial=initial_snapshot or empty_snapshot(); current=initial; snapshots=[]; seen={}
    ordered=tuple(events)
    for event in ordered:
        if not isinstance(event,_EVENT_CLASSES): raise TypeError("unknown event variant")
        event_id=str(event.metadata.event_id)
        prior=seen.get(event_id)
        if prior is not None:
            if prior!=event: raise ValueError("conflicting duplicate event_id")
        else: seen[event_id]=event
        current=apply_event(current,event); snapshots.append(current)
    identity=derive_content_id("replay-trace",{"initial":contract_to_json(initial),"events":[contract_to_json(event) for event in ordered]})
    return ReplayTrace(initial,ordered,tuple(snapshots),current,identity)
def replay_batches(batches:Sequence[Sequence[IngestEvent]],initial_snapshot:ObservedSnapshot|None=None)->ReplayTrace:
    return replay_events(tuple(event for batch in batches for event in batch),initial_snapshot)
def build_replay_events(topology:GeneratedTopology,sample:GeneratedLinearGaussianSample,node_order:Sequence[str]|None=None)->tuple[IngestEvent,...]:
    """Build a deterministic, leakage-free stream from explicit node ingest order."""
    nodes={node.node_id:node for node in topology.nodes}
    observations={item.node_id:item.observation for item in sample.observations}
    if sample.topology_id!=topology.topology_id or set(observations)!=set(nodes): raise ValueError("sample/topology domain mismatch")
    order=tuple(node_order) if node_order is not None else tuple(node.node_id for node in sorted(topology.nodes,key=lambda node:node.ingest_rank))
    if len(order)!=len(nodes) or set(order)!=set(nodes): raise ValueError("node_order must be an exact permutation")
    incoming={node_id:[] for node_id in nodes}
    for edge in topology.edges: incoming[edge.target_id].append(edge)
    known=set(); placeholders=set(); result=[]; occurrence=0
    def metadata(kind:str,payload:dict[str,object],ingest_rank:int)->EventMetadata:
        nonlocal occurrence
        event_id=derive_content_id("event",{"kind":kind,"payload":payload,"occurrence":occurrence})
        value=EventMetadata(EventId(event_id),occurrence,float(ingest_rank)); occurrence+=1
        return value
    for node_id in order:
        node=nodes[node_id]; rank=node.ingest_rank
        for edge in sorted(incoming[node_id],key=lambda item:(item.source_id,item.target_id,item.edge_kind.value)):
            if edge.source_id not in known:
                payload={"node_id":edge.source_id}
                result.append(CreatePlaceholder(metadata("create_placeholder",payload,rank),PlaceholderNode(NodeId(edge.source_id),NodeTime(None,float(rank)))))
                known.add(edge.source_id); placeholders.add(edge.source_id)
        materialized=MaterializedNode(NodeId(node_id),observations[node_id],NodeTime(float(node.emit_rank),float(rank)))
        if node_id in placeholders:
            result.append(MaterializePlaceholder(metadata("materialize_placeholder",{"node_id":node_id,"observation":list(observations[node_id])},rank),materialized)); placeholders.remove(node_id)
        elif node_id not in known:
            result.append(CreateMaterializedNode(metadata("create_materialized",{"node_id":node_id,"observation":list(observations[node_id])},rank),materialized))
        known.add(node_id)
        for edge in sorted(incoming[node_id],key=lambda item:(item.source_id,item.target_id,item.edge_kind.value)):
            observed=ObservedEdge(NodeId(edge.source_id),NodeId(edge.target_id))
            result.append(RevealObservedEdge(metadata("reveal_edge",{"parent_id":edge.source_id,"child_id":edge.target_id},rank),observed))
    return tuple(result)
