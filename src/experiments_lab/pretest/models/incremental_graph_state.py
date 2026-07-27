"""PRE-13 differentiable, event-only incremental graph-state model."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, log
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from experiments_lab.pretest.contracts import (
    CreateMaterializedNode, CreatePlaceholder, IncrementalModelState, IngestEvent,
    MaterializePlaceholder, NodeGaussianState, NodeId, ObservedSnapshot,
    PlaceholderNode, RevealObservation, RevealObservedEdge, RevisionField,
)
from experiments_lab.pretest.oracle.revision import compute_revision_field
from experiments_lab.pretest.reproducibility import canonical_digest, derive_content_id, derive_seed

_EVENT_TYPES = (
    CreateMaterializedNode, CreatePlaceholder, MaterializePlaceholder,
    RevealObservedEdge, RevealObservation,
)
_RUNTIME_SCHEMA_VERSION = 1
_INITIALIZATION_NAMESPACE = "model.incremental_graph_state.initialization"


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _tensor(value: object, label: str, ndim: int) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a tensor")
    if value.device.type != "cpu" or not value.dtype.is_floating_point:
        raise ValueError(f"{label} must be a CPU floating tensor")
    if value.ndim != ndim or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} has invalid shape or non-finite values")
    return value


@dataclass(frozen=True, slots=True)
class IncrementalGraphConfig:
    observation_dim: int = 2
    latent_dim: int = 2
    hidden_dim: int = 16
    num_heads: int = 2
    num_update_layers: int = 1
    dropout: float = 0.0
    variance_floor: float = 1e-4

    def __post_init__(self) -> None:
        for name in (
            "observation_dim", "latent_dim", "hidden_dim", "num_heads",
            "num_update_layers",
        ):
            _positive_int(getattr(self, name), name)
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not isfinite(self.dropout) or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be finite and in [0, 1)")
        if (
            isinstance(self.variance_floor, bool)
            or not isinstance(self.variance_floor, (int, float))
            or not isfinite(self.variance_floor) or self.variance_floor <= 0
        ):
            raise ValueError("variance_floor must be finite and positive")


@dataclass(frozen=True, slots=True)
class IncrementalNodeMemory:
    node_id: str
    hidden: torch.Tensor
    is_materialized: bool
    is_placeholder: bool
    observation_digest: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.node_id, "node_id")
        hidden = _tensor(self.hidden, "hidden", 1)
        if not isinstance(self.is_materialized, bool) or not isinstance(self.is_placeholder, bool):
            raise TypeError("node statuses must be booleans")
        if self.is_materialized == self.is_placeholder:
            raise ValueError("a node must have exactly one active status")
        if self.is_placeholder and self.observation_digest is not None:
            raise ValueError("placeholder memory cannot have an observation digest")
        if self.is_materialized:
            _sha256(self.observation_digest, "observation_digest")
        object.__setattr__(self, "hidden", hidden)


@dataclass(frozen=True, slots=True)
class IncrementalTensorRuntime:
    slots: torch.Tensor
    nodes: tuple[IncrementalNodeMemory, ...]
    seen_edges: tuple[tuple[str, str], ...]
    processed_event_ids: tuple[str, ...]
    model_digest: str

    def __post_init__(self) -> None:
        slots = _tensor(self.slots, "slots", 2)
        if slots.shape[0] <= 0 or slots.shape[1] <= 0:
            raise ValueError("slots must have positive [K, hidden_dim] shape")
        if not all(isinstance(node, IncrementalNodeMemory) for node in self.nodes):
            raise TypeError("nodes must contain IncrementalNodeMemory")
        nodes = tuple(sorted(self.nodes, key=lambda node: node.node_id))
        if len({node.node_id for node in nodes}) != len(nodes):
            raise ValueError("duplicate node_id")
        if any(node.hidden.shape != (slots.shape[1],) for node in nodes):
            raise ValueError("node hidden dimension mismatch")
        edges = tuple(sorted(self.seen_edges))
        if any(
            not isinstance(edge, tuple) or len(edge) != 2
            or any(not isinstance(endpoint, str) or not endpoint for endpoint in edge)
            for edge in edges
        ) or len(set(edges)) != len(edges):
            raise ValueError("seen_edges must be unique directed string pairs")
        event_ids = tuple(sorted(self.processed_event_ids))
        if (
            any(not isinstance(event_id, str) or not event_id for event_id in event_ids)
            or len(set(event_ids)) != len(event_ids)
        ):
            raise ValueError("processed_event_ids must be unique non-empty strings")
        parts = self.model_digest.split(":") if isinstance(self.model_digest, str) else ()
        if len(parts) != 2:
            raise ValueError("model_digest must contain config and parameter digests")
        _sha256(parts[0], "model configuration digest")
        _sha256(parts[1], "model parameter digest")
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "seen_edges", edges)
        object.__setattr__(self, "processed_event_ids", event_ids)


@dataclass(frozen=True, slots=True)
class IncrementalTensorNodePrediction:
    node_id: str
    mean: torch.Tensor
    diagonal_variance: torch.Tensor

    def __post_init__(self) -> None:
        _identifier(self.node_id, "node_id")
        mean = _tensor(self.mean, "mean", 1)
        variance = _tensor(self.diagonal_variance, "diagonal_variance", 1)
        if mean.shape != variance.shape or not bool((variance > 0).all()):
            raise ValueError("mean and positive diagonal variance must have the same shape")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "diagonal_variance", variance)


@dataclass(frozen=True, slots=True)
class IncrementalTensorPredictions:
    nodes: tuple[IncrementalTensorNodePrediction, ...]
    latent_dim: int

    def __post_init__(self) -> None:
        _positive_int(self.latent_dim, "latent_dim")
        if not all(isinstance(node, IncrementalTensorNodePrediction) for node in self.nodes):
            raise TypeError("nodes must contain IncrementalTensorNodePrediction")
        nodes = tuple(sorted(self.nodes, key=lambda node: node.node_id))
        if len({node.node_id for node in nodes}) != len(nodes):
            raise ValueError("duplicate prediction node_id")
        if any(node.mean.shape != (self.latent_dim,) for node in nodes):
            raise ValueError("prediction latent dimension mismatch")
        object.__setattr__(self, "nodes", nodes)


@dataclass(frozen=True, slots=True)
class IncrementalCostCounters:
    event_token_count: int
    touched_node_count: int
    queried_node_count: int
    slot_count: int
    slot_element_count: int
    node_memory_element_count: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class IncrementalStepResult:
    runtime: IncrementalTensorRuntime
    predictions: IncrementalTensorPredictions
    touched_node_ids: tuple[str, ...]
    semantic_update: bool
    cost: IncrementalCostCounters


@dataclass(frozen=True, slots=True)
class IncrementalTensorTrace:
    initial_runtime: IncrementalTensorRuntime
    steps: tuple[IncrementalStepResult, ...]
    predictions: tuple[IncrementalTensorPredictions, ...]
    final_runtime: IncrementalTensorRuntime

    def __post_init__(self) -> None:
        if len(self.steps) != len(self.predictions):
            raise ValueError("one tensor prediction state per event is required")
        expected = self.initial_runtime if not self.steps else self.steps[-1].runtime
        if self.final_runtime is not expected:
            raise ValueError("final runtime must be the last differentiable runtime")


@dataclass(frozen=True, slots=True)
class IncrementalGraphTrace:
    initial_state: IncrementalModelState
    states: tuple[IncrementalModelState, ...]
    revisions: tuple[RevisionField, ...]
    event_ids: tuple[str, ...]
    semantic_update_flags: tuple[bool, ...]
    touched_node_ids: tuple[tuple[str, ...], ...]
    costs: tuple[IncrementalCostCounters, ...]
    final_tensor_runtime: IncrementalTensorRuntime
    trace_id: str

    def __post_init__(self) -> None:
        count = len(self.states)
        if any(
            len(items) != count for items in (
                self.revisions, self.event_ids, self.semantic_update_flags,
                self.touched_node_ids, self.costs,
            )
        ):
            raise ValueError("one state, revision, and audit record per event is required")
        _identifier(self.trace_id, "trace_id")


class _SlotUpdateLayer(nn.Module):
    def __init__(self, config: IncrementalGraphConfig) -> None:
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(
            config.hidden_dim, config.num_heads, dropout=config.dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(config.hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, slots: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        attended, _ = self.cross_attention(
            slots.unsqueeze(0), tokens.unsqueeze(0), tokens.unsqueeze(0), need_weights=False
        )
        hidden = self.attention_norm(slots + self.dropout(attended.squeeze(0)))
        return self.output_norm(hidden + self.dropout(self.feed_forward(hidden)))


class IncrementalGraphStateModel(nn.Module):
    """Shared event encoder, fixed-slot update, touched-node update, and query head."""

    def __init__(self, config: IncrementalGraphConfig = IncrementalGraphConfig()) -> None:
        super().__init__()
        if not isinstance(config, IncrementalGraphConfig):
            raise TypeError("config must be IncrementalGraphConfig")
        self.config = config
        hidden = config.hidden_dim
        self.learned_slot_seed = nn.Parameter(torch.empty(hidden))
        self.slot_index_projection = nn.Linear(hidden, hidden, bias=False)
        self.slot_initialization_norm = nn.LayerNorm(hidden)
        self.placeholder_seed = nn.Parameter(torch.empty(hidden))
        self.materialized_seed = nn.Parameter(torch.empty(hidden))
        self.no_observation = nn.Parameter(torch.empty(hidden))
        self.event_type_embedding = nn.Embedding(len(_EVENT_TYPES), hidden)
        self.role_embedding = nn.Embedding(3, hidden)  # subject, parent, child
        self.status_embedding = nn.Embedding(2, hidden)  # placeholder, materialized
        self.observation_encoder = nn.Linear(config.observation_dim, hidden)
        self.event_fusion = nn.Linear(hidden * 2, hidden)
        self.slot_update_layers = nn.ModuleList(
            _SlotUpdateLayer(config) for _ in range(config.num_update_layers)
        )
        self.slot_to_node = nn.Linear(hidden, hidden, bias=False)
        self.touched_node_updater = nn.GRUCell(hidden, hidden)
        self.query_input = nn.Linear(hidden, hidden)
        self.query_attention = nn.MultiheadAttention(
            hidden, config.num_heads, dropout=config.dropout, batch_first=True
        )
        self.query_norm = nn.LayerNorm(hidden)
        self.query_feed_forward = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.query_output_norm = nn.LayerNorm(hidden)
        self.mean_decoder = nn.Linear(hidden, config.latent_dim)
        self.variance_decoder = nn.Linear(hidden, config.latent_dim)
        for parameter in (
            self.learned_slot_seed, self.placeholder_seed,
            self.materialized_seed, self.no_observation,
        ):
            nn.init.normal_(parameter, mean=0.0, std=0.02)

    def initial_slots(self, num_slots: int) -> torch.Tensor:
        count = _positive_int(num_slots, "num_slots")
        hidden = self.config.hidden_dim
        positions = torch.arange(count, dtype=torch.float32).unsqueeze(1) + 1.0
        dimensions = torch.arange(hidden, dtype=torch.float32).unsqueeze(0)
        frequencies = torch.exp(
            -log(10000.0) * (2 * torch.floor(dimensions / 2)) / hidden
        )
        angles = positions * frequencies
        basis = torch.where(
            dimensions.to(torch.int64) % 2 == 0, torch.sin(angles), torch.cos(angles)
        )
        return self.slot_initialization_norm(
            self.learned_slot_seed.unsqueeze(0) + self.slot_index_projection(basis)
        )

    def encode_event_token(
        self, previous_hidden: torch.Tensor, observation: torch.Tensor | None,
        event_type: int, role: int, is_materialized: bool,
    ) -> torch.Tensor:
        semantic = (
            previous_hidden + self.event_type_embedding.weight[event_type]
            + self.role_embedding.weight[role]
            + self.status_embedding.weight[int(is_materialized)]
        )
        visible = (
            self.no_observation if observation is None
            else self.observation_encoder(observation)
        )
        return torch.tanh(self.event_fusion(torch.cat((semantic, visible))))

    def update_slots(self, slots: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        updated = slots
        for layer in self.slot_update_layers:
            updated = layer(updated, tokens)
        return updated

    def update_touched_node(
        self, previous_hidden: torch.Tensor, token: torch.Tensor,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        update = token + self.slot_to_node(slots.mean(dim=0))
        return self.touched_node_updater(
            update.unsqueeze(0), previous_hidden.unsqueeze(0)
        ).squeeze(0)

    def query(self, runtime: IncrementalTensorRuntime) -> IncrementalTensorPredictions:
        predictions = []
        slots = runtime.slots.unsqueeze(0)
        for node in runtime.nodes:
            status = self.status_embedding.weight[int(node.is_materialized)]
            query = self.query_input(node.hidden + status).reshape(1, 1, -1)
            attended, _ = self.query_attention(query, slots, slots, need_weights=False)
            hidden = self.query_norm(
                query.squeeze(0).squeeze(0) + attended.squeeze(0).squeeze(0)
            )
            hidden = self.query_output_norm(hidden + self.query_feed_forward(hidden))
            predictions.append(IncrementalTensorNodePrediction(
                node.node_id, self.mean_decoder(hidden),
                F.softplus(self.variance_decoder(hidden)) + self.config.variance_floor,
            ))
        return IncrementalTensorPredictions(tuple(predictions), self.config.latent_dim)


def _config_digest(model: IncrementalGraphStateModel) -> str:
    return canonical_digest(asdict(model.config))


def _parameter_digest(model: IncrementalGraphStateModel) -> str:
    return canonical_digest([
        {
            "name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "values": tensor.detach().cpu().tolist(),
        }
        for name, tensor in sorted(model.state_dict().items())
    ])


def _model_digest(model: IncrementalGraphStateModel) -> str:
    return f"{_config_digest(model)}:{_parameter_digest(model)}"


def _validate_model(model: object) -> IncrementalGraphStateModel:
    if not isinstance(model, IncrementalGraphStateModel):
        raise TypeError("model must be IncrementalGraphStateModel")
    if any(
        parameter.device.type != "cpu" or parameter.dtype != torch.float32
        for parameter in model.parameters()
    ):
        raise ValueError("PRE-13 supports CPU float32 model parameters only")
    return model


def initialize_incremental_graph_model(
    config: IncrementalGraphConfig, *, master_seed: int, repetition_index: int = 0,
) -> IncrementalGraphStateModel:
    if not isinstance(config, IncrementalGraphConfig):
        raise TypeError("config must be IncrementalGraphConfig")
    seed = derive_seed(master_seed, _INITIALIZATION_NAMESPACE, repetition_index)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return IncrementalGraphStateModel(config).to(device="cpu", dtype=torch.float32)


def initialize_incremental_runtime(
    model: IncrementalGraphStateModel, *, num_slots: int,
) -> IncrementalTensorRuntime:
    model = _validate_model(model)
    return IncrementalTensorRuntime(
        model.initial_slots(num_slots), (), (), (), _model_digest(model)
    )


def _observation(
    values: tuple[float, ...], config: IncrementalGraphConfig,
) -> tuple[torch.Tensor, str]:
    if len(values) != config.observation_dim or any(not isfinite(value) for value in values):
        raise ValueError("event observation dimension or values are invalid")
    return (
        torch.tensor(values, dtype=torch.float32),
        canonical_digest({"observation": list(values)}),
    )


def _cost(
    runtime: IncrementalTensorRuntime, token_count: int, touched_count: int,
) -> IncrementalCostCounters:
    return IncrementalCostCounters(
        token_count, touched_count, len(runtime.nodes), runtime.slots.shape[0],
        runtime.slots.numel(), sum(node.hidden.numel() for node in runtime.nodes),
    )


def _noop(
    model: IncrementalGraphStateModel, runtime: IncrementalTensorRuntime,
    event_id: str, already_processed: bool = False,
) -> IncrementalStepResult:
    updated = runtime if already_processed else IncrementalTensorRuntime(
        runtime.slots, runtime.nodes, runtime.seen_edges,
        tuple((*runtime.processed_event_ids, event_id)), runtime.model_digest,
    )
    predictions = model.query(updated)
    return IncrementalStepResult(updated, predictions, (), False, _cost(updated, 0, 0))


def incremental_graph_step(
    model: IncrementalGraphStateModel,
    previous_runtime: IncrementalTensorRuntime,
    event: IngestEvent,
    *,
    retrieved_context: None = None,
) -> IncrementalStepResult:
    model = _validate_model(model)
    if retrieved_context is not None:
        raise ValueError("PRE-13 fixes retrieved_context to None (B=0)")
    if not isinstance(previous_runtime, IncrementalTensorRuntime):
        raise TypeError("previous_runtime must be IncrementalTensorRuntime")
    if not isinstance(event, _EVENT_TYPES):
        raise TypeError("unknown PRE-07 event variant")
    if previous_runtime.slots.shape[1] != model.config.hidden_dim:
        raise ValueError("runtime hidden dimension does not match model")
    if previous_runtime.model_digest != _model_digest(model):
        raise ValueError("runtime/model digest mismatch")
    event_id = str(event.metadata.event_id)
    if event_id in previous_runtime.processed_event_ids:
        return _noop(model, previous_runtime, event_id, True)

    nodes = {node.node_id: node for node in previous_runtime.nodes}
    edges = set(previous_runtime.seen_edges)
    event_type = _EVENT_TYPES.index(type(event))
    # node_id, prior memory, visible observation, digest, semantic role, new status
    plans: list[
        tuple[str, IncrementalNodeMemory | None, torch.Tensor | None, str | None, int, bool]
    ] = []
    if isinstance(event, CreatePlaceholder):
        node_id = str(event.node.node_id)
        if node_id in nodes:
            return _noop(model, previous_runtime, event_id)
        plans.append((node_id, None, None, None, 0, False))
    elif isinstance(event, CreateMaterializedNode):
        node_id = str(event.node.node_id)
        observation, digest = _observation(event.node.observation, model.config)
        prior = nodes.get(node_id)
        if prior is not None:
            if prior.is_placeholder:
                raise ValueError("placeholder requires a materialization event")
            if prior.observation_digest != digest:
                raise ValueError("conflicting second observation")
            return _noop(model, previous_runtime, event_id)
        plans.append((node_id, None, observation, digest, 0, True))
    elif isinstance(event, (MaterializePlaceholder, RevealObservation)):
        node_id = (
            str(event.node.node_id)
            if isinstance(event, MaterializePlaceholder) else str(event.node_id)
        )
        values = (
            event.node.observation
            if isinstance(event, MaterializePlaceholder) else event.observation
        )
        observation, digest = _observation(values, model.config)
        prior = nodes.get(node_id)
        if prior is None:
            raise ValueError("observation requires an existing placeholder")
        if prior.is_materialized:
            if prior.observation_digest != digest:
                raise ValueError("conflicting second observation")
            return _noop(model, previous_runtime, event_id)
        plans.append((node_id, prior, observation, digest, 0, True))
    else:
        parent_id, child_id = str(event.edge.parent_id), str(event.edge.child_id)
        edge = (parent_id, child_id)
        if parent_id not in nodes or child_id not in nodes:
            raise ValueError("edge endpoint is absent")
        if edge in edges:
            return _noop(model, previous_runtime, event_id)
        for node_id, role in ((parent_id, 1), (child_id, 2)):
            prior = nodes[node_id]
            plans.append((
                node_id, prior, None, prior.observation_digest, role,
                prior.is_materialized,
            ))
        edges.add(edge)

    tokens, previous_hidden = [], []
    for _, prior, observation, _, role, materialized in plans:
        hidden = (
            prior.hidden if prior is not None
            else model.materialized_seed if materialized else model.placeholder_seed
        )
        previous_hidden.append(hidden)
        tokens.append(model.encode_event_token(
            hidden, observation, event_type, role, materialized
        ))
    updated_slots = model.update_slots(previous_runtime.slots, torch.stack(tokens))
    for plan, hidden, token in zip(plans, previous_hidden, tokens):
        node_id, _, _, digest, _, materialized = plan
        nodes[node_id] = IncrementalNodeMemory(
            node_id, model.update_touched_node(hidden, token, updated_slots),
            materialized, not materialized, digest if materialized else None,
        )
    runtime = IncrementalTensorRuntime(
        updated_slots, tuple(nodes.values()), tuple(edges),
        tuple((*previous_runtime.processed_event_ids, event_id)),
        previous_runtime.model_digest,
    )
    predictions = model.query(runtime)
    touched = tuple(plan[0] for plan in plans)
    return IncrementalStepResult(
        runtime, predictions, touched, True, _cost(runtime, len(tokens), len(touched))
    )


def forward_incremental_event_sequence(
    model: IncrementalGraphStateModel,
    events: Sequence[IngestEvent],
    *,
    num_slots: int,
    initial_runtime: IncrementalTensorRuntime | None = None,
) -> IncrementalTensorTrace:
    _positive_int(num_slots, "num_slots")
    runtime = initial_runtime or initialize_incremental_runtime(model, num_slots=num_slots)
    if runtime.slots.shape[0] != num_slots:
        raise ValueError("initial runtime slot count does not match num_slots")
    initial = runtime
    steps, predictions = [], []
    for event in tuple(events):
        step = incremental_graph_step(model, runtime, event)
        steps.append(step)
        predictions.append(step.predictions)
        runtime = step.runtime
    return IncrementalTensorTrace(initial, tuple(steps), tuple(predictions), runtime)


def incremental_tensor_predictions_to_model_state(
    predictions: IncrementalTensorPredictions,
) -> IncrementalModelState:
    if not isinstance(predictions, IncrementalTensorPredictions):
        raise TypeError("predictions must be IncrementalTensorPredictions")
    entries = []
    for node in predictions.nodes:
        mean = tuple(float(value) for value in node.mean.detach().cpu().tolist())
        diagonal = node.diagonal_variance.detach().cpu().tolist()
        covariance = tuple(
            tuple(
                float(diagonal[row]) if row == column else 0.0
                for column in range(predictions.latent_dim)
            )
            for row in range(predictions.latent_dim)
        )
        entries.append(NodeGaussianState(NodeId(node.node_id), mean, covariance))
    return IncrementalModelState(tuple(entries))


def _detach_runtime(runtime: IncrementalTensorRuntime) -> IncrementalTensorRuntime:
    return IncrementalTensorRuntime(
        runtime.slots.detach().cpu().clone(),
        tuple(IncrementalNodeMemory(
            node.node_id, node.hidden.detach().cpu().clone(),
            node.is_materialized, node.is_placeholder, node.observation_digest,
        ) for node in runtime.nodes),
        runtime.seen_edges, runtime.processed_event_ids, runtime.model_digest,
    )


def _domain(state: IncrementalModelState) -> ObservedSnapshot:
    """Transient ID-only alignment input for PRE-08; never a model input."""
    return ObservedSnapshot(
        placeholder_nodes=tuple(PlaceholderNode(entry.node_id) for entry in state.entries)
    )


def _state_payload(state: IncrementalModelState) -> list[dict[str, object]]:
    return [{
        "node_id": str(entry.node_id), "mean": list(entry.mean),
        "covariance": [list(row) for row in entry.covariance],
    } for entry in state.entries]


def _revision_payload(field: RevisionField) -> list[dict[str, object]]:
    return [{
        "node_id": str(entry.node_id), "mean_delta": list(entry.mean_delta),
        "covariance_delta": [list(row) for row in entry.covariance_delta],
    } for entry in field.entries]


def run_incremental_graph_model(
    model: IncrementalGraphStateModel,
    events: Sequence[IngestEvent],
    *,
    num_slots: int,
    initial_runtime: IncrementalTensorRuntime | None = None,
) -> IncrementalGraphTrace:
    _positive_int(num_slots, "num_slots")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            runtime = initial_runtime or initialize_incremental_runtime(
                model, num_slots=num_slots
            )
            if runtime.slots.shape[0] != num_slots:
                raise ValueError("initial runtime slot count does not match num_slots")
            initial_state = incremental_tensor_predictions_to_model_state(model.query(runtime))
            previous_state, previous_domain = initial_state, _domain(initial_state)
            states, revisions, event_ids = [], [], []
            flags, touched, costs = [], [], []
            for event in tuple(events):
                step = incremental_graph_step(model, runtime, event)
                state = incremental_tensor_predictions_to_model_state(step.predictions)
                current_domain = _domain(state)
                event_id = str(event.metadata.event_id)
                revisions.append(compute_revision_field(
                    previous_domain, previous_state, current_domain, state, event_id
                ))
                states.append(state)
                event_ids.append(event_id)
                flags.append(step.semantic_update)
                touched.append(step.touched_node_ids)
                costs.append(step.cost)
                runtime = step.runtime
                previous_state, previous_domain = state, current_domain
            detached_runtime = _detach_runtime(runtime)
    finally:
        model.train(was_training)
    payload = {
        "model_digest": detached_runtime.model_digest, "num_slots": num_slots,
        "initial_state": _state_payload(initial_state),
        "states": [_state_payload(state) for state in states],
        "revisions": [_revision_payload(field) for field in revisions],
        "event_ids": event_ids, "semantic_update_flags": flags,
        "touched_node_ids": [list(ids) for ids in touched],
        "costs": [asdict(cost) for cost in costs],
    }
    return IncrementalGraphTrace(
        initial_state, tuple(states), tuple(revisions), tuple(event_ids),
        tuple(flags), tuple(touched), tuple(costs), detached_runtime,
        derive_content_id("incremental-graph-trace", payload),
    )


def serialize_incremental_runtime(
    runtime: IncrementalTensorRuntime,
) -> dict[str, object]:
    if not isinstance(runtime, IncrementalTensorRuntime):
        raise TypeError("runtime must be IncrementalTensorRuntime")
    if (
        runtime.slots.dtype != torch.float32
        or any(node.hidden.dtype != torch.float32 for node in runtime.nodes)
    ):
        raise ValueError("canonical inference runtime dtype is torch.float32")
    config_digest, parameter_digest = runtime.model_digest.split(":")
    return {
        "schema_version": _RUNTIME_SCHEMA_VERSION,
        "model_configuration_digest": config_digest,
        "model_parameter_digest": parameter_digest,
        "slot_count": runtime.slots.shape[0],
        "slots": runtime.slots.detach().cpu().tolist(),
        "nodes": [{
            "node_id": node.node_id, "hidden": node.hidden.detach().cpu().tolist(),
            "is_materialized": node.is_materialized,
            "is_placeholder": node.is_placeholder,
            "observation_digest": node.observation_digest,
        } for node in runtime.nodes],
        "seen_edges": [list(edge) for edge in runtime.seen_edges],
        "processed_event_ids": list(runtime.processed_event_ids),
        "dtype": "torch.float32", "device": "cpu",
    }


def _finite_row(value: object, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} has invalid dimensions")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not isfinite(item):
            raise ValueError(f"{label} must contain finite numbers")
        result.append(float(item))
    return result


def deserialize_incremental_runtime(
    payload: object, model: IncrementalGraphStateModel,
) -> IncrementalTensorRuntime:
    model = _validate_model(model)
    keys = {
        "schema_version", "model_configuration_digest", "model_parameter_digest",
        "slot_count", "slots", "nodes", "seen_edges", "processed_event_ids",
        "dtype", "device",
    }
    if not isinstance(payload, dict) or set(payload) != keys:
        raise ValueError("invalid or unknown runtime fields")
    if payload["schema_version"] != _RUNTIME_SCHEMA_VERSION:
        raise ValueError("unsupported runtime schema version")
    if payload["dtype"] != "torch.float32" or payload["device"] != "cpu":
        raise ValueError("serialized runtime must declare CPU torch.float32")
    config_digest, parameter_digest = _config_digest(model), _parameter_digest(model)
    if (
        payload["model_configuration_digest"] != config_digest
        or payload["model_parameter_digest"] != parameter_digest
    ):
        raise ValueError("serialized runtime/model digest mismatch")
    slot_count = _positive_int(payload["slot_count"], "slot_count")
    raw_slots = payload["slots"]
    if not isinstance(raw_slots, list) or len(raw_slots) != slot_count:
        raise ValueError("invalid slot count")
    slots = torch.tensor([
        _finite_row(row, model.config.hidden_dim, "slot") for row in raw_slots
    ], dtype=torch.float32).detach()
    raw_nodes = payload["nodes"]
    if not isinstance(raw_nodes, list):
        raise ValueError("nodes must be a list")
    nodes = []
    node_keys = {
        "node_id", "hidden", "is_materialized", "is_placeholder",
        "observation_digest",
    }
    for raw in raw_nodes:
        if not isinstance(raw, dict) or set(raw) != node_keys:
            raise ValueError("invalid or unknown node-memory fields")
        node_id = _identifier(raw["node_id"], "node_id")
        if not isinstance(raw["is_materialized"], bool) or not isinstance(raw["is_placeholder"], bool):
            raise ValueError("node statuses must be booleans")
        digest = raw["observation_digest"]
        if digest is not None:
            _sha256(digest, "observation_digest")
        nodes.append(IncrementalNodeMemory(
            node_id,
            torch.tensor(_finite_row(
                raw["hidden"], model.config.hidden_dim, "node hidden"
            ), dtype=torch.float32).detach(),
            raw["is_materialized"], raw["is_placeholder"], digest,
        ))
    if [node.node_id for node in nodes] != sorted(node.node_id for node in nodes):
        raise ValueError("serialized nodes are not canonically ordered")
    raw_edges = payload["seen_edges"]
    if not isinstance(raw_edges, list):
        raise ValueError("seen_edges must be a list")
    edges = []
    for raw in raw_edges:
        if not isinstance(raw, list) or len(raw) != 2:
            raise ValueError("invalid seen edge")
        edges.append((_identifier(raw[0], "parent_id"), _identifier(raw[1], "child_id")))
    if edges != sorted(edges) or len(set(edges)) != len(edges):
        raise ValueError("serialized edges are not canonical and unique")
    event_ids = payload["processed_event_ids"]
    if (
        not isinstance(event_ids, list)
        or any(not isinstance(value, str) or not value for value in event_ids)
        or event_ids != sorted(event_ids) or len(set(event_ids)) != len(event_ids)
    ):
        raise ValueError("serialized event IDs are not canonical and unique")
    return IncrementalTensorRuntime(
        slots, tuple(nodes), tuple(edges), tuple(event_ids),
        f"{config_digest}:{parameter_digest}",
    )


__all__ = [
    "IncrementalCostCounters", "IncrementalGraphConfig",
    "IncrementalGraphStateModel", "IncrementalGraphTrace",
    "IncrementalNodeMemory", "IncrementalStepResult",
    "IncrementalTensorNodePrediction", "IncrementalTensorPredictions",
    "IncrementalTensorRuntime", "IncrementalTensorTrace",
    "deserialize_incremental_runtime", "forward_incremental_event_sequence",
    "incremental_graph_step", "incremental_tensor_predictions_to_model_state",
    "initialize_incremental_graph_model", "initialize_incremental_runtime",
    "run_incremental_graph_model", "serialize_incremental_runtime",
]
