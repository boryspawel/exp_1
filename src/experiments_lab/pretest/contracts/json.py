"""Schema-versioned canonical JSON for PRE-02 contracts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import core

SCHEMA_VERSION = 1
_TYPES = {
    cls.__name__: cls for cls in (
        core.NodeTime, core.MaterializedNode, core.PlaceholderNode, core.ObservedEdge,
        core.EventMetadata, core.CreateMaterializedNode, core.CreatePlaceholder,
        core.MaterializePlaceholder, core.RevealObservedEdge, core.RevealObservation,
        core.ObservedSnapshot, core.LatentNodeTruth, core.AuditMetadata,
        core.NodeGaussianState, core.OracleState, core.FullModelState,
        core.IncrementalModelState, core.RevisionEntry, core.RevisionField,
    )
}
_EVENT_TYPES = {
    core.CreateMaterializedNode: "create_materialized_node",
    core.CreatePlaceholder: "create_placeholder",
    core.MaterializePlaceholder: "materialize_placeholder",
    core.RevealObservedEdge: "reveal_observed_edge",
    core.RevealObservation: "reveal_observation",
}


def _payload(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_payload(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    name = type(value).__name__
    if name not in _TYPES:
        raise TypeError(f"unsupported contract value: {name}")
    result: dict[str, Any] = {"type": name}
    for field in value.__dataclass_fields__:
        result[field] = _payload(getattr(value, field))
    if type(value) in _EVENT_TYPES:
        result["event_type"] = _EVENT_TYPES[type(value)]
    return result


def to_envelope(contract: Any) -> dict[str, Any]:
    name = type(contract).__name__
    if name not in _TYPES:
        raise TypeError(f"unsupported contract type: {name}")
    return {"schema_version": SCHEMA_VERSION, "contract_type": name, "payload": _payload(contract)}


def to_json(contract: Any) -> str:
    return json.dumps(to_envelope(contract), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _decode(value: Any, expected: type[Any] | None = None) -> Any:
    data = _require_dict(value, "payload")
    name = data.get("type")
    if not isinstance(name, str) or name not in _TYPES:
        raise ValueError("unknown or missing nested contract type")
    cls = _TYPES[name]
    if expected is not None and cls is not expected:
        raise ValueError(f"expected {expected.__name__}")
    fields = set(cls.__dataclass_fields__)
    expected_keys = fields | {"type"}
    if cls in _EVENT_TYPES:
        expected_keys |= {"event_type"}
        if data.get("event_type") != _EVENT_TYPES[cls]:
            raise ValueError("invalid event discriminator")
    if set(data) != expected_keys:
        raise ValueError(f"unexpected or missing fields for {name}")
    kwargs: dict[str, Any] = {}
    nested = {
        "time": core.NodeTime, "metadata": core.EventMetadata, "node": None,
        "edge": core.ObservedEdge,
    }
    for field in fields:
        item = data[field]
        if field == "node":
            item = _decode(item)
        elif field in nested and item is not None:
            item = _decode(item, nested[field])
        elif field in ("materialized_nodes",):
            item = tuple(_decode(x, core.MaterializedNode) for x in item)
        elif field in ("placeholder_nodes",):
            item = tuple(_decode(x, core.PlaceholderNode) for x in item)
        elif field == "observed_edges":
            item = tuple(_decode(x, core.ObservedEdge) for x in item)
        elif field == "entries":
            entry_type = core.RevisionEntry if cls is core.RevisionField else core.NodeGaussianState
            item = tuple(_decode(x, entry_type) for x in item)
        elif field in ("observation", "mean", "mean_delta", "latent_vector"):
            item = tuple(item)
        elif field in ("covariance", "covariance_delta", "memory_slots"):
            item = tuple(tuple(row) for row in item)
        kwargs[field] = item
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name} payload: {exc}") from exc


def from_envelope(envelope: Any) -> Any:
    data = _require_dict(envelope, "envelope")
    if set(data) != {"schema_version", "contract_type", "payload"}:
        raise ValueError("envelope has missing or unexpected fields")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version: {data['schema_version']!r}")
    name = data["contract_type"]
    if not isinstance(name, str) or name not in _TYPES:
        raise ValueError(f"unknown contract type: {name!r}")
    result = _decode(data["payload"], _TYPES[name])
    return result


def from_json(text: str) -> Any:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    return from_envelope(value)


def write_json(contract: Any, path: Path) -> None:
    if not isinstance(path, Path):
        raise TypeError("path must be pathlib.Path")
    path.write_text(to_json(contract), encoding="utf-8")


def read_json(path: Path) -> Any:
    if not isinstance(path, Path):
        raise TypeError("path must be pathlib.Path")
    return from_json(path.read_text(encoding="utf-8"))
