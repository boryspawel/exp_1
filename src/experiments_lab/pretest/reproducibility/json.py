"""Strict canonical JSON for PRE-03 records."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from .core import ConfigSection, EnvironmentSnapshot, ExecutionProfile, ExperimentConfig, RunIdentity, RunManifest, thaw_json

def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result: raise ValueError("duplicate JSON object key")
        result[key] = value
    return result

def _payload(value: Any) -> Any:
    if isinstance(value, ExperimentConfig):
        return {"schema_version": value.schema_version, "experiment_name": value.experiment_name, "task_id": value.task_id, "execution_profile": value.execution_profile.value, "master_seed": value.master_seed, "repetition_index": value.repetition_index, "artifact_root": value.artifact_root, "sections": [{"name": s.name, "schema_version": s.schema_version, "payload": thaw_json(s.payload)} for s in value.sections]}
    if isinstance(value, RunManifest):
        return {"schema_version": value.schema_version, "task_id": value.task_id, "experiment_name": value.experiment_name, "execution_profile": value.execution_profile.value, "master_seed": value.master_seed, "repetition_index": value.repetition_index, "identity": {"run_id": value.identity.run_id, "config_digest": value.identity.config_digest, "source_digest": value.identity.source_digest}, "environment": {"python_implementation": value.environment.python_implementation, "python_version": value.environment.python_version, "os_name": value.environment.os_name, "platform_release": value.environment.platform_release, "machine": value.environment.machine}, "created_at": value.created_at}
    return value

def to_envelope(value: ExperimentConfig | RunManifest) -> dict[str, Any]:
    name = "experiment_config" if isinstance(value, ExperimentConfig) else "run_manifest" if isinstance(value, RunManifest) else None
    if name is None: raise TypeError("unsupported record")
    return {"schema_version": 1, "record_type": name, "payload": _payload(value)}

def canonical_json(value: Any) -> str:
    return json.dumps(to_envelope(value) if isinstance(value, (ExperimentConfig, RunManifest)) else value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def from_envelope(value: Any) -> ExperimentConfig | RunManifest:
    if not isinstance(value, dict) or set(value) != {"schema_version", "record_type", "payload"} or value["schema_version"] != 1: raise ValueError("invalid or unsupported envelope")
    p = value["payload"]
    if not isinstance(p, dict): raise ValueError("payload must be object")
    if value["record_type"] == "experiment_config":
        keys = {"schema_version","experiment_name","task_id","execution_profile","master_seed","repetition_index","artifact_root","sections"}
        if set(p) != keys or not isinstance(p["sections"], list): raise ValueError("invalid config fields")
        if any(not isinstance(s, dict) or set(s) != {"name", "schema_version", "payload"} for s in p["sections"]):
            raise ValueError("invalid config section")
        return ExperimentConfig(p["schema_version"], p["experiment_name"], p["task_id"], ExecutionProfile(p["execution_profile"]), p["master_seed"], p["repetition_index"], p["artifact_root"], tuple(ConfigSection(s["name"], s["schema_version"], s["payload"]) for s in p["sections"]))
    if value["record_type"] == "run_manifest":
        keys={"schema_version","task_id","experiment_name","execution_profile","master_seed","repetition_index","identity","environment","created_at"}
        if set(p)!=keys or not isinstance(p["identity"],dict) or not isinstance(p["environment"],dict): raise ValueError("invalid manifest fields")
        if set(p["identity"])!={"run_id","config_digest","source_digest"} or set(p["environment"])!={"python_implementation","python_version","os_name","platform_release","machine"}: raise ValueError("invalid nested manifest fields")
        return RunManifest(p["schema_version"],p["task_id"],p["experiment_name"],ExecutionProfile(p["execution_profile"]),p["master_seed"],p["repetition_index"],RunIdentity(**p["identity"]),EnvironmentSnapshot(**p["environment"]),p["created_at"])
    raise ValueError("unknown record type")

def from_json(text: str) -> ExperimentConfig | RunManifest:
    try: return from_envelope(json.loads(text, object_pairs_hook=_object))
    except json.JSONDecodeError as exc: raise ValueError("invalid JSON") from exc

def to_json(value: ExperimentConfig | RunManifest) -> str: return canonical_json(value)
def read_json(path: Path) -> ExperimentConfig | RunManifest:
    if not isinstance(path, Path): raise TypeError("path must be Path")
    return from_json(path.read_text(encoding="utf-8"))
def write_json(value: ExperimentConfig | RunManifest, path: Path) -> None:
    if not isinstance(path, Path): raise TypeError("path must be Path")
    fd, temporary = tempfile.mkstemp(prefix=".pre03-", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle: handle.write(to_json(value))
        os.replace(temporary, path)
    except BaseException:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
        raise
