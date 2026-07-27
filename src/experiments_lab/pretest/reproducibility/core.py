"""Immutable, dependency-free PRE-03 reproducibility primitives."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath
import os
import platform
import random
import sys
from typing import Any, TypeAlias

FrozenJson: TypeAlias = None | bool | int | float | str | tuple["FrozenJson", ...] | tuple[tuple[str, "FrozenJson"], ...]
_MAX_SEED = (1 << 64) - 1


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty")
    return value


def _integer(value: int, label: str, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{label} is out of range")
    return value


def freeze_json(value: Any) -> FrozenJson:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("JSON float must be finite")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item) for item in value)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return tuple(sorted((key, freeze_json(item)) for key, item in value.items()))
    raise TypeError("unsupported JSON payload value")


def thaw_json(value: FrozenJson) -> Any:
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: thaw_json(item) for key, item in value}
        return [thaw_json(item) for item in value]
    return value


class ExecutionProfile(str, Enum):
    TINY = "tiny"
    STANDARD = "standard"


@dataclass(frozen=True, slots=True)
class ConfigSection:
    name: str
    schema_version: int
    payload: FrozenJson

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "section name"))
        object.__setattr__(self, "schema_version", _integer(self.schema_version, "section schema version", 1))
        object.__setattr__(self, "payload", freeze_json(self.payload))


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    schema_version: int
    experiment_name: str
    task_id: str
    execution_profile: ExecutionProfile
    master_seed: int
    repetition_index: int
    artifact_root: str
    sections: tuple[ConfigSection, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported config schema version")
        object.__setattr__(self, "experiment_name", _name(self.experiment_name, "experiment name"))
        object.__setattr__(self, "task_id", _name(self.task_id, "task id"))
        if not isinstance(self.execution_profile, ExecutionProfile):
            raise TypeError("execution_profile must be ExecutionProfile")
        object.__setattr__(self, "master_seed", _integer(self.master_seed, "master_seed", 0, _MAX_SEED))
        object.__setattr__(self, "repetition_index", _integer(self.repetition_index, "repetition_index"))
        path = PurePosixPath(self.artifact_root)
        if not self.artifact_root or "\\" in self.artifact_root or path.is_absolute() or ".." in path.parts or (len(self.artifact_root) > 1 and self.artifact_root[1] == ":"):
            raise ValueError("artifact_root must be a safe relative path")
        sections = tuple(sorted(self.sections, key=lambda section: section.name))
        if not all(isinstance(section, ConfigSection) for section in sections) or len({section.name for section in sections}) != len(sections):
            raise ValueError("sections must be unique ConfigSection values")
        object.__setattr__(self, "sections", sections)


def derive_seed(master_seed: int, namespace: str, index: int = 0) -> int:
    seed = _integer(master_seed, "master_seed", 0, _MAX_SEED)
    space = _name(namespace, "namespace").strip()
    number = _integer(index, "index")
    material = "\0".join(("experiments-lab-seed-v1", str(seed), space, str(number)))
    return int.from_bytes(sha256(material.encode("utf-8")).digest()[:8], "big", signed=False)


def make_random(master_seed: int, namespace: str, index: int = 0) -> random.Random:
    return random.Random(derive_seed(master_seed, namespace, index))


def canonical_digest(value: Any) -> str:
    from .json import canonical_json
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def derive_content_id(kind: str, payload_or_digest: Any) -> str:
    prefix = _name(kind, "kind").strip().lower()
    if not prefix.replace("-", "").replace("_", "").isalnum():
        raise ValueError("kind must be filesystem-safe")
    digest = payload_or_digest if isinstance(payload_or_digest, str) and len(payload_or_digest) == 64 else canonical_digest(payload_or_digest)
    return f"{prefix}-{sha256(('experiments-lab-content-v1\\0' + digest).encode()).hexdigest()[:24]}"


def fingerprint_source(root: Path, includes: tuple[Path, ...]) -> str:
    root = root.resolve()
    files: list[Path] = []
    for include in includes:
        relative = Path(include)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("included paths must be safe and relative")
        target = root / relative
        if not target.exists():
            raise FileNotFoundError(target)
        if target.is_symlink():
            raise ValueError("symlinks are rejected")
        files.extend([target] if target.is_file() else [item for item in target.rglob("*") if item.is_file()])
    digest = sha256(b"experiments-lab-source-v1\0")
    for item in sorted(set(files), key=lambda path: path.relative_to(root).as_posix()):
        if item.is_symlink():
            raise ValueError("symlinks are rejected")
        name = item.relative_to(root).as_posix().encode("utf-8")
        digest.update(name + b"\0" + item.read_bytes() + b"\0")
    return digest.hexdigest()


def fingerprint_repository(root: Path) -> str:
    return fingerprint_source(root, (Path("pyproject.toml"), Path("src")))


@dataclass(frozen=True, slots=True)
class RunIdentity:
    run_id: str
    config_digest: str
    source_digest: str


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    python_implementation: str
    python_version: str
    os_name: str
    platform_release: str
    machine: str

    @classmethod
    def capture(cls) -> "EnvironmentSnapshot":
        return cls(platform.python_implementation(), platform.python_version(), os.name, platform.release(), platform.machine())


@dataclass(frozen=True, slots=True)
class RunManifest:
    schema_version: int
    task_id: str
    experiment_name: str
    execution_profile: ExecutionProfile
    master_seed: int
    repetition_index: int
    identity: RunIdentity
    environment: EnvironmentSnapshot
    created_at: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported manifest schema version")
        _name(self.task_id, "task id")
        _name(self.experiment_name, "experiment name")
        _integer(self.master_seed, "master_seed", 0, _MAX_SEED)
        _integer(self.repetition_index, "repetition_index")
        stamp = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset() != timezone.utc.utcoffset(stamp):
            raise ValueError("created_at must be UTC")


def build_run_manifest(config: ExperimentConfig, source_digest: str, created_at: datetime | None = None) -> RunManifest:
    if not isinstance(config, ExperimentConfig) or len(source_digest) != 64:
        raise ValueError("invalid config or source digest")
    config_digest = canonical_digest(config)
    run_id = derive_content_id("run", sha256(("experiments-lab-run-v1\0" + config_digest + "\0" + source_digest).encode()).hexdigest())
    now = created_at or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() != timezone.utc.utcoffset(now):
        raise ValueError("created_at must be timezone-aware UTC")
    return RunManifest(1, config.task_id, config.experiment_name, config.execution_profile, config.master_seed, config.repetition_index, RunIdentity(run_id, config_digest, source_digest), EnvironmentSnapshot.capture(), now.isoformat().replace("+00:00", "Z"))
