"""Public exact-oracle and retrospective-revision API."""
from .linear_gaussian import SnapshotPrior, build_snapshot_prior, compute_exact_posterior
from .revision import OracleRevisionTrace, compute_replay_revisions, compute_revision_field

__all__=[
    "SnapshotPrior",
    "build_snapshot_prior",
    "compute_exact_posterior",
    "OracleRevisionTrace",
    "compute_replay_revisions",
    "compute_revision_field",
]
