"""Dependency-free metrics for Gaussian states, revisions, and paths."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import exp, isfinite, log, pi, sqrt
from typing import TypeAlias

from experiments_lab.pretest.contracts import (
    FullModelState,
    IncrementalModelState,
    LatentNodeTruth,
    NodeGaussianState,
    OracleState,
    RevisionEntry,
    RevisionField,
)

GaussianState: TypeAlias = OracleState | FullModelState | IncrementalModelState
_COVERAGE_QUANTILES = {
    0.50: 0.6744897501960817,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
}
_SYMMETRY_TOLERANCE = 1e-12


def _finite(value: float, label: str) -> float:
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _count(value: int, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class CoverageMetric:
    level: float
    empirical_coverage: float
    evaluated_coordinate_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", _finite(self.level, "level"))
        object.__setattr__(
            self,
            "empirical_coverage",
            _finite(self.empirical_coverage, "empirical_coverage"),
        )
        _count(self.evaluated_coordinate_count, "evaluated_coordinate_count", 1)


@dataclass(frozen=True, slots=True)
class StateMetrics:
    evaluated_node_count: int
    evaluated_coordinate_count: int
    evaluated_covariance_entry_count: int
    mean_rmse: float
    covariance_rmse: float
    mean_absolute_covariance_error: float
    mean_nll: float | None = None
    coverage: tuple[CoverageMetric, ...] = ()
    mean_absolute_calibration_error: float | None = None

    def __post_init__(self) -> None:
        _count(self.evaluated_node_count, "evaluated_node_count", 1)
        _count(self.evaluated_coordinate_count, "evaluated_coordinate_count", 1)
        _count(
            self.evaluated_covariance_entry_count,
            "evaluated_covariance_entry_count",
            1,
        )
        for name in (
            "mean_rmse",
            "covariance_rmse",
            "mean_absolute_covariance_error",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.mean_nll is not None:
            object.__setattr__(self, "mean_nll", _finite(self.mean_nll, "mean_nll"))
        if self.mean_absolute_calibration_error is not None:
            object.__setattr__(
                self,
                "mean_absolute_calibration_error",
                _finite(
                    self.mean_absolute_calibration_error,
                    "mean_absolute_calibration_error",
                ),
            )
        if any(not isinstance(item, CoverageMetric) for item in self.coverage):
            raise TypeError("coverage must contain CoverageMetric")


@dataclass(frozen=True, slots=True)
class TopKMetric:
    k: int
    overlap_count: int
    overlap_fraction: float
    oracle_recall: float

    def __post_init__(self) -> None:
        _count(self.k, "k", 1)
        _count(self.overlap_count, "overlap_count")
        object.__setattr__(
            self, "overlap_fraction", _finite(self.overlap_fraction, "overlap_fraction")
        )
        object.__setattr__(
            self, "oracle_recall", _finite(self.oracle_recall, "oracle_recall")
        )


@dataclass(frozen=True, slots=True)
class RevisionMetrics:
    evaluated_node_count: int
    evaluated_mean_coordinate_count: int
    evaluated_covariance_entry_count: int
    mean_delta_rmse: float
    covariance_delta_rmse: float
    mean_delta_cosine_similarity: float
    magnitude_spearman_correlation: float
    top_k: tuple[TopKMetric, ...]
    predicted_effective_range: float
    oracle_effective_range: float
    effective_range_absolute_error: float

    def __post_init__(self) -> None:
        _count(self.evaluated_node_count, "evaluated_node_count", 1)
        _count(
            self.evaluated_mean_coordinate_count,
            "evaluated_mean_coordinate_count",
            1,
        )
        _count(
            self.evaluated_covariance_entry_count,
            "evaluated_covariance_entry_count",
            1,
        )
        for name in (
            "mean_delta_rmse",
            "covariance_delta_rmse",
            "mean_delta_cosine_similarity",
            "magnitude_spearman_correlation",
            "predicted_effective_range",
            "oracle_effective_range",
            "effective_range_absolute_error",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if any(not isinstance(item, TopKMetric) for item in self.top_k):
            raise TypeError("top_k must contain TopKMetric")


@dataclass(frozen=True, slots=True)
class PathPairMetric:
    first_path: str
    second_path: str
    evaluated_node_count: int
    mean_state_rmse: float
    covariance_rmse: float

    def __post_init__(self) -> None:
        if not self.first_path or not self.second_path:
            raise ValueError("path names must be non-empty")
        _count(self.evaluated_node_count, "evaluated_node_count", 1)
        object.__setattr__(
            self, "mean_state_rmse", _finite(self.mean_state_rmse, "mean_state_rmse")
        )
        object.__setattr__(
            self, "covariance_rmse", _finite(self.covariance_rmse, "covariance_rmse")
        )


@dataclass(frozen=True, slots=True)
class PathConvergenceMetrics:
    path_count: int
    path_pair_count: int
    evaluated_node_count: int
    pairwise: tuple[PathPairMetric, ...]
    maximum_pairwise_mean_rmse: float
    maximum_pairwise_covariance_rmse: float
    mean_pairwise_mean_rmse: float
    mean_pairwise_covariance_rmse: float

    def __post_init__(self) -> None:
        _count(self.path_count, "path_count", 2)
        _count(self.path_pair_count, "path_pair_count", 1)
        _count(self.evaluated_node_count, "evaluated_node_count", 1)
        if len(self.pairwise) != self.path_pair_count or any(
            not isinstance(item, PathPairMetric) for item in self.pairwise
        ):
            raise ValueError("pairwise metrics do not match path_pair_count")
        for name in (
            "maximum_pairwise_mean_rmse",
            "maximum_pairwise_covariance_rmse",
            "mean_pairwise_mean_rmse",
            "mean_pairwise_covariance_rmse",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class TraceStateMetrics:
    step_count: int
    evaluated_node_count: int
    mean_per_step_state_rmse: float
    maximum_per_step_state_rmse: float
    final_step_state_rmse: float

    def __post_init__(self) -> None:
        _count(self.step_count, "step_count", 1)
        _count(self.evaluated_node_count, "evaluated_node_count", 1)
        for name in (
            "mean_per_step_state_rmse",
            "maximum_per_step_state_rmse",
            "final_step_state_rmse",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))


def _state_map(state: GaussianState) -> dict[str, NodeGaussianState]:
    if not isinstance(state, (OracleState, FullModelState, IncrementalModelState)):
        raise TypeError("state must be a Gaussian state contract")
    return {str(entry.node_id): entry for entry in state.entries}


def _validate_matrix(
    entry: NodeGaussianState, *, require_positive_definite: bool
) -> list[list[float]] | None:
    dimension = len(entry.mean)
    matrix = [[float(value) for value in row] for row in entry.covariance]
    if len(matrix) != dimension or any(len(row) != dimension for row in matrix):
        raise ValueError("covariance dimension mismatch")
    if any(not isfinite(value) for row in matrix for value in row):
        raise ValueError("covariance must be finite")
    for row in range(dimension):
        for column in range(row):
            if abs(matrix[row][column] - matrix[column][row]) > _SYMMETRY_TOLERANCE:
                raise ValueError("covariance must be symmetric")
    return _cholesky(matrix) if require_positive_definite else None


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    dimension = len(matrix)
    lower = [[0.0] * dimension for _ in range(dimension)]
    for row in range(dimension):
        for column in range(row + 1):
            value = matrix[row][column] - sum(
                lower[row][index] * lower[column][index]
                for index in range(column)
            )
            if row == column:
                if value <= 0.0 or not isfinite(value):
                    raise ValueError("predicted covariance must be positive definite")
                lower[row][column] = sqrt(value)
            else:
                lower[row][column] = value / lower[column][column]
    return lower


def _aligned_states(
    predicted_state: GaussianState, oracle_state: GaussianState
) -> tuple[tuple[str, NodeGaussianState, NodeGaussianState], ...]:
    predicted = _state_map(predicted_state)
    oracle = _state_map(oracle_state)
    if not predicted or predicted.keys() != oracle.keys():
        raise ValueError("state domains must be identical and non-empty")
    result = []
    for node_id in sorted(predicted):
        predicted_entry = predicted[node_id]
        oracle_entry = oracle[node_id]
        if len(predicted_entry.mean) != len(oracle_entry.mean):
            raise ValueError("mean dimension mismatch")
        _validate_matrix(predicted_entry, require_positive_definite=True)
        _validate_matrix(oracle_entry, require_positive_definite=False)
        result.append((node_id, predicted_entry, oracle_entry))
    return tuple(result)


def _rmse(errors: Sequence[float]) -> float:
    if not errors:
        raise ValueError("cannot evaluate an empty value collection")
    return sqrt(sum(value * value for value in errors) / len(errors))


def _truth_map(
    latent_truth: Sequence[LatentNodeTruth],
    expected_ids: set[str],
) -> dict[str, LatentNodeTruth]:
    truth = {}
    for entry in latent_truth:
        if not isinstance(entry, LatentNodeTruth):
            raise TypeError("latent_truth must contain LatentNodeTruth")
        node_id = str(entry.node_id)
        if node_id in truth:
            raise ValueError("duplicate latent truth node_id")
        truth[node_id] = entry
    if truth.keys() != expected_ids:
        raise ValueError("latent truth domain mismatch")
    return truth


def _quadratic_and_log_determinant(
    entry: NodeGaussianState, truth: tuple[float, ...]
) -> tuple[float, float]:
    if len(truth) != len(entry.mean):
        raise ValueError("latent truth dimension mismatch")
    lower = _validate_matrix(entry, require_positive_definite=True)
    assert lower is not None
    residual = [truth[index] - entry.mean[index] for index in range(len(truth))]
    transformed = [0.0] * len(truth)
    for row in range(len(truth)):
        transformed[row] = (
            residual[row]
            - sum(lower[row][column] * transformed[column] for column in range(row))
        ) / lower[row][row]
    return (
        sum(value * value for value in transformed),
        2.0 * sum(log(lower[index][index]) for index in range(len(truth))),
    )


def evaluate_gaussian_state(
    predicted_state: GaussianState,
    oracle_state: GaussianState,
    latent_truth: Sequence[LatentNodeTruth] | None = None,
    coverage_levels: Sequence[float] = (0.5, 0.9, 0.95),
) -> StateMetrics:
    """Evaluate a Gaussian state with strict node alignment."""
    aligned = _aligned_states(predicted_state, oracle_state)
    levels = []
    for level in coverage_levels:
        if isinstance(level, bool) or not isinstance(level, (int, float)):
            raise ValueError("unsupported coverage level")
        numeric = float(level)
        if numeric not in _COVERAGE_QUANTILES:
            raise ValueError("unsupported coverage level")
        levels.append(numeric)
    if len(set(levels)) != len(levels):
        raise ValueError("duplicate coverage level")
    levels.sort()
    mean_errors = []
    covariance_errors = []
    for _, predicted, oracle in aligned:
        mean_errors.extend(
            predicted.mean[index] - oracle.mean[index]
            for index in range(len(predicted.mean))
        )
        covariance_errors.extend(
            predicted.covariance[row][column] - oracle.covariance[row][column]
            for row in range(len(predicted.mean))
            for column in range(len(predicted.mean))
        )

    mean_nll = None
    coverage = ()
    calibration_error = None
    if latent_truth is not None:
        truths = _truth_map(latent_truth, {node_id for node_id, _, _ in aligned})
        nll_values = []
        covered = {level: 0 for level in levels}
        coordinate_count = 0
        for node_id, predicted, _ in aligned:
            truth = truths[node_id].latent_vector
            quadratic, log_determinant = _quadratic_and_log_determinant(
                predicted, truth
            )
            dimension = len(predicted.mean)
            nll_values.append(
                0.5
                * (
                    dimension * log(2.0 * pi)
                    + log_determinant
                    + quadratic
                )
            )
            for coordinate, actual in enumerate(truth):
                standard_deviation = sqrt(predicted.covariance[coordinate][coordinate])
                for level in levels:
                    radius = _COVERAGE_QUANTILES[level] * standard_deviation
                    if predicted.mean[coordinate] - radius <= actual <= predicted.mean[coordinate] + radius:
                        covered[level] += 1
                coordinate_count += 1
        mean_nll = sum(nll_values) / len(nll_values)
        coverage = tuple(
            CoverageMetric(level, covered[level] / coordinate_count, coordinate_count)
            for level in levels
        )
        calibration_error = (
            sum(abs(item.empirical_coverage - item.level) for item in coverage)
            / len(coverage)
            if coverage
            else 0.0
        )
    return StateMetrics(
        len(aligned),
        len(mean_errors),
        len(covariance_errors),
        _rmse(mean_errors),
        _rmse(covariance_errors),
        sum(abs(value) for value in covariance_errors) / len(covariance_errors),
        mean_nll,
        coverage,
        calibration_error,
    )


def _revision_map(field: RevisionField) -> dict[str, RevisionEntry]:
    if not isinstance(field, RevisionField):
        raise TypeError("field must be RevisionField")
    return {str(entry.node_id): entry for entry in field.entries}


def _average_ranks(values: Sequence[float]) -> tuple[float, ...]:
    ordered = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[ordered[position]] = average
        start = end
    return tuple(ranks)


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    left_constant = all(value == left[0] for value in left)
    right_constant = all(value == right[0] for value in right)
    if left_constant and right_constant:
        return 1.0
    if left_constant or right_constant:
        return 0.0
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum(
        (left_ranks[index] - left_mean) * (right_ranks[index] - right_mean)
        for index in range(len(left))
    )
    denominator = sqrt(
        sum((value - left_mean) ** 2 for value in left_ranks)
        * sum((value - right_mean) ** 2 for value in right_ranks)
    )
    return max(-1.0, min(1.0, numerator / denominator))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0.0 and right_norm == 0.0:
        return 1.0
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    value = sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
    return max(-1.0, min(1.0, value))


def _effective_range(magnitudes: Sequence[float]) -> float:
    total = sum(magnitudes)
    if total == 0.0:
        return 0.0
    probabilities = (value / total for value in magnitudes if value > 0.0)
    return exp(-sum(value * log(value) for value in probabilities))


def evaluate_revision_field(
    predicted_field: RevisionField,
    oracle_field: RevisionField,
    top_k_values: Sequence[int] = (1, 3, 5),
) -> RevisionMetrics:
    """Evaluate exact node-aligned revision vectors and matrices."""
    predicted = _revision_map(predicted_field)
    oracle = _revision_map(oracle_field)
    if not predicted or predicted.keys() != oracle.keys():
        raise ValueError("revision domains must be identical and non-empty")
    mean_predicted = []
    mean_oracle = []
    covariance_errors = []
    predicted_magnitudes = []
    oracle_magnitudes = []
    node_ids = sorted(predicted)
    for node_id in node_ids:
        left = predicted[node_id]
        right = oracle[node_id]
        if len(left.mean_delta) != len(right.mean_delta):
            raise ValueError("mean-delta dimension mismatch")
        dimension = len(left.mean_delta)
        if any(len(row) != dimension for row in left.covariance_delta) or any(
            len(row) != dimension for row in right.covariance_delta
        ):
            raise ValueError("covariance-delta dimension mismatch")
        mean_predicted.extend(left.mean_delta)
        mean_oracle.extend(right.mean_delta)
        covariance_errors.extend(
            left.covariance_delta[row][column]
            - right.covariance_delta[row][column]
            for row in range(dimension)
            for column in range(dimension)
        )
        predicted_magnitudes.append(
            sqrt(sum(value * value for value in left.mean_delta))
        )
        oracle_magnitudes.append(
            sqrt(sum(value * value for value in right.mean_delta))
        )
    mean_errors = [
        mean_predicted[index] - mean_oracle[index]
        for index in range(len(mean_predicted))
    ]
    requested = []
    for value in top_k_values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("top-k values must be positive integers")
        requested.append(min(value, len(node_ids)))
    requested = sorted(set(requested))
    predicted_order = sorted(
        range(len(node_ids)),
        key=lambda index: (-predicted_magnitudes[index], node_ids[index]),
    )
    oracle_order = sorted(
        range(len(node_ids)),
        key=lambda index: (-oracle_magnitudes[index], node_ids[index]),
    )
    top_k = []
    for k in requested:
        predicted_ids = {node_ids[index] for index in predicted_order[:k]}
        oracle_ids = {node_ids[index] for index in oracle_order[:k]}
        overlap = len(predicted_ids & oracle_ids)
        top_k.append(TopKMetric(k, overlap, overlap / k, overlap / len(oracle_ids)))
    predicted_range = _effective_range(predicted_magnitudes)
    oracle_range = _effective_range(oracle_magnitudes)
    return RevisionMetrics(
        len(node_ids),
        len(mean_errors),
        len(covariance_errors),
        _rmse(mean_errors),
        _rmse(covariance_errors),
        _cosine(mean_predicted, mean_oracle),
        _spearman(predicted_magnitudes, oracle_magnitudes),
        tuple(top_k),
        predicted_range,
        oracle_range,
        abs(predicted_range - oracle_range),
    )


def evaluate_final_state_convergence(
    states_by_path: Mapping[str, GaussianState],
) -> PathConvergenceMetrics:
    """Compare every pair of named final Gaussian states."""
    if len(states_by_path) < 2:
        raise ValueError("at least two named paths are required")
    names = sorted(states_by_path)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("path names must be non-empty strings")
    pairwise = []
    node_count = None
    for first, second in combinations(names, 2):
        metrics = evaluate_gaussian_state(
            states_by_path[first], states_by_path[second]
        )
        if node_count is None:
            node_count = metrics.evaluated_node_count
        pairwise.append(
            PathPairMetric(
                first,
                second,
                metrics.evaluated_node_count,
                metrics.mean_rmse,
                metrics.covariance_rmse,
            )
        )
    mean_values = [item.mean_state_rmse for item in pairwise]
    covariance_values = [item.covariance_rmse for item in pairwise]
    return PathConvergenceMetrics(
        len(names),
        len(pairwise),
        node_count or 0,
        tuple(pairwise),
        max(mean_values),
        max(covariance_values),
        sum(mean_values) / len(mean_values),
        sum(covariance_values) / len(covariance_values),
    )


def evaluate_state_trace(
    predicted_states: Sequence[GaussianState],
    oracle_states: Sequence[GaussianState],
) -> TraceStateMetrics:
    """Evaluate strict one-to-one state alignment across replay steps."""
    if not predicted_states or len(predicted_states) != len(oracle_states):
        raise ValueError("state traces require equal non-empty step counts")
    metrics = tuple(
        evaluate_gaussian_state(predicted, oracle)
        for predicted, oracle in zip(predicted_states, oracle_states)
    )
    values = [item.mean_rmse for item in metrics]
    return TraceStateMetrics(
        len(metrics),
        sum(item.evaluated_node_count for item in metrics),
        sum(values) / len(values),
        max(values),
        values[-1],
    )
