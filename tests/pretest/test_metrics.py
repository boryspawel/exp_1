"""Focused hand-computable PRE-09 metric tests."""
from dataclasses import fields, is_dataclass
from math import isfinite, log, pi, sqrt
import unittest

from experiments_lab.pretest.contracts import (
    FullModelState,
    LatentNodeTruth,
    NodeGaussianState,
    NodeId,
    OracleState,
    RevisionEntry,
    RevisionField,
)
from experiments_lab.pretest.evaluation import (
    evaluate_final_state_convergence,
    evaluate_gaussian_state,
    evaluate_revision_field,
    evaluate_state_trace,
)


def _node(
    node_id: str,
    mean: tuple[float, ...],
    covariance: tuple[tuple[float, ...], ...],
) -> NodeGaussianState:
    return NodeGaussianState(NodeId(node_id), mean, covariance)


def _scalar_state(
    values: tuple[tuple[str, float, float], ...],
    state_type=OracleState,
):
    return state_type(
        tuple(
            _node(node_id, (mean,), ((covariance,),))
            for node_id, mean, covariance in values
        )
    )


def _revision(
    values: tuple[tuple[str, tuple[float, ...]], ...],
    covariance_scale: float = 0.0,
) -> RevisionField:
    entries = []
    for node_id, delta in values:
        dimension = len(delta)
        covariance = tuple(
            tuple(covariance_scale if row == column else 0.0 for column in range(dimension))
            for row in range(dimension)
        )
        entries.append(RevisionEntry(NodeId(node_id), delta, covariance))
    return RevisionField(tuple(entries))


class MetricTest(unittest.TestCase):
    def test_perfect_state_prediction_has_zero_errors(self) -> None:
        oracle = _scalar_state((("a", 1.0, 2.0), ("b", -1.0, 3.0)))
        predicted = _scalar_state(
            (("b", -1.0, 3.0), ("a", 1.0, 2.0)), FullModelState
        )
        result = evaluate_gaussian_state(predicted, oracle)
        self.assertEqual(result.evaluated_node_count, 2)
        self.assertEqual(result.mean_rmse, 0.0)
        self.assertEqual(result.covariance_rmse, 0.0)
        self.assertEqual(result.mean_absolute_covariance_error, 0.0)

    def test_known_scalar_state_errors_match_hand_calculation(self) -> None:
        predicted = _scalar_state((("a", 2.0, 4.0),))
        oracle = _scalar_state((("a", 0.0, 1.0),))
        result = evaluate_gaussian_state(predicted, oracle)
        self.assertEqual(result.mean_rmse, 2.0)
        self.assertEqual(result.covariance_rmse, 3.0)
        self.assertEqual(result.mean_absolute_covariance_error, 3.0)

    def test_scalar_gaussian_nll_matches_closed_form(self) -> None:
        state = _scalar_state((("a", 0.0, 1.0),))
        truth = (LatentNodeTruth(NodeId("a"), (0.0,)),)
        result = evaluate_gaussian_state(state, state, truth, (0.5,))
        self.assertAlmostEqual(result.mean_nll, 0.5 * log(2.0 * pi), places=12)

    def test_full_covariance_nll_matches_two_dimensional_hand_calculation(self) -> None:
        state = OracleState(
            (_node("a", (0.0, 0.0), ((2.0, 1.0), (1.0, 2.0))),)
        )
        truth = (LatentNodeTruth(NodeId("a"), (1.0, -1.0)),)
        result = evaluate_gaussian_state(state, state, truth, (0.9,))
        expected = 0.5 * (2.0 * log(2.0 * pi) + log(3.0) + 2.0)
        self.assertAlmostEqual(result.mean_nll, expected, places=12)

    def test_fixed_marginal_interval_coverage(self) -> None:
        state = _scalar_state((("a", 0.0, 1.0), ("b", 0.0, 1.0)))
        truth = (
            LatentNodeTruth(NodeId("b"), (1.8,)),
            LatentNodeTruth(NodeId("a"), (0.0,)),
        )
        result = evaluate_gaussian_state(state, state, truth)
        self.assertEqual(
            tuple(item.empirical_coverage for item in result.coverage),
            (0.5, 0.5, 1.0),
        )
        expected = (abs(0.5 - 0.5) + abs(0.5 - 0.9) + abs(1.0 - 0.95)) / 3
        self.assertAlmostEqual(result.mean_absolute_calibration_error, expected)

    def test_state_validation_rejects_domains_dimensions_and_coverage(self) -> None:
        with self.assertRaisesRegex(ValueError, "domains"):
            evaluate_gaussian_state(
                _scalar_state((("a", 0.0, 1.0),)),
                _scalar_state((("b", 0.0, 1.0),)),
            )
        scalar = _scalar_state((("a", 0.0, 1.0),))
        vector = OracleState((_node("a", (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),))
        with self.assertRaisesRegex(ValueError, "mean dimension"):
            evaluate_gaussian_state(scalar, vector)
        with self.assertRaisesRegex(ValueError, "unsupported coverage"):
            evaluate_gaussian_state(scalar, scalar, coverage_levels=(0.8,))

    def test_rejects_asymmetric_and_non_positive_definite_covariance(self) -> None:
        oracle = OracleState((_node("a", (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),))
        asymmetric = OracleState(
            (_node("a", (0.0, 0.0), ((1.0, 0.1), (0.2, 1.0))),)
        )
        with self.assertRaisesRegex(ValueError, "symmetric"):
            evaluate_gaussian_state(asymmetric, oracle)
        indefinite = OracleState(
            (_node("a", (0.0, 0.0), ((1.0, 2.0), (2.0, 1.0))),)
        )
        with self.assertRaisesRegex(ValueError, "positive definite"):
            evaluate_gaussian_state(indefinite, oracle)

    def test_perfect_revision_prediction(self) -> None:
        field = _revision((("a", (3.0, 4.0)), ("b", (0.0, 2.0))), 0.5)
        result = evaluate_revision_field(field, field)
        self.assertEqual(result.mean_delta_rmse, 0.0)
        self.assertEqual(result.covariance_delta_rmse, 0.0)
        self.assertEqual(result.mean_delta_cosine_similarity, 1.0)
        self.assertEqual(result.magnitude_spearman_correlation, 1.0)
        self.assertEqual(result.effective_range_absolute_error, 0.0)

    def test_known_revision_rmse_and_cosine(self) -> None:
        predicted = _revision((("a", (1.0, 0.0)),), 1.0)
        oracle = _revision((("a", (0.0, 1.0)),), 0.0)
        result = evaluate_revision_field(predicted, oracle, (1,))
        self.assertEqual(result.mean_delta_rmse, 1.0)
        self.assertAlmostEqual(result.covariance_delta_rmse, sqrt(0.5))
        self.assertEqual(result.mean_delta_cosine_similarity, 0.0)

    def test_zero_vector_cosine_edge_cases(self) -> None:
        zero = _revision((("a", (0.0,)),))
        nonzero = _revision((("a", (1.0,)),))
        self.assertEqual(
            evaluate_revision_field(zero, zero).mean_delta_cosine_similarity, 1.0
        )
        self.assertEqual(
            evaluate_revision_field(zero, nonzero).mean_delta_cosine_similarity,
            0.0,
        )

    def test_spearman_normal_ties_and_constant_conventions(self) -> None:
        normal = _revision((("a", (1.0,)), ("b", (2.0,)), ("c", (3.0,))))
        reversed_field = _revision(
            (("a", (3.0,)), ("b", (2.0,)), ("c", (1.0,)))
        )
        self.assertEqual(
            evaluate_revision_field(normal, normal).magnitude_spearman_correlation,
            1.0,
        )
        self.assertEqual(
            evaluate_revision_field(
                normal, reversed_field
            ).magnitude_spearman_correlation,
            -1.0,
        )
        tied = _revision((("a", (1.0,)), ("b", (2.0,)), ("c", (2.0,))))
        self.assertAlmostEqual(
            evaluate_revision_field(
                tied, normal
            ).magnitude_spearman_correlation,
            sqrt(3.0) / 2.0,
        )
        constant = _revision((("a", (1.0,)), ("b", (1.0,)), ("c", (1.0,))))
        self.assertEqual(
            evaluate_revision_field(
                constant, constant
            ).magnitude_spearman_correlation,
            1.0,
        )
        self.assertEqual(
            evaluate_revision_field(
                constant, normal
            ).magnitude_spearman_correlation,
            0.0,
        )

    def test_deterministic_top_k_overlap_recall_and_clamping(self) -> None:
        predicted = _revision((("c", (1.0,)), ("b", (2.0,)), ("a", (2.0,))))
        oracle = _revision((("a", (1.0,)), ("b", (3.0,)), ("c", (2.0,))))
        result = evaluate_revision_field(predicted, oracle, (1, 2, 5))
        self.assertEqual(tuple(item.k for item in result.top_k), (1, 2, 3))
        self.assertEqual(tuple(item.overlap_count for item in result.top_k), (0, 1, 3))
        self.assertEqual(tuple(item.oracle_recall for item in result.top_k), (0.0, 0.5, 1.0))

    def test_effective_range_concentrated_and_uniform(self) -> None:
        concentrated = _revision((("a", (3.0,)), ("b", (0.0,)), ("c", (0.0,))))
        uniform = _revision((("a", (1.0,)), ("b", (1.0,)), ("c", (1.0,))))
        result = evaluate_revision_field(concentrated, uniform)
        self.assertAlmostEqual(result.predicted_effective_range, 1.0)
        self.assertAlmostEqual(result.oracle_effective_range, 3.0)
        self.assertAlmostEqual(result.effective_range_absolute_error, 2.0)
        zero = _revision((("a", (0.0,)),))
        self.assertEqual(
            evaluate_revision_field(zero, zero).predicted_effective_range, 0.0
        )

    def test_revision_metrics_ignore_node_storage_order(self) -> None:
        first = _revision((("b", (2.0,)), ("a", (1.0,))))
        second = _revision((("a", (1.0,)), ("b", (2.0,))))
        self.assertEqual(
            evaluate_revision_field(first, second),
            evaluate_revision_field(second, first),
        )

    def test_empty_revision_domain_fails_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            evaluate_revision_field(RevisionField(()), RevisionField(()))

    def test_perfect_final_path_convergence(self) -> None:
        state = _scalar_state((("a", 1.0, 2.0),))
        result = evaluate_final_state_convergence({"reverse": state, "topological": state})
        self.assertEqual(result.path_count, 2)
        self.assertEqual(result.path_pair_count, 1)
        self.assertEqual(result.maximum_pairwise_mean_rmse, 0.0)
        self.assertEqual(result.maximum_pairwise_covariance_rmse, 0.0)

    def test_different_final_paths_have_expected_errors(self) -> None:
        first = _scalar_state((("a", 0.0, 1.0),))
        second = _scalar_state((("a", 2.0, 4.0),))
        result = evaluate_final_state_convergence({"b": second, "a": first})
        self.assertEqual(result.mean_pairwise_mean_rmse, 2.0)
        self.assertEqual(result.mean_pairwise_covariance_rmse, 3.0)

    def test_trace_metrics_require_exact_step_alignment(self) -> None:
        zero = _scalar_state((("a", 0.0, 1.0),))
        shifted = _scalar_state((("a", 2.0, 1.0),))
        result = evaluate_state_trace((zero, shifted), (zero, zero))
        self.assertEqual(result.step_count, 2)
        self.assertEqual(result.mean_per_step_state_rmse, 1.0)
        self.assertEqual(result.maximum_per_step_state_rmse, 2.0)
        self.assertEqual(result.final_step_state_rmse, 2.0)
        with self.assertRaisesRegex(ValueError, "step counts"):
            evaluate_state_trace((zero,), (zero, zero))

    def test_outputs_are_finite_and_expose_no_evaluation_truth(self) -> None:
        state = _scalar_state((("a", 0.0, 1.0),))
        truth = (LatentNodeTruth(NodeId("a"), (0.0,)),)
        results = (
            evaluate_gaussian_state(state, state, truth),
            evaluate_revision_field(
                _revision((("a", (1.0,)),)), _revision((("a", (1.0,)),))
            ),
            evaluate_final_state_convergence({"a": state, "b": state}),
            evaluate_state_trace((state,), (state,)),
        )
        forbidden = {
            "branch_id",
            "latent_truth",
            "latent_vector",
            "future_graph",
            "future_observations",
        }
        for result in results:
            self.assertTrue(is_dataclass(result))
            self.assertFalse(forbidden & {item.name for item in fields(result)})
            for item in fields(result):
                value = getattr(result, item.name)
                if isinstance(value, float):
                    self.assertTrue(isfinite(value))


if __name__ == "__main__":
    unittest.main()
