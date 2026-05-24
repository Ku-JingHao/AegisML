"""
tests/unit/test_drift_metrics.py

Unit tests for all drift metric computations.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from monitoring.metrics.drift_metrics import (
    compute_aggregate_drift_index,
    compute_chi2,
    compute_cosine_distance,
    compute_js_distance,
    compute_kl_divergence,
    compute_ks,
    compute_psi,
    compute_wasserstein,
)


class TestPSI:
    """Tests for Population Stability Index computation."""

    def test_identical_distributions_returns_zero(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 1000)
        psi = compute_psi(baseline, baseline)
        assert psi < 0.01, "Identical distributions should yield PSI ≈ 0"

    def test_shifted_distribution_returns_high_psi(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 2000)
        production = rng.normal(5, 1, 2000)  # Huge shift
        psi = compute_psi(production, baseline)
        assert psi > 0.25, f"Major shift should yield PSI > 0.25, got {psi:.4f}"

    def test_mild_shift_returns_warn_range(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 5000)
        production = rng.normal(0.5, 1, 5000)  # Moderate shift
        psi = compute_psi(production, baseline)
        assert 0.05 < psi < 0.4, f"Moderate shift PSI should be in warn range, got {psi:.4f}"

    def test_empty_production_returns_zero(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 1000)
        psi = compute_psi(np.array([]), baseline)
        assert psi == 0.0

    def test_empty_baseline_returns_zero(self) -> None:
        rng = np.random.default_rng(42)
        production = rng.normal(0, 1, 1000)
        psi = compute_psi(production, np.array([]))
        assert psi == 0.0

    def test_psi_is_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(10):
            baseline = rng.exponential(1, 500)
            production = rng.exponential(1.5, 500)
            psi = compute_psi(production, baseline)
            assert psi >= 0.0, f"PSI must be non-negative, got {psi}"


class TestKS:
    """Tests for Kolmogorov-Smirnov statistic."""

    def test_identical_distributions_low_statistic(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 1000)
        ks, pval = compute_ks(data, data)
        assert ks < 0.05
        assert pval > 0.05

    def test_different_distributions_high_statistic(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 1000)
        production = rng.normal(3, 1, 1000)
        ks, pval = compute_ks(production, baseline)
        assert ks > 0.10, f"KS stat should be high for shifted distribution: {ks}"
        assert pval < 0.05

    def test_ks_statistic_in_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(rng.uniform(-2, 2), 1, 300)
            b = rng.normal(rng.uniform(-2, 2), 1, 300)
            ks, pval = compute_ks(a, b)
            assert 0.0 <= ks <= 1.0
            assert 0.0 <= pval <= 1.0

    def test_too_few_samples_returns_default(self) -> None:
        ks, pval = compute_ks(np.array([1.0]), np.array([1.0]))
        assert ks == 0.0
        assert pval == 1.0


class TestKLDivergence:
    """Tests for KL Divergence."""

    def test_identical_returns_near_zero(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 2000)
        kl = compute_kl_divergence(data, data)
        assert kl < 0.05

    def test_shifted_returns_positive(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 2000)
        production = rng.normal(2, 1, 2000)
        kl = compute_kl_divergence(production, baseline)
        assert kl > 0.05

    def test_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(0, 1, 500)
            b = rng.normal(rng.uniform(0, 3), 1, 500)
            kl = compute_kl_divergence(a, b)
            assert kl >= 0.0


class TestJSDistance:
    """Tests for Jensen-Shannon Distance."""

    def test_identical_returns_zero(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 2000)
        js = compute_js_distance(data, data)
        assert js < 0.05

    def test_distinct_returns_bounded(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 0.1, 2000)
        production = rng.normal(10, 0.1, 2000)
        js = compute_js_distance(production, baseline)
        assert 0.9 <= js <= 1.0, f"Completely separate distributions should yield JS ≈ 1, got {js}"

    def test_bounded_in_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(0, 1, 500)
            b = rng.normal(rng.uniform(-3, 3), 1, 500)
            js = compute_js_distance(a, b)
            assert 0.0 <= js <= 1.0, f"JS distance must be in [0,1], got {js}"


class TestWasserstein:
    """Tests for Wasserstein distance."""

    def test_identical_returns_zero(self) -> None:
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        w = compute_wasserstein(data, data)
        assert abs(w) < 1e-10

    def test_shifted_returns_shift_amount(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 5000)
        production = baseline + 3.0  # Exact shift
        w = compute_wasserstein(production, baseline)
        assert abs(w - 3.0) < 0.15, f"Wasserstein should approximate shift: {w}"

    def test_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(0, 1, 300)
            b = rng.normal(1, 1, 300)
            assert compute_wasserstein(a, b) >= 0.0


class TestChi2:
    """Tests for Chi-squared test on categorical features."""

    def test_identical_distributions_high_pvalue(self) -> None:
        rng = np.random.default_rng(42)
        categories = np.array(["a", "b", "c"])
        data = rng.choice(categories, size=1000, p=[0.5, 0.3, 0.2])
        _, pvalue = compute_chi2(data, data, categories=categories.tolist())
        assert pvalue > 0.05

    def test_different_distributions_low_pvalue(self) -> None:
        rng = np.random.default_rng(42)
        categories = ["a", "b", "c"]
        baseline = rng.choice(categories, size=1000, p=[0.5, 0.3, 0.2])
        production = rng.choice(categories, size=1000, p=[0.1, 0.1, 0.8])  # Heavy shift
        _, pvalue = compute_chi2(production, baseline, categories=categories)
        assert pvalue < 0.01, f"Different distributions should have p < 0.01, got {pvalue}"

    def test_empty_arrays_return_defaults(self) -> None:
        chi2, pvalue = compute_chi2(np.array([]), np.array([]))
        assert chi2 == 0.0
        assert pvalue == 1.0


class TestCosineDistance:
    """Tests for cosine distance (embedding monitoring)."""

    def test_identical_embeddings_zero_distance(self) -> None:
        centroid = np.array([1.0, 0.0, 0.0])
        embeddings = np.tile(centroid, (10, 1))
        dist = compute_cosine_distance(embeddings, centroid)
        assert abs(dist) < 1e-6

    def test_orthogonal_embeddings_distance_one(self) -> None:
        centroid = np.array([1.0, 0.0, 0.0])
        embeddings = np.array([[0.0, 1.0, 0.0]] * 5)
        dist = compute_cosine_distance(embeddings, centroid)
        assert abs(dist - 1.0) < 1e-6

    def test_single_embedding_handled(self) -> None:
        centroid = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
        embedding = np.array([1.0, 0.0, 0.0])
        dist = compute_cosine_distance(embedding, centroid)
        assert 0.0 <= dist <= 1.0

    def test_dimension_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="dimension mismatch"):
            compute_cosine_distance(
                np.array([[1.0, 0.0]]),
                np.array([1.0, 0.0, 0.0]),
            )


class TestAggregateIndex:
    """Tests for aggregate drift index."""

    def test_empty_returns_zero(self) -> None:
        assert compute_aggregate_drift_index({}) == 0.0

    def test_uniform_weights(self) -> None:
        scores = {"f1": 0.1, "f2": 0.3, "f3": 0.5}
        result = compute_aggregate_drift_index(scores)
        assert abs(result - 0.3) < 1e-6

    def test_weighted_returns_correct_value(self) -> None:
        scores = {"f1": 0.0, "f2": 1.0}
        weights = {"f1": 1.0, "f2": 3.0}
        result = compute_aggregate_drift_index(scores, weights=weights)
        assert abs(result - 0.75) < 1e-6
