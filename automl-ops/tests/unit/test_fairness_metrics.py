"""
tests/unit/test_fairness_metrics.py

Unit tests for fairness metric computations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from governance.fairness_metrics import (
    FairnessReport,
    GroupMetrics,
    _compute_group_metrics,
    _expected_calibration_error,
    compute_fairness_metrics,
)


class TestECE:
    def test_perfect_calibration_returns_zero(self) -> None:
        # When predicted probability equals actual frequency, ECE = 0
        y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        y_prob = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ece = _expected_calibration_error(y_true, y_prob)
        assert ece == pytest.approx(0.0, abs=0.05)

    def test_poor_calibration_returns_high_ece(self) -> None:
        # All probabilities wrong
        y_true = np.zeros(100, dtype=int)
        y_prob = np.ones(100) * 0.9
        ece = _expected_calibration_error(y_true, y_prob)
        assert ece > 0.5

    def test_short_array_returns_zero(self) -> None:
        ece = _expected_calibration_error(np.array([1, 0]), np.array([0.8, 0.2]))
        assert ece == 0.0


class TestGroupMetrics:
    def test_balanced_group(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 200)
        y_pred = y_true.copy()  # Perfect predictions
        y_prob = y_true.astype(float)
        gm = _compute_group_metrics(y_true, y_pred, y_prob, "group_a")
        assert gm.tpr == pytest.approx(1.0, abs=0.01)
        assert gm.fpr == pytest.approx(0.0, abs=0.01)

    def test_empty_group_returns_zeros(self) -> None:
        gm = _compute_group_metrics(
            np.array([]), np.array([]), np.array([]), "empty"
        )
        assert gm.n_samples == 0
        assert gm.tpr == 0.0


class TestFairnessMetrics:
    def _make_dataset(
        self, n: int = 1000, dp_delta: float = 0.0
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        rng = np.random.default_rng(42)
        group = pd.Series(np.where(rng.random(n) > 0.5, "A", "B"))
        y_true = pd.Series(rng.integers(0, 2, n))
        y_prob = pd.Series(rng.random(n))

        if dp_delta > 0.0:
            # Bias group B to have higher positive-rate
            mask_b = group == "B"
            y_prob[mask_b] = y_prob[mask_b] * (1 - dp_delta) + dp_delta

        return y_true, y_prob, group

    def test_unbiased_model_passes(self) -> None:
        y_true, y_prob, group = self._make_dataset(n=2000)
        report = compute_fairness_metrics(y_true, y_prob, group)
        assert isinstance(report, FairnessReport)
        assert 0.0 <= report.fairness_score <= 1.0

    def test_biased_model_fails(self) -> None:
        y_true, y_prob, group = self._make_dataset(n=2000, dp_delta=0.50)
        report = compute_fairness_metrics(
            y_true, y_prob, group, demographic_parity_threshold=0.10
        )
        assert report.demographic_parity_delta > 0.10
        assert report.passed is False

    def test_fairness_score_in_unit_interval(self) -> None:
        y_true, y_prob, group = self._make_dataset(n=500)
        report = compute_fairness_metrics(y_true, y_prob, group)
        assert 0.0 <= report.fairness_score <= 1.0

    def test_group_metrics_present(self) -> None:
        y_true, y_prob, group = self._make_dataset(n=500)
        report = compute_fairness_metrics(y_true, y_prob, group)
        assert "A" in report.group_metrics
        assert "B" in report.group_metrics

    def test_single_group_returns_zero_delta(self) -> None:
        n = 200
        y_true = pd.Series(np.random.randint(0, 2, n))
        y_prob = pd.Series(np.random.random(n))
        group = pd.Series(["A"] * n)
        report = compute_fairness_metrics(y_true, y_prob, group)
        assert report.demographic_parity_delta == 0.0
