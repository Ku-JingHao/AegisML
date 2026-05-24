"""
tests/integration/test_retraining_flow.py

Integration tests for the RetrainingFlow and its helper functions.

These tests use mocking to avoid real Ray, MLflow, or database dependencies.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from governance.promotion_gate import evaluate_promotion_gates
from models import ModelMetrics


# ---------------------------------------------------------------------------
# Helpers extracted for testing without importing the Metaflow flow module
# (avoids the hard metaflow import at collection time)
# ---------------------------------------------------------------------------

def _synthetic_training_data(model_id: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 2000
    return pd.DataFrame({
        "feature_1": rng.normal(0, 1, n),
        "feature_2": rng.normal(2, 1, n),
        "feature_3": rng.choice(["a", "b", "c"], n),
        "feature_4": rng.exponential(1, n),
        "target": (rng.random(n) > 0.5).astype(int),
    })


def _feature_engineer(df: pd.DataFrame, target_column: str):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    df = df.dropna(subset=[target_column]).copy()
    for col in df.select_dtypes(include=["object"]).columns:
        if col == target_column:
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    feature_cols = [c for c in df.columns if c != target_column]
    X = df[feature_cols].fillna(0.0)
    y = df[target_column]

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.10, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.111, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


def _evaluate_model(adapter, X_test, y_test):
    from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, brier_score_loss
    y_prob = adapter.predict_proba(X_test)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return ModelMetrics(
        auc=float(roc_auc_score(y_test, y_prob)),
        f1=float(f1_score(y_test, y_pred, zero_division=0)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        brier_score=float(brier_score_loss(y_test, y_prob)),
    )


class TestSyntheticData:
    def test_generates_dataframe(self) -> None:
        df = _synthetic_training_data("test_model")
        assert isinstance(df, pd.DataFrame)
        assert "target" in df.columns
        assert len(df) >= 100

    def test_has_numeric_target(self) -> None:
        df = _synthetic_training_data("test_model")
        assert df["target"].isin([0, 1]).all()


class TestFeatureEngineering:
    def test_produces_correct_splits(self) -> None:
        df = pd.DataFrame(
            {
                "f1": np.random.randn(1000),
                "f2": np.random.choice(["a", "b"], 1000),
                "target": np.random.randint(0, 2, 1000),
            }
        )
        X_train, X_val, X_test, y_train, y_val, y_test = _feature_engineer(df, "target")
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == 1000
        # Approximate 80/10/10 split
        assert len(X_test) / total == pytest.approx(0.10, abs=0.02)

    def test_encodes_categoricals(self) -> None:
        df = pd.DataFrame(
            {
                "cat_col": ["a", "b", "c"] * 100,
                "num_col": np.random.randn(300),
                "target": np.random.randint(0, 2, 300),
            }
        )
        X_train, *_ = _feature_engineer(df, "target")
        # Categorical should be encoded as numeric
        assert X_train["cat_col"].dtype in [np.int64, np.int32, int]

    def test_removes_target_from_features(self) -> None:
        df = _synthetic_training_data("m")
        X_train, _, _, _, _, _ = _feature_engineer(df, "target")
        assert "target" not in X_train.columns


class TestModelEvaluation:
    def test_evaluate_with_xgboost(self) -> None:
        from training.adapters.xgboost_adapter import XGBoostAdapter

        rng = np.random.default_rng(42)
        X = pd.DataFrame({"f1": rng.normal(0, 1, 500), "f2": rng.normal(1, 1, 500)})
        y = pd.Series((X["f1"] + X["f2"] > 0).astype(int))

        adapter = XGBoostAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50, "max_depth": 3})

        metrics = _evaluate_model(adapter, X, y)
        assert isinstance(metrics, ModelMetrics)
        assert 0.0 <= metrics.auc <= 1.0
        assert 0.0 <= metrics.f1 <= 1.0
        assert 0.0 <= metrics.brier_score <= 1.0


class TestPromotionGates:
    def test_all_gates_pass(self) -> None:
        new_m = ModelMetrics(auc=0.92, f1=0.87, precision=0.88, recall=0.86, brier_score=0.08, fairness_score=0.85)
        prod_m = ModelMetrics(auc=0.90, f1=0.85, precision=0.86, recall=0.84, brier_score=0.10)

        decision = evaluate_promotion_gates(
            model_id="test",
            candidate_version="2",
            production_version="1",
            new_metrics=new_m,
            prod_metrics=prod_m,
        )
        assert decision.should_promote is True
        assert len(decision.failed_gates) == 0

    def test_performance_gate_fails_insufficient_improvement(self) -> None:
        new_m = ModelMetrics(auc=0.901, f1=0.87, precision=0.88, recall=0.86, brier_score=0.08)
        prod_m = ModelMetrics(auc=0.90, f1=0.85, precision=0.86, recall=0.84, brier_score=0.10)

        # 1% improvement is 0.909, new model at 0.901 < 0.909
        decision = evaluate_promotion_gates(
            model_id="test",
            candidate_version="2",
            production_version="1",
            new_metrics=new_m,
            prod_metrics=prod_m,
            performance_improvement_floor=0.01,
        )
        # Performance gate should fail (0.901 < 0.90 * 1.01 = 0.909)
        perf_gate = next(g for g in decision.gates if g.gate_name == "performance")
        assert perf_gate.passed is False
        assert decision.should_promote is False

    def test_fairness_gate_fails_low_score(self) -> None:
        new_m = ModelMetrics(auc=0.95, f1=0.90, precision=0.91, recall=0.89, brier_score=0.06, fairness_score=0.55)
        prod_m = ModelMetrics(auc=0.90, f1=0.85, precision=0.86, recall=0.84, brier_score=0.10)

        decision = evaluate_promotion_gates(
            model_id="test",
            candidate_version="2",
            production_version="1",
            new_metrics=new_m,
            prod_metrics=prod_m,
            fairness_threshold=0.70,
        )
        fairness_gate = next(g for g in decision.gates if g.gate_name == "fairness")
        assert fairness_gate.passed is False

    def test_schema_gate_fails_on_removed_features(self) -> None:
        new_m = ModelMetrics(auc=0.95, f1=0.90, precision=0.91, recall=0.89, brier_score=0.06)
        prod_m = ModelMetrics(auc=0.90, f1=0.85, precision=0.86, recall=0.84, brier_score=0.10)

        decision = evaluate_promotion_gates(
            model_id="test",
            candidate_version="2",
            production_version="1",
            new_metrics=new_m,
            prod_metrics=prod_m,
            new_feature_schema=["f1", "f2"],
            prod_feature_schema=["f1", "f2", "f3"],  # f3 was removed
        )
        schema_gate = next(g for g in decision.gates if g.gate_name == "schema")
        assert schema_gate.passed is False

    def test_all_gates_present(self) -> None:
        new_m = ModelMetrics(auc=0.95, f1=0.90, precision=0.91, recall=0.89, brier_score=0.06)
        prod_m = ModelMetrics(auc=0.90, f1=0.85, precision=0.86, recall=0.84, brier_score=0.10)

        decision = evaluate_promotion_gates(
            model_id="test",
            candidate_version="2",
            production_version="1",
            new_metrics=new_m,
            prod_metrics=prod_m,
        )
        gate_names = {g.gate_name for g in decision.gates}
        assert gate_names == {"performance", "fairness", "stability", "calibration", "schema", "canary"}
