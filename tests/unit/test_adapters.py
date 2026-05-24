"""
tests/unit/test_adapters.py

Unit tests for model adapter implementations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.adapters.xgboost_adapter import XGBoostAdapter
from training.adapters.lightgbm_adapter import LightGBMAdapter


def _make_binary_data(n: int = 500, n_features: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(0, 1, (n, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    y = pd.Series((X["f0"] + X["f1"] > 0).astype(int), name="target")
    return X, y


class TestXGBoostAdapter:
    def test_train_and_predict(self) -> None:
        X, y = _make_binary_data()
        adapter = XGBoostAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50, "max_depth": 3})
        preds = adapter.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_predict_proba_binary(self) -> None:
        X, y = _make_binary_data()
        adapter = XGBoostAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50})
        proba = adapter.predict_proba(X)
        assert proba.shape == (len(X),)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_feature_importance_sums_to_one(self) -> None:
        X, y = _make_binary_data()
        adapter = XGBoostAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50})
        importance = adapter.get_feature_importance()
        assert abs(sum(importance.values()) - 1.0) < 1e-5

    def test_feature_importance_keys_match(self) -> None:
        X, y = _make_binary_data()
        adapter = XGBoostAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50})
        importance = adapter.get_feature_importance()
        assert set(importance.keys()) == set(X.columns)

    def test_early_stopping_with_val_set(self) -> None:
        X, y = _make_binary_data(n=300)
        split = 240
        adapter = XGBoostAdapter(task="classification", early_stopping_rounds=10)
        adapter.train(
            X[:split], y[:split],
            params={"n_estimators": 200, "max_depth": 3},
            X_val=X[split:], y_val=y[split:],
        )
        assert adapter.model is not None

    def test_regression_task(self) -> None:
        X, y_binary = _make_binary_data()
        y = y_binary.astype(float) * 100.0
        adapter = XGBoostAdapter(task="regression")
        adapter.train(X, y, params={"n_estimators": 50})
        preds = adapter.predict(X)
        assert preds.shape == (len(X),)

    def test_predict_before_train_raises(self) -> None:
        adapter = XGBoostAdapter()
        with pytest.raises(RuntimeError, match="not trained"):
            adapter.predict(pd.DataFrame({"f": [1.0]}))

    def test_model_type(self) -> None:
        assert XGBoostAdapter().get_model_type() == "xgboost"

    def test_supports_early_stopping(self) -> None:
        assert XGBoostAdapter().supports_early_stopping() is True


class TestLightGBMAdapter:
    def test_train_and_predict(self) -> None:
        X, y = _make_binary_data()
        adapter = LightGBMAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50, "num_leaves": 15})
        preds = adapter.predict(X)
        assert preds.shape == (len(X),)

    def test_predict_proba_sums_correct(self) -> None:
        X, y = _make_binary_data()
        adapter = LightGBMAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50})
        proba = adapter.predict_proba(X)
        assert proba.shape == (len(X),)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_feature_importance_sum(self) -> None:
        X, y = _make_binary_data()
        adapter = LightGBMAdapter(task="classification")
        adapter.train(X, y, params={"n_estimators": 50})
        importance = adapter.get_feature_importance()
        assert abs(sum(importance.values()) - 1.0) < 1e-5

    def test_model_type(self) -> None:
        assert LightGBMAdapter().get_model_type() == "lightgbm"

    def test_invalid_task_raises(self) -> None:
        with pytest.raises(ValueError, match="task must be"):
            LightGBMAdapter(task="unsupported_task")

    def test_regression(self) -> None:
        X, y_binary = _make_binary_data()
        y = y_binary.astype(float)
        adapter = LightGBMAdapter(task="regression")
        adapter.train(X, y, params={"n_estimators": 50})
        preds = adapter.predict(X)
        assert preds.shape == (len(X),)
