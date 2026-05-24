"""
training/adapters/xgboost_adapter.py

XGBoost ModelAdapter implementation.

Supports binary/multiclass classification and regression.
Integrates with Ray Tune for distributed HPO via the default param space.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from training.adapters.base_adapter import ModelAdapter

logger = logging.getLogger(__name__)


class XGBoostAdapter(ModelAdapter):
    """ModelAdapter for XGBoost models.

    Wraps ``xgboost.XGBClassifier`` and ``xgboost.XGBRegressor`` behind
    the unified ModelAdapter interface.

    Attributes:
        task: "classification" or "regression".
        early_stopping_rounds: Patience for early stopping if eval set provided.
    """

    def __init__(
        self,
        task: str = "classification",
        early_stopping_rounds: int = 50,
    ) -> None:
        """Initialise the adapter.

        Args:
            task: Task type — "classification" or "regression".
            early_stopping_rounds: Number of rounds without improvement before stopping.
        """
        super().__init__()
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification' or 'regression', got '{task}'")
        self.task = task
        self.early_stopping_rounds = early_stopping_rounds

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict[str, Any],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Any:
        """Train an XGBoost model.

        Args:
            X_train: Training feature matrix.
            y_train: Training labels.
            params: XGBoost hyperparameters (n_estimators, max_depth, etc.).
            X_val: Optional validation set for early stopping.
            y_val: Optional validation labels.

        Returns:
            Fitted XGBoost model.

        Raises:
            ImportError: If xgboost is not installed.
        """
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError("xgboost is required: pip install xgboost") from exc

        self.set_feature_names(list(X_train.columns))

        # Build model
        base_params = {
            "n_estimators": params.get("n_estimators", 300),
            "max_depth": params.get("max_depth", 6),
            "learning_rate": params.get("learning_rate", 0.05),
            "subsample": params.get("subsample", 0.8),
            "colsample_bytree": params.get("colsample_bytree", 0.8),
            "min_child_weight": params.get("min_child_weight", 1),
            "gamma": params.get("gamma", 0.0),
            "reg_alpha": params.get("reg_alpha", 0.0),
            "reg_lambda": params.get("reg_lambda", 1.0),
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
            "early_stopping_rounds": self.early_stopping_rounds if X_val is not None else None,
        }
        # Remove None values — XGBoost 3.x does not accept None for early_stopping_rounds
        base_params = {k: v for k, v in base_params.items() if v is not None}

        if self.task == "classification":
            num_classes = len(np.unique(y_train))
            if num_classes == 2:
                base_params["objective"] = "binary:logistic"
                base_params["eval_metric"] = "auc"
            else:
                base_params["objective"] = "multi:softprob"
                base_params["num_class"] = num_classes
                base_params["eval_metric"] = "mlogloss"
            model = xgb.XGBClassifier(**base_params)
        else:
            base_params["objective"] = "reg:squarederror"
            base_params["eval_metric"] = "rmse"
            model = xgb.XGBRegressor(**base_params)

        # Fit with optional eval set for early stopping
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        model.fit(X_train, y_train, **fit_kwargs)
        self.model = model

        logger.info(
            "XGBoost trained: task=%s best_iteration=%s",
            self.task,
            getattr(model, "best_iteration", "N/A"),
        )
        return model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted class labels or regression values.

        Args:
            X: Feature matrix.

        Returns:
            1-D numpy array of predictions.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates.

        For binary classification, returns 1-D array of positive-class probs.
        For multiclass, returns 2-D array of shape (n, n_classes).

        Args:
            X: Feature matrix.

        Returns:
            Probability array.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        if self.task == "regression":
            raise NotImplementedError("predict_proba is not available for regression tasks.")

        proba = self.model.predict_proba(X)
        # Binary: return positive-class probability as 1-D
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba

    def get_feature_importance(self) -> dict[str, float]:
        """Return normalised feature importances from the trained XGBoost model.

        Returns:
            Dict mapping feature name → importance score (sum to 1.0).
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        raw_importance = self.model.feature_importances_
        total = raw_importance.sum()

        if total == 0:
            return {name: 0.0 for name in self._feature_names}

        normalised = raw_importance / total
        return {
            name: float(score)
            for name, score in zip(self._feature_names, normalised)
        }

    def get_default_param_space(self) -> dict[str, Any]:
        """Return the Ray Tune hyperparameter search space for XGBoost.

        Returns:
            Dict of param_name → ray.tune distribution.
        """
        try:
            from ray import tune
        except ImportError:
            return {}

        return {
            "n_estimators": tune.randint(100, 800),
            "max_depth": tune.randint(3, 10),
            "learning_rate": tune.loguniform(0.005, 0.3),
            "subsample": tune.uniform(0.6, 1.0),
            "colsample_bytree": tune.uniform(0.6, 1.0),
            "min_child_weight": tune.randint(1, 10),
            "gamma": tune.loguniform(1e-4, 1.0),
            "reg_alpha": tune.loguniform(1e-4, 10.0),
            "reg_lambda": tune.loguniform(1e-4, 10.0),
        }

    def supports_early_stopping(self) -> bool:
        return True

    def get_model_type(self) -> str:
        return "xgboost"
