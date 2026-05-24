"""
training/adapters/lightgbm_adapter.py

LightGBM ModelAdapter implementation.

LightGBM is often faster than XGBoost on tabular data with many features
and is preferred when training speed is a priority in the retraining pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from training.adapters.base_adapter import ModelAdapter

logger = logging.getLogger(__name__)


class LightGBMAdapter(ModelAdapter):
    """ModelAdapter for LightGBM models.

    Wraps ``lightgbm.LGBMClassifier`` and ``lightgbm.LGBMRegressor``.

    Attributes:
        task: "classification" or "regression".
        early_stopping_rounds: Patience for early stopping.
        verbose_eval: Whether to print eval metrics during training.
    """

    def __init__(
        self,
        task: str = "classification",
        early_stopping_rounds: int = 50,
        verbose_eval: bool = False,
    ) -> None:
        """Initialise the adapter.

        Args:
            task: Task type — "classification" or "regression".
            early_stopping_rounds: Rounds without improvement before early stop.
            verbose_eval: Print training progress to stdout.
        """
        super().__init__()
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification' or 'regression', got '{task}'")
        self.task = task
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose_eval = verbose_eval

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict[str, Any],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Any:
        """Train a LightGBM model.

        Args:
            X_train: Training feature matrix.
            y_train: Training labels.
            params: LightGBM hyperparameters.
            X_val: Optional validation features for early stopping.
            y_val: Optional validation labels.

        Returns:
            Fitted LightGBM model.

        Raises:
            ImportError: If lightgbm is not installed.
        """
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError("lightgbm is required: pip install lightgbm") from exc

        self.set_feature_names(list(X_train.columns))

        base_params = {
            "n_estimators": params.get("n_estimators", 500),
            "max_depth": params.get("max_depth", -1),
            "num_leaves": params.get("num_leaves", 31),
            "learning_rate": params.get("learning_rate", 0.05),
            "subsample": params.get("subsample", 0.8),
            "colsample_bytree": params.get("colsample_bytree", 0.8),
            "min_child_samples": params.get("min_child_samples", 20),
            "reg_alpha": params.get("reg_alpha", 0.0),
            "reg_lambda": params.get("reg_lambda", 0.0),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }

        if self.task == "classification":
            num_classes = len(np.unique(y_train))
            if num_classes == 2:
                base_params["objective"] = "binary"
                base_params["metric"] = "auc"
            else:
                base_params["objective"] = "multiclass"
                base_params["num_class"] = num_classes
                base_params["metric"] = "multi_logloss"
            model = lgb.LGBMClassifier(**base_params)
        else:
            base_params["objective"] = "regression"
            base_params["metric"] = "rmse"
            model = lgb.LGBMRegressor(**base_params)

        callbacks = []
        if not self.verbose_eval:
            callbacks.append(lgb.log_evaluation(period=-1))

        fit_kwargs: dict[str, Any] = {"callbacks": callbacks}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            callbacks.append(
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)
            )

        model.fit(X_train, y_train, **fit_kwargs)
        self.model = model

        logger.info(
            "LightGBM trained: task=%s best_iteration=%s",
            self.task,
            getattr(model, "best_iteration_", "N/A"),
        )
        return model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted class labels or regression values.

        Args:
            X: Feature matrix.

        Returns:
            1-D numpy array.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates.

        Args:
            X: Feature matrix.

        Returns:
            1-D array of positive-class probs (binary) or 2-D (multiclass).
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        if self.task == "regression":
            raise NotImplementedError("predict_proba not available for regression.")

        proba = self.model.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba

    def get_feature_importance(self) -> dict[str, float]:
        """Return normalised feature importances.

        Returns:
            Dict of feature_name → importance (normalised).
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        raw = self.model.feature_importances_.astype(float)
        total = raw.sum()
        if total == 0:
            return {name: 0.0 for name in self._feature_names}

        normalised = raw / total
        return {name: float(score) for name, score in zip(self._feature_names, normalised)}

    def get_default_param_space(self) -> dict[str, Any]:
        """Return the Ray Tune hyperparameter search space for LightGBM.

        Returns:
            Dict of param_name → ray.tune distribution.
        """
        try:
            from ray import tune
        except ImportError:
            return {}

        return {
            "n_estimators": tune.randint(100, 1000),
            "num_leaves": tune.randint(20, 300),
            "learning_rate": tune.loguniform(0.005, 0.3),
            "subsample": tune.uniform(0.5, 1.0),
            "colsample_bytree": tune.uniform(0.5, 1.0),
            "min_child_samples": tune.randint(5, 100),
            "reg_alpha": tune.loguniform(1e-4, 10.0),
            "reg_lambda": tune.loguniform(1e-4, 10.0),
        }

    def supports_early_stopping(self) -> bool:
        return True

    def get_model_type(self) -> str:
        return "lightgbm"
