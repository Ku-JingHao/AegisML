"""
training/adapters/base_adapter.py

Abstract ModelAdapter interface.

Every model type (XGBoost, LightGBM, PyTorch, HuggingFace, Prophet) is wrapped
in a concrete adapter that implements this interface. The retraining pipeline
only ever interacts with ModelAdapter, never with framework-specific APIs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import pandas as pd


class ModelAdapter(ABC):
    """Abstract base class for all model-type-specific training adapters.

    All implementing classes must be stateless between calls except for the
    trained model artifact stored in ``self.model``.
    """

    def __init__(self) -> None:
        self.model: Any = None
        self._feature_names: list[str] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict[str, Any],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Any:
        """Fit the model on training data and return the fitted model object.

        Args:
            X_train: Training feature matrix.
            y_train: Training labels.
            params: Hyperparameter dict (from Ray Tune trial).
            X_val: Optional validation features for early stopping.
            y_val: Optional validation labels.

        Returns:
            The fitted model object (stored in ``self.model``).
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return raw predictions (class labels or regression values).

        Args:
            X: Feature matrix.

        Returns:
            1-D numpy array of predictions.
        """
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probability estimates for classification models.

        Args:
            X: Feature matrix.

        Returns:
            2-D array of shape (n_samples, n_classes), or 1-D array of
            positive-class probabilities for binary classification.
        """
        ...

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]:
        """Return a dict mapping feature name to importance score.

        Importance values should be normalised to sum to 1.0.

        Returns:
            Dict of feature_name → importance (float in [0, 1]).
        """
        ...

    # ------------------------------------------------------------------
    # Optional overrides
    # ------------------------------------------------------------------

    def get_default_param_space(self) -> dict[str, Any]:
        """Return the default Ray Tune hyperparameter search space.

        Returns:
            Dict of param_name → ray.tune distribution.
            Override in subclasses. Default returns empty dict.
        """
        return {}

    def supports_early_stopping(self) -> bool:
        """Return True if this adapter supports early stopping with eval set.

        Returns:
            bool — True if early stopping is supported.
        """
        return False

    def get_model_type(self) -> str:
        """Return a short string identifier for the model type.

        Returns:
            String such as "xgboost", "lightgbm", "pytorch", "huggingface".
        """
        return self.__class__.__name__.lower().replace("adapter", "")

    def set_feature_names(self, feature_names: list[str]) -> None:
        """Store the feature name list for importance mapping.

        Args:
            feature_names: Ordered list of feature column names.
        """
        self._feature_names = feature_names
