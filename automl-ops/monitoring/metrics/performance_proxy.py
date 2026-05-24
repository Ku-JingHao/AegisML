"""
monitoring/metrics/performance_proxy.py

Performance proxy meta-model.

When ground truth labels are unavailable (common in real-time scoring), this
module estimates likely model performance degradation from drift signals alone.

Architecture:
- Input: Rolling drift metrics from the last N monitoring cycles
  (PSI, KS, JS, null_rate_delta, prediction_dist_shift, etc.)
- Output: Predicted AUC estimate + 90% confidence interval
- Training: Supervised on historical windows where labels eventually arrived
- Logged as MLflow experiment: meta_model_perf_proxy

Blueprint reference: Section 5.2 (Performance Proxy Estimation), Section 10.2
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Feature names for the proxy meta-model input
PROXY_FEATURE_NAMES = [
    "aggregate_psi",
    "max_ks_stat",
    "aggregate_js_distance",
    "null_rate_delta",
    "prediction_drift_score",
    "psi_rolling_mean_3cycle",
    "ks_rolling_mean_3cycle",
    "cycles_since_last_retrain",
    "num_critical_features",
]


def _extract_proxy_features(drift_history: list[dict[str, Any]]) -> np.ndarray:
    """Extract proxy model input features from a history of drift records.

    Args:
        drift_history: List of drift record dicts, ordered oldest → newest.
            Each dict should have keys matching columns in the drift_records table.

    Returns:
        1-D numpy array of proxy feature values.
    """
    if not drift_history:
        return np.zeros(len(PROXY_FEATURE_NAMES))

    latest = drift_history[-1]
    psi_values = [d.get("aggregate_psi", 0.0) for d in drift_history]
    ks_values = [d.get("max_ks_stat", 0.0) for d in drift_history]

    # Rolling means over last 3 cycles
    psi_mean3 = float(np.mean(psi_values[-3:]))
    ks_mean3 = float(np.mean(ks_values[-3:]))

    # Count critical features in latest cycle
    num_critical = sum(
        1 for v in psi_values[-1:] if v > 0.25
    )

    return np.array([
        latest.get("aggregate_psi", 0.0),
        latest.get("max_ks_stat", 0.0),
        latest.get("js_distance", 0.0),
        latest.get("null_rate_delta", 0.0),
        latest.get("prediction_drift_score", 0.0),
        psi_mean3,
        ks_mean3,
        float(latest.get("cycles_since_last_retrain", 0)),
        float(num_critical),
    ], dtype=float)


class PerformanceProxyModel:
    """Meta-model that estimates model AUC from drift signals.

    This is a lightweight gradient-boosted regressor trained on historical
    (drift_features, true_auc) pairs from periods where labels were available.

    Attributes:
        model_id: The monitored model this proxy is trained for.
        proxy_model: Fitted sklearn-compatible regressor.
    """

    def __init__(self, model_id: str) -> None:
        """Initialise the proxy model for a specific monitored model.

        Args:
            model_id: The monitored model identifier.
        """
        self.model_id = model_id
        self.proxy_model: Optional[Any] = None
        self._is_trained = False

    def train(
        self,
        drift_records: list[dict[str, Any]],
        true_auc_labels: list[float],
        experiment_name: str = "meta_model_perf_proxy",
    ) -> float:
        """Train the proxy model on labelled (drift_features, true_auc) pairs.

        Args:
            drift_records: List of drift record dicts with historical drift metrics.
            true_auc_labels: True AUC values corresponding to each drift record.
            experiment_name: MLflow experiment name.

        Returns:
            Cross-validated MAE on the training data.
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.model_selection import cross_val_score
        except ImportError as exc:
            raise ImportError("scikit-learn is required") from exc

        if len(drift_records) != len(true_auc_labels):
            raise ValueError("drift_records and true_auc_labels must have the same length")

        if len(drift_records) < 10:
            logger.warning(
                "Insufficient data to train proxy model (%d records). Need >= 10.",
                len(drift_records),
            )
            return float("nan")

        # Build feature matrix
        X = np.array([_extract_proxy_features([r]) for r in drift_records])
        y = np.array(true_auc_labels)

        self.proxy_model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )
        self.proxy_model.fit(X, y)
        self._is_trained = True

        # Cross-validated MAE
        cv_scores = cross_val_score(
            self.proxy_model, X, y,
            cv=min(5, len(drift_records) // 2),
            scoring="neg_mean_absolute_error",
        )
        mae = float(-cv_scores.mean())

        self._log_to_mlflow(X, y, mae, experiment_name)
        logger.info(
            "Proxy model trained for %s: MAE=%.4f on %d samples",
            self.model_id, mae, len(drift_records),
        )
        return mae

    def predict(
        self,
        drift_history: list[dict[str, Any]],
        confidence: float = 0.90,
    ) -> dict[str, float]:
        """Estimate AUC and confidence interval from recent drift history.

        Uses bootstrap resampling on the training residuals for CI estimation.

        Args:
            drift_history: Recent drift records (most recent last).
            confidence: Confidence level for the interval (default 90%).

        Returns:
            Dict with keys: predicted_auc, ci_lower, ci_upper, uncertainty.
        """
        if not self._is_trained or self.proxy_model is None:
            # If proxy not trained, return a conservative estimate
            recent_psi = float(np.mean([
                d.get("aggregate_psi", 0.0) for d in drift_history[-3:]
            ])) if drift_history else 0.0

            # Simple heuristic: high PSI → low AUC
            estimated_auc = max(0.50, 0.90 - recent_psi * 1.5)
            return {
                "predicted_auc": estimated_auc,
                "ci_lower": max(0.50, estimated_auc - 0.05),
                "ci_upper": min(1.0, estimated_auc + 0.05),
                "uncertainty": 0.10,
                "method": "heuristic",
            }

        features = _extract_proxy_features(drift_history).reshape(1, -1)
        point_estimate = float(np.clip(self.proxy_model.predict(features)[0], 0.0, 1.0))

        # Estimate CI via staged predictions (individual tree predictions)
        staged = list(self.proxy_model.staged_predict(features))
        if len(staged) > 1:
            preds = np.array([float(p[0]) for p in staged])
            tail_preds = preds[-20:]  # Last 20 iterations for stability
            std = float(np.std(tail_preds))
        else:
            std = 0.03

        z = 1.645 if confidence >= 0.90 else 1.282  # 90% or 80% CI
        return {
            "predicted_auc": point_estimate,
            "ci_lower": float(np.clip(point_estimate - z * std, 0.0, 1.0)),
            "ci_upper": float(np.clip(point_estimate + z * std, 0.0, 1.0)),
            "uncertainty": std,
            "method": "proxy_model",
        }

    def _log_to_mlflow(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mae: float,
        experiment_name: str,
    ) -> None:
        """Log the trained proxy model to MLflow.

        Args:
            X: Feature matrix.
            y: True AUC labels.
            mae: Cross-validated MAE.
            experiment_name: MLflow experiment.
        """
        try:
            import mlflow
            from config import get_settings

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(
                run_name=f"proxy_{self.model_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                tags={"model_id": self.model_id, "run_type": "proxy_training"},
            ):
                mlflow.log_metric("proxy_cv_mae", mae)
                mlflow.log_metric("training_samples", len(X))
                mlflow.log_param("model_id", self.model_id)
                mlflow.log_param("feature_count", len(PROXY_FEATURE_NAMES))
                mlflow.sklearn.log_model(
                    self.proxy_model,
                    "proxy_model",
                    registered_model_name=f"perf_proxy_{self.model_id}",
                )
        except Exception as exc:
            logger.warning("Could not log proxy model to MLflow: %s", exc)

    def save(self, path: str) -> None:
        """Serialise the proxy model to disk.

        Args:
            path: File path ending in .pkl.
        """
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "PerformanceProxyModel":
        """Load a proxy model from disk.

        Args:
            path: Path to the serialised .pkl file.

        Returns:
            Loaded PerformanceProxyModel instance.
        """
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
