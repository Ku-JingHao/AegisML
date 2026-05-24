"""
monitoring/drift_classifier/train_meta_model.py

Training script for the drift type classifier meta-model.

The drift classifier is trained on labelled historical drift episodes to
output structured drift diagnosis (covariate / label / concept / data_quality).

Input features:
  [psi_per_feature_vector, ks_scores, prediction_shift, null_rates, ...]

Output:
  drift_type label (covariate / label / concept / quality)

Blueprint reference: Section 7.1, Section 10.1
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Drift classifier feature schema
CLASSIFIER_FEATURE_NAMES = [
    "aggregate_psi",
    "max_ks_stat",
    "aggregate_js_distance",
    "prediction_drift_score",
    "null_rate_delta",
    "num_features_above_psi_warn",
    "num_features_above_psi_critical",
    "prediction_distribution_shift",
    "label_frequency_shift",
    "schema_violation_detected",
]

DRIFT_TYPE_LABELS = ["covariate", "label", "concept", "data_quality", "none"]


def _build_feature_vector(drift_record: dict[str, Any]) -> np.ndarray:
    """Convert a drift record dict into the classifier feature vector.

    Args:
        drift_record: Dict with drift metric values.

    Returns:
        1-D numpy array of float features.
    """
    return np.array([
        drift_record.get("aggregate_psi", 0.0),
        drift_record.get("max_ks_stat", 0.0),
        drift_record.get("aggregate_js_distance", 0.0),
        drift_record.get("prediction_drift_score", 0.0),
        drift_record.get("null_rate_delta", 0.0),
        drift_record.get("num_features_above_psi_warn", 0.0),
        drift_record.get("num_features_above_psi_critical", 0.0),
        drift_record.get("prediction_distribution_shift", 0.0),
        drift_record.get("label_frequency_shift", 0.0),
        float(drift_record.get("schema_violation_detected", False)),
    ], dtype=float)


def generate_synthetic_training_data(n_samples: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic labelled drift episodes for classifier training.

    In production, this would be replaced by historically-labelled episodes.
    Here we generate realistic synthetic data with class-discriminating patterns.

    Args:
        n_samples: Number of synthetic training episodes.

    Returns:
        Tuple of (X, y) where X is the feature matrix and y is label array.
    """
    rng = np.random.default_rng(42)
    X_list = []
    y_list = []

    # Generate synthetic episodes for each drift type
    per_class = n_samples // len(DRIFT_TYPE_LABELS)

    patterns = {
        "covariate": {
            "aggregate_psi": (0.15, 0.20),
            "max_ks_stat": (0.08, 0.15),
            "prediction_drift_score": (0.03, 0.08),
            "null_rate_delta": (0.0, 0.01),
            "schema_violation_detected": (0.0, 0.05),
        },
        "label": {
            "aggregate_psi": (0.05, 0.10),
            "max_ks_stat": (0.03, 0.07),
            "prediction_drift_score": (0.15, 0.30),
            "null_rate_delta": (0.0, 0.01),
            "label_frequency_shift": (0.10, 0.25),
        },
        "concept": {
            "aggregate_psi": (0.20, 0.35),
            "max_ks_stat": (0.10, 0.25),
            "prediction_drift_score": (0.20, 0.40),
            "null_rate_delta": (0.0, 0.02),
        },
        "data_quality": {
            "aggregate_psi": (0.05, 0.15),
            "max_ks_stat": (0.05, 0.10),
            "null_rate_delta": (0.05, 0.20),
            "schema_violation_detected": (0.5, 1.0),
        },
        "none": {
            "aggregate_psi": (0.0, 0.08),
            "max_ks_stat": (0.0, 0.04),
            "prediction_drift_score": (0.0, 0.03),
            "null_rate_delta": (0.0, 0.005),
        },
    }

    for drift_type, pattern in patterns.items():
        for _ in range(per_class):
            record: dict[str, Any] = {f: 0.0 for f in CLASSIFIER_FEATURE_NAMES}
            for feat, (lo, hi) in pattern.items():
                record[feat] = float(rng.uniform(lo, hi))
            record["num_features_above_psi_warn"] = float(
                rng.integers(0, 5) if record["aggregate_psi"] > 0.10 else 0
            )
            record["num_features_above_psi_critical"] = float(
                rng.integers(0, 3) if record["aggregate_psi"] > 0.25 else 0
            )

            X_list.append(_build_feature_vector(record))
            y_list.append(drift_type)

    return np.array(X_list), np.array(y_list)


def train_drift_classifier(
    X: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    use_synthetic: bool = True,
    experiment_name: str = "meta_model_perf_proxy",
) -> Any:
    """Train the drift type classifier.

    Args:
        X: Feature matrix. If None and use_synthetic=True, generates synthetic data.
        y: Label array.
        use_synthetic: If True and X/y are None, use synthetic training data.
        experiment_name: MLflow experiment name for logging.

    Returns:
        Fitted XGBClassifier model.

    Raises:
        ValueError: If X or y is None and use_synthetic is False.
    """
    try:
        from xgboost import XGBClassifier
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import cross_val_score
    except ImportError as exc:
        raise ImportError("xgboost and scikit-learn are required") from exc

    if X is None or y is None:
        if not use_synthetic:
            raise ValueError("Provide X and y, or set use_synthetic=True.")
        logger.info("Using synthetic training data for drift classifier")
        X, y = generate_synthetic_training_data(n_samples=1000)

    le = LabelEncoder()
    le.fit(DRIFT_TYPE_LABELS)
    y_encoded = le.transform(y)

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
    )
    clf.fit(X, y_encoded)

    cv_accuracy = float(
        cross_val_score(clf, X, y_encoded, cv=5, scoring="accuracy").mean()
    )
    logger.info("Drift classifier trained: CV accuracy=%.4f", cv_accuracy)

    _log_classifier_to_mlflow(clf, le, cv_accuracy, X, experiment_name)
    return clf, le


def _log_classifier_to_mlflow(
    clf: Any,
    le: Any,
    cv_accuracy: float,
    X: np.ndarray,
    experiment_name: str,
) -> None:
    """Log drift classifier to MLflow.

    Args:
        clf: Fitted XGBClassifier.
        le: Fitted LabelEncoder.
        cv_accuracy: CV accuracy.
        X: Training feature matrix.
        experiment_name: MLflow experiment.
    """
    try:
        import mlflow

        from config import get_settings
        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(
            run_name=f"drift_classifier_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
            tags={"run_type": "drift_classifier_training"},
        ):
            mlflow.log_metric("cv_accuracy", cv_accuracy)
            mlflow.log_metric("training_samples", len(X))
            mlflow.log_param("feature_count", X.shape[1])
            mlflow.sklearn.log_model(clf, "drift_classifier")

    except Exception as exc:
        logger.warning("Could not log drift classifier to MLflow: %s", exc)
