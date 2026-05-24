"""
monitoring/drift_classifier/classify_drift.py

Drift type classifier inference module.

Given a DriftReport, classifies the drift type and returns a structured
diagnosis with confidence and recommended action.

Blueprint reference: Section 7.1, Section 10.1
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from models import DriftReport, DriftType

logger = logging.getLogger(__name__)

# Map classifier output labels to recommended actions
ACTION_MAP = {
    "covariate": "retrain_with_recency_weighted_data",
    "label": "recalibrate_and_retrain",
    "concept": "full_retrain_with_feature_review",
    "data_quality": "fix_upstream_pipeline",
    "none": "no_action",
}


def classify_drift_report(
    report: DriftReport,
    classifier: Optional[Any] = None,
    label_encoder: Optional[Any] = None,
) -> dict[str, Any]:
    """Classify the drift type in a DriftReport using the meta-model.

    Falls back to heuristic classification if the classifier is not available.

    Args:
        report: DriftReport from ModelMonitorActor.run_monitoring_cycle().
        classifier: Fitted drift classifier (XGBClassifier). If None, uses heuristics.
        label_encoder: Fitted LabelEncoder for decoding predictions.

    Returns:
        Dict with keys:
            drift_type (str), confidence (float), top_drifted_features (list),
            recommended_action (str).
    """
    from monitoring.drift_classifier.train_meta_model import (
        DRIFT_TYPE_LABELS,
        _build_feature_vector,
    )

    # Build feature vector from the report
    num_critical = sum(
        1 for r in report.feature_drift.values() if r.psi > 0.25
    )
    num_warn = sum(
        1 for r in report.feature_drift.values() if r.psi > 0.10
    )
    pred_drift = report.prediction_drift_score
    label_freq_shift = 0.0  # Unknown without ground truth

    record = {
        "aggregate_psi": report.aggregate_psi,
        "max_ks_stat": report.max_ks_stat,
        "aggregate_js_distance": report.aggregate_js_distance,
        "prediction_drift_score": pred_drift,
        "null_rate_delta": report.null_rate_delta,
        "num_features_above_psi_warn": float(num_warn),
        "num_features_above_psi_critical": float(num_critical),
        "prediction_distribution_shift": pred_drift,
        "label_frequency_shift": label_freq_shift,
        "schema_violation_detected": float(report.schema_violation_detected),
    }

    features = _build_feature_vector(record).reshape(1, -1)

    if classifier is not None and label_encoder is not None:
        try:
            proba = classifier.predict_proba(features)[0]
            predicted_idx = int(np.argmax(proba))
            predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
            confidence = float(proba[predicted_idx])

        except Exception as exc:
            logger.warning("Classifier inference failed: %s — using heuristic", exc)
            predicted_label, confidence = _heuristic_classify(report)
    else:
        predicted_label, confidence = _heuristic_classify(report)

    # Identify top drifted features
    top_features = sorted(
        report.feature_drift.keys(),
        key=lambda f: report.feature_drift[f].psi,
        reverse=True,
    )[:5]

    return {
        "drift_type": predicted_label,
        "confidence": confidence,
        "top_drifted_features": top_features,
        "recommended_action": ACTION_MAP.get(predicted_label, "no_action"),
    }


def _heuristic_classify(report: DriftReport) -> tuple[str, float]:
    """Classify drift type using rule-based heuristics.

    Used when the meta-model is not yet trained.

    Args:
        report: DriftReport to classify.

    Returns:
        Tuple of (drift_type_string, confidence_float).
    """
    if report.schema_violation_detected:
        return "data_quality", 0.90

    if report.null_rate_delta > 0.05:
        return "data_quality", 0.80

    if report.aggregate_psi < 0.05 and report.prediction_drift_score < 0.05:
        return "none", 0.90

    if report.prediction_drift_score > 0.15 and report.aggregate_psi < 0.15:
        return "label", 0.70

    if report.aggregate_psi > 0.20 and report.prediction_drift_score > 0.15:
        return "concept", 0.75

    if report.aggregate_psi > 0.10:
        return "covariate", 0.80

    return "none", 0.60
