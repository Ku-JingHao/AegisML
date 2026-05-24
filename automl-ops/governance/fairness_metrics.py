"""
governance/fairness_metrics.py

Fairness evaluation module.

Computes standard group-fairness metrics given model predictions and a
sensitive attribute column. Used both in the retraining evaluation pipeline
and in continuous production monitoring.

Metrics implemented:
- Demographic Parity Delta
- Equalized Odds Delta (TPR gap)
- Predictive Parity Delta (PPV gap)
- Calibration Gap (ECE per group)
- False Positive Rate Gap
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix

logger = logging.getLogger(__name__)


@dataclass
class GroupMetrics:
    """Performance metrics for a single demographic group.

    Attributes:
        group_value: Value of the sensitive attribute for this group.
        n_samples: Number of samples in this group.
        positive_rate: P(Y_hat=1) for this group.
        tpr: True Positive Rate (recall) for this group.
        fpr: False Positive Rate for this group.
        ppv: Positive Predictive Value (precision) for this group.
        ece: Expected Calibration Error for this group.
    """

    group_value: str
    n_samples: int
    positive_rate: float
    tpr: float
    fpr: float
    ppv: float
    ece: float
    tnr: float = 0.0
    fnr: float = 0.0


@dataclass
class FairnessReport:
    """Fairness evaluation report across all demographic groups.

    Attributes:
        sensitive_attribute: Name of the sensitive feature column.
        demographic_parity_delta: Max pairwise positive rate gap.
        equalized_odds_delta: Max pairwise TPR gap.
        fpr_gap: Max pairwise FPR gap.
        predictive_parity_delta: Max pairwise PPV gap.
        calibration_gap: Max pairwise ECE gap.
        fairness_score: Composite score in [0, 1]. Higher = fairer.
        group_metrics: Per-group breakdown.
        passed: Whether all fairness thresholds are met.
    """

    sensitive_attribute: str
    demographic_parity_delta: float
    equalized_odds_delta: float
    fpr_gap: float
    predictive_parity_delta: float
    calibration_gap: float
    fairness_score: float
    group_metrics: dict[str, GroupMetrics] = field(default_factory=dict)
    passed: bool = True


def _expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute the Expected Calibration Error (ECE).

    Args:
        y_true: Binary true labels.
        y_prob: Predicted probabilities.
        n_bins: Number of calibration bins.

    Returns:
        ECE float in [0, 1].
    """
    if len(y_true) < 10:
        return 0.0

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bin_accuracy = y_true[mask].mean()
        bin_confidence = y_prob[mask].mean()
        bin_weight = mask.sum() / len(y_true)
        ece += bin_weight * abs(bin_accuracy - bin_confidence)

    return float(ece)


def _compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_value: str,
    threshold: float = 0.5,
) -> GroupMetrics:
    """Compute performance metrics for a single group.

    Args:
        y_true: Binary true labels for this group.
        y_pred: Binary predictions for this group.
        y_prob: Predicted probabilities for this group.
        group_value: Label for this group (e.g. "female").
        threshold: Decision threshold.

    Returns:
        GroupMetrics instance.
    """
    if len(y_true) == 0:
        return GroupMetrics(
            group_value=group_value,
            n_samples=0,
            positive_rate=0.0,
            tpr=0.0,
            fpr=0.0,
            ppv=0.0,
            ece=0.0,
        )

    positive_rate = float(y_pred.mean())

    # Confusion matrix
    if len(np.unique(y_true)) < 2:
        # Only one class in this group
        return GroupMetrics(
            group_value=group_value,
            n_samples=len(y_true),
            positive_rate=positive_rate,
            tpr=0.0,
            fpr=0.0,
            ppv=0.0,
            ece=_expected_calibration_error(y_true, y_prob),
        )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return GroupMetrics(
        group_value=group_value,
        n_samples=len(y_true),
        positive_rate=positive_rate,
        tpr=tpr,
        fpr=fpr,
        ppv=ppv,
        ece=_expected_calibration_error(y_true, y_prob),
        tnr=tnr,
        fnr=fnr,
    )


def compute_fairness_metrics(
    y_true: pd.Series,
    y_prob: pd.Series,
    sensitive_attr: pd.Series,
    threshold: float = 0.5,
    demographic_parity_threshold: float = 0.10,
    equalized_odds_threshold: float = 0.10,
    calibration_threshold: float = 0.05,
) -> FairnessReport:
    """Compute group fairness metrics for a model's predictions.

    This is the primary entry point for fairness evaluation in the
    retraining pipeline and governance layer.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities (positive class).
        sensitive_attr: Sensitive attribute column (e.g. gender, age_group).
        threshold: Decision threshold for converting probs to labels.
        demographic_parity_threshold: Max allowed positive-rate gap.
        equalized_odds_threshold: Max allowed TPR gap.
        calibration_threshold: Max allowed ECE gap.

    Returns:
        FairnessReport with per-group breakdown and composite score.
    """
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)
    attr_arr = np.asarray(sensitive_attr.astype(str))

    groups = sorted(np.unique(attr_arr).tolist())
    group_metrics: dict[str, GroupMetrics] = {}

    for group_val in groups:
        mask = attr_arr == group_val
        gm = _compute_group_metrics(
            y_true=y_true_arr[mask],
            y_pred=y_pred_arr[mask],
            y_prob=y_prob_arr[mask],
            group_value=group_val,
            threshold=threshold,
        )
        group_metrics[group_val] = gm

    # Compute max pairwise gaps
    positive_rates = [gm.positive_rate for gm in group_metrics.values()]
    tprs = [gm.tpr for gm in group_metrics.values()]
    fprs = [gm.fpr for gm in group_metrics.values()]
    ppvs = [gm.ppv for gm in group_metrics.values()]
    eces = [gm.ece for gm in group_metrics.values()]

    dp_delta = float(max(positive_rates) - min(positive_rates)) if len(positive_rates) >= 2 else 0.0
    eo_delta = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    pp_delta = float(max(ppvs) - min(ppvs)) if len(ppvs) >= 2 else 0.0
    calib_gap = float(max(eces) - min(eces)) if len(eces) >= 2 else 0.0

    # Composite fairness score: 1 = perfect, 0 = maximally unfair
    # Each dimension contributes equally; penalised by how much threshold is exceeded
    components = [
        max(0.0, 1.0 - dp_delta / max(demographic_parity_threshold, 1e-6)),
        max(0.0, 1.0 - eo_delta / max(equalized_odds_threshold, 1e-6)),
        max(0.0, 1.0 - calib_gap / max(calibration_threshold, 1e-6)),
    ]
    fairness_score = float(np.mean(components))
    fairness_score = float(np.clip(fairness_score, 0.0, 1.0))

    passed = (
        dp_delta <= demographic_parity_threshold
        and eo_delta <= equalized_odds_threshold
        and calib_gap <= calibration_threshold
    )

    report = FairnessReport(
        sensitive_attribute=str(sensitive_attr.name or "unknown"),
        demographic_parity_delta=dp_delta,
        equalized_odds_delta=eo_delta,
        fpr_gap=fpr_gap,
        predictive_parity_delta=pp_delta,
        calibration_gap=calib_gap,
        fairness_score=fairness_score,
        group_metrics=group_metrics,
        passed=passed,
    )

    logger.info(
        "Fairness evaluation: attr=%s dp_delta=%.4f eo_delta=%.4f score=%.4f passed=%s",
        sensitive_attr.name, dp_delta, eo_delta, fairness_score, passed,
    )
    return report


def log_fairness_to_mlflow(
    report: FairnessReport,
    run_id: Optional[str] = None,
) -> None:
    """Log fairness metrics to the current (or specified) MLflow run.

    Args:
        report: FairnessReport from compute_fairness_metrics().
        run_id: Optional MLflow run ID. If None, uses the active run.
    """
    try:
        import mlflow

        context = mlflow.active_run() if run_id is None else None
        if context is None and run_id is not None:
            client = mlflow.tracking.MlflowClient()
            # Just log metrics directly
            client.log_metric(run_id, "fairness_demographic_parity_delta", report.demographic_parity_delta)
            client.log_metric(run_id, "fairness_equalized_odds_delta", report.equalized_odds_delta)
            client.log_metric(run_id, "fairness_fpr_gap", report.fpr_gap)
            client.log_metric(run_id, "fairness_predictive_parity_delta", report.predictive_parity_delta)
            client.log_metric(run_id, "fairness_calibration_gap", report.calibration_gap)
            client.log_metric(run_id, "fairness_score", report.fairness_score)
            client.set_tag(run_id, "fairness_passed", str(report.passed))
        else:
            mlflow.log_metric("fairness_demographic_parity_delta", report.demographic_parity_delta)
            mlflow.log_metric("fairness_equalized_odds_delta", report.equalized_odds_delta)
            mlflow.log_metric("fairness_fpr_gap", report.fpr_gap)
            mlflow.log_metric("fairness_predictive_parity_delta", report.predictive_parity_delta)
            mlflow.log_metric("fairness_calibration_gap", report.calibration_gap)
            mlflow.log_metric("fairness_score", report.fairness_score)
            mlflow.set_tag("fairness_passed", str(report.passed))

        logger.info("Fairness metrics logged to MLflow")

    except Exception as exc:
        logger.warning("Could not log fairness metrics to MLflow: %s", exc)
