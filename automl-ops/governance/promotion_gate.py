"""
governance/promotion_gate.py

Six-gate promotion decision engine.

Blueprint Section 9.1 defines all six gates that must pass before a
candidate model is promoted to Production. This module evaluates all gates,
returns a detailed PromotionDecision, and logs the outcome to MLflow.

Gates (all must pass):
  1. Performance Gate  — new_auc >= prod_auc * 1.01
  2. Fairness Gate     — fairness_score >= threshold
  3. Stability Gate    — residual_drift < prod_residual_drift
  4. Calibration Gate  — brier_score <= prod_brier_score
  5. Schema Gate       — feature schemas are compatible
  6. Canary Gate       — canary error rate <= prod * 1.05
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from models import (
    ModelMetrics,
    PromotionDecision,
    PromotionGateResult,
)

logger = logging.getLogger(__name__)

# Default gate thresholds (can be overridden via model contract)
DEFAULT_PERFORMANCE_IMPROVEMENT_FLOOR = 0.01  # 1% AUC improvement required
DEFAULT_FAIRNESS_THRESHOLD = 0.70
DEFAULT_CANARY_ERROR_TOLERANCE = 1.05  # Max 5% degradation vs production


def _gate_performance(
    new_metrics: ModelMetrics,
    prod_metrics: ModelMetrics,
    improvement_floor: float = DEFAULT_PERFORMANCE_IMPROVEMENT_FLOOR,
) -> PromotionGateResult:
    """Gate 1: Performance Gate.

    New model must achieve at least ``improvement_floor`` relative improvement
    in AUC over the current production model.

    Args:
        new_metrics: Metrics of the candidate model.
        prod_metrics: Metrics of the current production model.
        improvement_floor: Minimum relative improvement (e.g. 0.01 = 1%).

    Returns:
        PromotionGateResult.
    """
    threshold = prod_metrics.auc * (1.0 + improvement_floor)
    passed = new_metrics.auc >= threshold
    return PromotionGateResult(
        gate_name="performance",
        passed=passed,
        new_value=new_metrics.auc,
        production_value=prod_metrics.auc,
        threshold=threshold,
        reason=(
            f"AUC {new_metrics.auc:.4f} >= {threshold:.4f} (prod={prod_metrics.auc:.4f} + {improvement_floor*100:.0f}%)"
            if passed
            else f"AUC {new_metrics.auc:.4f} < required {threshold:.4f} (prod={prod_metrics.auc:.4f} + {improvement_floor*100:.0f}%)"
        ),
    )


def _gate_fairness(
    new_metrics: ModelMetrics,
    threshold: float = DEFAULT_FAIRNESS_THRESHOLD,
) -> PromotionGateResult:
    """Gate 2: Fairness Gate.

    Candidate must not regress on fairness score below the configured threshold.

    Args:
        new_metrics: Metrics of the candidate model (must include fairness_score).
        threshold: Minimum acceptable fairness score.

    Returns:
        PromotionGateResult.
    """
    score = new_metrics.fairness_score
    if score is None:
        return PromotionGateResult(
            gate_name="fairness",
            passed=True,
            new_value=0.0,
            threshold=threshold,
            reason="Fairness score not available — gate skipped (no sensitive attribute data).",
        )

    passed = score >= threshold
    return PromotionGateResult(
        gate_name="fairness",
        passed=passed,
        new_value=score,
        threshold=threshold,
        reason=(
            f"Fairness score {score:.4f} >= threshold {threshold:.4f}"
            if passed
            else f"Fairness score {score:.4f} < threshold {threshold:.4f} — FAILED"
        ),
    )


def _gate_stability(
    new_metrics: ModelMetrics,
    prod_metrics: ModelMetrics,
) -> PromotionGateResult:
    """Gate 3: Stability Gate.

    Candidate model's residual drift score must be strictly lower than the
    production model's (i.e., the new model reduces observed drift).

    Args:
        new_metrics: Candidate model metrics (must include residual_drift_score).
        prod_metrics: Production model metrics.

    Returns:
        PromotionGateResult.
    """
    new_drift = new_metrics.residual_drift_score
    prod_drift = prod_metrics.residual_drift_score

    if new_drift is None or prod_drift is None:
        return PromotionGateResult(
            gate_name="stability",
            passed=True,
            new_value=new_drift or 0.0,
            production_value=prod_drift,
            reason="Residual drift score not available — gate skipped.",
        )

    passed = new_drift < prod_drift
    return PromotionGateResult(
        gate_name="stability",
        passed=passed,
        new_value=new_drift,
        production_value=prod_drift,
        threshold=prod_drift,
        reason=(
            f"Residual drift {new_drift:.4f} < prod drift {prod_drift:.4f}"
            if passed
            else f"Residual drift {new_drift:.4f} >= prod drift {prod_drift:.4f} — not reduced"
        ),
    )


def _gate_calibration(
    new_metrics: ModelMetrics,
    prod_metrics: ModelMetrics,
) -> PromotionGateResult:
    """Gate 4: Calibration Gate.

    Candidate's Brier score must not exceed the production model's Brier score.
    (Lower Brier score = better calibration.)

    Args:
        new_metrics: Candidate model metrics.
        prod_metrics: Production model metrics.

    Returns:
        PromotionGateResult.
    """
    passed = new_metrics.brier_score <= prod_metrics.brier_score
    return PromotionGateResult(
        gate_name="calibration",
        passed=passed,
        new_value=new_metrics.brier_score,
        production_value=prod_metrics.brier_score,
        threshold=prod_metrics.brier_score,
        reason=(
            f"Brier score {new_metrics.brier_score:.4f} <= prod {prod_metrics.brier_score:.4f}"
            if passed
            else f"Brier score {new_metrics.brier_score:.4f} > prod {prod_metrics.brier_score:.4f} — FAILED"
        ),
    )


def _gate_schema(
    new_feature_schema: list[str],
    prod_feature_schema: list[str],
) -> PromotionGateResult:
    """Gate 5: Schema Gate.

    Candidate model must not introduce breaking schema changes vs production.
    Missing required features = breaking change.

    Args:
        new_feature_schema: Feature names expected by the candidate model.
        prod_feature_schema: Feature names expected by the production model.

    Returns:
        PromotionGateResult.
    """
    new_set = set(new_feature_schema)
    prod_set = set(prod_feature_schema)

    removed = prod_set - new_set  # Features prod expects that new model drops
    added = new_set - prod_set    # New features (non-breaking unless required)

    passed = len(removed) == 0
    details = []
    if removed:
        details.append(f"Removed features: {sorted(removed)}")
    if added:
        details.append(f"Added features: {sorted(added)}")

    return PromotionGateResult(
        gate_name="schema",
        passed=passed,
        new_value=float(len(new_feature_schema)),
        production_value=float(len(prod_feature_schema)),
        reason=(
            "Feature schema compatible (no breaking removals)"
            if passed
            else f"Breaking schema change — {'; '.join(details)}"
        ),
    )


def _gate_canary(
    canary_error_rate: Optional[float],
    production_error_rate: Optional[float],
    tolerance: float = DEFAULT_CANARY_ERROR_TOLERANCE,
) -> PromotionGateResult:
    """Gate 6: Canary Gate.

    Canary model's error rate must not exceed production error rate by more
    than the configured tolerance.

    Args:
        canary_error_rate: Error rate observed for the canary model.
        production_error_rate: Baseline production error rate.
        tolerance: Multiplier (e.g. 1.05 = 5% degradation allowed).

    Returns:
        PromotionGateResult.
    """
    if canary_error_rate is None or production_error_rate is None:
        return PromotionGateResult(
            gate_name="canary",
            passed=True,
            new_value=canary_error_rate or 0.0,
            production_value=production_error_rate,
            reason="Canary data not available — gate skipped (no traffic yet).",
        )

    threshold = production_error_rate * tolerance
    passed = canary_error_rate <= threshold

    return PromotionGateResult(
        gate_name="canary",
        passed=passed,
        new_value=canary_error_rate,
        production_value=production_error_rate,
        threshold=threshold,
        reason=(
            f"Canary error {canary_error_rate:.4f} <= {threshold:.4f} (prod * {tolerance})"
            if passed
            else f"Canary error {canary_error_rate:.4f} > {threshold:.4f} — FAILED"
        ),
    )


def evaluate_promotion_gates(
    model_id: str,
    candidate_version: str,
    production_version: str,
    new_metrics: ModelMetrics,
    prod_metrics: ModelMetrics,
    new_feature_schema: Optional[list[str]] = None,
    prod_feature_schema: Optional[list[str]] = None,
    canary_error_rate: Optional[float] = None,
    production_error_rate: Optional[float] = None,
    fairness_threshold: float = DEFAULT_FAIRNESS_THRESHOLD,
    performance_improvement_floor: float = DEFAULT_PERFORMANCE_IMPROVEMENT_FLOOR,
    triggered_by: str = "automated",
    notes: Optional[str] = None,
) -> PromotionDecision:
    """Evaluate all 6 promotion gates and return a PromotionDecision.

    This is the single function called by the RetrainingFlow's
    ``promotion_decision`` step.

    Args:
        model_id: Model being evaluated.
        candidate_version: Version string of the new candidate model.
        production_version: Version string of the current production model.
        new_metrics: ModelMetrics for the candidate.
        prod_metrics: ModelMetrics for the production model.
        new_feature_schema: Feature names of the candidate model.
        prod_feature_schema: Feature names of the production model.
        canary_error_rate: Error rate from canary traffic (optional).
        production_error_rate: Baseline production error rate (optional).
        fairness_threshold: Minimum acceptable fairness score.
        performance_improvement_floor: Minimum relative AUC improvement.
        triggered_by: Who triggered this evaluation (human name or "automated").
        notes: Optional free-text notes.

    Returns:
        PromotionDecision with full gate audit trail and final decision.
    """
    gates: list[PromotionGateResult] = []

    # Gate 1: Performance
    gates.append(_gate_performance(new_metrics, prod_metrics, performance_improvement_floor))

    # Gate 2: Fairness
    gates.append(_gate_fairness(new_metrics, fairness_threshold))

    # Gate 3: Stability (residual drift)
    gates.append(_gate_stability(new_metrics, prod_metrics))

    # Gate 4: Calibration
    gates.append(_gate_calibration(new_metrics, prod_metrics))

    # Gate 5: Schema
    if new_feature_schema is not None and prod_feature_schema is not None:
        gates.append(_gate_schema(new_feature_schema, prod_feature_schema))
    else:
        gates.append(
            PromotionGateResult(
                gate_name="schema",
                passed=True,
                new_value=0.0,
                reason="Schema check skipped — no schema provided.",
            )
        )

    # Gate 6: Canary
    gates.append(_gate_canary(canary_error_rate, production_error_rate))

    # Final decision: ALL gates must pass
    should_promote = all(g.passed for g in gates)

    decision = PromotionDecision(
        model_id=model_id,
        candidate_version=candidate_version,
        production_version=production_version,
        should_promote=should_promote,
        gates=gates,
        new_metrics=new_metrics,
        production_metrics=prod_metrics,
        triggered_by=triggered_by,
        notes=notes,
    )

    # Log outcome
    passed_count = sum(1 for g in gates if g.passed)
    logger.info(
        "Promotion gate evaluation: model=%s candidate=%s promote=%s gates=%d/%d",
        model_id, candidate_version, should_promote, passed_count, len(gates),
    )
    for gate in gates:
        status = "PASS" if gate.passed else "FAIL"
        logger.info("  [%s] %s: %s", status, gate.gate_name, gate.reason)

    return decision


def log_promotion_decision_to_mlflow(decision: PromotionDecision, run_id: Optional[str] = None) -> None:
    """Log a PromotionDecision to MLflow as metrics and tags.

    Args:
        decision: PromotionDecision from evaluate_promotion_gates().
        run_id: Optional MLflow run ID. Uses active run if None.
    """
    try:
        import mlflow
        from config import get_settings

        mlflow.set_tracking_uri(get_settings().mlflow.tracking_uri)

        def _log(log_fn_metric: Any, log_fn_tag: Any) -> None:
            log_fn_metric("promotion_gates_passed", sum(1 for g in decision.gates if g.passed))
            log_fn_metric("promotion_gates_total", len(decision.gates))
            log_fn_tag("promotion_decision", str(decision.should_promote))
            log_fn_tag("promotion_triggered_by", decision.triggered_by)
            for gate in decision.gates:
                log_fn_tag(f"gate_{gate.gate_name}", "pass" if gate.passed else "fail")

        if run_id:
            client = mlflow.tracking.MlflowClient()
            _log(
                lambda k, v: client.log_metric(run_id, k, v),
                lambda k, v: client.set_tag(run_id, k, v),
            )
        else:
            _log(mlflow.log_metric, mlflow.set_tag)

        logger.info("Promotion decision logged to MLflow: promote=%s", decision.should_promote)

    except Exception as exc:
        logger.warning("Could not log promotion decision to MLflow: %s", exc)
