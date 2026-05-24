"""
registry/promotion_manager.py

Auto-promotion manager.

Executes the promotion decision: if all gates pass, transitions the candidate
model version from Staging → Production in the MLflow Model Registry, and
archives the previously active production version.

Also writes the promotion audit record to PostgreSQL.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from models import AuditEvent, ModelStage, PromotionDecision

logger = logging.getLogger(__name__)


def promote_model(
    decision: PromotionDecision,
    dry_run: bool = False,
) -> bool:
    """Execute a model promotion if all gates passed.

    Workflow:
    1. Validate decision.should_promote is True
    2. Transition candidate version: Staging → Production in MLflow registry
    3. Archive the previously Production version
    4. Write AuditEvent to PostgreSQL
    5. Log outcome to MLflow

    Args:
        decision: PromotionDecision from evaluate_promotion_gates().
        dry_run: If True, log intent but do not mutate registry state.

    Returns:
        True if promotion was executed (or would be in dry_run), False otherwise.
    """
    if not decision.should_promote:
        logger.info(
            "Promotion DENIED for %s v%s. Failed gates: %s",
            decision.model_id,
            decision.candidate_version,
            [g.gate_name for g in decision.failed_gates],
        )
        _write_audit_event(
            event_type="promotion_denied",
            decision=decision,
        )
        return False

    logger.info(
        "All gates passed for %s v%s → promoting to Production (dry_run=%s)",
        decision.model_id, decision.candidate_version, dry_run,
    )

    if not dry_run:
        _transition_to_production(decision)
        _archive_old_production(decision)

    _write_audit_event(
        event_type="promotion_approved" if not dry_run else "promotion_dry_run",
        decision=decision,
    )
    _log_promotion_to_mlflow(decision, dry_run=dry_run)
    return True


def _transition_to_production(decision: PromotionDecision) -> None:
    """Transition candidate model version to Production in MLflow registry.

    Args:
        decision: The approved PromotionDecision.

    Raises:
        Exception: If the registry transition fails.
    """
    try:
        from mlflow.tracking import MlflowClient
        from config import get_settings
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        client.transition_model_version_stage(
            name=decision.model_id,
            version=decision.candidate_version,
            stage=ModelStage.PRODUCTION.value,
            archive_existing_versions=False,
        )

        client.set_model_version_tag(
            name=decision.model_id,
            version=decision.candidate_version,
            key="promoted_at",
            value=datetime.utcnow().isoformat(),
        )
        client.set_model_version_tag(
            name=decision.model_id,
            version=decision.candidate_version,
            key="promoted_by",
            value=decision.triggered_by,
        )

        logger.info(
            "Registry transition: %s v%s → Production",
            decision.model_id, decision.candidate_version,
        )

    except Exception as exc:
        logger.exception(
            "Failed to transition %s v%s to Production: %s",
            decision.model_id, decision.candidate_version, exc,
        )
        raise


def _archive_old_production(decision: PromotionDecision) -> None:
    """Archive the previously Production-stage version.

    Args:
        decision: The approved PromotionDecision (contains production_version).
    """
    if not decision.production_version:
        return

    try:
        from mlflow.tracking import MlflowClient
        from config import get_settings
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        client.transition_model_version_stage(
            name=decision.model_id,
            version=decision.production_version,
            stage=ModelStage.ARCHIVED.value,
        )
        client.set_model_version_tag(
            name=decision.model_id,
            version=decision.production_version,
            key="archived_at",
            value=datetime.utcnow().isoformat(),
        )

        logger.info(
            "Archived old production: %s v%s → Archived",
            decision.model_id, decision.production_version,
        )

    except Exception as exc:
        logger.warning(
            "Could not archive old version %s v%s: %s",
            decision.model_id, decision.production_version, exc,
        )


def _write_audit_event(event_type: str, decision: PromotionDecision) -> None:
    """Persist a promotion audit event to PostgreSQL.

    Args:
        event_type: "promotion_approved", "promotion_denied", or "promotion_dry_run".
        decision: The PromotionDecision being recorded.
    """
    try:
        from sqlalchemy import create_engine, text
        from config import get_settings

        engine = create_engine(get_settings().db.url)

        gates_dict = {g.gate_name: g.passed for g in decision.gates}
        metrics_dict: dict[str, float] = {}
        if decision.new_metrics:
            metrics_dict = {
                "new_auc": decision.new_metrics.auc,
                "new_f1": decision.new_metrics.f1,
                "new_brier": decision.new_metrics.brier_score,
            }
            if decision.new_metrics.fairness_score is not None:
                metrics_dict["new_fairness"] = decision.new_metrics.fairness_score
        if decision.production_metrics:
            metrics_dict["prod_auc"] = decision.production_metrics.auc

        import json
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO audit_log (
                        event_type, model_id, from_version, to_version,
                        triggered_by, gates_passed, metrics, notes
                    ) VALUES (
                        :event_type, :model_id, :from_version, :to_version,
                        :triggered_by, :gates_passed::jsonb, :metrics::jsonb, :notes
                    )
                    """
                ),
                {
                    "event_type": event_type,
                    "model_id": decision.model_id,
                    "from_version": decision.production_version,
                    "to_version": decision.candidate_version if decision.should_promote else None,
                    "triggered_by": decision.triggered_by,
                    "gates_passed": json.dumps(gates_dict),
                    "metrics": json.dumps(metrics_dict),
                    "notes": decision.notes,
                },
            )
        logger.info("Audit event written: type=%s model=%s", event_type, decision.model_id)

    except Exception as exc:
        logger.exception("Failed to write audit event to PostgreSQL: %s", exc)


def _log_promotion_to_mlflow(decision: PromotionDecision, dry_run: bool = False) -> None:
    """Log promotion outcome to MLflow retraining experiment.

    Args:
        decision: The PromotionDecision.
        dry_run: Whether this was a dry run.
    """
    try:
        import mlflow
        from config import get_settings
        from governance.promotion_gate import log_promotion_decision_to_mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(settings.mlflow.experiment_retraining)

        with mlflow.start_run(
            run_name=(
                f"promotion_{decision.model_id}_{decision.candidate_version}"
                f"{'_dry' if dry_run else ''}"
            ),
            tags={
                "model_id": decision.model_id,
                "run_type": "promotion_decision",
                "dry_run": str(dry_run),
            },
        ) as run:
            log_promotion_decision_to_mlflow(decision)

    except Exception as exc:
        logger.warning("Could not log promotion to MLflow: %s", exc)


def get_current_production_version(model_id: str) -> Optional[str]:
    """Return the current Production version for a model from the MLflow registry.

    Args:
        model_id: Model name in the registry.

    Returns:
        Version string (e.g. "3") or None if no Production version exists.
    """
    try:
        from mlflow.tracking import MlflowClient
        from config import get_settings
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        versions = client.get_latest_versions(model_id, stages=[ModelStage.PRODUCTION.value])
        if not versions:
            return None
        return str(versions[0].version)

    except Exception as exc:
        logger.warning("Could not fetch production version for %s: %s", model_id, exc)
        return None


def update_retraining_cooldown(model_id: str) -> None:
    """Record a successful retraining event to enforce cooldown.

    Args:
        model_id: The model that was just retrained.
    """
    try:
        from sqlalchemy import create_engine, text
        from config import get_settings

        engine = create_engine(get_settings().db.url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO retraining_cooldown (model_id, last_retrain_at, retrain_count)
                    VALUES (:model_id, NOW(), 1)
                    ON CONFLICT (model_id) DO UPDATE
                    SET last_retrain_at = NOW(),
                        retrain_count = retraining_cooldown.retrain_count + 1,
                        updated_at = NOW()
                    """
                ),
                {"model_id": model_id},
            )
        logger.info("Cooldown updated for model_id=%s", model_id)

    except Exception as exc:
        logger.warning("Failed to update cooldown for %s: %s", model_id, exc)
