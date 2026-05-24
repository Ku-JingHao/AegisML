"""
flows/rollback_flow.py

Metaflow RollbackFlow.

Performs an emergency rollback to the previously archived production version.
Can be triggered automatically (by canary degradation, error rate spike) or
manually by an on-call engineer.

Blueprint reference: Section 9.2, Section 14 (< 2 min rollback time)

Run:
    python flows/rollback_flow.py run --model_id fraud_model
    python flows/rollback_flow.py run --model_id fraud_model --target_version 2
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from metaflow import FlowSpec, Parameter, catch, retry, step
except ImportError as exc:
    raise ImportError("metaflow is required: pip install metaflow") from exc

from config import configure_logging, get_settings

configure_logging()
logger = logging.getLogger(__name__)


def _find_rollback_target(model_id: str, target_version: Optional[str] = None) -> Optional[str]:
    """Find the appropriate version to roll back to.

    Strategy:
    1. If target_version is specified, use it (validate it exists)
    2. Otherwise, find the most recent Archived version before the current Production

    Args:
        model_id: Model identifier.
        target_version: Explicit rollback target version.

    Returns:
        Version string to roll back to, or None if not found.
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        if target_version:
            # Verify the specified version exists
            mv = client.get_model_version(model_id, target_version)
            return str(mv.version)

        # Find most recent Archived version
        archived = client.get_latest_versions(model_id, stages=["Archived"])
        if not archived:
            logger.warning("No Archived versions found for %s", model_id)
            return None

        # Sort by version number descending, return the most recent
        latest = sorted(archived, key=lambda v: int(v.version), reverse=True)[0]
        return str(latest.version)

    except Exception as exc:
        logger.exception("Failed to find rollback target for %s: %s", model_id, exc)
        return None


def _execute_rollback(
    model_id: str,
    rollback_to_version: str,
    current_production_version: str,
    triggered_by: str,
    reason: str,
) -> bool:
    """Execute the registry stage transitions for rollback.

    Steps:
    1. Transition rollback_to_version: Archived → Production
    2. Transition current_production_version: Production → Archived
    3. Reset traffic routing to 100% on rollback version
    4. Write audit event

    Args:
        model_id: Model being rolled back.
        rollback_to_version: Version to reinstate as Production.
        current_production_version: Version being replaced.
        triggered_by: Who/what triggered the rollback.
        reason: Reason string for audit trail.

    Returns:
        True if rollback succeeded.
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        from sqlalchemy import create_engine, text
        import json

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        # Stage transitions
        client.transition_model_version_stage(
            name=model_id,
            version=rollback_to_version,
            stage="Production",
        )
        logger.info("Transitioned %s v%s → Production", model_id, rollback_to_version)

        if current_production_version:
            client.transition_model_version_stage(
                name=model_id,
                version=current_production_version,
                stage="Archived",
            )
            logger.info("Archived %s v%s", model_id, current_production_version)

        # Tag the rolled-back version
        client.set_model_version_tag(model_id, rollback_to_version, "rolled_back_at", datetime.utcnow().isoformat())
        client.set_model_version_tag(model_id, rollback_to_version, "rollback_triggered_by", triggered_by)
        client.set_model_version_tag(model_id, rollback_to_version, "rollback_reason", reason)

        # Reset traffic routing
        engine = create_engine(settings.db.url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO traffic_routing (model_id, config)
                    VALUES (:model_id, :config::jsonb)
                    ON CONFLICT (model_id) DO UPDATE
                    SET config = :config::jsonb, updated_at = NOW()
                    """
                ),
                {
                    "model_id": model_id,
                    "config": json.dumps({
                        "production_version": rollback_to_version,
                        "canary_version": None,
                        "canary_pct": 0,
                        "production_pct": 100,
                        "updated_at": datetime.utcnow().isoformat(),
                    }),
                },
            )

        # Write audit event
        conn_data = {
            "event_type": "rollback",
            "model_id": model_id,
            "from_version": current_production_version,
            "to_version": rollback_to_version,
            "triggered_by": triggered_by,
            "gates_passed": json.dumps({}),
            "metrics": json.dumps({}),
            "notes": reason,
        }
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO audit_log (event_type, model_id, from_version, to_version,
                        triggered_by, gates_passed, metrics, notes)
                    VALUES (:event_type, :model_id, :from_version, :to_version,
                        :triggered_by, :gates_passed::jsonb, :metrics::jsonb, :notes)
                    """
                ),
                conn_data,
            )

        logger.info(
            "Rollback complete: %s reverted from v%s to v%s",
            model_id, current_production_version, rollback_to_version,
        )
        return True

    except Exception as exc:
        logger.exception("Rollback execution failed for %s: %s", model_id, exc)
        return False


def _send_rollback_alert(model_id: str, version: str, reason: str) -> None:
    """Send a Slack/PagerDuty alert for rollback events.

    Args:
        model_id: Model that was rolled back.
        version: Version that is now active.
        reason: Why the rollback was triggered.
    """
    try:
        import httpx

        settings = get_settings()
        if not settings.alerting.alerting_enabled or not settings.alerting.slack_webhook_url:
            return

        payload = {
            "text": (
                f":rotating_light: *Rollback executed* for `{model_id}`\n"
                f"• Reverted to version `{version}`\n"
                f"• Reason: {reason}\n"
                f"• Time: {datetime.utcnow().isoformat()} UTC"
            )
        }
        httpx.post(settings.alerting.slack_webhook_url, json=payload, timeout=5)

    except Exception as exc:
        logger.warning("Failed to send rollback alert: %s", exc)


class RollbackFlow(FlowSpec):
    """Metaflow flow for model rollback.

    Reverts a Production model to the previous stable version.
    Completes in < 2 minutes (blueprint SLA: Section 14).
    """

    model_id = Parameter(
        "model_id",
        help="Model to roll back.",
        required=True,
    )

    target_version = Parameter(
        "target_version",
        help="Specific version to roll back to. If not set, uses most recent Archived.",
        default=None,
        required=False,
    )

    reason = Parameter(
        "reason",
        help="Reason for rollback (for audit trail).",
        default="Manual rollback",
    )

    triggered_by = Parameter(
        "triggered_by",
        help="Who triggered the rollback.",
        default="operator",
    )

    dry_run = Parameter(
        "dry_run",
        help="Log intent but do not mutate registry state.",
        default=False,
        is_flag=True,
    )

    @step
    def start(self) -> None:
        """Resolve current production version and rollback target."""
        from registry.promotion_manager import get_current_production_version

        self.current_production_version = get_current_production_version(self.model_id) or "unknown"
        self.rollback_target = _find_rollback_target(
            model_id=self.model_id,
            target_version=self.target_version,
        )

        logger.info(
            "RollbackFlow: model=%s current_prod=v%s rollback_to=v%s reason=%s dry_run=%s",
            self.model_id, self.current_production_version,
            self.rollback_target, self.reason, self.dry_run,
        )

        if self.rollback_target is None:
            logger.error("No valid rollback target found for %s", self.model_id)
            self.next(self.end)
        else:
            self.next(self.execute_rollback)

    @catch(var="rollback_error")
    @retry(times=2)
    @step
    def execute_rollback(self) -> None:
        """Execute the rollback — registry transitions + traffic routing."""
        if self.dry_run:
            logger.info(
                "[DRY RUN] Would roll back %s from v%s to v%s",
                self.model_id, self.current_production_version, self.rollback_target,
            )
            self.rollback_succeeded = True
        else:
            self.rollback_succeeded = _execute_rollback(
                model_id=self.model_id,
                rollback_to_version=str(self.rollback_target),
                current_production_version=self.current_production_version,
                triggered_by=self.triggered_by,
                reason=self.reason,
            )

        self.next(self.notify)

    @step
    def notify(self) -> None:
        """Send alerts and log to MLflow."""
        if self.rollback_succeeded and not self.dry_run:
            _send_rollback_alert(
                model_id=self.model_id,
                version=str(self.rollback_target),
                reason=self.reason,
            )
            self._log_to_mlflow()

        self.next(self.end)

    def _log_to_mlflow(self) -> None:
        """Log the rollback event to MLflow."""
        try:
            import mlflow
            from config import get_settings

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
            mlflow.set_experiment(settings.mlflow.experiment_retraining)

            with mlflow.start_run(
                run_name=f"rollback_{self.model_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                tags={
                    "model_id": self.model_id,
                    "run_type": "rollback",
                    "rollback_from": self.current_production_version,
                    "rollback_to": str(self.rollback_target),
                    "triggered_by": self.triggered_by,
                    "reason": self.reason,
                },
            ):
                pass

        except Exception as exc:
            logger.warning("Could not log rollback to MLflow: %s", exc)

    @step
    def end(self) -> None:
        """Final step."""
        logger.info(
            "RollbackFlow complete: model=%s succeeded=%s target=v%s",
            self.model_id,
            getattr(self, "rollback_succeeded", False),
            self.rollback_target,
        )


if __name__ == "__main__":
    RollbackFlow()
