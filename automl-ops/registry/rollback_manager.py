"""
registry/rollback_manager.py

Rollback manager — high-level API for triggering model rollbacks.

Called by:
- CanaryDeploymentFlow (on canary degradation)
- Prometheus alertmanager webhook (on error rate spike)
- On-call engineer (manual emergency rollback)

Blueprint reference: Section 9.2, Section 14 (< 2 min rollback time)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from governance.audit_logger import get_audit_logger

logger = logging.getLogger(__name__)


def trigger_rollback(
    model_id: str,
    reason: str,
    triggered_by: str = "automated",
    target_version: Optional[str] = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """Trigger a rollback for a production model.

    This is the main entry point. It:
    1. Finds the rollback target (most recent Archived version)
    2. Executes registry transitions
    3. Resets traffic routing
    4. Writes audit event
    5. Sends alerting notification

    Args:
        model_id: Model to roll back.
        reason: Human-readable reason for the rollback.
        triggered_by: Who/what triggered it ("automated", operator name, etc.).
        target_version: Explicit rollback target. If None, uses most recent Archived.
        dry_run: If True, log intent but do not mutate any state.

    Returns:
        Dict with keys: success (bool), rolled_back_to (str), message (str).
    """
    audit = get_audit_logger()

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        from config import get_settings

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        client = MlflowClient()

        # Resolve current production version
        prod_versions = client.get_latest_versions(model_id, stages=["Production"])
        current_prod = str(prod_versions[0].version) if prod_versions else "unknown"

        # Find rollback target
        if target_version:
            rollback_to = target_version
        else:
            archived = client.get_latest_versions(model_id, stages=["Archived"])
            if not archived:
                msg = f"No Archived versions found for {model_id} — cannot roll back."
                logger.error(msg)
                return {"success": False, "rolled_back_to": None, "message": msg}

            rollback_to = str(
                sorted(archived, key=lambda v: int(v.version), reverse=True)[0].version
            )

        logger.info(
            "Rollback %s: %s v%s → v%s (dry_run=%s)",
            "requested" if dry_run else "executing",
            model_id, current_prod, rollback_to, dry_run,
        )

        if not dry_run:
            # Stage transitions
            client.transition_model_version_stage(
                name=model_id,
                version=rollback_to,
                stage="Production",
            )
            if current_prod != "unknown":
                client.transition_model_version_stage(
                    name=model_id,
                    version=current_prod,
                    stage="Archived",
                )

            # Reset traffic routing to 100% on rollback version
            _reset_traffic(model_id, rollback_to)

            # Tag versions
            now_iso = datetime.utcnow().isoformat()
            client.set_model_version_tag(model_id, rollback_to, "rolled_back_at", now_iso)
            client.set_model_version_tag(model_id, rollback_to, "rollback_reason", reason)
            client.set_model_version_tag(model_id, rollback_to, "rollback_triggered_by", triggered_by)

        # Audit
        audit.log_rollback(
            model_id=model_id,
            from_version=current_prod,
            to_version=rollback_to,
            triggered_by=triggered_by,
            reason=reason,
        )

        # Alert
        _send_alert(model_id=model_id, rollback_to=rollback_to, reason=reason, dry_run=dry_run)

        msg = (
            f"{'[DRY RUN] Would roll back' if dry_run else 'Rolled back'} "
            f"{model_id} from v{current_prod} to v{rollback_to}: {reason}"
        )
        logger.info(msg)
        return {"success": True, "rolled_back_to": rollback_to, "message": msg}

    except Exception as exc:
        msg = f"Rollback failed for {model_id}: {exc}"
        logger.exception(msg)
        return {"success": False, "rolled_back_to": None, "message": msg}


def _reset_traffic(model_id: str, production_version: str) -> None:
    """Reset traffic routing to 100% on the production version.

    Args:
        model_id: Model being served.
        production_version: Version string to route all traffic to.
    """
    try:
        from sqlalchemy import create_engine, text
        from config import get_settings
        import json

        engine = create_engine(get_settings().db.url)
        config = {
            "production_version": production_version,
            "canary_version": None,
            "canary_pct": 0,
            "production_pct": 100,
            "updated_at": datetime.utcnow().isoformat(),
        }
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
                {"model_id": model_id, "config": json.dumps(config)},
            )
    except Exception as exc:
        logger.warning("Could not reset traffic routing for %s: %s", model_id, exc)


def _send_alert(model_id: str, rollback_to: str, reason: str, dry_run: bool) -> None:
    """Send a Slack notification about the rollback.

    Args:
        model_id: Model that was rolled back.
        rollback_to: Version restored.
        reason: Rollback reason.
        dry_run: Whether this was a dry run.
    """
    try:
        import httpx
        from config import get_settings

        settings = get_settings()
        if not settings.alerting.alerting_enabled or not settings.alerting.slack_webhook_url:
            return

        prefix = "[DRY RUN] " if dry_run else ""
        payload = {
            "text": (
                f":rotating_light: {prefix}*Rollback* for `{model_id}`\n"
                f"• Reverted to version `{rollback_to}`\n"
                f"• Reason: {reason}\n"
                f"• Time: {datetime.utcnow().isoformat()} UTC"
            )
        }
        httpx.post(settings.alerting.slack_webhook_url, json=payload, timeout=5)
    except Exception as exc:
        logger.warning("Failed to send rollback alert: %s", exc)
