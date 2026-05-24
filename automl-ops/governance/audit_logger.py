"""
governance/audit_logger.py

Full audit logger for all lifecycle events.

Provides a high-level API that other modules call to record:
- Promotion / demotion events
- Rollback events
- Retraining triggers
- Schema violations
- Manual overrides
- Drift threshold breaches

All events are:
1. Written to PostgreSQL (primary audit store, 2-year retention)
2. Logged as structured JSON to the application log
3. Optionally emitted to MLflow as tags

Blueprint reference: Section 9.3, Section 14 (Audit Log Retention: 2 years)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from models import AuditEvent

logger = logging.getLogger(__name__)


class AuditLogger:
    """Thread-safe audit event logger.

    All public methods are safe to call from multiple threads simultaneously.
    PostgreSQL writes use connection pooling via SQLAlchemy.

    Usage:
        audit = AuditLogger()
        audit.log_promotion(decision=decision)
        audit.log_rollback(model_id="fraud_model", ...)
    """

    def __init__(self) -> None:
        """Initialise the audit logger with a lazy DB engine."""
        self._engine: Any = None

    def _get_engine(self) -> Any:
        """Return the SQLAlchemy engine, initialising lazily.

        Returns:
            SQLAlchemy Engine.
        """
        if self._engine is None:
            from sqlalchemy import create_engine
            from config import get_settings

            self._engine = create_engine(
                get_settings().db.url,
                pool_size=5,
                max_overflow=5,
                pool_pre_ping=True,
            )
        return self._engine

    def _write_event(self, event: AuditEvent) -> bool:
        """Write an AuditEvent to PostgreSQL.

        Args:
            event: The event to persist.

        Returns:
            True if write succeeded.
        """
        try:
            from sqlalchemy import text

            engine = self._get_engine()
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
                        "event_type": event.event_type,
                        "model_id": event.model_id,
                        "from_version": event.from_version,
                        "to_version": event.to_version,
                        "triggered_by": event.triggered_by,
                        "gates_passed": json.dumps(event.gates_passed or {}),
                        "metrics": json.dumps(event.metrics or {}),
                        "notes": event.notes,
                    },
                )
            return True

        except Exception as exc:
            logger.exception("Failed to write audit event to PostgreSQL: %s", exc)
            return False

    def _emit(self, event: AuditEvent) -> None:
        """Emit the event to the structured log and PostgreSQL.

        Args:
            event: AuditEvent to record.
        """
        logger.info(
            "AUDIT: event_type=%s model_id=%s from_v=%s to_v=%s triggered_by=%s",
            event.event_type,
            event.model_id,
            event.from_version,
            event.to_version,
            event.triggered_by,
            extra={"audit_event": event.model_dump(mode="json")},
        )
        self._write_event(event)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def log_promotion(
        self,
        model_id: str,
        from_version: str,
        to_version: str,
        triggered_by: str,
        gates_passed: Optional[dict[str, bool]] = None,
        metrics: Optional[dict[str, float]] = None,
        notes: Optional[str] = None,
    ) -> None:
        """Log a model promotion event.

        Args:
            model_id: Model that was promoted.
            from_version: Previous production version.
            to_version: New production version.
            triggered_by: "automated" or operator name.
            gates_passed: Dict of gate_name → pass/fail.
            metrics: Key performance metrics at promotion time.
            notes: Free-text notes.
        """
        self._emit(AuditEvent(
            event_type="promotion",
            model_id=model_id,
            from_version=from_version,
            to_version=to_version,
            triggered_by=triggered_by,
            gates_passed=gates_passed,
            metrics=metrics,
            notes=notes,
        ))

    def log_promotion_denied(
        self,
        model_id: str,
        candidate_version: str,
        triggered_by: str,
        failed_gates: list[str],
        notes: Optional[str] = None,
    ) -> None:
        """Log a failed promotion attempt.

        Args:
            model_id: Model whose promotion was denied.
            candidate_version: The candidate version that was rejected.
            triggered_by: Who triggered the evaluation.
            failed_gates: List of gate names that failed.
            notes: Additional context.
        """
        self._emit(AuditEvent(
            event_type="promotion_denied",
            model_id=model_id,
            from_version=None,
            to_version=candidate_version,
            triggered_by=triggered_by,
            gates_passed={g: False for g in failed_gates},
            notes=notes or f"Failed gates: {failed_gates}",
        ))

    def log_rollback(
        self,
        model_id: str,
        from_version: str,
        to_version: str,
        triggered_by: str,
        reason: str,
        metrics: Optional[dict[str, float]] = None,
    ) -> None:
        """Log an emergency rollback event.

        Args:
            model_id: Model that was rolled back.
            from_version: The version that was reverted from.
            to_version: The version that was restored.
            triggered_by: "automated" or operator name.
            reason: Why the rollback was triggered.
            metrics: Metrics at rollback time (e.g. error rates).
        """
        self._emit(AuditEvent(
            event_type="rollback",
            model_id=model_id,
            from_version=from_version,
            to_version=to_version,
            triggered_by=triggered_by,
            metrics=metrics,
            notes=reason,
        ))

    def log_retrain_triggered(
        self,
        model_id: str,
        trigger_reason: str,
        triggered_by: str,
        drift_metrics: Optional[dict[str, float]] = None,
    ) -> None:
        """Log a retraining trigger event.

        Args:
            model_id: Model being retrained.
            trigger_reason: Why retraining was triggered (e.g. "psi_critical").
            triggered_by: "drift_monitoring_flow" or operator.
            drift_metrics: Current drift metric values.
        """
        self._emit(AuditEvent(
            event_type="retrain_triggered",
            model_id=model_id,
            triggered_by=triggered_by,
            metrics=drift_metrics,
            notes=trigger_reason,
        ))

    def log_schema_violation(
        self,
        model_id: str,
        violation_rate: float,
        failed_expectations: int,
        details: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Log a data contract / schema violation event.

        Args:
            model_id: Model whose contract was violated.
            violation_rate: Fraction of expectations that failed.
            failed_expectations: Count of failed checks.
            details: List of failure detail dicts.
        """
        self._emit(AuditEvent(
            event_type="schema_violation",
            model_id=model_id,
            triggered_by="data_validator",
            metrics={"violation_rate": violation_rate, "failed_expectations": float(failed_expectations)},
            notes=json.dumps(details[:5] if details else []),
        ))

    def log_drift_critical(
        self,
        model_id: str,
        aggregate_psi: float,
        max_ks: float,
        retrain_triggered: bool,
    ) -> None:
        """Log a critical drift threshold breach.

        Args:
            model_id: Model experiencing critical drift.
            aggregate_psi: Current aggregate PSI.
            max_ks: Current maximum KS statistic.
            retrain_triggered: Whether retraining was immediately triggered.
        """
        self._emit(AuditEvent(
            event_type="drift_critical",
            model_id=model_id,
            triggered_by="model_monitor_actor",
            metrics={
                "aggregate_psi": aggregate_psi,
                "max_ks_stat": max_ks,
            },
            notes=f"Retrain triggered: {retrain_triggered}",
        ))

    def log_canary_result(
        self,
        model_id: str,
        canary_version: str,
        outcome: str,
        canary_error_rate: float,
        production_error_rate: float,
    ) -> None:
        """Log the outcome of a canary deployment observation window.

        Args:
            model_id: Model under canary evaluation.
            canary_version: The canary version string.
            outcome: "promoted" or "rolled_back".
            canary_error_rate: Canary error rate during observation.
            production_error_rate: Production error rate during observation.
        """
        self._emit(AuditEvent(
            event_type=f"canary_{outcome}",
            model_id=model_id,
            to_version=canary_version,
            triggered_by="canary_deployment_flow",
            metrics={
                "canary_error_rate": canary_error_rate,
                "production_error_rate": production_error_rate,
            },
            notes=f"Canary outcome: {outcome}",
        ))

    def get_audit_history(
        self,
        model_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve audit history for a model from PostgreSQL.

        Args:
            model_id: Model to query.
            limit: Maximum number of records.

        Returns:
            List of audit record dicts, most recent first.
        """
        try:
            import pandas as pd
            from sqlalchemy import text

            engine = self._get_engine()
            query = text(
                """
                SELECT event_type, model_id, from_version, to_version,
                       triggered_by, gates_passed, metrics, notes, created_at
                FROM audit_log
                WHERE model_id = :model_id
                ORDER BY created_at DESC
                LIMIT :limit
                """
            )
            df = pd.read_sql(query, con=engine, params={"model_id": model_id, "limit": limit})
            return df.to_dict("records")

        except Exception as exc:
            logger.exception("Failed to retrieve audit history for %s: %s", model_id, exc)
            return []


# Module-level singleton for convenience
_default_logger: Optional[AuditLogger] = None


def get_audit_logger() -> AuditLogger:
    """Return the module-level singleton AuditLogger.

    Returns:
        AuditLogger instance (created on first call).
    """
    global _default_logger
    if _default_logger is None:
        _default_logger = AuditLogger()
    return _default_logger
