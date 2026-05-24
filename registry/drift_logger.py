"""
registry/drift_logger.py

Drift signal time-series logging to MLflow.

Every monitoring cycle, DriftReports are stored as MLflow runs under the
`drift_monitoring` experiment. This module also handles writing drift records
to PostgreSQL for dashboard queries.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Optional

from models import DriftReport, DriftSeverity

logger = logging.getLogger(__name__)


def log_drift_report_to_mlflow(
    report: DriftReport,
    experiment_name: str = "drift_monitoring",
) -> Optional[str]:
    """Log a complete DriftReport to MLflow as a monitoring cycle run.

    Logs:
    - Per-feature PSI, KS, KL, JS metrics
    - Aggregate drift index and performance proxy
    - Tags for model_id, severity, drift_type, retrain decision

    Args:
        report: DriftReport from ModelMonitorActor.run_monitoring_cycle().
        experiment_name: MLflow experiment name.

    Returns:
        The MLflow run_id string, or None if logging failed.
    """
    try:
        import mlflow
        from config import get_settings

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(
            run_name=(
                f"drift_{report.model_id}_"
                f"{report.timestamp.strftime('%Y%m%d_%H%M%S')}"
            ),
            tags={
                "model_id": report.model_id,
                "model_version": report.model_version,
                "run_type": "drift_monitoring",
                "severity": report.severity.value,
                "drift_type": report.drift_type.value,
                "retrain_triggered": str(report.retrain_recommended),
                "threshold_breached": str(report.threshold_breached),
                "window_days": str(
                    (report.window_end - report.window_start).days
                ),
            },
        ) as run:
            # Per-feature drift metrics
            for feature_name, result in report.feature_drift.items():
                safe = feature_name.replace(" ", "_").replace(".", "_")
                mlflow.log_metric(f"psi_{safe}", result.psi)
                mlflow.log_metric(f"ks_{safe}", result.ks_stat)
                mlflow.log_metric(f"js_{safe}", result.js_distance)
                mlflow.log_metric(f"kl_{safe}", result.kl_divergence)
                if result.wasserstein_distance is not None:
                    mlflow.log_metric(f"wasserstein_{safe}", result.wasserstein_distance)

            # Aggregate scores
            mlflow.log_metric("aggregate_drift_index", report.aggregate_psi)
            mlflow.log_metric("max_ks_statistic", report.max_ks_stat)
            mlflow.log_metric("aggregate_js_distance", report.aggregate_js_distance)
            mlflow.log_metric("num_production_samples", report.num_production_samples)
            mlflow.log_metric("null_rate_delta", report.null_rate_delta)
            mlflow.log_metric("prediction_drift_score", report.prediction_drift_score)

            if report.performance_proxy_auc is not None:
                mlflow.log_metric("performance_proxy_auc", report.performance_proxy_auc)
            if report.performance_proxy_ci_lower is not None:
                mlflow.log_metric(
                    "performance_proxy_ci_lower", report.performance_proxy_ci_lower
                )
            if report.performance_proxy_ci_upper is not None:
                mlflow.log_metric(
                    "performance_proxy_ci_upper", report.performance_proxy_ci_upper
                )

            # Store full report as JSON artifact
            mlflow.log_dict(
                report.model_dump(mode="json"),
                "drift_report.json",
            )

            run_id = run.info.run_id
            logger.info(
                "Drift report logged to MLflow: run_id=%s model_id=%s psi=%.4f",
                run_id, report.model_id, report.aggregate_psi,
            )
            return run_id

    except Exception as exc:
        logger.exception("Failed to log drift report to MLflow: %s", exc)
        return None


def log_drift_report_to_postgres(report: DriftReport) -> bool:
    """Persist a DriftReport to the PostgreSQL drift_records table.

    Used for dashboard queries and cooldown checks.

    Args:
        report: DriftReport to persist.

    Returns:
        True if write succeeded, False otherwise.
    """
    try:
        from sqlalchemy import create_engine, text
        from config import get_settings

        engine = create_engine(get_settings().db.url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO drift_records (
                        model_id, model_version, window_start, window_end,
                        aggregate_psi, max_ks_stat, js_distance,
                        performance_proxy, threshold_breached, retrain_triggered,
                        drift_type, mlflow_run_id
                    ) VALUES (
                        :model_id, :model_version, :window_start, :window_end,
                        :aggregate_psi, :max_ks_stat, :js_distance,
                        :performance_proxy, :threshold_breached, :retrain_triggered,
                        :drift_type, :mlflow_run_id
                    )
                    """
                ),
                {
                    "model_id": report.model_id,
                    "model_version": report.model_version,
                    "window_start": report.window_start,
                    "window_end": report.window_end,
                    "aggregate_psi": report.aggregate_psi,
                    "max_ks_stat": report.max_ks_stat,
                    "js_distance": report.aggregate_js_distance,
                    "performance_proxy": report.performance_proxy_auc,
                    "threshold_breached": report.threshold_breached,
                    "retrain_triggered": report.retrain_recommended,
                    "drift_type": report.drift_type.value,
                    "mlflow_run_id": report.mlflow_run_id,
                },
            )
        return True

    except Exception as exc:
        logger.exception("Failed to persist drift record to PostgreSQL: %s", exc)
        return False


def get_drift_history(
    model_id: str,
    lookback_days: int = 30,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Fetch drift history from PostgreSQL for a given model.

    Args:
        model_id: The model to query.
        lookback_days: How many days back to retrieve.
        limit: Maximum number of records.

    Returns:
        List of drift record dicts, ordered by created_at descending.
    """
    try:
        import pandas as pd
        from sqlalchemy import create_engine, text
        from config import get_settings

        engine = create_engine(get_settings().db.url)
        query = text(
            """
            SELECT model_id, model_version, window_start, window_end,
                   aggregate_psi, max_ks_stat, js_distance, performance_proxy,
                   threshold_breached, retrain_triggered, drift_type, mlflow_run_id,
                   created_at
            FROM drift_records
            WHERE model_id = :model_id
              AND created_at >= NOW() - INTERVAL ':days days'
            ORDER BY created_at DESC
            LIMIT :limit
            """
        )
        df = pd.read_sql(
            query, con=engine,
            params={"model_id": model_id, "days": lookback_days, "limit": limit},
        )
        return df.to_dict("records")

    except Exception as exc:
        logger.exception("Failed to fetch drift history for %s: %s", model_id, exc)
        return []
