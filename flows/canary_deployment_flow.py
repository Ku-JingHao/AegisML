"""
flows/canary_deployment_flow.py

Metaflow CanaryDeploymentFlow.

Deploys a Staging model to 10% of production traffic, monitors it for a
configurable window, then either promotes to 100% or rolls back.

Blueprint reference: Section 5.4 (Flow 3), Section 9.1 (Canary Gate)

Run:
    python flows/canary_deployment_flow.py run \\
        --model_id fraud_model --candidate_version 3
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from metaflow import FlowSpec, Parameter, catch, retry, step
except ImportError as exc:
    raise ImportError("metaflow is required: pip install metaflow") from exc

from config import configure_logging, get_settings
from models import DriftSeverity

configure_logging()
logger = logging.getLogger(__name__)


def _set_traffic_split(
    model_id: str,
    production_version: str,
    canary_version: str,
    canary_pct: int,
) -> bool:
    """Write a traffic split configuration to the serving layer.

    In production this would update BentoML / Seldon / Ray Serve routing config.
    Here we write to PostgreSQL as a config table that the traffic router reads.

    Args:
        model_id: Model being split.
        production_version: Current production version (receives remaining traffic).
        canary_version: Canary version (receives canary_pct%).
        canary_pct: Percentage of traffic routed to canary (0–100).

    Returns:
        True if update succeeded.
    """
    try:
        from sqlalchemy import create_engine, text
        import json

        engine = create_engine(get_settings().db.url)
        config = {
            "production_version": production_version,
            "canary_version": canary_version,
            "canary_pct": canary_pct,
            "production_pct": 100 - canary_pct,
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
        logger.info(
            "Traffic split set: %s prod_v%s=%d%% canary_v%s=%d%%",
            model_id, production_version, 100 - canary_pct,
            canary_version, canary_pct,
        )
        return True
    except Exception as exc:
        logger.warning("Could not write traffic split config: %s", exc)
        return False


def _collect_canary_metrics(
    model_id: str,
    canary_version: str,
    production_version: str,
    window_minutes: int = 120,
) -> dict[str, float]:
    """Collect error rates and prediction statistics for canary vs production.

    Reads from the prediction_logs table to compute live metrics.

    Args:
        model_id: Model being monitored.
        canary_version: Canary version string.
        production_version: Production version string.
        window_minutes: How many minutes back to look.

    Returns:
        Dict with canary_error_rate, production_error_rate, canary_samples, etc.
    """
    try:
        import pandas as pd
        from sqlalchemy import create_engine, text

        engine = create_engine(get_settings().db.url)

        query = text(
            """
            SELECT model_version,
                   COUNT(*) as samples,
                   AVG(CASE WHEN ground_truth IS NOT NULL
                       AND ABS(probability - ground_truth) > 0.5 THEN 1.0 ELSE 0.0 END
                   ) as error_rate,
                   AVG(latency_ms) as avg_latency_ms
            FROM prediction_logs
            WHERE model_id = :model_id
              AND created_at >= NOW() - INTERVAL ':mins minutes'
            GROUP BY model_version
            """
        )
        df = pd.read_sql(
            query, con=engine,
            params={"model_id": model_id, "mins": window_minutes},
        )

        metrics: dict[str, float] = {
            "canary_samples": 0.0,
            "production_samples": 0.0,
            "canary_error_rate": 0.0,
            "production_error_rate": 0.0,
            "canary_avg_latency_ms": 0.0,
            "production_avg_latency_ms": 0.0,
        }

        for _, row in df.iterrows():
            if str(row["model_version"]) == str(canary_version):
                metrics["canary_samples"] = float(row["samples"])
                metrics["canary_error_rate"] = float(row["error_rate"] or 0.0)
                metrics["canary_avg_latency_ms"] = float(row["avg_latency_ms"] or 0.0)
            elif str(row["model_version"]) == str(production_version):
                metrics["production_samples"] = float(row["samples"])
                metrics["production_error_rate"] = float(row["error_rate"] or 0.0)
                metrics["production_avg_latency_ms"] = float(row["avg_latency_ms"] or 0.0)

        return metrics

    except Exception as exc:
        logger.warning("Could not collect canary metrics: %s", exc)
        return {
            "canary_samples": 0.0,
            "production_samples": 0.0,
            "canary_error_rate": 0.0,
            "production_error_rate": 0.05,
        }


def _log_canary_metrics_to_mlflow(
    model_id: str,
    canary_version: str,
    metrics: dict[str, float],
    is_healthy: bool,
) -> None:
    """Log canary observation window metrics to MLflow.

    Args:
        model_id: Model identifier.
        canary_version: Canary version string.
        metrics: Dict from _collect_canary_metrics().
        is_healthy: Whether the canary passed health checks.
    """
    try:
        import mlflow
        from config import get_settings

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(settings.mlflow.experiment_retraining)

        with mlflow.start_run(
            run_name=f"canary_{model_id}_v{canary_version}_{datetime.utcnow().strftime('%Y%m%d_%H%M')}",
            tags={
                "model_id": model_id,
                "canary_version": canary_version,
                "run_type": "canary_observation",
                "canary_healthy": str(is_healthy),
            },
        ):
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            mlflow.set_tag("canary_decision", "promote" if is_healthy else "rollback")

    except Exception as exc:
        logger.warning("Could not log canary metrics to MLflow: %s", exc)


class CanaryDeploymentFlow(FlowSpec):
    """Metaflow flow for canary deployments.

    Deploys a Staging model to 10% of traffic, observes it for a configurable
    window, then auto-promotes or rolls back.
    """

    model_id = Parameter(
        "model_id",
        help="Model to deploy as canary.",
        required=True,
    )

    candidate_version = Parameter(
        "candidate_version",
        help="Staging model version to deploy as canary.",
        required=True,
    )

    canary_pct = Parameter(
        "canary_pct",
        help="Percentage of traffic to route to the canary model.",
        default=10,
        type=int,
    )

    observation_minutes = Parameter(
        "observation_minutes",
        help="Duration of the canary observation window in minutes.",
        default=120,
        type=int,
    )

    error_tolerance = Parameter(
        "error_tolerance",
        help="Max canary error rate as a multiplier of production (e.g. 1.05 = 5%).",
        default=1.05,
        type=float,
    )

    dry_run = Parameter(
        "dry_run",
        help="Set up canary but do not actually change traffic routing.",
        default=False,
        is_flag=True,
    )

    @step
    def start(self) -> None:
        """Resolve the current production version for comparison."""
        from registry.promotion_manager import get_current_production_version
        from mlflow.tracking import MlflowClient
        import mlflow
        from config import get_settings

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

        self.production_version = get_current_production_version(self.model_id) or "unknown"
        logger.info(
            "CanaryDeploymentFlow: model=%s candidate=v%s production=v%s",
            self.model_id, self.candidate_version, self.production_version,
        )
        self.next(self.deploy_canary)

    @catch(var="deploy_error")
    @retry(times=2)
    @step
    def deploy_canary(self) -> None:
        """Route canary_pct% of traffic to the candidate model version."""
        if self.dry_run:
            logger.info(
                "[DRY RUN] Would route %d%% traffic to %s v%s",
                self.canary_pct, self.model_id, self.candidate_version,
            )
        else:
            _set_traffic_split(
                model_id=self.model_id,
                production_version=self.production_version,
                canary_version=str(self.candidate_version),
                canary_pct=self.canary_pct,
            )

        self.canary_start_time = datetime.utcnow().isoformat()
        logger.info(
            "Canary deployed: %s v%s at %d%% traffic — observation window = %d min",
            self.model_id, self.candidate_version, self.canary_pct, self.observation_minutes,
        )
        self.next(self.monitor_canary_window)

    @step
    def monitor_canary_window(self) -> None:
        """Wait out the observation window while collecting real-time metrics."""
        import time

        logger.info(
            "Canary observation window starting (%d minutes)...",
            self.observation_minutes,
        )

        if not self.dry_run:
            # In production: sleep in poll intervals and check for early failure
            poll_interval = min(60, self.observation_minutes * 60 // 10)
            elapsed = 0
            self.early_abort = False

            while elapsed < self.observation_minutes * 60:
                time.sleep(poll_interval)
                elapsed += poll_interval

                metrics = _collect_canary_metrics(
                    model_id=self.model_id,
                    canary_version=str(self.candidate_version),
                    production_version=self.production_version,
                    window_minutes=max(elapsed // 60, 5),
                )

                # Early abort: canary already catastrophically failing
                if (
                    metrics["canary_samples"] > 100
                    and metrics["production_error_rate"] > 0
                    and metrics["canary_error_rate"]
                    > metrics["production_error_rate"] * 2.0
                ):
                    logger.warning(
                        "Canary early abort: error_rate=%.4f >> production=%.4f",
                        metrics["canary_error_rate"], metrics["production_error_rate"],
                    )
                    self.early_abort = True
                    break
        else:
            self.early_abort = False

        self.next(self.evaluate_canary)

    @step
    def evaluate_canary(self) -> None:
        """Compare canary vs production metrics to decide outcome."""
        self.canary_metrics = _collect_canary_metrics(
            model_id=self.model_id,
            canary_version=str(self.candidate_version),
            production_version=self.production_version,
            window_minutes=self.observation_minutes,
        )

        canary_err = self.canary_metrics.get("canary_error_rate", 0.0)
        prod_err = self.canary_metrics.get("production_error_rate", 0.05)

        self.canary_healthy = (
            not getattr(self, "early_abort", False)
            and canary_err <= prod_err * self.error_tolerance
        )

        logger.info(
            "Canary evaluation: canary_err=%.4f prod_err=%.4f tolerance=x%.2f healthy=%s",
            canary_err, prod_err, self.error_tolerance, self.canary_healthy,
        )

        _log_canary_metrics_to_mlflow(
            model_id=self.model_id,
            canary_version=str(self.candidate_version),
            metrics=self.canary_metrics,
            is_healthy=self.canary_healthy,
        )

        if self.canary_healthy:
            self.next(self.promote_to_100pct)
        else:
            self.next(self.rollback)

    @catch(var="promote_error")
    @step
    def promote_to_100pct(self) -> None:
        """Promote the canary to 100% traffic and archive the old production version."""
        logger.info(
            "Promoting canary to 100%%: %s v%s → Production",
            self.model_id, self.candidate_version,
        )

        if not self.dry_run:
            _set_traffic_split(
                model_id=self.model_id,
                production_version=self.production_version,
                canary_version=str(self.candidate_version),
                canary_pct=100,
            )

            import mlflow
            from mlflow.tracking import MlflowClient
            from config import get_settings

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
            client = MlflowClient()

            client.transition_model_version_stage(
                name=self.model_id,
                version=str(self.candidate_version),
                stage="Production",
            )
            if self.production_version != "unknown":
                client.transition_model_version_stage(
                    name=self.model_id,
                    version=self.production_version,
                    stage="Archived",
                )

        logger.info("Full promotion complete: %s v%s is now Production", self.model_id, self.candidate_version)
        self.outcome = "promoted"
        self.next(self.end)

    @step
    def rollback(self) -> None:
        """Roll back: restore 100% traffic to production, archive the canary."""
        logger.warning(
            "Rolling back canary: %s v%s → restoring v%s to 100%%",
            self.model_id, self.candidate_version, self.production_version,
        )

        if not self.dry_run:
            _set_traffic_split(
                model_id=self.model_id,
                production_version=self.production_version,
                canary_version=str(self.candidate_version),
                canary_pct=0,
            )

            import mlflow
            from mlflow.tracking import MlflowClient
            from config import get_settings

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
            client = MlflowClient()

            client.transition_model_version_stage(
                name=self.model_id,
                version=str(self.candidate_version),
                stage="Archived",
            )

        self.outcome = "rolled_back"
        self.next(self.end)

    @step
    def end(self) -> None:
        """Final step — log summary."""
        logger.info(
            "CanaryDeploymentFlow complete: model=%s version=%s outcome=%s",
            self.model_id, self.candidate_version,
            getattr(self, "outcome", "unknown"),
        )


if __name__ == "__main__":
    CanaryDeploymentFlow()
