"""
flows/drift_monitoring_flow.py

Metaflow DriftMonitoringFlow — the central orchestration loop.

Scheduled every 6 hours (via Argo/Airflow cron), this flow:
1. Fetches all Production models from the MLflow registry
2. Dispatches parallel Ray drift checks (fan-out across ModelMonitorActors)
3. Evaluates breach thresholds
4. Triggers RetrainingFlow for any model that fails thresholds
5. Logs a monitoring cycle summary to MLflow

Run locally:
    python flows/drift_monitoring_flow.py run

Run with a specific model:
    python flows/drift_monitoring_flow.py run --model_id fraud_model
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional

# Ensure project root is on the path when running via metaflow CLI
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from metaflow import FlowSpec, Parameter, catch, retry, schedule, step
except ImportError as exc:
    raise ImportError("metaflow is required: pip install metaflow") from exc

from config import configure_logging, get_settings
from models import DriftReport, MonitorConfig

configure_logging()
logger = logging.getLogger(__name__)


def _get_production_models(model_id_filter: Optional[str] = None) -> list[dict]:
    """Query the MLflow Model Registry for all Production-stage models.

    Args:
        model_id_filter: If set, return only this model_id.

    Returns:
        List of dicts with keys: model_id, model_version, config.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    client = MlflowClient()

    models = []
    for rm in client.search_registered_models():
        if model_id_filter and rm.name != model_id_filter:
            continue

        for mv in client.get_latest_versions(rm.name, stages=["Production"]):
            models.append(
                {
                    "model_id": rm.name,
                    "model_version": mv.version,
                    "config": MonitorConfig(
                        model_id=rm.name,
                        model_version=mv.version,
                    ).model_dump(),
                }
            )

    logger.info("Found %d production models for monitoring", len(models))
    return models


def _is_in_cooldown(model_id: str, cooldown_hours: int) -> bool:
    """Check whether the model is in a retraining cooldown period.

    Args:
        model_id: Model identifier.
        cooldown_hours: Cooldown period in hours.

    Returns:
        True if still in cooldown, False if retraining is allowed.
    """
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(get_settings().db.url)
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT last_retrain_at FROM retraining_cooldown WHERE model_id = :model_id"
                ),
                {"model_id": model_id},
            ).fetchone()

        if row is None:
            return False

        from datetime import timedelta
        elapsed = datetime.utcnow() - row[0].replace(tzinfo=None)
        return elapsed.total_seconds() < cooldown_hours * 3600

    except Exception as exc:
        logger.warning("Cooldown check failed for %s: %s", model_id, exc)
        return False


def _run_parallel_drift_checks(models: list[dict], window_days: int = 7) -> list[DriftReport]:
    """Fan out drift checks to Ray ModelMonitorActors for all models simultaneously.

    Args:
        models: List of model dicts from _get_production_models().
        window_days: Monitoring window in days.

    Returns:
        List of DriftReport objects, one per model.
    """
    import ray
    from monitoring.actors.model_monitor_actor import ModelMonitorActor
    from ingestion.kafka_consumer import PredictionConsumer

    settings = get_settings()

    if not ray.is_initialized():
        try:
            ray.init(address=settings.ray.head_address, ignore_reinit_error=True)
        except Exception:
            ray.init(ignore_reinit_error=True)  # Local fallback

    consumer = PredictionConsumer(
        topic_pattern=f"{settings.kafka.topic_prefix}.*"
    )

    actor_futures = []
    for model_def in models:
        model_id = model_def["model_id"]
        config = MonitorConfig(**model_def["config"])

        try:
            # Attempt to get a named actor (reuse if running)
            try:
                actor = ray.get_actor(f"monitor_{model_id}")
            except ValueError:
                actor = ModelMonitorActor.options(
                    name=f"monitor_{model_id}",
                    lifetime="detached",
                    max_restarts=3,
                ).remote(model_id, config)

            production_data = consumer.fetch_production_window(
                model_id=model_id,
                window_days=window_days,
            )

            future = actor.run_monitoring_cycle.remote(production_data, window_days)
            actor_futures.append((model_id, future))

        except Exception as exc:
            logger.exception("Failed to dispatch monitoring for %s: %s", model_id, exc)

    reports = []
    for model_id, future in actor_futures:
        try:
            report: DriftReport = ray.get(future, timeout=300)  # 5 min timeout per model
            reports.append(report)
        except Exception as exc:
            logger.exception("Monitoring check failed for %s: %s", model_id, exc)

    logger.info(
        "Drift checks complete: %d/%d models reported",
        len(reports), len(models),
    )
    return reports


def _trigger_retraining(model_id: str) -> None:
    """Launch the RetrainingFlow as a subprocess for the given model.

    Uses Metaflow's run API so each retraining run is fully versioned.

    Args:
        model_id: The model to retrain.
    """
    import subprocess

    logger.info("Triggering retraining for model_id=%s", model_id)
    flow_path = os.path.join(os.path.dirname(__file__), "retraining_flow.py")
    cmd = [
        sys.executable, flow_path, "run",
        "--model_id", model_id,
        "--trigger", "drift_monitoring_flow",
    ]

    try:
        subprocess.Popen(cmd, cwd=os.path.dirname(os.path.dirname(__file__)))
        logger.info("RetrainingFlow launched for model_id=%s", model_id)
    except Exception as exc:
        logger.exception("Failed to launch RetrainingFlow for %s: %s", model_id, exc)


def _log_cycle_summary(reports: list[DriftReport]) -> None:
    """Log monitoring cycle summary to MLflow.

    Args:
        reports: All DriftReport objects from this cycle.
    """
    try:
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(settings.mlflow.experiment_drift)

        with mlflow.start_run(
            run_name=f"cycle_summary_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
            tags={"run_type": "cycle_summary"},
        ):
            mlflow.log_metric("models_checked", len(reports))
            mlflow.log_metric(
                "models_breached",
                sum(1 for r in reports if r.threshold_breached),
            )
            mlflow.log_metric(
                "models_retrain_triggered",
                sum(1 for r in reports if r.retrain_recommended),
            )
            mlflow.log_dict(
                {
                    r.model_id: {
                        "aggregate_psi": r.aggregate_psi,
                        "max_ks": r.max_ks_stat,
                        "severity": r.severity.value,
                        "threshold_breached": r.threshold_breached,
                    }
                    for r in reports
                },
                "cycle_summary.json",
            )
    except Exception as exc:
        logger.warning("Could not log cycle summary to MLflow: %s", exc)


# =============================================================================
# Metaflow Flow Definition
# =============================================================================


class DriftMonitoringFlow(FlowSpec):
    """Metaflow flow for continuous drift monitoring across the model fleet.

    Scheduled every 6 hours. Queries the MLflow model registry, fans out
    drift checks to Ray actors, evaluates thresholds, and triggers retraining
    for any model that breaches its configured limits.
    """

    model_id = Parameter(
        "model_id",
        help="Restrict monitoring to a single model_id (optional).",
        default=None,
        required=False,
    )

    window_days = Parameter(
        "window_days",
        help="Production monitoring window in days.",
        default=7,
        type=int,
    )

    dry_run = Parameter(
        "dry_run",
        help="If True, evaluate thresholds but do not trigger retraining.",
        default=False,
        is_flag=True,
    )

    @step
    def start(self) -> None:
        """Fetch all Production-stage models from the MLflow registry."""
        logger.info(
            "DriftMonitoringFlow started: model_id=%s window_days=%d dry_run=%s",
            self.model_id, self.window_days, self.dry_run,
        )
        self.active_models = _get_production_models(
            model_id_filter=self.model_id or None
        )
        if not self.active_models:
            logger.warning("No production models found. Nothing to monitor.")
        self.next(self.run_ray_drift_checks)

    @retry(times=2)
    @step
    def run_ray_drift_checks(self) -> None:
        """Fan out drift checks to Ray ModelMonitorActors for all models."""
        if not self.active_models:
            self.drift_reports = []
            self.next(self.evaluate_thresholds)
            return

        self.drift_reports = _run_parallel_drift_checks(
            models=self.active_models,
            window_days=self.window_days,
        )
        self.next(self.evaluate_thresholds)

    @step
    def evaluate_thresholds(self) -> None:
        """Evaluate all DriftReports against thresholds and build retrain queue."""
        self.retrain_queue: list[DriftReport] = []

        for report in self.drift_reports:
            config_dict = next(
                (m["config"] for m in self.active_models if m["model_id"] == report.model_id),
                {},
            )
            cooldown_hours = config_dict.get("cooldown_hours", 24)

            if report.threshold_breached and not _is_in_cooldown(
                report.model_id, cooldown_hours
            ):
                self.retrain_queue.append(report)
                logger.info(
                    "Model %s added to retrain queue: psi=%.4f severity=%s",
                    report.model_id, report.aggregate_psi, report.severity.value,
                )
            else:
                logger.info(
                    "Model %s OK or in cooldown: psi=%.4f severity=%s",
                    report.model_id, report.aggregate_psi, report.severity.value,
                )

        logger.info(
            "Threshold evaluation complete: %d/%d models require retraining",
            len(self.retrain_queue), len(self.drift_reports),
        )

        if self.retrain_queue:
            self.next(self.trigger_retraining, foreach="retrain_queue")
        else:
            self.next(self.no_action)

    @catch(var="retraining_error")
    @step
    def trigger_retraining(self) -> None:
        """Trigger the RetrainingFlow for a single model that breached thresholds.

        This step runs once per model in the retrain_queue (foreach).
        """
        report: DriftReport = self.input  # type: ignore[assignment]
        model_id = report.model_id

        if self.dry_run:
            logger.info("[DRY RUN] Would trigger retraining for model_id=%s", model_id)
        else:
            _trigger_retraining(model_id)

        self.triggered_model = model_id
        self.next(self.join)

    @step
    def no_action(self) -> None:
        """Handle the case where no models need retraining."""
        logger.info("No retraining required this cycle.")
        self.triggered_models = []
        self.next(self.summarise)

    @step
    def join(self, inputs: Any) -> None:  # type: ignore[override]
        """Collect results from all parallel trigger_retraining branches."""
        self.triggered_models = [i.triggered_model for i in inputs]
        self.next(self.summarise)

    @step
    def summarise(self) -> None:
        """Log the monitoring cycle summary to MLflow and complete."""
        _log_cycle_summary(self.drift_reports)
        logger.info(
            "DriftMonitoringFlow complete: checked=%d breached=%d triggered=%d",
            len(self.drift_reports),
            len(self.retrain_queue) if hasattr(self, "retrain_queue") else 0,
            len(self.triggered_models),
        )
        self.next(self.end)

    @step
    def end(self) -> None:
        """Final step — Metaflow requires an end step."""
        pass


if __name__ == "__main__":
    DriftMonitoringFlow()
