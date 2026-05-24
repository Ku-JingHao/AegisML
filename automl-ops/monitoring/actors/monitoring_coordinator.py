"""
monitoring/actors/monitoring_coordinator.py

MonitoringCoordinator — top-level Ray actor that orchestrates the fleet.

Responsibilities:
- Maintain the registry of ModelMonitorActors (one per deployed model)
- Schedule and dispatch monitoring cycles
- Aggregate results and expose fleet health state
- Handle actor failures with automatic restart
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import ray

from config import get_settings
from models import DriftReport, DriftSeverity, MonitorConfig
from monitoring.actors.model_monitor_actor import ModelMonitorActor

logger = logging.getLogger(__name__)


@ray.remote
class MonitoringCoordinator:
    """Fleet-level monitoring coordinator actor.

    One instance per Ray cluster. Manages all ModelMonitorActors and provides
    a single interface for triggering and collecting fleet-wide monitoring cycles.

    Attributes:
        actors: Dict mapping model_id → ModelMonitorActor remote handle.
        last_cycle_reports: Most recent DriftReport for each model.
    """

    def __init__(self) -> None:
        """Initialise the coordinator with an empty actor registry."""
        self._settings = get_settings()
        self.actors: dict[str, Any] = {}
        self.last_cycle_reports: dict[str, DriftReport] = {}
        self._logger = logging.getLogger("MonitoringCoordinator")
        self._logger.info("MonitoringCoordinator initialised")

    def register_model(self, model_id: str, config: MonitorConfig) -> None:
        """Register a new model and spawn (or reuse) its ModelMonitorActor.

        If an actor for this model_id already exists, the config is updated.

        Args:
            model_id: Unique model identifier.
            config: MonitorConfig with thresholds and policies.
        """
        actor_name = f"monitor_{model_id}"

        try:
            # Try to reuse an existing detached actor
            existing = ray.get_actor(actor_name)
            ray.get(existing.update_config.remote(config))
            self.actors[model_id] = existing
            self._logger.info("Re-registered existing actor for model_id=%s", model_id)

        except ValueError:
            # No existing actor — create a new one
            actor = ModelMonitorActor.options(
                name=actor_name,
                lifetime="detached",
                max_restarts=5,
                max_task_retries=3,
            ).remote(model_id, config)
            self.actors[model_id] = actor
            self._logger.info("Registered new ModelMonitorActor for model_id=%s", model_id)

    def deregister_model(self, model_id: str) -> None:
        """Remove a model from monitoring (e.g. when it is archived).

        Args:
            model_id: Model to remove.
        """
        if model_id in self.actors:
            del self.actors[model_id]
            self._logger.info("Deregistered model_id=%s from monitoring", model_id)

    def run_fleet_monitoring_cycle(
        self,
        production_data_map: dict[str, Any],
        window_days: int = 7,
    ) -> list[DriftReport]:
        """Run a monitoring cycle for all registered models in parallel.

        Fan-out: all ModelMonitorActors are invoked simultaneously via Ray futures.
        Fan-in: ray.get() collects all results.

        Args:
            production_data_map: Dict mapping model_id → pd.DataFrame of production data.
            window_days: Monitoring window in days.

        Returns:
            List of DriftReport objects, one per model checked.
        """
        if not self.actors:
            self._logger.warning("No models registered for monitoring")
            return []

        # Fan-out: dispatch all actors in parallel
        futures: list[tuple[str, Any]] = []
        for model_id, actor in self.actors.items():
            prod_data = production_data_map.get(model_id)
            if prod_data is None:
                import pandas as pd
                prod_data = pd.DataFrame()

            future = actor.run_monitoring_cycle.remote(prod_data, window_days)
            futures.append((model_id, future))

        self._logger.info(
            "Dispatched monitoring to %d actors (parallel fan-out)", len(futures)
        )

        # Fan-in: collect results with per-actor timeout
        reports: list[DriftReport] = []
        failed: list[str] = []

        for model_id, future in futures:
            try:
                report: DriftReport = ray.get(future, timeout=300)
                reports.append(report)
                self.last_cycle_reports[model_id] = report
            except ray.exceptions.GetTimeoutError:
                self._logger.error("Monitoring timed out for model_id=%s", model_id)
                failed.append(model_id)
            except Exception as exc:
                self._logger.exception(
                    "Monitoring failed for model_id=%s: %s", model_id, exc
                )
                failed.append(model_id)

        self._logger.info(
            "Fleet monitoring cycle complete: %d succeeded, %d failed",
            len(reports), len(failed),
        )

        return reports

    def get_fleet_health(self) -> dict[str, Any]:
        """Return a snapshot of fleet health based on the last monitoring cycle.

        Returns:
            Dict containing per-model severity, aggregate metrics, and counts.
        """
        total = len(self.last_cycle_reports)
        critical = sum(
            1 for r in self.last_cycle_reports.values()
            if r.severity == DriftSeverity.CRITICAL
        )
        warn = sum(
            1 for r in self.last_cycle_reports.values()
            if r.severity == DriftSeverity.WARN
        )
        ok = total - critical - warn

        return {
            "total_models": total,
            "ok": ok,
            "warn": warn,
            "critical": critical,
            "registered_actors": len(self.actors),
            "last_updated": datetime.utcnow().isoformat(),
            "models": {
                model_id: {
                    "severity": r.severity.value,
                    "aggregate_psi": r.aggregate_psi,
                    "max_ks": r.max_ks_stat,
                    "threshold_breached": r.threshold_breached,
                    "timestamp": r.timestamp.isoformat(),
                }
                for model_id, r in self.last_cycle_reports.items()
            },
        }

    def get_actor_status(self, model_id: str) -> Optional[dict[str, Any]]:
        """Return health information for a specific model's actor.

        Args:
            model_id: Model to query.

        Returns:
            Dict from ModelMonitorActor.get_status(), or None if not found.
        """
        if model_id not in self.actors:
            return None
        try:
            return ray.get(self.actors[model_id].get_status.remote(), timeout=10)
        except Exception as exc:
            self._logger.warning("Failed to get status for %s: %s", model_id, exc)
            return None

    def reload_baseline(self, model_id: str) -> bool:
        """Force a baseline reload for a specific model (called post-retraining).

        Args:
            model_id: Model whose baseline should be reloaded.

        Returns:
            True if reload succeeded, False otherwise.
        """
        if model_id not in self.actors:
            self._logger.warning("Cannot reload baseline: %s not registered", model_id)
            return False
        try:
            return bool(ray.get(self.actors[model_id].reload_baseline.remote(), timeout=60))
        except Exception as exc:
            self._logger.exception("Baseline reload failed for %s: %s", model_id, exc)
            return False

    def list_registered_models(self) -> list[str]:
        """Return the list of registered model IDs.

        Returns:
            Sorted list of model_id strings.
        """
        return sorted(self.actors.keys())
