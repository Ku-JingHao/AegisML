"""
monitoring/actors/model_monitor_actor.py

Ray actor for stateful, per-model drift monitoring.

One ModelMonitorActor is instantiated per deployed model. It is long-lived,
reused across monitoring cycles, and maintains a cached baseline to avoid
repeated MLflow round-trips.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    import ray
except ImportError as exc:
    raise ImportError("ray is required: pip install 'ray[serve]'") from exc

from config import get_settings
from models import (
    BaselineStats,
    DriftReport,
    DriftSeverity,
    DriftType,
    FeatureDriftResult,
    MonitorConfig,
)
from monitoring.metrics.drift_metrics import (
    compute_aggregate_drift_index,
    compute_chi2,
    compute_js_distance,
    compute_kl_divergence,
    compute_ks,
    compute_psi,
    compute_wasserstein,
)
from registry.baseline_logger import load_baseline_from_mlflow

logger = logging.getLogger(__name__)


@ray.remote
class ModelMonitorActor:
    """Stateful Ray actor responsible for monitoring a single deployed model.

    One actor per model_id. Actors are long-lived and reused across monitoring
    cycles. The baseline is loaded once from MLflow and cached in-process.

    Attributes:
        model_id: Unique identifier for the monitored model.
        config: Monitoring configuration (thresholds, windows, etc.).
        baseline: Cached training-time baseline statistics.
    """

    def __init__(self, model_id: str, config: MonitorConfig) -> None:
        """Initialise the actor and load the baseline from MLflow.

        Args:
            model_id: The model to monitor.
            config: MonitorConfig with thresholds and policies.
        """
        self.model_id = model_id
        self.config = config
        self._settings = get_settings()
        self._logger = logging.getLogger(f"ModelMonitorActor.{model_id}")

        # Configure MLflow endpoint
        import mlflow
        mlflow.set_tracking_uri(self._settings.mlflow.tracking_uri)
        self._mlflow = mlflow

        # Load baseline — cached for the actor's lifetime
        self.baseline: Optional[BaselineStats] = self._load_baseline()

        if self.baseline is None:
            self._logger.warning(
                "No baseline found for model_id=%s. Monitoring will be skipped until "
                "a baseline is registered via baseline_logger.log_baseline_to_mlflow().",
                model_id,
            )

    def _load_baseline(self) -> Optional[BaselineStats]:
        """Load pre-computed training baseline from MLflow artifacts."""
        try:
            baseline = load_baseline_from_mlflow(
                model_id=self.model_id,
                model_version=self.config.model_version,
            )
            if baseline:
                self._logger.info(
                    "Baseline loaded for model_id=%s version=%s num_features=%d",
                    self.model_id,
                    baseline.model_version,
                    baseline.num_features,
                )
            return baseline
        except Exception as exc:
            self._logger.exception("Failed to load baseline for %s: %s", self.model_id, exc)
            return None

    def reload_baseline(self) -> bool:
        """Force-reload the baseline from MLflow (use after retraining).

        Returns:
            True if reload succeeded, False otherwise.
        """
        self.baseline = self._load_baseline()
        return self.baseline is not None

    def update_config(self, config: MonitorConfig) -> None:
        """Update the monitoring configuration for this actor.

        Args:
            config: New MonitorConfig to apply.
        """
        self.config = config
        self._logger.info("Config updated for model_id=%s", self.model_id)

    def run_monitoring_cycle(
        self,
        production_data: pd.DataFrame,
        window_days: int = 7,
    ) -> DriftReport:
        """Execute a full drift monitoring cycle and return a structured report.

        Steps:
        1. Validate that baseline exists
        2. Compute per-feature drift metrics
        3. Compute aggregate drift index
        4. Evaluate against thresholds
        5. Log results to MLflow
        6. Return DriftReport

        Args:
            production_data: DataFrame of recent production predictions/features.
            window_days: Number of days the production window covers.

        Returns:
            DriftReport containing all computed metrics and the retrain decision.
        """
        now = datetime.utcnow()
        window_start = now - timedelta(days=window_days)

        if self.baseline is None:
            self._logger.error("Cannot run monitoring cycle: no baseline loaded for %s", self.model_id)
            return self._empty_report(window_start, now, len(production_data))

        if production_data.empty:
            self._logger.warning("Empty production data for %s — skipping cycle", self.model_id)
            return self._empty_report(window_start, now, 0)

        try:
            feature_drift = self._compute_drift(production_data)
            aggregate_psi = compute_aggregate_drift_index(
                {name: r.psi for name, r in feature_drift.items()}
            )
            max_ks = max((r.ks_stat for r in feature_drift.values()), default=0.0)
            aggregate_js = float(
                np.mean([r.js_distance for r in feature_drift.values()])
                if feature_drift else 0.0
            )

            severity, threshold_breached = self._evaluate_thresholds(aggregate_psi, max_ks)
            drift_type = self._classify_drift(feature_drift, aggregate_psi)

            run_id = self._log_to_mlflow(
                feature_drift=feature_drift,
                aggregate_psi=aggregate_psi,
                max_ks=max_ks,
                severity=severity,
                threshold_breached=threshold_breached,
                drift_type=drift_type,
                window_days=window_days,
                num_samples=len(production_data),
            )

            report = DriftReport(
                model_id=self.model_id,
                model_version=self.config.model_version,
                window_start=window_start,
                window_end=now,
                num_production_samples=len(production_data),
                feature_drift=feature_drift,
                aggregate_psi=aggregate_psi,
                max_ks_stat=max_ks,
                aggregate_js_distance=aggregate_js,
                threshold_breached=threshold_breached,
                severity=severity,
                drift_type=drift_type,
                retrain_recommended=threshold_breached,
                mlflow_run_id=run_id,
            )

            self._logger.info(
                "Monitoring cycle complete: model=%s psi=%.4f ks=%.4f breached=%s",
                self.model_id, aggregate_psi, max_ks, threshold_breached,
            )
            return report

        except Exception as exc:
            self._logger.exception("Monitoring cycle failed for %s: %s", self.model_id, exc)
            return self._empty_report(window_start, now, len(production_data))

    def _compute_drift(
        self, production_data: pd.DataFrame
    ) -> dict[str, FeatureDriftResult]:
        """Compute drift metrics for all features in parallel using Ray tasks.

        Args:
            production_data: Production window DataFrame.

        Returns:
            Dict mapping feature name to FeatureDriftResult.
        """
        assert self.baseline is not None

        results: dict[str, FeatureDriftResult] = {}

        for feature_name in self.baseline.feature_names:
            if feature_name not in production_data.columns:
                self._logger.warning("Feature %s not in production data; skipping", feature_name)
                continue

            baseline_stats = self.baseline.feature_stats.get(feature_name, {})
            prod_series = production_data[feature_name].dropna()

            if len(prod_series) == 0:
                continue

            is_categorical = baseline_stats.get("type") == "categorical"

            try:
                result = _compute_feature_drift_local(
                    feature_name=feature_name,
                    production=prod_series.values,
                    baseline_stats=baseline_stats,
                    is_categorical=is_categorical,
                    psi_warn=self.config.psi_warn,
                    psi_critical=self.config.psi_critical,
                )
                results[feature_name] = result
            except Exception as exc:
                self._logger.warning("Failed to compute drift for feature %s: %s", feature_name, exc)

        return results

    def _evaluate_thresholds(
        self, aggregate_psi: float, max_ks: float
    ) -> tuple[DriftSeverity, bool]:
        """Determine severity and whether a threshold breach has occurred.

        Args:
            aggregate_psi: Weighted mean PSI across features.
            max_ks: Maximum KS statistic across features.

        Returns:
            Tuple of (DriftSeverity, threshold_breached_bool).
        """
        if aggregate_psi >= self.config.psi_critical or max_ks >= self.config.ks_critical:
            return DriftSeverity.CRITICAL, True
        if aggregate_psi >= self.config.psi_warn or max_ks >= self.config.ks_warn:
            return DriftSeverity.WARN, False
        return DriftSeverity.OK, False

    def _classify_drift(
        self,
        feature_drift: dict[str, FeatureDriftResult],
        aggregate_psi: float,
    ) -> DriftType:
        """Classify the type of drift detected (heuristic pre-meta-model).

        Args:
            feature_drift: Per-feature drift results.
            aggregate_psi: Aggregate PSI score.

        Returns:
            DriftType enum value.
        """
        if aggregate_psi < self.config.psi_warn:
            return DriftType.NONE

        null_rate_high = any(
            self.baseline.feature_stats.get(f, {}).get("null_rate", 0.0) > 0.10
            for f in feature_drift
        )
        if null_rate_high:
            return DriftType.DATA_QUALITY

        return DriftType.COVARIATE  # Default to covariate until meta-model is available

    def _log_to_mlflow(
        self,
        feature_drift: dict[str, FeatureDriftResult],
        aggregate_psi: float,
        max_ks: float,
        severity: DriftSeverity,
        threshold_breached: bool,
        drift_type: DriftType,
        window_days: int,
        num_samples: int,
    ) -> Optional[str]:
        """Log drift monitoring results to MLflow.

        Args:
            feature_drift: Per-feature drift results.
            aggregate_psi: Aggregate PSI score.
            max_ks: Maximum KS statistic.
            severity: Computed severity level.
            threshold_breached: Whether a critical threshold was crossed.
            drift_type: Classified drift type.
            window_days: Monitoring window in days.
            num_samples: Number of production samples evaluated.

        Returns:
            MLflow run ID string, or None if logging failed.
        """
        try:
            self._mlflow.set_experiment(
                self._settings.mlflow.experiment_drift
            )

            with self._mlflow.start_run(
                run_name=f"drift_{self.model_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                tags={
                    "model_id": self.model_id,
                    "model_version": self.config.model_version,
                    "run_type": "drift_monitoring",
                    "severity": severity.value,
                    "drift_type": drift_type.value,
                    "retrain_triggered": str(threshold_breached),
                    "window_days": str(window_days),
                },
            ) as run:
                # Log per-feature metrics
                for feature_name, result in feature_drift.items():
                    safe = feature_name.replace(" ", "_").replace(".", "_")
                    self._mlflow.log_metric(f"psi_{safe}", result.psi)
                    self._mlflow.log_metric(f"ks_{safe}", result.ks_stat)
                    self._mlflow.log_metric(f"js_{safe}", result.js_distance)
                    self._mlflow.log_metric(f"kl_{safe}", result.kl_divergence)

                # Log aggregate scores
                self._mlflow.log_metric("aggregate_drift_index", aggregate_psi)
                self._mlflow.log_metric("max_ks_statistic", max_ks)
                self._mlflow.log_metric("num_production_samples", num_samples)

                return run.info.run_id

        except Exception as exc:
            self._logger.exception("Failed to log drift results to MLflow: %s", exc)
            return None

    def _empty_report(
        self,
        window_start: datetime,
        window_end: datetime,
        num_samples: int,
    ) -> DriftReport:
        """Return an empty DriftReport used when monitoring cannot run.

        Args:
            window_start: Start of monitoring window.
            window_end: End of monitoring window.
            num_samples: Number of samples (may be 0).

        Returns:
            DriftReport with all metrics at 0.
        """
        return DriftReport(
            model_id=self.model_id,
            model_version=self.config.model_version,
            window_start=window_start,
            window_end=window_end,
            num_production_samples=num_samples,
            feature_drift={},
            aggregate_psi=0.0,
            max_ks_stat=0.0,
            aggregate_js_distance=0.0,
            threshold_breached=False,
            severity=DriftSeverity.OK,
            drift_type=DriftType.NONE,
        )

    def get_status(self) -> dict[str, Any]:
        """Return current actor status for health checks.

        Returns:
            Dict with model_id, baseline_loaded, config summary.
        """
        return {
            "model_id": self.model_id,
            "model_version": self.config.model_version,
            "baseline_loaded": self.baseline is not None,
            "num_features": self.baseline.num_features if self.baseline else 0,
            "psi_critical_threshold": self.config.psi_critical,
        }


# =============================================================================
# Standalone helper (callable from both inside and outside the actor)
# =============================================================================


def _compute_feature_drift_local(
    feature_name: str,
    production: np.ndarray,
    baseline_stats: dict[str, Any],
    is_categorical: bool,
    psi_warn: float = 0.10,
    psi_critical: float = 0.25,
) -> FeatureDriftResult:
    """Compute all drift metrics for a single feature.

    This is extracted as a pure function so it can be called as a Ray remote
    task for large feature sets.

    Args:
        feature_name: Name of the feature.
        production: Production window values.
        baseline_stats: Dict of pre-computed baseline statistics.
        is_categorical: Whether this is a categorical feature.
        psi_warn: PSI warning threshold.
        psi_critical: PSI critical threshold.

    Returns:
        FeatureDriftResult with all computed metrics.
    """
    if is_categorical:
        # Reconstruct baseline distribution from value_counts
        value_counts = baseline_stats.get("value_counts", {})
        categories = list(value_counts.keys())
        baseline_freq = np.array([value_counts.get(c, 0.0) for c in categories])

        prod_arr = np.array([str(v) for v in production])
        production_counts = np.array(
            [np.sum(prod_arr == cat) for cat in categories], dtype=float
        )
        baseline_counts_raw = baseline_freq * baseline_stats.get("count", 1)
        baseline_arr = np.repeat(
            np.array(categories),
            np.maximum(baseline_counts_raw.astype(int), 1)
        )

        psi = compute_psi(production_counts, baseline_counts_raw)
        ks_stat, ks_pvalue = 0.0, 1.0  # KS not defined for categorical
        kl_div = 0.0
        js_dist = 0.0
        chi2_stat, chi2_pvalue = compute_chi2(prod_arr, baseline_arr, categories=categories)
        wasserstein = None

    else:
        # Reconstruct baseline sample from histogram
        hist = np.array(baseline_stats.get("histogram", []))
        bin_edges = np.array(baseline_stats.get("histogram_bin_edges", []))

        if len(hist) > 0 and len(bin_edges) > 1:
            bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
            baseline_reconstructed = np.repeat(bin_midpoints, hist.astype(int).clip(0))
        else:
            baseline_reconstructed = np.array([
                baseline_stats.get("mean", 0.0)
            ] * max(1, baseline_stats.get("count", 1)))

        psi = compute_psi(production, baseline_reconstructed)
        ks_stat, ks_pvalue = compute_ks(production, baseline_reconstructed)
        kl_div = compute_kl_divergence(production, baseline_reconstructed)
        js_dist = compute_js_distance(production, baseline_reconstructed)
        wasserstein = compute_wasserstein(production, baseline_reconstructed)
        chi2_stat, chi2_pvalue = None, None

    # Determine severity
    if psi >= psi_critical:
        severity = DriftSeverity.CRITICAL
    elif psi >= psi_warn:
        severity = DriftSeverity.WARN
    else:
        severity = DriftSeverity.OK

    return FeatureDriftResult(
        feature=feature_name,
        psi=psi,
        ks_stat=ks_stat,
        ks_pvalue=ks_pvalue,
        kl_divergence=kl_div,
        js_distance=js_dist,
        wasserstein_distance=wasserstein,
        chi2_stat=chi2_stat,
        chi2_pvalue=chi2_pvalue,
        severity=severity,
        is_categorical=is_categorical,
    )


@ray.remote
def compute_feature_drift_remote(
    feature_name: str,
    production: np.ndarray,
    baseline_stats: dict[str, Any],
    is_categorical: bool,
    psi_warn: float = 0.10,
    psi_critical: float = 0.25,
) -> FeatureDriftResult:
    """Ray remote task version of _compute_feature_drift_local.

    Used by MonitoringCoordinator when fan-out per feature is needed
    for large feature sets (100+ features).

    Args:
        feature_name: Name of the feature.
        production: Production window values.
        baseline_stats: Dict of pre-computed baseline statistics.
        is_categorical: Whether this is a categorical feature.
        psi_warn: PSI warning threshold.
        psi_critical: PSI critical threshold.

    Returns:
        FeatureDriftResult with all computed metrics.
    """
    return _compute_feature_drift_local(
        feature_name=feature_name,
        production=production,
        baseline_stats=baseline_stats,
        is_categorical=is_categorical,
        psi_warn=psi_warn,
        psi_critical=psi_critical,
    )
