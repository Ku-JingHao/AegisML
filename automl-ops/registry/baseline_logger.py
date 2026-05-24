"""
registry/baseline_logger.py

Baseline logging pipeline executed at model training time.

Computes and stores training-time feature distribution statistics in MLflow
as the reference baseline for future drift monitoring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError as exc:
    raise ImportError("mlflow is required: pip install mlflow") from exc

from models import BaselineStats, DataContract

logger = logging.getLogger(__name__)


def _compute_sha256(data: pd.DataFrame) -> str:
    """Compute a SHA-256 hash of a DataFrame for reproducibility.

    Args:
        data: Input DataFrame.

    Returns:
        Hex digest string.
    """
    # Convert to stable byte representation
    csv_bytes = data.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def _compute_feature_stats(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive statistics and histogram for a single feature.

    Args:
        series: Pandas Series for one feature.

    Returns:
        Dictionary of statistics including mean, std, percentiles, and histogram.
    """
    stats: dict[str, Any] = {}

    if series.dtype in (np.float64, np.float32, np.int64, np.int32, float, int):
        arr = series.dropna().astype(float).values
        if len(arr) == 0:
            return {"type": "numeric", "count": 0}

        stats["type"] = "numeric"
        stats["count"] = int(len(arr))
        stats["null_count"] = int(series.isna().sum())
        stats["null_rate"] = float(series.isna().mean())
        stats["mean"] = float(np.mean(arr))
        stats["std"] = float(np.std(arr))
        stats["min"] = float(np.min(arr))
        stats["max"] = float(np.max(arr))
        percentiles = [5, 10, 25, 50, 75, 90, 95, 99]
        for p in percentiles:
            stats[f"p{p}"] = float(np.percentile(arr, p))

        # Store histogram for PSI computation
        hist, bin_edges = np.histogram(arr, bins=20)
        stats["histogram"] = hist.tolist()
        stats["histogram_bin_edges"] = bin_edges.tolist()

    elif series.dtype == object or str(series.dtype) == "category":
        stats["type"] = "categorical"
        stats["count"] = int(series.notna().sum())
        stats["null_count"] = int(series.isna().sum())
        stats["null_rate"] = float(series.isna().mean())
        value_counts = series.value_counts(normalize=True).head(100)
        stats["value_counts"] = {str(k): float(v) for k, v in value_counts.items()}
        stats["num_unique"] = int(series.nunique())
    else:
        stats["type"] = str(series.dtype)
        stats["count"] = int(len(series))

    return stats


def compute_baseline_stats(
    training_data: pd.DataFrame,
    model_id: str,
    model_version: str,
    feature_names: Optional[list[str]] = None,
) -> BaselineStats:
    """Compute and return baseline statistics for a training dataset.

    This is called once at training time and the result is stored in MLflow.

    Args:
        training_data: Full training DataFrame (pre-split).
        model_id: Identifier of the model being trained.
        model_version: Version string (e.g., "v3").
        feature_names: Optional subset of features to include. Defaults to all columns.

    Returns:
        BaselineStats Pydantic model with per-feature statistics.
    """
    if feature_names is None:
        feature_names = list(training_data.columns)

    feature_stats = {
        name: _compute_feature_stats(training_data[name])
        for name in feature_names
        if name in training_data.columns
    }

    dataset_hash = _compute_sha256(training_data[feature_names])
    schema_hash = hashlib.md5(json.dumps(sorted(feature_names)).encode()).hexdigest()

    return BaselineStats(
        model_id=model_id,
        model_version=model_version,
        training_date=datetime.utcnow(),
        dataset_hash=dataset_hash,
        num_samples=len(training_data),
        num_features=len(feature_names),
        feature_names=feature_names,
        feature_stats=feature_stats,
        schema_hash=schema_hash,
    )


def log_baseline_to_mlflow(
    baseline: BaselineStats,
    model: Any,
    drift_thresholds: Optional[dict[str, float]] = None,
    experiment_name: str = "baseline_training",
    artifact_path: str = "baseline",
) -> str:
    """Log baseline statistics and model to MLflow.

    This function logs:
    - Training parameters (model_id, date, dataset hash, feature count)
    - Per-feature statistics JSON artifact
    - Drift threshold configuration
    - The trained model (scikit-learn compatible)

    Args:
        baseline: Computed BaselineStats object.
        model: Trained model object (sklearn-compatible or any serialisable model).
        drift_thresholds: Optional dict of drift thresholds. Defaults to global defaults.
        experiment_name: MLflow experiment name. Defaults to "baseline_training".
        artifact_path: Subdirectory within the run's artifact store.

    Returns:
        The MLflow run ID for the baseline run.

    Raises:
        mlflow.exceptions.MlflowException: On MLflow connectivity issues.
    """
    if drift_thresholds is None:
        drift_thresholds = {
            "psi_warn": 0.10,
            "psi_critical": 0.25,
            "ks_warn": 0.05,
            "ks_critical": 0.10,
            "js_warn": 0.05,
            "js_critical": 0.15,
            "performance_proxy_floor_auc": 0.82,
        }

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        run_name=f"baseline_{baseline.model_id}_{baseline.model_version}",
        tags={
            "model_id": baseline.model_id,
            "model_version": baseline.model_version,
            "run_type": "baseline_training",
        },
    ) as run:
        # Log training metadata as parameters
        mlflow.log_params(
            {
                "model_id": baseline.model_id,
                "model_version": baseline.model_version,
                "training_date": baseline.training_date.isoformat(),
                "dataset_hash": baseline.dataset_hash,
                "schema_hash": baseline.schema_hash,
                "num_features": baseline.num_features,
                "num_samples": baseline.num_samples,
            }
        )

        # Log feature-level aggregate statistics as metrics
        for feature_name, fstats in baseline.feature_stats.items():
            safe_name = feature_name.replace(" ", "_").replace(".", "_")
            if fstats.get("type") == "numeric":
                mlflow.log_metric(f"baseline_mean_{safe_name}", fstats.get("mean", 0.0))
                mlflow.log_metric(f"baseline_std_{safe_name}", fstats.get("std", 0.0))
                mlflow.log_metric(f"baseline_null_rate_{safe_name}", fstats.get("null_rate", 0.0))
            elif fstats.get("type") == "categorical":
                mlflow.log_metric(f"baseline_null_rate_{safe_name}", fstats.get("null_rate", 0.0))
                mlflow.log_metric(f"baseline_num_unique_{safe_name}", fstats.get("num_unique", 0))

        # Log full feature statistics as JSON artifact
        mlflow.log_dict(baseline.feature_stats, f"{artifact_path}/feature_stats.json")

        # Log drift thresholds
        mlflow.log_dict(drift_thresholds, f"{artifact_path}/thresholds.json")

        # Log feature names list
        mlflow.log_dict(
            {"feature_names": baseline.feature_names, "schema_hash": baseline.schema_hash},
            f"{artifact_path}/schema.json",
        )

        # Log model (try sklearn first, fall back to pickle)
        try:
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=baseline.model_id,
                input_example=None,
            )
            logger.info(
                "Logged model to MLflow registry",
                extra={"model_id": baseline.model_id, "version": baseline.model_version},
            )
        except Exception:
            import pickle
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
                pickle.dump(model, tmp)
                tmp_path = tmp.name
            mlflow.log_artifact(tmp_path, artifact_path="model")
            os.unlink(tmp_path)

        run_id = run.info.run_id
        logger.info(
            "Baseline logged to MLflow",
            extra={
                "run_id": run_id,
                "model_id": baseline.model_id,
                "num_samples": baseline.num_samples,
            },
        )

    return run_id


def load_baseline_from_mlflow(
    model_id: str,
    model_version: Optional[str] = None,
    experiment_name: str = "baseline_training",
) -> Optional[BaselineStats]:
    """Load the most recent baseline statistics for a model from MLflow.

    Args:
        model_id: Model identifier to look up.
        model_version: Optional version string to match. If None, loads latest.
        experiment_name: MLflow experiment to search in.

    Returns:
        BaselineStats if found, else None.
    """
    client = MlflowClient()

    try:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            logger.warning("Experiment '%s' not found in MLflow", experiment_name)
            return None

        filter_str = f"tags.model_id = '{model_id}'"
        if model_version:
            filter_str += f" AND tags.model_version = '{model_version}'"

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_str,
            order_by=["start_time DESC"],
            max_results=1,
        )

        if not runs:
            logger.warning("No baseline run found for model_id=%s", model_id)
            return None

        run = runs[0]
        run_id = run.info.run_id

        # Download and parse feature stats artifact
        artifact_uri = f"mlflow-artifacts:/{experiment.experiment_id}/{run_id}/artifacts/baseline"
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="baseline/feature_stats.json"
        )
        with open(local_path) as f:
            feature_stats = json.load(f)

        schema_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="baseline/schema.json"
        )
        with open(schema_path) as f:
            schema_data = json.load(f)

        params = run.data.params
        tags = run.data.tags

        return BaselineStats(
            model_id=params.get("model_id", model_id),
            model_version=params.get("model_version", model_version or "unknown"),
            training_date=datetime.fromisoformat(
                params.get("training_date", datetime.utcnow().isoformat())
            ),
            dataset_hash=params.get("dataset_hash", ""),
            schema_hash=params.get("schema_hash", schema_data.get("schema_hash", "")),
            num_samples=int(params.get("num_samples", 0)),
            num_features=int(params.get("num_features", len(feature_stats))),
            feature_names=schema_data.get("feature_names", list(feature_stats.keys())),
            feature_stats=feature_stats,
            mlflow_run_id=run_id,
        )

    except Exception as exc:
        logger.exception("Failed to load baseline from MLflow: %s", exc)
        return None
