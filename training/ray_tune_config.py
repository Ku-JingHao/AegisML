"""
training/ray_tune_config.py

Ray Tune distributed hyperparameter optimisation configuration.

Provides ``run_ray_tune_training()`` which the RetrainingFlow calls to fan out
HPO trials across the Ray cluster. Uses ASHA scheduler for early stopping and
Bayesian optimisation (Optuna) for smart parameter sampling.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from training.adapters.base_adapter import ModelAdapter

logger = logging.getLogger(__name__)

# Default number of HPO trials — can be overridden via env var
DEFAULT_NUM_SAMPLES = int(os.getenv("RAY_TUNE_NUM_SAMPLES", "20"))
DEFAULT_MAX_CONCURRENT = int(os.getenv("RAY_TUNE_MAX_CONCURRENT", "4"))
DEFAULT_CPUS_PER_TRIAL = float(os.getenv("RAY_TUNE_CPUS_PER_TRIAL", "2"))


def _build_train_fn(
    adapter_cls: type[ModelAdapter],
    adapter_kwargs: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Any:
    """Build a Ray Tune trainable function for a specific adapter.

    The returned function accepts a ``config`` dict from Tune and reports
    the validation AUC at the end of training.

    Args:
        adapter_cls: ModelAdapter subclass to instantiate.
        adapter_kwargs: Constructor kwargs for the adapter.
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.

    Returns:
        Callable compatible with ray.tune.run().
    """
    def trainable(config: dict[str, Any]) -> None:
        try:
            from ray import train as ray_train
        except ImportError:
            pass  # Older Ray versions report via tune.report

        adapter = adapter_cls(**adapter_kwargs)
        adapter.train(X_train, y_train, params=config, X_val=X_val, y_val=y_val)

        y_pred_proba = adapter.predict_proba(X_val)
        if y_pred_proba.ndim == 2:
            y_pred_proba = y_pred_proba[:, 1]

        val_auc = float(roc_auc_score(y_val, y_pred_proba))

        try:
            from ray import train as ray_train
            ray_train.report({"val_auc": val_auc})
        except Exception:
            from ray import tune
            tune.report(val_auc=val_auc)

    return trainable


def run_ray_tune_training(
    train_data: pd.DataFrame,
    target_column: str,
    adapter: ModelAdapter,
    param_space: Optional[dict[str, Any]] = None,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    max_concurrent_trials: int = DEFAULT_MAX_CONCURRENT,
    cpus_per_trial: float = DEFAULT_CPUS_PER_TRIAL,
    metric: str = "val_auc",
    mode: str = "max",
    val_size: float = 0.15,
    time_budget_seconds: Optional[int] = None,
) -> tuple[ModelAdapter, dict[str, Any], float]:
    """Run distributed hyperparameter optimisation via Ray Tune.

    Strategy:
    - ASHA scheduler for aggressive early stopping of poor trials
    - Optuna sampler (TPE) for Bayesian-guided parameter sampling
    - Parallel trials up to ``max_concurrent_trials``

    Args:
        train_data: Combined training DataFrame (features + target column).
        target_column: Name of the target/label column.
        adapter: Pre-constructed (unfitted) ModelAdapter instance.
        param_space: Override the adapter's default search space.
        num_samples: Total number of HPO trials to run.
        max_concurrent_trials: Parallelism level.
        cpus_per_trial: CPU resources per trial.
        metric: Metric to optimise.
        mode: "max" or "min".
        val_size: Fraction of data for validation split.
        time_budget_seconds: Hard wall-clock limit. None = unlimited.

    Returns:
        Tuple of (best_fitted_adapter, best_params, best_metric_value).

    Raises:
        ImportError: If ray[tune] is not installed.
        RuntimeError: If no trials complete successfully.
    """
    try:
        import ray
        from ray import tune
        from ray.tune.schedulers import ASHAScheduler
    except ImportError as exc:
        raise ImportError("ray[tune] is required: pip install 'ray[tune]'") from exc

    if not ray.is_initialized():
        try:
            from config import get_settings
            ray.init(address=get_settings().ray.head_address, ignore_reinit_error=True)
        except Exception:
            ray.init(ignore_reinit_error=True)

    # Prepare data splits
    feature_cols = [c for c in train_data.columns if c != target_column]
    X = train_data[feature_cols]
    y = train_data[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=42, stratify=y if y.nunique() <= 20 else None
    )
    adapter.set_feature_names(feature_cols)

    # Resolve param space
    search_space = param_space or adapter.get_default_param_space()
    if not search_space:
        logger.warning(
            "No search space defined for %s; training with default params.",
            adapter.get_model_type(),
        )
        adapter.train(X_train, y_train, params={}, X_val=X_val, y_val=y_val)
        proba = adapter.predict_proba(X_val)
        if proba.ndim == 2:
            proba = proba[:, 1]
        score = float(roc_auc_score(y_val, proba))
        return adapter, {}, score

    # ASHA scheduler — kills bad trials early
    scheduler = ASHAScheduler(
        metric=metric,
        mode=mode,
        max_t=100,
        grace_period=10,
        reduction_factor=3,
    )

    # Optuna TPE sampler for Bayesian exploration
    try:
        from ray.tune.search.optuna import OptunaSearch
        searcher = OptunaSearch(metric=metric, mode=mode)
    except Exception:
        searcher = None  # Fall back to random search
        logger.warning("OptunaSearch unavailable; falling back to random sampling")

    train_fn = _build_train_fn(
        adapter_cls=type(adapter),
        adapter_kwargs={
            "task": getattr(adapter, "task", "classification"),
        },
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    tune_config = tune.TuneConfig(
        metric=metric,
        mode=mode,
        num_samples=num_samples,
        max_concurrent_trials=max_concurrent_trials,
        scheduler=scheduler,
        search_alg=searcher,
        time_budget_s=time_budget_seconds,
    )

    run_config_kwargs: dict[str, Any] = {}

    logger.info(
        "Starting Ray Tune HPO: model=%s trials=%d concurrent=%d",
        adapter.get_model_type(), num_samples, max_concurrent_trials,
    )

    tuner = tune.Tuner(
        tune.with_resources(
            train_fn,
            resources={"cpu": cpus_per_trial},
        ),
        param_space=search_space,
        tune_config=tune_config,
    )

    results = tuner.fit()
    best_result = results.get_best_result(metric=metric, mode=mode)

    if best_result is None or best_result.config is None:
        raise RuntimeError("Ray Tune completed with no successful trials.")

    best_params = best_result.config
    best_metric = best_result.metrics.get(metric, 0.0) if best_result.metrics else 0.0

    logger.info(
        "HPO complete: best_%s=%.4f params=%s",
        metric, best_metric, best_params,
    )

    # Re-train on full training set with best params
    adapter.train(X_train, y_train, params=best_params, X_val=X_val, y_val=y_val)
    return adapter, best_params, float(best_metric)
