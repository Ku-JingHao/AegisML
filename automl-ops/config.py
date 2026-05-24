"""
AutoML Ops — Centralized configuration using Pydantic Settings.

All configuration is loaded from environment variables (with .env file support).
Secrets are never hardcoded here.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """PostgreSQL connection settings."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_", extra="ignore")

    host: str = Field(default="localhost")
    port: int = Field(default=5432)
    db: str = Field(default="automl_ops")
    user: str = Field(default="automl")
    password: str = Field(default="changeme")

    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"


class MLflowSettings(BaseSettings):
    """MLflow tracking server settings."""

    model_config = SettingsConfigDict(env_prefix="MLFLOW_", extra="ignore")

    tracking_uri: str = Field(default="http://localhost:5000")
    s3_endpoint_url: str = Field(default="http://localhost:9000")
    artifact_root: str = Field(default="s3://mlflow-artifacts")

    # Experiment names
    experiment_baseline: str = Field(default="baseline_training")
    experiment_drift: str = Field(default="drift_monitoring")
    experiment_retraining: str = Field(default="retraining")
    experiment_perf_proxy: str = Field(default="meta_model_perf_proxy")


class KafkaSettings(BaseSettings):
    """Apache Kafka connection settings."""

    model_config = SettingsConfigDict(env_prefix="KAFKA_", extra="ignore")

    bootstrap_servers: str = Field(default="localhost:9092")
    security_protocol: str = Field(default="PLAINTEXT")
    consumer_group_id: str = Field(default="automl-ops-consumer")
    auto_offset_reset: str = Field(default="earliest")
    topic_prefix: str = Field(default="predictions")


class RaySettings(BaseSettings):
    """Ray cluster settings."""

    model_config = SettingsConfigDict(env_prefix="RAY_", extra="ignore")

    head_address: str = Field(default="ray://localhost:10001")
    dashboard_host: str = Field(default="0.0.0.0")
    dashboard_port: int = Field(default=8265)
    num_cpus: int = Field(default=4)
    num_gpus: int = Field(default=0)
    object_store_memory: int = Field(default=2_000_000_000)


class S3Settings(BaseSettings):
    """S3 / MinIO object storage settings."""

    model_config = SettingsConfigDict(extra="ignore")

    aws_access_key_id: str = Field(default="minioadmin")
    aws_secret_access_key: str = Field(default="minioadmin")
    aws_default_region: str = Field(default="us-east-1")
    s3_bucket_artifacts: str = Field(default="mlflow-artifacts")
    s3_bucket_datasets: str = Field(default="automl-datasets")
    s3_endpoint_url: str = Field(default="http://localhost:9000")


class DriftSettings(BaseSettings):
    """Global drift monitoring thresholds (per-model contracts override these)."""

    model_config = SettingsConfigDict(env_prefix="DRIFT_", extra="ignore")

    psi_warn: float = Field(default=0.10)
    psi_critical: float = Field(default=0.25)
    ks_warn: float = Field(default=0.05)
    ks_critical: float = Field(default=0.10)
    js_warn: float = Field(default=0.05)
    js_critical: float = Field(default=0.15)
    performance_proxy_floor: float = Field(default=0.82)
    check_interval_hours: int = Field(default=6)

    retrain_cooldown_hours: int = Field(default=24, alias="RETRAIN_COOLDOWN_HOURS")
    retrain_max_per_week: int = Field(default=3, alias="RETRAIN_MAX_PER_WEEK")
    monitoring_window_days: int = Field(default=7, alias="MONITORING_WINDOW_DAYS")


class AlertingSettings(BaseSettings):
    """Alerting channel configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    alerting_enabled: bool = Field(default=False)
    slack_webhook_url: Optional[str] = Field(default=None)
    slack_channel: str = Field(default="#ml-alerts")
    pagerduty_integration_key: Optional[str] = Field(default=None)


class AppSettings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")

    # Sub-settings are composed
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    ray: RaySettings = Field(default_factory=RaySettings)
    s3: S3Settings = Field(default_factory=S3Settings)
    drift: DriftSettings = Field(default_factory=DriftSettings)
    alerting: AlertingSettings = Field(default_factory=AlertingSettings)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Ensure log level is a valid Python logging level."""
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return upper

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings singleton."""
    return AppSettings()


def configure_logging(settings: Optional[AppSettings] = None) -> None:
    """Configure structured logging based on application settings."""
    if settings is None:
        settings = get_settings()

    level = getattr(logging, settings.log_level, logging.INFO)

    if settings.log_format == "json":
        try:
            import structlog

            structlog.configure(
                processors=[
                    structlog.contextvars.merge_contextvars,
                    structlog.processors.add_log_level,
                    structlog.processors.TimeStamper(fmt="iso"),
                    structlog.processors.JSONRenderer(),
                ],
                wrapper_class=structlog.make_filtering_bound_logger(level),
                context_class=dict,
                logger_factory=structlog.PrintLoggerFactory(),
            )
        except ImportError:
            logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    else:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
