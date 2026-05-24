"""
AutoML Ops — Shared Pydantic data models.

All structured data flowing through the system is validated via these models.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


# =============================================================================
# Enumerations
# =============================================================================


class DriftType(str, Enum):
    """Classification of the type of drift detected."""

    COVARIATE = "covariate"
    LABEL = "label"
    CONCEPT = "concept"
    DATA_QUALITY = "data_quality"
    NONE = "none"


class DriftSeverity(str, Enum):
    """Severity level of a drift signal."""

    OK = "ok"
    WARN = "warn"
    CRITICAL = "critical"


class ModelStage(str, Enum):
    """MLflow model registry stages."""

    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class RetrainMode(str, Enum):
    """How retraining was triggered."""

    THRESHOLD_TRIGGERED = "threshold_triggered"
    SCHEDULED = "scheduled"
    MANUAL = "manual"
    SHADOW_TRIGGERED = "shadow_triggered"


class DeploymentStrategy(str, Enum):
    """Model deployment strategy."""

    BLUE_GREEN = "blue_green"
    CANARY = "canary"
    SHADOW = "shadow"
    AB_TEST = "ab_test"


# =============================================================================
# Core Metric Models
# =============================================================================


class FeatureDriftResult(BaseModel):
    """Drift metrics computed for a single feature."""

    feature: str
    psi: float = Field(ge=0.0, description="Population Stability Index")
    ks_stat: float = Field(ge=0.0, le=1.0, description="Kolmogorov-Smirnov statistic")
    ks_pvalue: float = Field(ge=0.0, le=1.0, description="KS test p-value")
    kl_divergence: float = Field(ge=0.0, description="KL divergence (baseline || production)")
    js_distance: float = Field(ge=0.0, le=1.0, description="Jensen-Shannon distance")
    wasserstein_distance: Optional[float] = Field(default=None, ge=0.0, description="Earth mover's distance (continuous only)")
    chi2_stat: Optional[float] = Field(default=None, ge=0.0, description="Chi-squared statistic (categorical only)")
    chi2_pvalue: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    severity: DriftSeverity = DriftSeverity.OK
    is_categorical: bool = False


class BaselineStats(BaseModel):
    """Training-time feature distribution statistics stored in MLflow."""

    model_id: str
    model_version: str
    training_date: datetime
    dataset_hash: str
    num_samples: int
    num_features: int
    feature_names: list[str]
    feature_stats: dict[str, dict[str, Any]]
    """Per-feature stats: mean, std, min, max, percentiles, histogram, value_counts."""
    schema_hash: str
    mlflow_run_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MonitorConfig(BaseModel):
    """Configuration for a single model's monitoring policy."""

    model_id: str
    model_version: str
    psi_warn: float = 0.10
    psi_critical: float = 0.25
    ks_warn: float = 0.05
    ks_critical: float = 0.10
    js_warn: float = 0.05
    js_critical: float = 0.15
    performance_proxy_floor: float = 0.82
    monitoring_window_days: int = 7
    cooldown_hours: int = 24
    max_retrains_per_week: int = 3
    soft_trigger_count: int = 2


class DriftReport(BaseModel):
    """Full drift monitoring report for one model in one monitoring cycle."""

    report_id: UUID = Field(default_factory=uuid4)
    model_id: str
    model_version: str
    window_start: datetime
    window_end: datetime
    num_production_samples: int
    feature_drift: dict[str, FeatureDriftResult]
    aggregate_psi: float = Field(ge=0.0)
    max_ks_stat: float = Field(ge=0.0, le=1.0)
    aggregate_js_distance: float = Field(ge=0.0, le=1.0)
    performance_proxy_auc: Optional[float] = None
    performance_proxy_ci_lower: Optional[float] = None
    performance_proxy_ci_upper: Optional[float] = None
    prediction_drift_score: float = 0.0
    null_rate_delta: float = 0.0
    schema_violation_detected: bool = False
    threshold_breached: bool = False
    severity: DriftSeverity = DriftSeverity.OK
    drift_type: DriftType = DriftType.NONE
    retrain_recommended: bool = False
    in_cooldown: bool = False
    mlflow_run_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# Prediction Logging Models
# =============================================================================


class PredictionLog(BaseModel):
    """Single prediction log entry emitted to Kafka."""

    request_id: UUID = Field(default_factory=uuid4)
    model_id: str
    model_version: str
    features: dict[str, Any]
    prediction: Any
    probability: Optional[float] = None
    ground_truth: Optional[float] = None
    latency_ms: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# Retraining & Governance Models
# =============================================================================


class RetrainConfig(BaseModel):
    """Configuration controlling when and how retraining is triggered."""

    model_id: str
    mode: RetrainMode = RetrainMode.THRESHOLD_TRIGGERED
    psi_critical: float = 0.25
    auc_floor: float = 0.82
    null_rate_threshold: float = 0.10
    pred_drift_warn: float = 0.15
    soft_trigger_threshold: int = 2
    cooldown_hours: int = 24
    max_retrains_per_week: int = 3
    data_lookback_days: int = 90


class ModelMetrics(BaseModel):
    """Performance metrics for a trained model."""

    auc: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    fairness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    demographic_parity_delta: Optional[float] = None
    equalized_odds_delta: Optional[float] = None
    residual_drift_score: Optional[float] = None
    rmse: Optional[float] = None
    log_loss: Optional[float] = None


class PromotionGateResult(BaseModel):
    """Outcome of a single promotion gate check."""

    gate_name: str
    passed: bool
    new_value: float
    production_value: Optional[float] = None
    threshold: Optional[float] = None
    reason: str


class PromotionDecision(BaseModel):
    """Final promotion decision with full gate audit trail."""

    decision_id: UUID = Field(default_factory=uuid4)
    model_id: str
    candidate_version: str
    production_version: str
    should_promote: bool
    gates: list[PromotionGateResult]
    new_metrics: ModelMetrics
    production_metrics: Optional[ModelMetrics] = None
    triggered_by: str = "automated"
    notes: Optional[str] = None
    decided_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def failed_gates(self) -> list[PromotionGateResult]:
        return [g for g in self.gates if not g.passed]


class AuditEvent(BaseModel):
    """Immutable audit trail record for any lifecycle event."""

    event_id: UUID = Field(default_factory=uuid4)
    event_type: str
    model_id: Optional[str] = None
    from_version: Optional[str] = None
    to_version: Optional[str] = None
    triggered_by: str
    gates_passed: Optional[dict[str, bool]] = None
    metrics: Optional[dict[str, float]] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# Data Contract Models
# =============================================================================


class FeatureSpec(BaseModel):
    """Specification for a single feature in a data contract."""

    name: str
    dtype: str
    required: bool = True
    range: Optional[list[float]] = None
    allowed_values: Optional[list[Any]] = None


class DataContract(BaseModel):
    """Full data contract registered at model onboarding time."""

    model_id: str
    version: str
    owner: str
    sla_latency_ms: int = 100
    sla_availability: float = 0.9999
    input_schema: list[FeatureSpec]
    output_schema: list[FeatureSpec]
    drift_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "psi_warn": 0.10,
            "psi_critical": 0.25,
            "performance_proxy_floor_auc": 0.82,
        }
    )
    retraining_policy: dict[str, Any] = Field(
        default_factory=lambda: {
            "mode": "threshold_triggered",
            "cooldown_hours": 24,
            "max_retrains_per_week": 3,
            "data_lookback_days": 90,
        }
    )


class ValidationResult(BaseModel):
    """Outcome of a Great Expectations data contract validation."""

    model_id: str
    passed: bool
    total_expectations: int
    failed_expectations: int
    failure_details: list[dict[str, Any]] = Field(default_factory=list)
    violation_rate: float = 0.0
    validated_at: datetime = Field(default_factory=datetime.utcnow)
