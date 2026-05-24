"""
tests/unit/test_models.py

Unit tests for Pydantic data models.
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from models import (
    AuditEvent,
    BaselineStats,
    DataContract,
    DriftReport,
    DriftSeverity,
    DriftType,
    FeatureDriftResult,
    FeatureSpec,
    ModelMetrics,
    MonitorConfig,
    PredictionLog,
    PromotionDecision,
    PromotionGateResult,
    RetrainConfig,
    ValidationResult,
)


class TestFeatureDriftResult:
    def test_valid_creation(self) -> None:
        result = FeatureDriftResult(
            feature="amount",
            psi=0.15,
            ks_stat=0.08,
            ks_pvalue=0.02,
            kl_divergence=0.12,
            js_distance=0.06,
            severity=DriftSeverity.WARN,
        )
        assert result.feature == "amount"
        assert result.psi == 0.15

    def test_psi_cannot_be_negative(self) -> None:
        with pytest.raises(ValidationError):
            FeatureDriftResult(
                feature="amount",
                psi=-0.1,
                ks_stat=0.0,
                ks_pvalue=1.0,
                kl_divergence=0.0,
                js_distance=0.0,
            )

    def test_ks_stat_bounds(self) -> None:
        with pytest.raises(ValidationError):
            FeatureDriftResult(
                feature="amount",
                psi=0.0,
                ks_stat=1.5,
                ks_pvalue=1.0,
                kl_divergence=0.0,
                js_distance=0.0,
            )


class TestDriftReport:
    def test_valid_report(self) -> None:
        now = datetime.utcnow()
        report = DriftReport(
            model_id="fraud_model",
            model_version="v2",
            window_start=now,
            window_end=now,
            num_production_samples=5000,
            feature_drift={},
            aggregate_psi=0.05,
            max_ks_stat=0.03,
            aggregate_js_distance=0.02,
        )
        assert report.model_id == "fraud_model"
        assert report.severity == DriftSeverity.OK
        assert report.threshold_breached is False

    def test_failed_gates_property(self) -> None:
        gates = [
            PromotionGateResult(gate_name="performance", passed=True, new_value=0.91, reason="OK"),
            PromotionGateResult(gate_name="fairness", passed=False, new_value=0.75, reason="Failed"),
        ]
        decision = PromotionDecision(
            model_id="model",
            candidate_version="v2",
            production_version="v1",
            should_promote=False,
            gates=gates,
            new_metrics=ModelMetrics(
                auc=0.91, f1=0.85, precision=0.88, recall=0.82, brier_score=0.12
            ),
        )
        assert len(decision.failed_gates) == 1
        assert decision.failed_gates[0].gate_name == "fairness"


class TestPredictionLog:
    def test_auto_generates_request_id(self) -> None:
        log = PredictionLog(
            model_id="fraud_model",
            model_version="v2",
            features={"amount": 100.0},
            prediction=0.95,
        )
        assert log.request_id is not None

    def test_custom_request_id(self) -> None:
        uid = uuid4()
        log = PredictionLog(
            request_id=uid,
            model_id="fraud_model",
            model_version="v2",
            features={"amount": 100.0},
            prediction=0.95,
        )
        assert log.request_id == uid


class TestDataContract:
    def test_valid_contract(self) -> None:
        contract = DataContract(
            model_id="fraud_model",
            version="v2",
            owner="team@company.com",
            input_schema=[
                FeatureSpec(name="amount", dtype="float", required=True),
                FeatureSpec(name="merchant", dtype="string", required=True),
            ],
            output_schema=[
                FeatureSpec(name="fraud_prob", dtype="float"),
            ],
        )
        assert contract.model_id == "fraud_model"
        assert len(contract.input_schema) == 2
        assert contract.drift_thresholds["psi_warn"] == 0.10

    def test_default_thresholds_present(self) -> None:
        contract = DataContract(
            model_id="test_model",
            version="v1",
            owner="test@test.com",
            input_schema=[],
            output_schema=[],
        )
        assert "psi_critical" in contract.drift_thresholds
        assert "psi_warn" in contract.drift_thresholds


class TestModelMetrics:
    def test_valid_metrics(self) -> None:
        m = ModelMetrics(auc=0.92, f1=0.87, precision=0.89, recall=0.85, brier_score=0.10)
        assert m.auc == 0.92

    def test_auc_bounds(self) -> None:
        with pytest.raises(ValidationError):
            ModelMetrics(auc=1.5, f1=0.5, precision=0.5, recall=0.5, brier_score=0.2)

    def test_negative_auc_fails(self) -> None:
        with pytest.raises(ValidationError):
            ModelMetrics(auc=-0.1, f1=0.5, precision=0.5, recall=0.5, brier_score=0.2)


class TestMonitorConfig:
    def test_defaults(self) -> None:
        config = MonitorConfig(model_id="m1", model_version="v1")
        assert config.psi_warn == 0.10
        assert config.psi_critical == 0.25
        assert config.monitoring_window_days == 7
