"""
tests/unit/test_data_validator.py

Unit tests for the DataValidator using native (non-GE) validation path.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ingestion.data_validator import _run_native_validation
from models import DataContract, FeatureSpec


def _make_contract(extra_specs: list[FeatureSpec] | None = None) -> DataContract:
    specs = [
        FeatureSpec(name="amount", dtype="float", required=True, range=[0, 10000]),
        FeatureSpec(
            name="category",
            dtype="string",
            required=True,
            allowed_values=["retail", "food", "travel"],
        ),
        FeatureSpec(name="optional_field", dtype="float", required=False),
    ]
    if extra_specs:
        specs.extend(extra_specs)

    return DataContract(
        model_id="test_model",
        version="v1",
        owner="test@test.com",
        input_schema=specs,
        output_schema=[],
    )


class TestNativeValidation:
    def test_valid_data_passes(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [100.0, 200.0, 300.0],
                "category": ["retail", "food", "travel"],
            }
        )
        result = _run_native_validation(df, _make_contract())
        assert result.passed is True
        assert result.failed_expectations == 0

    def test_missing_required_column_fails(self) -> None:
        df = pd.DataFrame({"amount": [100.0, 200.0]})
        result = _run_native_validation(df, _make_contract())
        assert result.passed is False
        assert any(f["column"] == "category" for f in result.failure_details)

    def test_out_of_range_values_fail(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [-100.0] * 100,  # All out of [0, 10000]
                "category": ["retail"] * 100,
            }
        )
        result = _run_native_validation(df, _make_contract())
        assert result.passed is False
        range_failures = [f for f in result.failure_details if f.get("check") == "range"]
        assert len(range_failures) > 0

    def test_invalid_category_values_fail(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [100.0] * 50,
                "category": ["unknown_cat"] * 50,  # Not in allowed_values
            }
        )
        result = _run_native_validation(df, _make_contract())
        assert result.passed is False

    def test_optional_field_null_allowed(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [100.0, 200.0],
                "category": ["retail", "food"],
                "optional_field": [None, None],
            }
        )
        result = _run_native_validation(df, _make_contract())
        assert result.passed is True

    def test_high_null_rate_on_required_field_fails(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [None] * 100,  # 100% nulls on required field
                "category": ["retail"] * 100,
            }
        )
        result = _run_native_validation(df, _make_contract())
        assert result.passed is False
        null_failures = [f for f in result.failure_details if f.get("check") == "not_null"]
        assert len(null_failures) > 0

    def test_empty_dataframe_fails(self) -> None:
        df = pd.DataFrame()
        result = _run_native_validation(df, _make_contract())
        # All required columns are missing
        assert result.passed is False
