"""
ingestion/data_validator.py

Great Expectations-based data contract validation.

Validates incoming prediction batches against the model's registered data
contract. Schema violations are logged to MLflow and surfaced in Grafana.

Blueprint reference: Section 5.1, Section 11.2
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from models import DataContract, FeatureSpec, ValidationResult

logger = logging.getLogger(__name__)


def _load_contract(model_id: str, contracts_dir: Optional[str] = None) -> Optional[DataContract]:
    """Load a data contract from the contracts/ directory.

    Args:
        model_id: Model identifier to look up.
        contracts_dir: Path to contracts directory. Defaults to ./contracts/.

    Returns:
        DataContract instance if found, else None.
    """
    if contracts_dir is None:
        contracts_dir = str(
            Path(__file__).parent.parent / "contracts"
        )

    # Try exact filename match first, then prefix match
    for fname in Path(contracts_dir).glob("*.yaml"):
        if fname.stem.startswith(model_id.replace("-", "_")):
            with open(fname) as f:
                raw = yaml.safe_load(f)
            try:
                return DataContract(**raw)
            except Exception as exc:
                logger.warning("Failed to parse contract %s: %s", fname, exc)

    logger.warning("No data contract found for model_id=%s in %s", model_id, contracts_dir)
    return None


def _build_ge_suite(contract: DataContract) -> dict[str, Any]:
    """Build a Great Expectations expectation suite from a DataContract.

    Args:
        contract: DataContract Pydantic model.

    Returns:
        Dict representation of a GE expectation suite.
    """
    expectations = []

    for spec in contract.input_schema:
        col = spec.name

        # Required / not-null expectation
        if spec.required:
            expectations.append(
                {
                    "expectation_type": "expect_column_values_to_not_be_null",
                    "kwargs": {"column": col},
                }
            )

        # Type expectation
        ge_type_map = {
            "float": ["float", "FLOAT", "DOUBLE", "NUMERIC"],
            "int": ["int", "INTEGER", "BIGINT"],
            "string": ["str", "STRING", "TEXT", "VARCHAR"],
        }
        ge_types = ge_type_map.get(spec.dtype, [spec.dtype])
        expectations.append(
            {
                "expectation_type": "expect_column_values_to_be_in_type_list",
                "kwargs": {"column": col, "type_list": ge_types},
            }
        )

        # Range expectation for numeric columns
        if spec.range is not None and len(spec.range) == 2:
            expectations.append(
                {
                    "expectation_type": "expect_column_values_to_be_between",
                    "kwargs": {
                        "column": col,
                        "min_value": spec.range[0],
                        "max_value": spec.range[1],
                    },
                }
            )

        # Allowed values for categorical columns
        if spec.allowed_values is not None:
            expectations.append(
                {
                    "expectation_type": "expect_column_values_to_be_in_set",
                    "kwargs": {
                        "column": col,
                        "value_set": spec.allowed_values,
                        "mostly": 0.95,
                    },
                }
            )

    # Schema-level: required columns must exist
    required_cols = [s.name for s in contract.input_schema if s.required]
    for col in required_cols:
        expectations.append(
            {
                "expectation_type": "expect_column_to_exist",
                "kwargs": {"column": col},
            }
        )

    return {
        "expectation_suite_name": f"{contract.model_id}_input_validation",
        "expectations": expectations,
        "meta": {
            "model_id": contract.model_id,
            "version": contract.version,
            "generated_at": datetime.utcnow().isoformat(),
        },
    }


def _run_native_validation(
    data: pd.DataFrame,
    contract: DataContract,
) -> ValidationResult:
    """Run validation directly with pandas (no GE dependency required at runtime).

    Falls back to this when great-expectations is not installed.

    Args:
        data: DataFrame to validate.
        contract: DataContract to validate against.

    Returns:
        ValidationResult.
    """
    failures: list[dict[str, Any]] = []
    total_checks = 0

    for spec in contract.input_schema:
        col = spec.name

        # Check column exists
        total_checks += 1
        if col not in data.columns:
            if spec.required:
                failures.append(
                    {
                        "column": col,
                        "check": "column_exists",
                        "message": f"Required column '{col}' is missing.",
                    }
                )
            continue

        series = data[col]

        # Null check
        total_checks += 1
        null_rate = series.isna().mean()
        if spec.required and null_rate > 0.01:
            failures.append(
                {
                    "column": col,
                    "check": "not_null",
                    "null_rate": null_rate,
                    "message": f"Column '{col}' has {null_rate:.1%} null values (required).",
                }
            )

        # Range check
        if spec.range is not None and len(spec.range) == 2:
            total_checks += 1
            lo, hi = spec.range
            try:
                numeric_series = pd.to_numeric(series, errors="coerce")
                out_of_range = numeric_series.dropna()
                out_of_range = out_of_range[(out_of_range < lo) | (out_of_range > hi)]
                violation_rate = len(out_of_range) / max(len(series), 1)
                if violation_rate > 0.01:
                    failures.append(
                        {
                            "column": col,
                            "check": "range",
                            "violation_rate": violation_rate,
                            "message": (
                                f"Column '{col}' has {violation_rate:.1%} values "
                                f"outside range [{lo}, {hi}]."
                            ),
                        }
                    )
            except Exception:
                pass

        # Allowed values check
        if spec.allowed_values is not None:
            total_checks += 1
            valid = series.isin(spec.allowed_values)
            violation_rate = (~valid).mean()
            if violation_rate > 0.05:
                failures.append(
                    {
                        "column": col,
                        "check": "allowed_values",
                        "violation_rate": violation_rate,
                        "message": (
                            f"Column '{col}' has {violation_rate:.1%} values "
                            f"not in allowed set."
                        ),
                    }
                )

    passed = len(failures) == 0
    return ValidationResult(
        model_id=contract.model_id,
        passed=passed,
        total_expectations=total_checks,
        failed_expectations=len(failures),
        failure_details=failures,
        violation_rate=len(failures) / max(total_checks, 1),
    )


def _run_ge_validation(
    data: pd.DataFrame,
    contract: DataContract,
) -> ValidationResult:
    """Run validation using Great Expectations (preferred).

    Args:
        data: DataFrame to validate.
        contract: DataContract to validate against.

    Returns:
        ValidationResult.
    """
    try:
        import great_expectations as gx

        context = gx.get_context()
        suite_dict = _build_ge_suite(contract)

        # Create or replace the expectation suite
        suite_name = suite_dict["expectation_suite_name"]

        try:
            suite = context.get_expectation_suite(suite_name)
        except Exception:
            suite = context.add_expectation_suite(expectation_suite_name=suite_name)

        for exp_def in suite_dict["expectations"]:
            suite.add_expectation(
                gx.core.ExpectationConfiguration(
                    expectation_type=exp_def["expectation_type"],
                    kwargs=exp_def["kwargs"],
                )
            )

        # Run validation
        ds = context.sources.add_or_update_pandas(name="in_memory")
        asset = ds.add_dataframe_asset(name=f"{contract.model_id}_batch")
        batch_def = asset.add_batch_definition_whole_dataframe("batch")
        batch = batch_def.get_batch(batch_parameters={"dataframe": data})
        results = batch.validate(expectation_suite=suite)

        failed_results = [r for r in results.results if not r.success]
        return ValidationResult(
            model_id=contract.model_id,
            passed=bool(results.success),
            total_expectations=len(results.results),
            failed_expectations=len(failed_results),
            failure_details=[
                {
                    "expectation_type": r.expectation_config.expectation_type,
                    "column": r.expectation_config.kwargs.get("column"),
                    "result": str(r.result),
                }
                for r in failed_results
            ],
            violation_rate=len(failed_results) / max(len(results.results), 1),
        )

    except ImportError:
        logger.warning(
            "great-expectations not available; falling back to native validation"
        )
        return _run_native_validation(data, contract)


class DataValidator:
    """Validates incoming prediction batches against registered data contracts.

    Attributes:
        model_id: The model whose contract to enforce.
        contract: Loaded DataContract instance.
    """

    def __init__(
        self,
        model_id: str,
        contracts_dir: Optional[str] = None,
    ) -> None:
        """Initialise the validator for a specific model.

        Args:
            model_id: Model identifier.
            contracts_dir: Path to the contracts directory.
        """
        self.model_id = model_id
        self.contract = _load_contract(model_id, contracts_dir)
        if self.contract is None:
            logger.warning(
                "No contract found for model_id=%s; validation will be permissive.",
                model_id,
            )

    def validate(self, data: pd.DataFrame, use_ge: bool = True) -> ValidationResult:
        """Validate a DataFrame against the model's data contract.

        Also logs violations to MLflow if found.

        Args:
            data: Incoming batch DataFrame to validate.
            use_ge: If True, use Great Expectations; else use native pandas validation.

        Returns:
            ValidationResult with pass/fail status and failure details.
        """
        if self.contract is None:
            return ValidationResult(
                model_id=self.model_id,
                passed=True,
                total_expectations=0,
                failed_expectations=0,
            )

        if use_ge:
            result = _run_ge_validation(data, self.contract)
        else:
            result = _run_native_validation(data, self.contract)

        if not result.passed:
            logger.warning(
                "Data contract violation: model_id=%s failed=%d/%d violation_rate=%.2f",
                self.model_id,
                result.failed_expectations,
                result.total_expectations,
                result.violation_rate,
            )
            self._log_violation_to_mlflow(result)

        return result

    def _log_violation_to_mlflow(self, result: ValidationResult) -> None:
        """Log a contract violation event to MLflow.

        Args:
            result: ValidationResult indicating what failed.
        """
        try:
            import mlflow
            from config import get_settings

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
            mlflow.set_experiment(settings.mlflow.experiment_drift)

            with mlflow.start_run(
                run_name=(
                    f"schema_violation_{self.model_id}_"
                    f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
                ),
                tags={
                    "model_id": self.model_id,
                    "run_type": "schema_violation",
                    "passed": str(result.passed),
                },
            ):
                mlflow.log_metric("failed_expectations", result.failed_expectations)
                mlflow.log_metric("total_expectations", result.total_expectations)
                mlflow.log_metric("violation_rate", result.violation_rate)
                mlflow.log_dict(result.model_dump(mode="json"), "validation_result.json")

        except Exception as exc:
            logger.warning("Could not log violation to MLflow: %s", exc)
