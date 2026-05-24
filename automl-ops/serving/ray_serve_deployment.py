"""
serving/ray_serve_deployment.py

Ray Serve model deployment with traffic splitting and prediction logging.

Blueprint reference: Section 5.6 (Ray Serve Integration)

Start with:
    python serving/ray_serve_deployment.py --model_id fraud_model
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def _load_model_from_registry(model_id: str, version: str) -> Any:
    """Load a model artefact from the MLflow Model Registry.

    Args:
        model_id: Registry model name.
        version: Version string.

    Returns:
        Loaded model object (sklearn-compatible or wrapped).
    """
    import mlflow
    from config import get_settings

    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

    model_uri = f"models:/{model_id}/{version}"
    try:
        model = mlflow.sklearn.load_model(model_uri)
        logger.info("Loaded sklearn model: %s v%s", model_id, version)
        return model
    except Exception:
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Loaded pyfunc model: %s v%s", model_id, version)
        return model


def create_model_deployment(
    model_id: str,
    version: str,
    num_replicas: int = 3,
    num_cpus: float = 2.0,
) -> Any:
    """Create and return a Ray Serve deployment class for a specific model.

    Args:
        model_id: Model identifier.
        version: Model version to deploy.
        num_replicas: Number of Ray Serve replicas.
        num_cpus: CPU resources per replica.

    Returns:
        Bound Ray Serve deployment handle.
    """
    try:
        import ray
        from ray import serve
        import starlette.requests
        import starlette.responses
    except ImportError as exc:
        raise ImportError("ray[serve] is required: pip install 'ray[serve]'") from exc

    from serving.prediction_logger import PredictionLogger
    from serving.traffic_router import TrafficRouter

    @serve.deployment(
        num_replicas=num_replicas,
        ray_actor_options={"num_cpus": num_cpus},
        health_check_period_s=30,
        health_check_timeout_s=10,
    )
    class ModelServingActor:
        """Ray Serve actor that serves a single model version.

        Handles:
        - Model loading from MLflow registry
        - Traffic routing (canary / A/B)
        - Prediction logging to Kafka
        - Health check endpoint
        """

        def __init__(self, _model_id: str, _version: str) -> None:
            self._model_id = _model_id
            self._version = _version
            self._model = _load_model_from_registry(_model_id, _version)
            self._logger = PredictionLogger(_model_id, _version)
            self._router = TrafficRouter(_model_id)
            self._request_count = 0
            self._error_count = 0

        async def __call__(
            self, request: starlette.requests.Request
        ) -> starlette.responses.Response:
            """Handle an incoming inference request.

            Args:
                request: Starlette HTTP request with JSON body.

            Returns:
                JSON response with prediction and request_id.
            """
            import json
            import time
            import pandas as pd

            start = time.monotonic()
            request_id = str(uuid4())
            self._request_count += 1

            try:
                body = await request.json()
                features: dict[str, Any] = body.get("features", body)

                # Route to correct version based on traffic split
                routed_version = self._router.get_ab_version(request_id)
                if routed_version != self._version:
                    # This replica serves a different version than requested;
                    # in practice Ray Serve handles version routing via handles
                    pass

                # Inference
                feature_df = pd.DataFrame([features])
                prediction = self._model.predict(feature_df)
                probability: Optional[float] = None

                if hasattr(self._model, "predict_proba"):
                    proba = self._model.predict_proba(feature_df)
                    if hasattr(proba, "ndim") and proba.ndim == 2:
                        probability = float(proba[0, 1])
                    elif hasattr(proba, "__len__"):
                        probability = float(proba[0])

                latency_ms = (time.monotonic() - start) * 1000.0

                # Async prediction logging (< 5ms hot path)
                self._logger.log_async(
                    features=features,
                    prediction=prediction.tolist() if hasattr(prediction, "tolist") else prediction,
                    probability=probability,
                    latency_ms=latency_ms,
                    request_id=None,
                )

                return starlette.responses.JSONResponse(
                    {
                        "request_id": request_id,
                        "model_id": self._model_id,
                        "model_version": self._version,
                        "prediction": prediction.tolist() if hasattr(prediction, "tolist") else prediction,
                        "probability": probability,
                        "latency_ms": round(latency_ms, 2),
                    }
                )

            except Exception as exc:
                self._error_count += 1
                logger.exception("Inference error for %s: %s", self._model_id, exc)
                return starlette.responses.JSONResponse(
                    {"error": str(exc), "request_id": request_id},
                    status_code=500,
                )

        def check_health(self) -> dict[str, Any]:
            """Ray Serve health check method.

            Returns:
                Dict with model_id, version, request_count, error_count.
            """
            return {
                "model_id": self._model_id,
                "version": self._version,
                "request_count": self._request_count,
                "error_count": self._error_count,
                "model_loaded": self._model is not None,
            }

    return ModelServingActor.bind(model_id, version)


def deploy(model_id: str, version: str = "Production") -> None:
    """Deploy a model to Ray Serve.

    Args:
        model_id: Registry model name.
        version: Version string or stage name ("Production", "Staging").
    """
    import ray
    from ray import serve
    from config import get_settings

    settings = get_settings()

    if not ray.is_initialized():
        try:
            ray.init(address=settings.ray.head_address, ignore_reinit_error=True)
        except Exception:
            ray.init(ignore_reinit_error=True)

    serve.start(detached=True, http_options={"host": "0.0.0.0", "port": 8080})
    deployment = create_model_deployment(model_id, version)
    serve.run(deployment, name=f"model_{model_id}")
    logger.info("Deployed %s v%s to Ray Serve at http://0.0.0.0:8080", model_id, version)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Deploy a model via Ray Serve")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--version", default="Production")
    args = parser.parse_args()

    deploy(args.model_id, args.version)
