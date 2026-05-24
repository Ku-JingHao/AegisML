"""
serving/prediction_logger.py

Kafka-based prediction logger injected into the model serving layer.

Each inference call asynchronously emits a PredictionLog message to Kafka.
The topic is namespaced per model: `{prefix}.{model_id}.{model_version}`.
Logging latency is < 5ms (blueprint requirement) via async fire-and-forget.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import ValidationError

from config import get_settings
from models import PredictionLog

logger = logging.getLogger(__name__)


def _get_kafka_producer():
    """Lazily import and return a configured KafkaProducer.

    Returns:
        A configured kafka.KafkaProducer instance.

    Raises:
        ImportError: If kafka-python is not installed.
    """
    try:
        from kafka import KafkaProducer
    except ImportError as exc:
        raise ImportError("kafka-python is required: pip install kafka-python") from exc

    settings = get_settings()
    return KafkaProducer(
        bootstrap_servers=settings.kafka.bootstrap_servers,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        acks="all",
        retries=3,
        max_in_flight_requests_per_connection=1,
        compression_type="gzip",
        # Tuned for low-latency fire-and-forget
        linger_ms=5,
        batch_size=16_384,
        request_timeout_ms=5_000,
    )


class PredictionLogger:
    """Thread-safe prediction logger that emits to Kafka.

    One instance is created per model serving replica. The Kafka producer
    is initialised lazily to avoid blocking on startup if Kafka is not yet
    available.

    Attributes:
        model_id: The model identifier.
        model_version: The deployed model version.
        topic: Kafka topic name for this model.
    """

    def __init__(
        self,
        model_id: str,
        model_version: str,
        topic_prefix: Optional[str] = None,
    ) -> None:
        """Initialise the logger.

        Args:
            model_id: Model identifier.
            model_version: Model version string.
            topic_prefix: Optional Kafka topic prefix. Defaults to settings.
        """
        settings = get_settings()
        self.model_id = model_id
        self.model_version = model_version
        self.topic = (
            f"{topic_prefix or settings.kafka.topic_prefix}"
            f".{model_id}.{model_version}"
        )
        self._producer: Any = None
        self._lock = threading.Lock()
        self._failed_log_count = 0

    def _get_producer(self) -> Any:
        """Return a cached Kafka producer, initialising lazily.

        Returns:
            Configured KafkaProducer.
        """
        if self._producer is None:
            with self._lock:
                if self._producer is None:
                    try:
                        self._producer = _get_kafka_producer()
                        logger.info(
                            "Kafka producer initialised for topic=%s", self.topic
                        )
                    except Exception as exc:
                        logger.exception("Failed to create Kafka producer: %s", exc)
                        raise
        return self._producer

    def log(
        self,
        features: dict[str, Any],
        prediction: Any,
        probability: Optional[float] = None,
        ground_truth: Optional[float] = None,
        latency_ms: Optional[float] = None,
        request_id: Optional[UUID] = None,
    ) -> None:
        """Log a single prediction event to Kafka (synchronous, low-latency).

        This method is designed to be called inline with the serving path.
        It completes in < 5ms under normal conditions.

        Args:
            features: Input feature dictionary.
            prediction: Model output (any JSON-serialisable type).
            probability: Optional confidence/probability score.
            ground_truth: Optional ground truth label (if available).
            latency_ms: Inference latency in milliseconds.
            request_id: Optional request UUID (generated if not provided).
        """
        try:
            log_entry = PredictionLog(
                request_id=request_id or uuid4(),
                model_id=self.model_id,
                model_version=self.model_version,
                features=features,
                prediction=prediction,
                probability=probability,
                ground_truth=ground_truth,
                latency_ms=latency_ms,
                timestamp=datetime.utcnow(),
            )

            producer = self._get_producer()
            producer.send(
                topic=self.topic,
                key=str(log_entry.request_id),
                value=log_entry.model_dump(mode="json"),
            )
            # Non-blocking flush with a short timeout
            producer.flush(timeout=0.005)

        except ValidationError as exc:
            logger.warning("Prediction log validation failed: %s", exc)
            self._failed_log_count += 1
        except Exception as exc:
            logger.exception("Failed to send prediction log to Kafka: %s", exc)
            self._failed_log_count += 1

    def log_async(
        self,
        features: dict[str, Any],
        prediction: Any,
        probability: Optional[float] = None,
        ground_truth: Optional[float] = None,
        latency_ms: Optional[float] = None,
        request_id: Optional[UUID] = None,
    ) -> None:
        """Log a prediction asynchronously in a background thread.

        Use this in async serving frameworks (FastAPI, Ray Serve) to avoid
        any blocking on the serving hot path.

        Args:
            features: Input feature dictionary.
            prediction: Model output.
            probability: Optional confidence score.
            ground_truth: Optional label.
            latency_ms: Inference latency.
            request_id: Optional request UUID.
        """
        thread = threading.Thread(
            target=self.log,
            args=(features, prediction, probability, ground_truth, latency_ms, request_id),
            daemon=True,
        )
        thread.start()

    def get_topic(self) -> str:
        """Return the Kafka topic for this model.

        Returns:
            Topic name string.
        """
        return self.topic

    def get_failed_count(self) -> int:
        """Return the count of failed log attempts.

        Returns:
            Integer count of failures since startup.
        """
        return self._failed_log_count

    def close(self) -> None:
        """Flush and close the Kafka producer.

        Call this on service shutdown to ensure all buffered messages are sent.
        """
        if self._producer is not None:
            try:
                self._producer.flush(timeout=5.0)
                self._producer.close(timeout=5.0)
                logger.info("Kafka producer closed for topic=%s", self.topic)
            except Exception as exc:
                logger.warning("Error closing Kafka producer: %s", exc)
