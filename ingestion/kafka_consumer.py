"""
ingestion/kafka_consumer.py

Kafka consumer that reads prediction logs from all model topics and writes
them to:
  1. A rolling PostgreSQL window table (last N days, for fast drift queries)
  2. Parquet files in S3 (long-term archival storage)

Runs as a long-lived service. Designed for at-least-once delivery semantics.
"""

from __future__ import annotations

import io
import json
import logging
import os
import signal
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from config import get_settings
from models import PredictionLog

logger = logging.getLogger(__name__)

_RUNNING = True


def _signal_handler(signum: int, frame: Any) -> None:
    """Handle SIGTERM / SIGINT for graceful shutdown."""
    global _RUNNING
    logger.info("Shutdown signal received (%d); stopping consumer loop.", signum)
    _RUNNING = False


signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)


class PredictionConsumer:
    """Kafka consumer that writes prediction logs to PostgreSQL and S3.

    Attributes:
        topics: List of Kafka topics to subscribe to.
        batch_size: Number of messages to accumulate before flushing to DB/S3.
        flush_interval_seconds: Maximum wait before flushing even if batch is not full.
    """

    def __init__(
        self,
        topics: Optional[list[str]] = None,
        topic_pattern: Optional[str] = None,
        batch_size: int = 500,
        flush_interval_seconds: int = 30,
    ) -> None:
        """Initialise the consumer.

        Args:
            topics: Explicit list of topic names. Mutually exclusive with topic_pattern.
            topic_pattern: Regex pattern for dynamic topic subscription (e.g. "predictions.*").
            batch_size: Number of messages per flush batch.
            flush_interval_seconds: Max seconds between flushes.
        """
        if topics and topic_pattern:
            raise ValueError("Specify either 'topics' or 'topic_pattern', not both.")

        self._settings = get_settings()
        self.topics = topics
        self.topic_pattern = topic_pattern
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds

        self._consumer: Any = None
        self._db_engine: Any = None
        self._s3_client: Any = None

        self._buffer: list[dict[str, Any]] = []
        self._last_flush = time.monotonic()

        logger.info(
            "PredictionConsumer initialised: topics=%s pattern=%s batch=%d",
            topics, topic_pattern, batch_size,
        )

    def _get_consumer(self) -> Any:
        """Create and return a configured KafkaConsumer."""
        try:
            from kafka import KafkaConsumer
        except ImportError as exc:
            raise ImportError("kafka-python is required: pip install kafka-python") from exc

        settings = self._settings.kafka
        kwargs: dict[str, Any] = {
            "bootstrap_servers": settings.bootstrap_servers,
            "group_id": settings.consumer_group_id,
            "auto_offset_reset": settings.auto_offset_reset,
            "enable_auto_commit": False,
            "value_deserializer": lambda v: json.loads(v.decode("utf-8")),
            "key_deserializer": lambda k: k.decode("utf-8") if k else None,
            "max_poll_records": self.batch_size,
            "session_timeout_ms": 30_000,
            "heartbeat_interval_ms": 10_000,
        }

        if self.topic_pattern:
            import re
            consumer = KafkaConsumer(**kwargs)
            consumer.subscribe(pattern=self.topic_pattern)
        else:
            consumer = KafkaConsumer(*self.topics, **kwargs)

        return consumer

    def _get_db_engine(self) -> Any:
        """Return a SQLAlchemy engine for PostgreSQL writes."""
        try:
            from sqlalchemy import create_engine
        except ImportError as exc:
            raise ImportError("sqlalchemy is required: pip install sqlalchemy") from exc

        if self._db_engine is None:
            self._db_engine = create_engine(
                self._settings.db.url,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True,
            )
        return self._db_engine

    def _get_s3_client(self) -> Any:
        """Return a boto3 S3 client."""
        try:
            import boto3
        except ImportError as exc:
            raise ImportError("boto3 is required: pip install boto3") from exc

        s3 = self._settings.s3
        if self._s3_client is None:
            self._s3_client = boto3.client(
                "s3",
                aws_access_key_id=s3.aws_access_key_id,
                aws_secret_access_key=s3.aws_secret_access_key,
                region_name=s3.aws_default_region,
                endpoint_url=s3.s3_endpoint_url or None,
            )
        return self._s3_client

    def _parse_message(self, raw: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Validate and parse a raw Kafka message into a flat record.

        Args:
            raw: Deserialized message value.

        Returns:
            Flat dict suitable for DB/Parquet insertion, or None if invalid.
        """
        try:
            log = PredictionLog(**raw)
            return {
                "request_id": str(log.request_id),
                "model_id": log.model_id,
                "model_version": log.model_version,
                "features": json.dumps(log.features, default=str),
                "prediction": json.dumps(log.prediction, default=str),
                "probability": log.probability,
                "ground_truth": log.ground_truth,
                "latency_ms": log.latency_ms,
                "created_at": log.timestamp,
            }
        except Exception as exc:
            logger.warning("Failed to parse prediction log: %s | raw=%s", exc, raw)
            return None

    def _flush_to_postgres(self, records: list[dict[str, Any]]) -> int:
        """Batch-insert records into PostgreSQL prediction_logs table.

        Args:
            records: List of flat record dicts.

        Returns:
            Number of rows inserted.
        """
        if not records:
            return 0

        try:
            from sqlalchemy import text

            engine = self._get_db_engine()
            df = pd.DataFrame(records)
            df.to_sql(
                "prediction_logs",
                con=engine,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=500,
            )
            logger.debug("Flushed %d records to PostgreSQL", len(records))
            return len(records)
        except Exception as exc:
            logger.exception("Failed to flush records to PostgreSQL: %s", exc)
            return 0

    def _flush_to_s3(self, records: list[dict[str, Any]]) -> None:
        """Write records as a Parquet file to S3 for long-term archival.

        Files are partitioned by model_id and date:
            s3://{bucket}/predictions/{model_id}/date={YYYY-MM-DD}/{timestamp}.parquet

        Args:
            records: List of flat record dicts.
        """
        if not records:
            return

        try:
            df = pd.DataFrame(records)
            today = datetime.utcnow().strftime("%Y-%m-%d")
            timestamp = datetime.utcnow().strftime("%H%M%S")

            s3 = self._get_s3_client()

            # Group by model_id for partitioned writes
            for model_id, group in df.groupby("model_id"):
                buf = io.BytesIO()
                group.to_parquet(buf, index=False, engine="pyarrow")
                buf.seek(0)

                key = (
                    f"predictions/{model_id}/date={today}/"
                    f"{model_id}_{timestamp}_{len(group)}.parquet"
                )

                s3.put_object(
                    Bucket=self._settings.s3.s3_bucket_datasets,
                    Key=key,
                    Body=buf.getvalue(),
                    ContentType="application/octet-stream",
                )
                logger.debug("Wrote %d rows to S3: %s", len(group), key)

        except Exception as exc:
            logger.exception("Failed to write Parquet to S3: %s", exc)

    def _should_flush(self) -> bool:
        """Check if it's time to flush the buffer.

        Returns:
            True if buffer is full or flush interval has elapsed.
        """
        buffer_full = len(self._buffer) >= self.batch_size
        time_elapsed = (time.monotonic() - self._last_flush) >= self.flush_interval_seconds
        return buffer_full or (time_elapsed and len(self._buffer) > 0)

    def _flush(self, consumer: Any) -> None:
        """Flush the buffer to PostgreSQL and S3, then commit offsets.

        Args:
            consumer: KafkaConsumer instance (for committing offsets).
        """
        records = list(self._buffer)
        self._buffer.clear()
        self._last_flush = time.monotonic()

        inserted = self._flush_to_postgres(records)
        self._flush_to_s3(records)

        # Commit Kafka offsets only after successful DB write
        if inserted > 0 or len(records) == 0:
            consumer.commit()
            logger.info("Flushed and committed %d prediction log records", len(records))

    def run(self) -> None:
        """Start the consumer loop. Blocks until shutdown signal is received.

        Handles graceful shutdown via SIGTERM / SIGINT.
        """
        global _RUNNING
        logger.info(
            "Starting PredictionConsumer loop: pattern=%s batch_size=%d",
            self.topic_pattern or self.topics, self.batch_size,
        )

        consumer = self._get_consumer()
        try:
            while _RUNNING:
                # poll() returns a dict of topic_partition → messages
                msg_pack = consumer.poll(timeout_ms=1_000)

                for tp, messages in msg_pack.items():
                    for msg in messages:
                        record = self._parse_message(msg.value)
                        if record:
                            self._buffer.append(record)

                if self._should_flush():
                    self._flush(consumer)

        except Exception as exc:
            logger.exception("Consumer loop error: %s", exc)
        finally:
            # Final flush on shutdown
            if self._buffer:
                logger.info("Flushing %d remaining records before shutdown", len(self._buffer))
                self._flush(consumer)
            consumer.close()
            logger.info("PredictionConsumer shut down cleanly.")

    def fetch_production_window(
        self,
        model_id: str,
        window_days: int = 7,
    ) -> pd.DataFrame:
        """Query PostgreSQL for recent production predictions for a model.

        Used by ModelMonitorActor to retrieve the production window for drift computation.

        Args:
            model_id: The model to fetch predictions for.
            window_days: Number of lookback days.

        Returns:
            DataFrame with one row per prediction, features JSON unpacked.
        """
        try:
            from sqlalchemy import text

            engine = self._get_db_engine()
            query = text(
                """
                SELECT request_id, model_id, model_version, features,
                       prediction, probability, ground_truth, created_at
                FROM prediction_logs
                WHERE model_id = :model_id
                  AND created_at >= NOW() - INTERVAL ':days days'
                ORDER BY created_at DESC
                LIMIT 100000
                """
            )
            df = pd.read_sql(query, con=engine, params={"model_id": model_id, "days": window_days})

            if df.empty:
                return pd.DataFrame()

            # Unpack features JSON into columns
            features_df = pd.json_normalize(df["features"].apply(json.loads))
            return pd.concat([df.drop(columns=["features"]), features_df], axis=1)

        except Exception as exc:
            logger.exception("Failed to fetch production window for %s: %s", model_id, exc)
            return pd.DataFrame()
