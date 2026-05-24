"""
serving/traffic_router.py

Traffic router for canary, A/B, and blue-green deployments.

Reads the traffic routing configuration from PostgreSQL (written by
CanaryDeploymentFlow) and routes incoming requests accordingly. Works with
both synchronous (Flask/FastAPI) and async (Ray Serve) serving frameworks.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class TrafficConfig:
    """Current traffic routing configuration for a model.

    Attributes:
        model_id: Model being served.
        production_version: Primary production version.
        canary_version: Active canary version (None if no canary).
        canary_pct: Traffic percentage routed to canary (0–100).
        production_pct: Traffic percentage routed to production.
        updated_at: When the config was last written.
    """

    model_id: str
    production_version: str
    canary_version: Optional[str]
    canary_pct: int
    production_pct: int
    updated_at: datetime


class TrafficRouter:
    """Routes prediction requests to production or canary model versions.

    Uses a PostgreSQL-backed config table as the routing control plane.
    Config is cached with a TTL to avoid per-request DB hits.

    Attributes:
        model_id: Model this router serves.
        cache_ttl_seconds: How long to cache routing config before refreshing.
    """

    def __init__(
        self,
        model_id: str,
        cache_ttl_seconds: int = 30,
    ) -> None:
        """Initialise the router.

        Args:
            model_id: Model identifier.
            cache_ttl_seconds: Config cache TTL.
        """
        self.model_id = model_id
        self.cache_ttl_seconds = cache_ttl_seconds
        self._config: Optional[TrafficConfig] = None
        self._cache_time: Optional[datetime] = None

    def _load_config(self) -> Optional[TrafficConfig]:
        """Load traffic routing config from PostgreSQL.

        Returns:
            TrafficConfig or None if not found.
        """
        try:
            from sqlalchemy import create_engine, text
            from config import get_settings

            engine = create_engine(get_settings().db.url)
            with engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT config, updated_at FROM traffic_routing WHERE model_id = :model_id"
                    ),
                    {"model_id": self.model_id},
                ).fetchone()

            if row is None:
                return None

            cfg = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            return TrafficConfig(
                model_id=self.model_id,
                production_version=cfg.get("production_version", "1"),
                canary_version=cfg.get("canary_version"),
                canary_pct=int(cfg.get("canary_pct", 0)),
                production_pct=int(cfg.get("production_pct", 100)),
                updated_at=row[1] if row[1] else datetime.utcnow(),
            )
        except Exception as exc:
            logger.warning("Could not load traffic config for %s: %s", self.model_id, exc)
            return None

    def _get_config(self) -> Optional[TrafficConfig]:
        """Return cached config, refreshing if TTL has expired.

        Returns:
            TrafficConfig instance.
        """
        now = datetime.utcnow()
        if (
            self._config is None
            or self._cache_time is None
            or (now - self._cache_time).total_seconds() > self.cache_ttl_seconds
        ):
            self._config = self._load_config()
            self._cache_time = now
        return self._config

    def select_version(self) -> str:
        """Randomly select a model version based on current traffic split.

        Returns:
            The selected model version string.
        """
        config = self._get_config()

        if config is None or config.canary_version is None or config.canary_pct == 0:
            # No canary active — always use production
            return config.production_version if config else "1"

        # Weighted random selection
        roll = random.randint(1, 100)
        if roll <= config.canary_pct:
            return config.canary_version
        return config.production_version

    def get_ab_version(self, request_id: str) -> str:
        """Deterministically assign a request to a version for A/B testing.

        Uses a hash of the request_id to ensure the same request always
        routes to the same version (consistent assignment).

        Args:
            request_id: Unique request identifier (UUID string).

        Returns:
            Selected model version string.
        """
        config = self._get_config()
        if config is None or config.canary_version is None or config.canary_pct == 0:
            return config.production_version if config else "1"

        # Deterministic hash-based routing
        hash_val = int(request_id.replace("-", ""), 16) % 100
        if hash_val < config.canary_pct:
            return config.canary_version
        return config.production_version

    def get_routing_status(self) -> dict[str, Any]:
        """Return current routing status for health-check endpoints.

        Returns:
            Dict with version percentages and last update time.
        """
        config = self._get_config()
        if config is None:
            return {"model_id": self.model_id, "status": "no_config"}

        return {
            "model_id": self.model_id,
            "production_version": config.production_version,
            "canary_version": config.canary_version,
            "canary_pct": config.canary_pct,
            "production_pct": config.production_pct,
            "last_updated": config.updated_at.isoformat(),
        }
