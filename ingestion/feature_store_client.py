"""
ingestion/feature_store_client.py

Feature store client wrapping Feast for online/offline feature retrieval.

Provides a consistent interface for the retraining pipeline and serving layer
to access feature values, regardless of the underlying feature store backend.

Blueprint reference: Section 4.1 (Feature Store: Feast / Tecton)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FeatureStoreClient:
    """Thin wrapper around Feast for feature retrieval.

    Provides:
    - Offline retrieval for training (point-in-time joins)
    - Online retrieval for real-time serving
    - Schema introspection

    Attributes:
        repo_path: Path to the Feast feature repository.
    """

    def __init__(self, repo_path: Optional[str] = None) -> None:
        """Initialise the client.

        Args:
            repo_path: Path to the Feast feature repository (feature_store.yaml dir).
                       Defaults to settings.FEAST_REPO_PATH.
        """
        from config import get_settings

        settings = get_settings()
        self.repo_path = repo_path or getattr(settings, "feast_repo_path", "./feature_store")
        self._store: Any = None

    def _get_store(self) -> Any:
        """Lazily initialise and return the Feast FeatureStore.

        Returns:
            feast.FeatureStore instance.

        Raises:
            ImportError: If feast is not installed.
        """
        if self._store is None:
            try:
                from feast import FeatureStore

                self._store = FeatureStore(repo_path=self.repo_path)
                logger.info("Feast FeatureStore initialised from %s", self.repo_path)
            except ImportError as exc:
                raise ImportError("feast is required: pip install feast") from exc
            except Exception as exc:
                logger.warning(
                    "Could not initialise Feast (%s); running in passthrough mode.", exc
                )
        return self._store

    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_refs: list[str],
    ) -> pd.DataFrame:
        """Retrieve historical features for training (point-in-time join).

        Args:
            entity_df: DataFrame with entity keys and event_timestamp column.
            feature_refs: List of feature references like ["feature_view:feature_name"].

        Returns:
            DataFrame with features joined at the correct point-in-time.

        Raises:
            RuntimeError: If feature retrieval fails.
        """
        try:
            store = self._get_store()
            training_df = store.get_historical_features(
                entity_df=entity_df,
                features=feature_refs,
            ).to_df()

            logger.info(
                "Retrieved %d historical rows with %d features",
                len(training_df), len(feature_refs),
            )
            return training_df

        except Exception as exc:
            logger.exception("Historical feature retrieval failed: %s", exc)
            raise RuntimeError(f"Feature store retrieval failed: {exc}") from exc

    def get_online_features(
        self,
        entity_rows: list[dict[str, Any]],
        feature_refs: list[str],
    ) -> pd.DataFrame:
        """Retrieve online features for real-time inference.

        Args:
            entity_rows: List of entity key dicts (e.g. [{"customer_id": "abc"}]).
            feature_refs: List of feature references.

        Returns:
            DataFrame with online feature values.
        """
        try:
            store = self._get_store()
            feature_vector = store.get_online_features(
                features=feature_refs,
                entity_rows=entity_rows,
            )
            return feature_vector.to_df()

        except Exception as exc:
            logger.exception("Online feature retrieval failed: %s", exc)
            raise RuntimeError(f"Online feature retrieval failed: {exc}") from exc

    def materialize_latest(self, feature_views: Optional[list[str]] = None) -> None:
        """Materialise latest offline features to the online store.

        Args:
            feature_views: List of view names. If None, materialises all.
        """
        try:
            from feast import FeatureStore
            from datetime import timedelta

            store = self._get_store()
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=7)

            if feature_views:
                store.materialize(
                    start_date=start_date,
                    end_date=end_date,
                    feature_views=feature_views,
                )
            else:
                store.materialize_incremental(end_date=end_date)

            logger.info("Materialised features to online store")

        except Exception as exc:
            logger.warning("Materialisation failed: %s", exc)

    def list_feature_views(self) -> list[str]:
        """Return names of all registered feature views.

        Returns:
            List of feature view name strings.
        """
        try:
            store = self._get_store()
            return [fv.name for fv in store.list_feature_views()]
        except Exception as exc:
            logger.warning("Could not list feature views: %s", exc)
            return []
