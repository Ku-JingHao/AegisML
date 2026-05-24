"""
monitoring/metrics/drift_metrics.py

Drift metric computations: PSI, KS, KL Divergence, Jensen-Shannon Distance,
Wasserstein Distance, and Chi-squared test.

All functions are pure and stateless — they operate only on numpy arrays.
They are designed to be called both from Ray remote tasks and directly.
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance

logger = logging.getLogger(__name__)

# Numerical stability constant
_EPSILON = 1e-10


# =============================================================================
# PSI — Population Stability Index
# =============================================================================


def compute_psi(
    production: np.ndarray,
    baseline: np.ndarray,
    num_bins: int = 10,
    min_bin_count: int = 5,
) -> float:
    """Compute the Population Stability Index between production and baseline.

    PSI measures how much a distribution has shifted compared to a reference.

    Interpretation:
        < 0.10  — No significant shift
        0.10–0.25 — Moderate shift (warning)
        > 0.25  — Major shift (critical)

    Args:
        production: Array of production values.
        baseline: Array of baseline (training) values.
        num_bins: Number of histogram bins. Defaults to 10.
        min_bin_count: Minimum samples per bin to avoid instability.

    Returns:
        PSI score as a non-negative float.
    """
    production = np.asarray(production, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    if len(baseline) == 0 or len(production) == 0:
        logger.warning("Empty array passed to compute_psi; returning 0.0")
        return 0.0

    # Use baseline to define bin edges so comparison is consistent
    bin_edges = np.percentile(baseline, np.linspace(0, 100, num_bins + 1))
    bin_edges = np.unique(bin_edges)  # Remove duplicates from constant values

    if len(bin_edges) < 2:
        logger.warning("Cannot create bins for PSI (constant baseline); returning 0.0")
        return 0.0

    # Bin both arrays
    baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
    production_counts, _ = np.histogram(production, bins=bin_edges)

    # Convert to proportions, clipping zeros for numerical stability
    baseline_pct = np.clip(baseline_counts / len(baseline), _EPSILON, None)
    production_pct = np.clip(production_counts / len(production), _EPSILON, None)

    psi = np.sum((production_pct - baseline_pct) * np.log(production_pct / baseline_pct))
    return float(np.nan_to_num(psi, nan=0.0, posinf=0.0))


# =============================================================================
# KS — Kolmogorov-Smirnov Test
# =============================================================================


def compute_ks(
    production: np.ndarray,
    baseline: np.ndarray,
) -> tuple[float, float]:
    """Perform a two-sample Kolmogorov-Smirnov test.

    The KS test measures the maximum absolute difference between two empirical
    cumulative distribution functions.

    Args:
        production: Array of production values.
        baseline: Array of baseline (training) values.

    Returns:
        Tuple of (ks_statistic, p_value). Higher statistic = more drift.
    """
    production = np.asarray(production, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    if len(baseline) < 2 or len(production) < 2:
        logger.warning("Insufficient samples for KS test; returning (0.0, 1.0)")
        return 0.0, 1.0

    result = ks_2samp(baseline, production)
    return float(result.statistic), float(result.pvalue)


# =============================================================================
# KL Divergence
# =============================================================================


def compute_kl_divergence(
    production: np.ndarray,
    baseline: np.ndarray,
    num_bins: int = 50,
) -> float:
    """Compute KL Divergence KL(baseline || production).

    KL divergence measures how much the baseline distribution diverges from
    the production distribution.

    Note: Not symmetric — KL(P||Q) != KL(Q||P). We use baseline as P.

    Args:
        production: Array of production values.
        baseline: Array of baseline (training) values.
        num_bins: Histogram bin count for density estimation.

    Returns:
        KL divergence as a non-negative float.
    """
    production = np.asarray(production, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    if len(baseline) == 0 or len(production) == 0:
        return 0.0

    combined = np.concatenate([baseline, production])
    bin_edges = np.linspace(combined.min(), combined.max(), num_bins + 1)

    baseline_hist, _ = np.histogram(baseline, bins=bin_edges, density=True)
    production_hist, _ = np.histogram(production, bins=bin_edges, density=True)

    # Normalize and smooth
    baseline_prob = np.clip(baseline_hist, _EPSILON, None)
    production_prob = np.clip(production_hist, _EPSILON, None)
    baseline_prob /= baseline_prob.sum()
    production_prob /= production_prob.sum()

    kl = float(stats.entropy(baseline_prob, production_prob))
    return float(np.nan_to_num(kl, nan=0.0, posinf=10.0))


# =============================================================================
# Jensen-Shannon Distance
# =============================================================================


def compute_js_distance(
    production: np.ndarray,
    baseline: np.ndarray,
    num_bins: int = 50,
) -> float:
    """Compute the Jensen-Shannon Distance between two distributions.

    JS distance is the square root of JS divergence. It is symmetric and bounded
    in [0, 1], making it easier to threshold than KL divergence.

    Args:
        production: Array of production values.
        baseline: Array of baseline (training) values.
        num_bins: Histogram bin count for density estimation.

    Returns:
        JS distance in [0, 1]. 0 = identical, 1 = maximally different.
    """
    production = np.asarray(production, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    if len(baseline) == 0 or len(production) == 0:
        return 0.0

    combined = np.concatenate([baseline, production])
    bin_edges = np.linspace(combined.min(), combined.max(), num_bins + 1)

    baseline_hist, _ = np.histogram(baseline, bins=bin_edges, density=True)
    production_hist, _ = np.histogram(production, bins=bin_edges, density=True)

    baseline_prob = np.clip(baseline_hist, _EPSILON, None)
    production_prob = np.clip(production_hist, _EPSILON, None)
    baseline_prob /= baseline_prob.sum()
    production_prob /= production_prob.sum()

    js = float(jensenshannon(baseline_prob, production_prob, base=2))
    return float(np.nan_to_num(js, nan=0.0, posinf=1.0))


# =============================================================================
# Wasserstein Distance (Earth Mover's Distance)
# =============================================================================


def compute_wasserstein(
    production: np.ndarray,
    baseline: np.ndarray,
) -> float:
    """Compute the first Wasserstein distance (Earth Mover's Distance).

    The Wasserstein distance measures the minimum cost of transforming one
    distribution into the other. It is sensitive to the magnitude of shifts.

    Note: The scale depends on the feature units. Normalise before comparing
    across features.

    Args:
        production: Array of production values.
        baseline: Array of baseline (training) values.

    Returns:
        Wasserstein distance as a non-negative float.
    """
    production = np.asarray(production, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    if len(baseline) == 0 or len(production) == 0:
        return 0.0

    distance = wasserstein_distance(baseline, production)
    return float(np.nan_to_num(distance, nan=0.0, posinf=0.0))


# =============================================================================
# Chi-Squared Test (Categorical)
# =============================================================================


def compute_chi2(
    production: np.ndarray,
    baseline: np.ndarray,
    categories: Optional[list[str]] = None,
) -> tuple[float, float]:
    """Perform a Chi-squared test for categorical feature distribution shift.

    Compares observed frequencies in production vs baseline.

    Args:
        production: Array of categorical values from production window.
        baseline: Array of categorical values from baseline dataset.
        categories: Optional explicit category list to define contingency table.

    Returns:
        Tuple of (chi2_statistic, p_value). Low p-value = significant drift.
    """
    if len(baseline) == 0 or len(production) == 0:
        return 0.0, 1.0

    if categories is None:
        categories = sorted(set(np.concatenate([baseline, production]).tolist()))

    baseline_counts = np.array(
        [np.sum(baseline == cat) for cat in categories], dtype=float
    )
    production_counts = np.array(
        [np.sum(production == cat) for cat in categories], dtype=float
    )

    # Avoid zero rows/columns in contingency table
    contingency = np.vstack([baseline_counts, production_counts])
    mask = contingency.sum(axis=0) > 0
    contingency = contingency[:, mask]

    if contingency.shape[1] < 2:
        logger.warning("Insufficient categories for Chi-squared test; returning (0.0, 1.0)")
        return 0.0, 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2, pvalue, _, _ = chi2_contingency(contingency)

    return float(chi2), float(pvalue)


# =============================================================================
# Cosine Distance (Embedding-based, for NLP/Vision)
# =============================================================================


def compute_cosine_distance(
    production_embedding: np.ndarray,
    baseline_centroid: np.ndarray,
) -> float:
    """Compute the mean cosine distance of production embeddings from the baseline centroid.

    Used for NLP and vision models where the output is a dense vector embedding.

    Args:
        production_embedding: 2-D array of shape (N, dim) with production embeddings,
            or a single 1-D embedding of shape (dim,).
        baseline_centroid: 1-D centroid vector of shape (dim,) from training embeddings.

    Returns:
        Mean cosine distance in [0, 1]. 0 = identical direction, 1 = orthogonal.
    """
    production_embedding = np.asarray(production_embedding, dtype=float)
    baseline_centroid = np.asarray(baseline_centroid, dtype=float)

    if production_embedding.ndim == 1:
        production_embedding = production_embedding.reshape(1, -1)

    if production_embedding.shape[1] != baseline_centroid.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: production={production_embedding.shape[1]}, "
            f"baseline={baseline_centroid.shape[0]}"
        )

    # Normalise
    prod_norm = np.linalg.norm(production_embedding, axis=1, keepdims=True)
    base_norm = np.linalg.norm(baseline_centroid)

    if base_norm < _EPSILON or np.any(prod_norm < _EPSILON):
        return 0.0

    prod_unit = production_embedding / np.clip(prod_norm, _EPSILON, None)
    base_unit = baseline_centroid / base_norm

    cosine_similarities = prod_unit @ base_unit
    mean_cosine_distance = float(1.0 - np.mean(cosine_similarities))
    return float(np.clip(mean_cosine_distance, 0.0, 1.0))


# =============================================================================
# Aggregate Drift Index
# =============================================================================


def compute_aggregate_drift_index(
    feature_psi_scores: dict[str, float],
    weights: Optional[dict[str, float]] = None,
) -> float:
    """Compute a weighted aggregate drift index across all features.

    Args:
        feature_psi_scores: Mapping of feature name to PSI score.
        weights: Optional feature importance weights. Defaults to uniform.

    Returns:
        Weighted mean PSI as a float.
    """
    if not feature_psi_scores:
        return 0.0

    features = list(feature_psi_scores.keys())
    psi_values = np.array([feature_psi_scores[f] for f in features])

    if weights:
        w = np.array([weights.get(f, 1.0) for f in features])
        w = w / w.sum()
        return float(np.dot(psi_values, w))

    return float(np.mean(psi_values))
