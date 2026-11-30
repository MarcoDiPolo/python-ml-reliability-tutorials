"""Cross-sectional rank blending, time-decay weighting, and feature neutralization.

Self-contained reference module accompanying Tutorial #2:
"Building Regime-Robust Cross-Sectional ML Pipelines in Python".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EquityPanel:
    """Synthetic multi-era cross-sectional panel with regime-shifting risk factors."""

    eras: np.ndarray        # shape (n_rows,), integer era id 0..n_eras-1
    features: np.ndarray    # shape (n_rows, n_features), standardized per era
    target: np.ndarray      # shape (n_rows,), forward return proxy


def generate_synthetic_panel(
    n_eras: int = 120,
    stocks_per_era: int = 250,
    n_features: int = 24,
    seed: int = 42,
) -> EquityPanel:
    """Generate a reproducible equity panel with persistent alpha + flipping risk factors.

    Features 0..2 are high-variance 'risk' factors whose sign flips in the test regime
    (mimicking momentum/value crashes). Features 3..10 carry smaller, stable nonlinear
    alpha that survives across regimes. Remaining features are pure noise.
    """
    rng = np.random.default_rng(seed)
    n_rows = n_eras * stocks_per_era
    eras = np.repeat(np.arange(n_eras, dtype=np.int32), stocks_per_era)
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features)).astype(np.float32)

    # Era-varying risk factor loadings: strong positive in training eras,
    # volatile and sign-flipping in out-of-sample test eras (last 25% of eras)
    split_era = max(1, int(0.75 * n_eras))
    risk_loadings = np.zeros((n_eras, 3), dtype=np.float32)
    risk_loadings[:split_era, 0] = 0.24 + rng.normal(0.0, 0.05, split_era)
    risk_loadings[:split_era, 1] = -0.18 + rng.normal(0.0, 0.05, split_era)
    risk_loadings[:split_era, 2] = 0.14 + rng.normal(0.0, 0.04, split_era)

    # Out-of-sample regime shock: risk factors flip and oscillate sharply!
    n_test_eras = n_eras - split_era
    if n_test_eras > 0:
        risk_loadings[split_era:, 0] = -0.22 + rng.normal(0.0, 0.22, n_test_eras)
        risk_loadings[split_era:, 1] = 0.16 + rng.normal(0.0, 0.20, n_test_eras)
        risk_loadings[split_era:, 2] = -0.12 + rng.normal(0.0, 0.18, n_test_eras)

    row_risk = np.sum(X[:, :3] * risk_loadings[eras], axis=1)

    # Stable multi-feature alpha (linear + mild nonlinear interaction)
    stable_alpha = (
        0.055 * X[:, 3]
        - 0.050 * X[:, 4]
        + 0.045 * np.tanh(X[:, 5])
        + 0.045 * (X[:, 6] * np.sign(X[:, 7]))
        - 0.040 * np.clip(X[:, 8], -2.0, 2.0)
        + 0.035 * X[:, 9]
        - 0.030 * X[:, 10]
    )

    noise = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    y = (row_risk + stable_alpha + noise).astype(np.float32)
    return EquityPanel(eras=eras, features=X, target=y)


def cross_sectional_rank(values: np.ndarray, eras: np.ndarray) -> np.ndarray:
    """Rank-normalize values strictly within each era to (-0.5, +0.5)."""
    out = np.empty_like(values, dtype=np.float64)
    for era in np.unique(eras):
        mask = eras == era
        v = values[mask]
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(-0.5, 0.5, len(v), dtype=np.float64)
        out[mask] = ranks
    return out


def exponential_era_weights(eras: np.ndarray, half_life: float = 45.0) -> np.ndarray:
    """Assign exponentially decaying sample weights emphasizing recent eras."""
    if half_life <= 0.0:
        raise ValueError("half_life must be positive")
    age = float(np.max(eras)) - eras.astype(np.float64)
    weights = np.power(0.5, age / half_life)
    return weights / np.mean(weights)


def neutralize_by_era(
    predictions: np.ndarray,
    exposures: np.ndarray,
    eras: np.ndarray,
    proportion: float = 0.5,
    ridge_eps: float = 1e-4,
) -> np.ndarray:
    """Project out a fraction `proportion` of linear feature exposures within each era."""
    if not 0.0 <= proportion <= 1.0:
        raise ValueError("proportion must be in [0.0, 1.0]")

    out = np.empty_like(predictions, dtype=np.float64)
    for era in np.unique(eras):
        mask = eras == era
        p = predictions[mask].astype(np.float64)
        p = p - np.mean(p)
        X = exposures[mask].astype(np.float64)
        X = X - np.mean(X, axis=0, keepdims=True)

        # Solve (X^T X + eps I) beta = X^T p
        gram = X.T @ X + ridge_eps * np.eye(X.shape[1])
        beta = np.linalg.solve(gram, X.T @ p)
        neutral = p - proportion * (X @ beta)
        std = float(np.std(neutral))
        out[mask] = neutral / std if std > 1e-12 else neutral
    return out


def era_pearson_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eras: np.ndarray,
) -> dict[str, float]:
    """Compute per-era Pearson correlation mean, std, Sharpe, and worst era."""
    corrs: list[float] = []
    for era in np.unique(eras):
        mask = eras == era
        yt = y_true[mask]
        yp = y_pred[mask]
        if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(yt, yp)[0, 1]))
    arr = np.asarray(corrs, dtype=np.float64)
    mean_c = float(np.mean(arr))
    std_c = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = mean_c / std_c if std_c > 1e-12 else 0.0
    return {
        "mean_corr": mean_c,
        "std_corr": std_c,
        "sharpe": sharpe,
        "min_era_corr": float(np.min(arr)),
        "hit_rate": float(np.mean(arr > 0.0)),
    }
