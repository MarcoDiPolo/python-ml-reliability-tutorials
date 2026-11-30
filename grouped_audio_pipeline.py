"""Leave-One-Group-Out validation and compact vs high-dimensional feature audit.

Self-contained reference module accompanying Tutorial #3:
"Why High-Dimensional Features Fail on Small Grouped Datasets in Python".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass(frozen=True)
class GroupedAcousticDataset:
    """Synthetic multi-site speech/psychometric dataset with group-level confounders."""

    X_compact: np.ndarray   # shape (n_samples, 12), genuine acoustic & fluency features
    X_wide: np.ndarray      # shape (n_samples, 132), compact + 120 noisy/site-confounded item features
    y: np.ndarray           # shape (n_samples,), continuous outcome score
    groups: np.ndarray      # shape (n_samples,), site / school IDs


def generate_grouped_dataset(
    n_groups: int = 18,
    samples_per_group: int = 30,
    n_compact: int = 12,
    n_item_features: int = 120,
    seed: int = 42,
) -> GroupedAcousticDataset:
    """Generate a reproducible small grouped dataset mimicking speech-modeling cohorts.

    - The 12 compact features carry stable cross-site signal (speech rate, pause ratio,
      pitch stability, item-adjusted accuracy).
    - The 120 wide item-interaction features contain subtle site-specific recording /
      curriculum signatures correlated with group means (causing random KFold to look
      great while hurting unseen-group generalization).
    """
    rng = np.random.default_rng(seed)
    n_samples = n_groups * samples_per_group
    groups = np.repeat(np.arange(n_groups, dtype=np.int32), samples_per_group)

    # Group-level latent shift (different schools / microphones / curricula)
    group_shift = rng.normal(0.0, 4.5, size=n_groups)

    # 12 compact physical/prosodic features
    X_compact = rng.normal(0.0, 1.0, size=(n_samples, n_compact)).astype(np.float64)
    true_weights = np.array(
        [2.6, -2.1, 1.8, 1.5, -1.3, 1.1, 0.9, -0.7, 0.5, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )[:n_compact]

    # Outcome depends on compact features + idiosyncratic group baseline shift + student noise
    y = (
        100.0
        + X_compact @ true_weights
        + group_shift[groups]
        + rng.normal(0.0, 5.5, size=n_samples)
    )

    # 120 wide item/recording features: idiosyncratic per-site fingerprints (orthogonal to
    # any generalizable rule across unseen groups, so Random KFold memorizes the 18 training
    # sites while Leave-One-Group-Out exposes severe overfitting on unseen sites!)
    site_fingerprints = rng.normal(0.0, 1.2, size=(n_groups, n_item_features))
    X_items = site_fingerprints[groups] + rng.normal(0.0, 0.7, size=(n_samples, n_item_features))

    X_wide = np.hstack([X_compact, X_items])
    return GroupedAcousticDataset(
        X_compact=X_compact,
        X_wide=X_wide,
        y=y,
        groups=groups,
    )


def build_compact_ridge() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=np.logspace(0, 4, 33))),
    ])


def build_compact_huber() -> Pipeline:
    return Pipeline([
        ("scaler", RobustScaler()),
        ("model", HuberRegressor(alpha=35.0, max_iter=1000)),
    ])


def evaluate_random_vs_logo(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    builder,
) -> dict[str, float]:
    """Compare naive 5-fold random CV against strict Leave-One-Group-Out CV."""
    oof_rand = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        model = builder()
        model.fit(X[tr_idx], y[tr_idx])
        oof_rand[va_idx] = model.predict(X[va_idx])

    oof_logo = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in LeaveOneGroupOut().split(X, y, groups):
        model = builder()
        model.fit(X[tr_idx], y[tr_idx])
        oof_logo[va_idx] = model.predict(X[va_idx])

    return {
        "random_kfold_r2": float(r2_score(y, oof_rand)),
        "logo_r2": float(r2_score(y, oof_logo)),
        "leakage_gap": float(r2_score(y, oof_rand) - r2_score(y, oof_logo)),
    }
