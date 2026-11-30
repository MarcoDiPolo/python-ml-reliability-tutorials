"""End-to-end reproducible benchmark for cross-sectional rank blending
and linear feature neutralization under an out-of-sample regime shift.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from cross_sectional_ml import (
    cross_sectional_rank,
    era_pearson_metrics,
    exponential_era_weights,
    generate_synthetic_panel,
    neutralize_by_era,
)


def main() -> None:
    panel = generate_synthetic_panel(n_eras=120, stocks_per_era=250, n_features=24, seed=42)
    train_mask = panel.eras < 90
    test_mask = panel.eras >= 90

    X_tr, y_tr, eras_tr = panel.features[train_mask], panel.target[train_mask], panel.eras[train_mask]
    X_te, y_te, eras_te = panel.features[test_mask], panel.target[test_mask], panel.eras[test_mask]

    # Rank-normalize target per era so extreme outliers do not dominate MSE
    y_tr_rank = cross_sectional_rank(y_tr, eras_tr)
    sample_w = exponential_era_weights(eras_tr, half_life=45.0)

    # Model 1: Regularized linear baseline (Ridge)
    ridge = Ridge(alpha=500.0)
    ridge.fit(X_tr, y_tr_rank, sample_weight=sample_w)
    pred_ridge = ridge.predict(X_te)

    # Model 2: Shallow HistGradientBoosting (captures nonlinear alpha interactions)
    gbdt = HistGradientBoostingRegressor(
        max_iter=100,
        max_depth=3,
        learning_rate=0.05,
        l2_regularization=20.0,
        min_samples_leaf=80,
        random_state=42,
    )
    gbdt.fit(X_tr, y_tr_rank, sample_weight=sample_w)
    pred_gbdt = gbdt.predict(X_te)

    # Cross-sectional rank blend (50% Ridge + 50% GBDT)
    pred_blend = 0.5 * cross_sectional_rank(pred_ridge, eras_te) + 0.5 * cross_sectional_rank(pred_gbdt, eras_te)

    # Neutralize predictions against the 3 high-variance risk factors (features 0..2)
    # and compare partial (50%) vs full (100%) neutralization
    pred_neut_50 = neutralize_by_era(pred_blend, X_te[:, :3], eras_te, proportion=0.50)
    pred_neut_100 = neutralize_by_era(pred_blend, X_te[:, :3], eras_te, proportion=1.00)

    print(
        f"Panel: {len(panel.eras):,} rows ({len(np.unique(panel.eras))} eras x 250 stocks) "
        "| Train eras: 0..89 | Out-of-sample regime-shift eras: 90..119\n"
    )
    print(f"{'Strategy':<34} | {'Mean Corr':>9} | {'Std':>7} | {'Sharpe':>7} | {'Worst Era':>9} | {'Hit%':>6}")
    print("-" * 86)

    for label, preds in [
        ("Ridge only (raw)", pred_ridge),
        ("GBDT only (raw)", pred_gbdt),
        ("Rank Blend (0% neutralized)", pred_blend),
        ("Rank Blend (50% neutralized)", pred_neut_50),
        ("Rank Blend (100% neutralized)", pred_neut_100),
    ]:
        m = era_pearson_metrics(y_te, preds, eras_te)
        print(
            f"{label:<34} | {m['mean_corr']:>+9.5f} | {m['std_corr']:>7.4f} | "
            f"{m['sharpe']:>+7.3f} | {m['min_era_corr']:>+9.4f} | {m['hit_rate']*100:>5.1f}%"
        )


if __name__ == "__main__":
    main()
