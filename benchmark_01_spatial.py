"""End-to-end reproducible benchmark comparing Random CV vs Spatial-Block CV
and naive thresholding vs hysteresis post-processing.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from spatial_hysteresis import (
    distance_tolerant_iou,
    extract_multiscale_features,
    generate_synthetic_raster,
    hysteresis_postprocess,
    iter_spatial_splits,
)


def run_cv_experiment(X: np.ndarray, y: np.ndarray, splits) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float32)
    for tr_idx, va_idx in splits:
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=5,
            learning_rate=0.06,
            l2_regularization=2.0,
            random_state=42,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
    return oof


def main() -> None:
    raster = generate_synthetic_raster(height=240, width=240, n_faults=18, seed=42)
    h, w = raster.target.shape
    X = extract_multiscale_features(raster)
    y = raster.target.ravel()

    print(f"Raster shape: {h}x{w} ({len(y):,} pixels) | Positive rate: {y.mean() * 100:.2f}%")
    print(f"Extracted features: {X.shape[1]} multi-scale gradient/Laplacian/Hessian channels\n")

    # 1. Leaky Random Stratified K-Fold (adjacent pixels split across train and val!)
    skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
    oof_random = run_cv_experiment(X, y, skf).reshape(h, w)

    # 2. Honest Spatial-Block CV (3x3 contiguous spatial blocks)
    spatial_splits = list(iter_spatial_splits(h, w, n_rows=3, n_cols=3))
    oof_spatial = run_cv_experiment(X, y, spatial_splits).reshape(h, w)

    print("=== 1. Cross-Validation Leakage Audit ===")
    print(
        f"Naive Random 5-Fold CV  | ROC-AUC: {roc_auc_score(y, oof_random.ravel()):.4f} "
        f"| PR-AUC: {average_precision_score(y, oof_random.ravel()):.4f}"
    )
    print(
        f"Honest Spatial-Block CV | ROC-AUC: {roc_auc_score(y, oof_spatial.ravel()):.4f} "
        f"| PR-AUC: {average_precision_score(y, oof_spatial.ravel()):.4f}\n"
    )

    # 3. Post-processing comparison on honest Spatial-Block OOF predictions
    dti_raw = distance_tolerant_iou(raster.target, oof_spatial)

    best_thr, best_bin_dti = 0.0, -1.0
    for thr in np.linspace(0.015, 0.25, 48):
        score = distance_tolerant_iou(raster.target, (oof_spatial >= thr).astype(np.float32))
        if score > best_bin_dti:
            best_bin_dti = score
            best_thr = float(thr)

    best_cfg = None
    best_hyst_dti = -1.0
    for sigma in (0.0, 0.8, 1.2, 1.8):
        for lo in (0.02, 0.03, 0.04, 0.055):
            for mult in (1.4, 1.8, 2.2):
                hi = lo * mult
                for min_sz in (6, 12, 20):
                    pred = hysteresis_postprocess(
                        oof_spatial,
                        sigma=sigma,
                        low_threshold=lo,
                        high_threshold=hi,
                        min_component_size=min_sz,
                    )
                    score = distance_tolerant_iou(raster.target, pred)
                    if score > best_hyst_dti:
                        best_hyst_dti = score
                        best_cfg = (sigma, lo, round(hi, 4), min_sz)

    print("=== 2. Post-Processing Impact (Honest Spatial-Block OOF) ===")
    print(f"Raw continuous probabilities           | DTI = {dti_raw:.4f}")
    print(f"Best pixel-wise binary (thr={best_thr:.3f})     | DTI = {best_bin_dti:.4f}")
    print(f"Spatial hysteresis {best_cfg} | DTI = {best_hyst_dti:.4f}")
    print(f"Net gain over raw probabilities        | +{best_hyst_dti - dti_raw:.4f} DTI")
    print(f"Net gain over pixel-wise binary        | +{best_hyst_dti - best_bin_dti:.4f} DTI")


if __name__ == "__main__":
    main()
