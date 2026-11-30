"""Reproducible benchmark showing how naive KFold rewards high-dimensional
overfitting while Leave-One-Group-Out CV selects compact, generalizable models.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut

from grouped_audio_pipeline import (
    build_compact_huber,
    build_compact_ridge,
    evaluate_random_vs_logo,
    generate_grouped_dataset,
)


def main() -> None:
    ds = generate_grouped_dataset(n_groups=18, samples_per_group=30, seed=42)
    print(
        f"Dataset: {len(ds.y)} subjects across {len(np.unique(ds.groups))} groups | "
        f"Compact features: {ds.X_compact.shape[1]} | Wide features: {ds.X_wide.shape[1]}\n"
    )

    wide_res = evaluate_random_vs_logo(ds.X_wide, ds.y, ds.groups, build_compact_ridge)
    compact_ridge_res = evaluate_random_vs_logo(ds.X_compact, ds.y, ds.groups, build_compact_ridge)
    compact_huber_res = evaluate_random_vs_logo(ds.X_compact, ds.y, ds.groups, build_compact_huber)

    # 50/50 compact Ridge + Huber blend under strict Leave-One-Group-Out CV
    oof_blend = np.zeros(len(ds.y), dtype=np.float64)
    for tr_idx, va_idx in LeaveOneGroupOut().split(ds.X_compact, ds.y, ds.groups):
        m1 = build_compact_ridge().fit(ds.X_compact[tr_idx], ds.y[tr_idx])
        m2 = build_compact_huber().fit(ds.X_compact[tr_idx], ds.y[tr_idx])
        oof_blend[va_idx] = 0.5 * m1.predict(ds.X_compact[va_idx]) + 0.5 * m2.predict(ds.X_compact[va_idx])
    blend_logo_r2 = float(r2_score(ds.y, oof_blend))

    print(f"{'Model & Feature Set':<36} | {'Random 5-Fold R2':>16} | {'LOGO Unseen R2':>14} | {'Illusion Gap':>12}")
    print("-" * 88)
    for label, res in [
        ("Wide Ridge (132 features)", wide_res),
        ("Compact Ridge (12 features)", compact_ridge_res),
        ("Compact Huber (12 features)", compact_huber_res),
    ]:
        print(
            f"{label:<36} | {res['random_kfold_r2']:>16.4f} | "
            f"{res['logo_r2']:>14.4f} | {res['leakage_gap']:>+12.4f}"
        )
    print(f"{'Compact Ridge + Huber Blend (LOGO)':<36} | {'(strict LOGO)':>16} | {blend_logo_r2:>14.4f} | {'n/a':>12}")
    print(
        f"\nKey result: On unseen groups, Compact Blend beats Wide 132-feature Ridge by "
        f"+{blend_logo_r2 - wide_res['logo_r2']:.4f} R2."
    )


if __name__ == "__main__":
    main()
