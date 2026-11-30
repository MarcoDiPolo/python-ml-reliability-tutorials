"""Automated unit tests for grouped_audio_pipeline.py (unittest / pytest compatible)."""

from __future__ import annotations

import unittest
import numpy as np

from grouped_audio_pipeline import (
    build_compact_huber,
    build_compact_ridge,
    evaluate_random_vs_logo,
    generate_grouped_dataset,
)


class TestGroupedAudioPipeline(unittest.TestCase):
    def test_dataset_shapes_and_determinism(self) -> None:
        d1 = generate_grouped_dataset(n_groups=10, samples_per_group=20, seed=7)
        d2 = generate_grouped_dataset(n_groups=10, samples_per_group=20, seed=7)
        np.testing.assert_array_equal(d1.X_wide, d2.X_wide)
        np.testing.assert_array_equal(d1.y, d2.y)
        self.assertEqual(d1.X_compact.shape, (200, 12))
        self.assertEqual(d1.X_wide.shape, (200, 132))
        self.assertEqual(len(np.unique(d1.groups)), 10)

    def test_wide_model_exhibits_positive_random_cv_illusion_gap(self) -> None:
        ds = generate_grouped_dataset(n_groups=18, samples_per_group=30, seed=42)
        wide = evaluate_random_vs_logo(ds.X_wide, ds.y, ds.groups, build_compact_ridge)
        self.assertGreater(wide["leakage_gap"], 0.05)

    def test_compact_models_outperform_wide_model_on_unseen_groups(self) -> None:
        ds = generate_grouped_dataset(n_groups=18, samples_per_group=30, seed=42)
        wide = evaluate_random_vs_logo(ds.X_wide, ds.y, ds.groups, build_compact_ridge)
        compact_r = evaluate_random_vs_logo(ds.X_compact, ds.y, ds.groups, build_compact_ridge)
        compact_h = evaluate_random_vs_logo(ds.X_compact, ds.y, ds.groups, build_compact_huber)
        self.assertGreater(compact_r["logo_r2"], wide["logo_r2"])
        self.assertGreater(compact_h["logo_r2"], wide["logo_r2"])


if __name__ == "__main__":
    unittest.main()
