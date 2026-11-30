"""Automated unit tests for spatial_hysteresis.py (pytest and unittest compatible)."""

from __future__ import annotations

import unittest
import numpy as np

from spatial_hysteresis import (
    distance_tolerant_iou,
    extract_multiscale_features,
    generate_synthetic_raster,
    hysteresis_postprocess,
    iter_spatial_splits,
)


class TestSpatialHysteresis(unittest.TestCase):
    def test_synthetic_raster_is_deterministic_and_sparse(self) -> None:
        r1 = generate_synthetic_raster(height=80, width=80, n_faults=6, seed=123)
        r2 = generate_synthetic_raster(height=80, width=80, n_faults=6, seed=123)
        np.testing.assert_array_equal(r1.target, r2.target)
        np.testing.assert_array_equal(r1.elevation, r2.elevation)
        pos_rate = float(r1.target.mean())
        self.assertGreater(pos_rate, 0.005)
        self.assertLess(pos_rate, 0.15)

    def test_feature_extractor_shape_and_finiteness(self) -> None:
        r = generate_synthetic_raster(height=64, width=64, n_faults=5, seed=7)
        X = extract_multiscale_features(r)
        self.assertEqual(X.shape, (64 * 64, 39))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_spatial_splits_partition_without_overlap(self) -> None:
        h, w = 60, 60
        seen = np.zeros(h * w, dtype=int)
        for tr_idx, va_idx in iter_spatial_splits(h, w, n_rows=3, n_cols=3):
            self.assertEqual(len(np.intersect1d(tr_idx, va_idx)), 0)
            self.assertEqual(len(tr_idx) + len(va_idx), h * w)
            seen[va_idx] += 1
        np.testing.assert_array_equal(seen, np.ones(h * w, dtype=int))

    def test_distance_tolerant_iou_bounds_and_shift_tolerance(self) -> None:
        y_true = np.zeros((30, 30), dtype=np.float32)
        y_true[15, 5:25] = 1.0

        self.assertAlmostEqual(distance_tolerant_iou(y_true, y_true), 1.0, places=5)
        self.assertAlmostEqual(distance_tolerant_iou(y_true, np.zeros_like(y_true)), 0.0, places=5)

        # Prediction shifted by 1 pixel should still score high under R=3 tolerance
        shifted = np.zeros_like(y_true)
        shifted[16, 5:25] = 1.0
        self.assertGreater(distance_tolerant_iou(y_true, shifted, radius=3), 0.70)

    def test_hysteresis_prunes_isolated_noise_and_keeps_connected_ridge(self) -> None:
        prob = np.zeros((40, 40), dtype=np.float32)
        # Connected weak ridge anchored by a strong core
        prob[20, 5:25] = 0.18
        prob[20, 12:15] = 0.45
        # Isolated weak speck (no strong anchor, tiny size)
        prob[5:7, 5:7] = 0.20

        out = hysteresis_postprocess(
            prob,
            sigma=0.0,
            low_threshold=0.15,
            high_threshold=0.40,
            min_component_size=10,
        )
        self.assertEqual(float(out[20, 10]), 1.0)
        self.assertEqual(float(out[5, 5]), 0.0)

    def test_hysteresis_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            hysteresis_postprocess(np.zeros((10, 10)), low_threshold=0.5, high_threshold=0.2)


if __name__ == "__main__":
    unittest.main()
