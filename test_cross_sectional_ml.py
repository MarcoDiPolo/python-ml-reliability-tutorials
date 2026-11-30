"""Automated unit tests for cross_sectional_ml.py (unittest / pytest compatible)."""

from __future__ import annotations

import unittest
import numpy as np

from cross_sectional_ml import (
    cross_sectional_rank,
    era_pearson_metrics,
    exponential_era_weights,
    generate_synthetic_panel,
    neutralize_by_era,
)


class TestCrossSectionalML(unittest.TestCase):
    def test_rank_normalization_is_centered_within_each_era(self) -> None:
        eras = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        vals = np.array([10.0, 2.0, 5.0, 1.0, -5.0, 100.0, 0.0, 50.0])
        ranked = cross_sectional_rank(vals, eras)
        self.assertAlmostEqual(float(np.mean(ranked[:4])), 0.0, places=6)
        self.assertAlmostEqual(float(np.mean(ranked[4:])), 0.0, places=6)
        self.assertAlmostEqual(float(np.min(ranked)), -0.5, places=6)
        self.assertAlmostEqual(float(np.max(ranked)), 0.5, places=6)

    def test_exponential_weights_are_monotonic_and_normalized(self) -> None:
        eras = np.array([0, 10, 20, 30, 40])
        w = exponential_era_weights(eras, half_life=20.0)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)
        self.assertTrue(np.all(np.diff(w) > 0))
        with self.assertRaises(ValueError):
            exponential_era_weights(eras, half_life=0.0)

    def test_full_neutralization_removes_linear_exposure_per_era(self) -> None:
        rng = np.random.default_rng(7)
        eras = np.repeat(np.arange(3), 100)
        X = rng.normal(0.0, 1.0, size=(300, 3))
        preds = 2.5 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.5, size=300)

        neut = neutralize_by_era(preds, X, eras, proportion=1.0, ridge_eps=1e-8)
        for era in range(3):
            m = eras == era
            for j in range(3):
                corr = abs(float(np.corrcoef(neut[m], X[m, j])[0, 1]))
                self.assertLess(corr, 1e-4)

    def test_neutralization_rejects_out_of_range_proportion(self) -> None:
        with self.assertRaises(ValueError):
            neutralize_by_era(np.ones(10), np.ones((10, 2)), np.zeros(10), proportion=1.2)

    def test_panel_is_deterministic_and_metrics_are_finite(self) -> None:
        p1 = generate_synthetic_panel(n_eras=10, stocks_per_era=50, n_features=12, seed=99)
        p2 = generate_synthetic_panel(n_eras=10, stocks_per_era=50, n_features=12, seed=99)
        np.testing.assert_array_equal(p1.target, p2.target)
        metrics = era_pearson_metrics(p1.target, p1.target, p1.eras)
        self.assertAlmostEqual(metrics["mean_corr"], 1.0, places=6)
        self.assertEqual(metrics["hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
