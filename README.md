# Python ML Reliability Tutorials (Reproducible Code & Benchmarks)

Three self-contained, test-verified Python machine learning guides focused on real-world validation pitfalls and post-processing engineering (numpy, scipy, scikit-learn, unittest — zero external dataset downloads required).

| # | Article | Benchmark Script | Key Measured Result | Tests |
| :---: | :--- | :--- | :--- | :---: |
| **01** | [Preventing Spatial Leakage & Rare-Event Calibration](01_spatial_leakage_and_hysteresis.md) | enchmark_01_spatial.py | Random CV inflates PR-AUC by 2.7x (0.1544 vs 0.0571); calibration + hysteresis lifts Spatial-Block DTI from 0.2302 to 0.5590 (+0.3288) | 6/6 |
| **02** | [Regime-Robust Cross-Sectional ML & Feature Neutralization](02_cross_sectional_feature_neutralization.md) | enchmark_02_neutralization.py | Linear per-era feature neutralization flips out-of-sample regime-shift Sharpe from -1.107 (13.3% hit rate) to +1.031 (86.7% hit rate) | 5/5 |
| **03** | [Why 12 Compact Features Beat 132 Wide Features on Grouped Data](03_leave_one_group_out_compact_features.md) | enchmark_03_grouped_cv.py | Wide 132-feature Ridge shows a +0.3240 R2 random-CV illusion (0.4814 vs 0.1574 LOGO); 12-feature Compact Ridge beats it by +0.1285 R2 (0.2859) on unseen groups | 3/3 |

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -v
python benchmark_01_spatial.py
python benchmark_02_neutralization.py
python benchmark_03_grouped_cv.py
```
