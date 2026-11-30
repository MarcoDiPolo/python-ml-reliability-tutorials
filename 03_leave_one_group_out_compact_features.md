# Stop Trusting Random K-Fold on Grouped Data: Why 12 Compact Features Beat 132 Wide Features on Unseen Sites

Adding more features feels like progress. When your training set has only a few hundred subjects collected across a dozen schools, clinics, or recording studios, expanding a 12-feature tabular representation into a 132-feature item-interaction matrix almost always boosts your random cross-validation score.

Yet when you deploy that "better" model to a brand-new school or clinic, accuracy drops.

The reason is simple: on small grouped datasets, high-dimensional features rarely capture deeper domain signal. Instead, they give the model an easy fingerprint of **which training group each row came from**. Random `KFold` rewards that memorization because every group appears in both train and validation splits.

Below is a reproducible Python experiment (`numpy` and `scikit-learn`) that quantifies this trap and shows how **Leave-One-Group-Out (`LOGO`) cross-validation** immediately catches it.

---

## 1. Reproducing the Multi-Site Overfitting Trap

`generate_grouped_dataset()` in `grouped_audio_pipeline.py` builds a deterministic cohort of `540` subjects across `18` groups (`30` per group):

- **`X_compact` (12 features):** Clean, domain-grounded features (such as speech rate, pause ratio, pitch stability, and normalized accuracy) that genuinely predict the continuous outcome across all groups.
- **`X_wide` (132 features):** The same `12` compact features plus `120` fine-grained item/recording features that carry idiosyncratic per-site fingerprints (room acoustics, microphone response, or local curriculum quirks).

Each group also has a real baseline shift (`group_shift`), just like real-world schools or hospital cohorts.

---

## 2. Auditing Random 5-Fold vs Leave-One-Group-Out CV

`evaluate_random_vs_logo()` trains the exact same regularized `RidgeCV` pipeline twice: once with `KFold(n_splits=5, shuffle=True)` and once with `LeaveOneGroupOut()` holding out one entire group per fold.

```python
oof_logo = np.zeros(len(y), dtype=np.float64)
for tr_idx, va_idx in LeaveOneGroupOut().split(X, y, groups):
    model = builder()
    model.fit(X[tr_idx], y[tr_idx])
    oof_logo[va_idx] = model.predict(X[va_idx])
```

Running `python run_benchmark.py` exposes the illusion in black and white:

| Model & Feature Set | Random 5-Fold R2 | LOGO Unseen-Group R2 | Random-CV Illusion Gap |
| :--- | :---: | :---: | :---: |
| Wide Ridge (132 features) | `0.4814` | `0.1574` | **`+0.3240`** |
| **Compact Ridge (12 features)** | `0.3242` | **`0.2859`** | `+0.0382` |
| Compact Huber (12 features) | `0.2227` | `0.2004` | `+0.0224` |
| Compact Ridge + Huber Blend (LOGO) | *(strict LOGO)* | `0.2640` | n/a |

Look closely at the top two rows:

- If you trust random 5-Fold CV, the 132-feature wide model appears to crush the compact model (`0.4814` vs `0.3242`).
- The moment you evaluate on **unseen groups** via `LeaveOneGroupOut`, the wide model collapses by `-0.3240` down to `0.1574`. Meanwhile, the 12-feature compact Ridge holds steady at **`0.2859`** — beating the wide model by **`+0.1285 R2`** where it actually counts.

---

## 3. Three Practical Rules for Small Grouped ML Pipelines

1. **Match your split to your deployment boundary.** If production predictions happen on new users, new schools, or new devices, random `KFold` is invalid. Use `LeaveOneGroupOut` or `GroupKFold` from day one.
2. **Respect the `p << n` budget.** With `500` rows and `18` groups, regularization alone (`RidgeCV`) cannot prevent `120` site-confounded columns from stealing weight from true predictors. Aggregate noisy item matrices into compact, physically meaningful summaries first.
3. **Turn leakage checks into unit tests.** In `test_grouped_audio_pipeline.py`, `python -m unittest discover -v` runs 3 automated assertions (`2.559s`) verifying both the random-CV illusion gap and the unseen-group advantage of compact representations.

Before spending another week tuning tree depth or adding 100 new interaction columns to a small grouped dataset, run a `LeaveOneGroupOut` audit. Deleting leaky high-dimensional features is often the single highest-ROI change you can ship.
