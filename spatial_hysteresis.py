"""Spatial-block cross-validation and hysteresis thresholding for rare-event rasters.

Self-contained reference module accompanying Tutorial #1:
"Preventing Spatial Leakage and Boosting Rare-Event Segmentation in Python".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class SyntheticRaster:
    """Synthetic 2D geophysical/imagery grid with sparse linear target structures."""

    elevation: np.ndarray
    magnetics: np.ndarray
    gravity: np.ndarray
    target: np.ndarray  # Binary mask (0 or 1), ~1.5% positive rate


def generate_synthetic_raster(
    height: int = 240,
    width: int = 240,
    n_faults: int = 18,
    seed: int = 42,
) -> SyntheticRaster:
    """Generate a reproducible 2D multi-band raster with sparse linear anomalies."""
    rng = np.random.default_rng(seed)
    target = np.zeros((height, width), dtype=np.uint8)

    # Draw smooth curved fracture / fault traces across the 2D grid
    for _ in range(n_faults):
        y0 = rng.uniform(15, height - 15)
        x0 = rng.uniform(15, width - 15)
        angle = rng.uniform(0, 2.0 * np.pi)
        length = rng.uniform(45, 110)
        curvature = rng.uniform(-0.015, 0.015)

        steps = int(length * 2)
        t = np.linspace(0.0, length, steps)
        xs = np.rint(x0 + t * np.cos(angle) - curvature * (t**2) * np.sin(angle)).astype(int)
        ys = np.rint(y0 + t * np.sin(angle) + curvature * (t**2) * np.cos(angle)).astype(int)

        in_bounds = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        target[ys[in_bounds], xs[in_bounds]] = 1

    # Smooth physical background fields (strong spatial autocorrelation!)
    bg_elev = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=14.0)
    bg_mag = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=10.0)
    bg_grav = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=18.0)

    # Subtle physical signatures along the linear structures + realistic sensor noise
    ridge_signal = ndimage.gaussian_filter(target.astype(np.float32), sigma=1.6)
    ridge_broad = ndimage.gaussian_filter(target.astype(np.float32), sigma=3.5)

    # Add distractor blobs (high local amplitude, NOT linear faults)
    distractors = np.zeros((height, width), dtype=np.float32)
    for _ in range(35):
        cy, cx = int(rng.integers(10, height - 10)), int(rng.integers(10, width - 10))
        distractors[cy, cx] = rng.uniform(1.5, 3.0)
    distractors = ndimage.gaussian_filter(distractors, sigma=2.5)

    elevation = (
        10.0 * bg_elev
        + 0.65 * ridge_signal
        + 0.95 * distractors
        + rng.normal(0.0, 0.85, (height, width))
    ).astype(np.float32)

    magnetics = (
        6.0 * bg_mag
        + 0.75 * ridge_broad
        + 1.15 * distractors
        + rng.normal(0.0, 0.95, (height, width))
    ).astype(np.float32)

    gravity = (
        8.0 * bg_grav
        - 0.55 * ridge_signal
        + rng.normal(0.0, 0.85, (height, width))
    ).astype(np.float32)

    return SyntheticRaster(
        elevation=elevation,
        magnetics=magnetics,
        gravity=gravity,
        target=target,
    )


def extract_multiscale_features(raster: SyntheticRaster) -> np.ndarray:
    """Compute multi-scale gradient, Laplacian, and Hessian ridge descriptors.

    Returns an array of shape (height * width, n_features).
    """
    bands = [raster.elevation, raster.magnetics, raster.gravity]
    feature_maps: list[np.ndarray] = []

    for band in bands:
        feature_maps.append(band)
        for sigma in (1.5, 3.5):
            smooth = ndimage.gaussian_filter(band, sigma=sigma)
            gy, gx = np.gradient(smooth)
            grad_mag = np.hypot(gx, gy)
            lap = ndimage.gaussian_laplace(band, sigma=sigma)

            # 2D Hessian eigenvalues capture elongated ridge-like structures
            hyy, hyx = np.gradient(gy)
            _, hxx = np.gradient(gx)
            trace = hxx + hyy
            disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * (hyx**2), 0.0))
            eig_max = 0.5 * (trace + disc)
            eig_min = 0.5 * (trace - disc)
            anisotropy = np.abs(eig_max - eig_min)

            feature_maps.extend([smooth, grad_mag, lap, eig_max, eig_min, anisotropy])

    stacked = np.stack(feature_maps, axis=-1).astype(np.float32)
    return stacked.reshape(-1, stacked.shape[-1])


def spatial_block_ids(height: int, width: int, n_rows: int = 3, n_cols: int = 3) -> np.ndarray:
    """Assign each pixel to a contiguous 2D spatial block (0 .. n_rows*n_cols - 1)."""
    row_bins = np.floor(np.arange(height) * n_rows / height).astype(int)
    col_bins = np.floor(np.arange(width) * n_cols / width).astype(int)
    block_grid = row_bins[:, None] * n_cols + col_bins[None, :]
    return block_grid.ravel()


def iter_spatial_splits(
    height: int,
    width: int,
    n_rows: int = 3,
    n_cols: int = 3,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_indices, val_indices) leaving one contiguous spatial block out."""
    blocks = spatial_block_ids(height, width, n_rows=n_rows, n_cols=n_cols)
    all_idx = np.arange(height * width)
    for block_id in np.unique(blocks):
        val_mask = blocks == block_id
        yield all_idx[~val_mask], all_idx[val_mask]


def distance_tolerant_iou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.2,
    beta: float = 0.8,
    radius: int = 3,
) -> float:
    """Compute Distance-Tolerant Index (DTI) with radial tolerance `radius` pixels.

    Matches geospatial rare-event evaluation where false negatives (beta=0.8)
    are penalized more heavily than false positives (alpha=0.2).
    """
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dist = np.hypot(xx, yy)
    kernel = np.maximum(1.0 - dist / float(radius), 0.0).astype(np.float32)

    t = np.clip(y_true.astype(np.float32), 0.0, 1.0)
    p = np.clip(y_pred.astype(np.float32), 0.0, 1.0)

    t_dil = np.minimum(1.0, ndimage.convolve(t, kernel, mode="constant", cval=0.0))
    p_dil = np.minimum(1.0, ndimage.convolve(p, kernel, mode="constant", cval=0.0))

    tp = float(np.sum(p * t_dil))
    fp = float(np.sum(p * (1.0 - t_dil)))
    fn = float(np.sum(t * (1.0 - p_dil)))
    return tp / (tp + alpha * fp + beta * fn + 1e-12)


def hysteresis_postprocess(
    prob_map: np.ndarray,
    sigma: float = 1.0,
    low_threshold: float = 0.12,
    high_threshold: float = 0.28,
    min_component_size: int = 12,
) -> np.ndarray:
    """Apply Gaussian smoothing, hysteresis thresholding, and tiny-blob pruning.

    Connected regions above `low_threshold` are kept only if they contain at least
    one strong anchor pixel >= `high_threshold` and cover >= `min_component_size` pixels.
    """
    if high_threshold < low_threshold:
        raise ValueError("high_threshold must be >= low_threshold")

    smoothed = (
        ndimage.gaussian_filter(prob_map.astype(np.float32), sigma=sigma)
        if sigma > 0.0
        else prob_map.astype(np.float32)
    )
    low_mask = smoothed >= low_threshold
    labeled, n_components = ndimage.label(low_mask)
    if n_components == 0:
        return np.zeros_like(prob_map, dtype=np.float32)

    sizes = np.bincount(labeled.ravel())
    maxima = ndimage.maximum(smoothed, labels=labeled, index=np.arange(1, n_components + 1))

    keep = np.zeros(n_components + 1, dtype=bool)
    keep[1:] = (maxima >= high_threshold) & (sizes[1:] >= min_component_size)
    return keep[labeled].astype(np.float32)
