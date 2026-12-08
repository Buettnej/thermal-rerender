"""
Tone correction: a curve applied after the AGC that removes the remaining
brightness offset from the camera (median camera gray value per AGC gray bin).
"""

import numpy as np


def fit_tone(inputs, targets, step: int = 4, margin: int = 8) -> np.ndarray:
    """inputs: AGC outputs at native resolution; targets: camera gray values on
    the same grid. The border (margin) is skipped, every step-th pixel is used,
    saturated camera pixels count. Result: 256 values, monotonic, in [0, 255]."""
    bins, vals = [], []
    for u, t in zip(inputs, targets):
        u = np.asarray(u, np.float64)
        t = np.asarray(t, np.float64)
        if margin > 0:
            u = u[margin:-margin, margin:-margin]
            t = t[margin:-margin, margin:-margin]
        u = u[::step, ::step]
        t = t[::step, ::step]
        bins.append(np.clip(np.round(u), 0, 255).astype(np.intp).ravel())
        vals.append(t.ravel())
    bins = np.concatenate(bins)
    vals = np.concatenate(vals)
    grid = np.arange(256)
    med = np.full(256, np.nan)
    for b in np.unique(bins):
        med[b] = np.median(vals[bins == b])
    filled = np.isfinite(med)
    if not filled.any():
        return grid.astype(np.float64)
    med[filled] = np.maximum.accumulate(med[filled])
    lut = np.interp(grid, grid[filled], med[filled])
    return np.clip(lut, 0.0, 255.0)


def apply_tone(u: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply the curve to floating-point gray values (linear interpolation)."""
    return np.interp(u, np.arange(256), lut)
