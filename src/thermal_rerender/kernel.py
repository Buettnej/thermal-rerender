"""
Approach 1: the camera's detail enhancement as a learned linear filter.

From image pairs (input u = gray value after the characteristic, target =
camera JPEG) a kernel k is determined by least squares:  target ~ correlate(u, k).
No assumption about its shape -- it takes over the measured band-pass as it
is, and with super-resolution the upscaling as well.

It is then made point-symmetric (a camera has no preferred direction between
left and right; this halves the free parameters) and normalized to sum 1 so
that the brightness stays at the characteristic.
"""

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from thermal_rerender.detail import _Target, _amplitude, _crop, _split, gain_curve


def apply_kernel(u: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Correlation with k, border reflected. For point-symmetric k this equals convolution."""
    return cv2.filter2D(np.asarray(u, np.float64), cv2.CV_64F, k,
                        borderType=cv2.BORDER_REFLECT)


@dataclass
class KernelGain:
    """Amplitude-dependent gain of the kernel (g_hi = 1): small detail is
    attenuated by g_lo, detail from about knee upward is taken over fully."""
    g_lo: float
    knee: float

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(g_lo=float(d['g_lo']), knee=float(d['knee']))


def apply_kernel_adaptive(u: np.ndarray, k: np.ndarray, kg: KernelGain) -> np.ndarray:
    """u + G(a)*d1 with d1 = apply_kernel(u, k) - u, a = GaussianBlur(|d1|, 1), g_hi = 1."""
    u = np.asarray(u, np.float64)
    d1 = apply_kernel(u, k)
    d1 -= u
    a = cv2.GaussianBlur(np.abs(d1), (0, 0), 1.0)
    d1 *= gain_curve(a, kg.g_lo, 1.0, kg.knee)
    d1 += u
    return d1


def _usable(target, size, margin):
    """Pixels without border influence and without saturated target pixels.

    Only the saturated pixels themselves are dropped, not their surroundings. In
    thermal_rerender.compare the surroundings helped against the distortion from
    clipping (there with an unsharp mask as the model); this does not hold for
    the freely learned kernel: with a noisy target and ~3 % saturation, excluding
    the surroundings pushed the center coefficient down to 82 % of the true value,
    excluding only the pixels themselves to 92 %, no exclusion at all to 93 %
    (test_noisy_saturated_targets_keep_gain).
    """
    m = np.zeros(target.shape, bool)
    m[margin:-margin or None, margin:-margin or None] = True
    return m & (target > 0.5) & (target < 254.5)


def fit_kernel(inputs, targets, size: int, ridge: float = 1e-3,
               margin: int = None, max_pixels: int = 40000, seed: int = 0) -> np.ndarray:
    """Kernel size x size from pairs (u_i, target_i), normal equations accumulated.

    What is fitted is the deviation from the identity kernel, k = delta + k', on
    mean-free images:  (target - u) ~ correlate(u - mean(u), k').
    This is exact as long as sum(k) = 1, which is what the kernel is normalized
    to anyway. The ridge term therefore pulls toward "no enhancement" instead of
    toward zero, and it scales with the signal variance: on the raw values the
    DC component (~128^2) dominates the diagonal of A^T A, and even ridge=1e-6
    bent the kernel by 0.1 in the sparsely populated high frequencies.

    ridge is relative: lambda = ridge * mean diagonal of A^T A.
    At most max_pixels randomly drawn equations per image.
    """
    if size % 2 == 0:
        raise ValueError('Kernel size must be odd')
    r = size // 2
    margin = r if margin is None else max(margin, r)
    rng = np.random.default_rng(seed)
    n = size * size
    ata = np.zeros((n, n))
    atb = np.zeros(n)
    for u, y in zip(inputs, targets):
        u = np.asarray(u, np.float64)
        y = np.asarray(y, np.float64)
        ys, xs = np.nonzero(_usable(y, size, margin))
        res = y - u                                    # target of the deviation k'
        uc = u - u.mean()
        win = sliding_window_view(np.pad(uc, r, mode='reflect'), (size, size))
        if len(ys) > max_pixels:
            pick = rng.choice(len(ys), max_pixels, replace=False)
            ys, xs = ys[pick], xs[pick]
        for s in range(0, len(ys), 5000):
            a = win[ys[s:s + 5000], xs[s:s + 5000]].reshape(-1, n)
            ata += a.T @ a
            atb += a.T @ res[ys[s:s + 5000], xs[s:s + 5000]]
    lam = ridge * np.trace(ata) / n
    k = np.linalg.solve(ata + lam * np.eye(n), atb).reshape(size, size)
    k[r, r] += 1.0                                     # k = delta + k'
    k = 0.5 * (k + k[::-1, ::-1])
    return k / k.sum()


KG_G_LOS = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
KG_KNEES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def fit_kernel_gain(inputs, targets, k: np.ndarray, margin: int = 8) -> KernelGain:
    """Grid over g_lo and knee (g_hi = 1) for the fixed kernel k, criterion J
    (detail.objective: MAE + distance of noise and edges from the camera) on the
    rounded result, averaged over the images. On a tie, g_lo = 1 (no
    attenuation) wins, then the smaller knee."""
    grid = [(g_lo, knee) for knee in KG_KNEES for g_lo in sorted(KG_G_LOS, reverse=True)]
    total = np.zeros(len(grid))
    for u, y in zip(inputs, targets):
        tgt = _Target(y, margin)
        u = np.asarray(u, np.float64)
        d1 = apply_kernel(u, k) - u
        uc, dc, ac = _crop(u, margin), _crop(d1, margin), _crop(_amplitude(d1), margin)
        for knee in KG_KNEES:
            lo, hi = _split(dc, ac, knee)
            for i, (g_lo, kn) in enumerate(grid):
                if kn == knee:
                    total[i] += tgt.j_parts(uc, lo, hi, g_lo, 1.0)
    best = min(range(len(grid)), key=lambda i: (total[i], -grid[i][0], grid[i][1]))
    g_lo, knee = grid[best]
    return KernelGain(g_lo=float(g_lo), knee=float(knee))
