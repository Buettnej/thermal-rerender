"""
Re-creation of the DJI AGC: temperature -> gray value, per pixel, depending on the image.

Measured on Mavic 3T images, the camera curve is histogram-based: steep in the
densely populated temperature range, flat in rare ranges. The model is a
plateau histogram equalization (bin counts clipped at `plateau` x mean
occupancy), blended with a linear stretch between robust percentiles:

    u = out_lo + (out_hi - out_lo) * (alpha * HE(T) + (1 - alpha) * LIN(T))

plateau = inf is pure histogram equalization, alpha = 0 a pure stretch.

If the image span (between the percentiles) is smaller than `min_span` kelvin,
the mapping range is widened symmetrically about the image center to
`min_span`: a narrow scene then fills only part of the gray values. The H20T
behaves this way (13 K used on average for a 9.6 K image span); the Mavic 3T
stretches every image fully (min_span = 0).
"""

import itertools
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from thermal_rerender.compare import apply_curve, fit_tone_curve

PLATEAUS = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
P_LOS = (0.0, 0.1, 1.0)
# No 100: the maximum as the upper limit fits training images without
# outliers marginally better at times (H20T: p_hi=100 was chosen), but in use
# it squeezes the rest of the image by 43 % when four 400 °C pixels (sun,
# engine) are present. Robustness comes before the last tenth of a gray value.
P_HIS = (99.0, 99.9)
# Only 0: the minimum span helped nowhere on the test images (the H20T chose
# 0 K, the Mavic 3T 640 chose 10 K and got worse). Add it back for data from
# several flights, e.g. (0, 8, 10, 12, 14, 16, 20).
MIN_SPANS = (0.0,)


@dataclass
class AgcParams:
    plateau: float
    alpha: float
    p_lo: float
    p_hi: float
    out_lo: float
    out_hi: float
    n_bins: int = 1024
    min_span: float = 0.0

    def to_dict(self):
        d = asdict(self)
        d['plateau'] = None if np.isinf(self.plateau) else self.plateau
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d['plateau'] = np.inf if d['plateau'] is None else d['plateau']
        return cls(**d)


def agc(temp: np.ndarray, p: AgcParams) -> np.ndarray:
    """Gray values in [out_lo, out_hi]; non-finite pixels go to out_lo."""
    t = np.asarray(temp, dtype=np.float64)
    ok = np.isfinite(t)
    out = np.full(t.shape, float(p.out_lo))
    if not ok.any():
        return out
    tv = t[ok]
    q_lo, q_hi = np.percentile(tv, [p.p_lo, p.p_hi])
    r_lo, r_hi = q_lo, q_hi                          # mapping range
    if q_hi - q_lo < p.min_span:
        mid = 0.5 * (q_lo + q_hi)
        r_lo, r_hi = mid - 0.5 * p.min_span, mid + 0.5 * p.min_span
    if not r_hi - r_lo > 1e-9:                       # no span: image center
        out[ok] = 0.5 * (p.out_lo + p.out_hi)
        return out
    tc = np.clip(tv, q_lo, q_hi)

    # Histogram equalization as a temperature within [q_lo, q_hi], so that it
    # falls into the (possibly widened) mapping range like the linear part.
    if q_hi - q_lo > 1e-9:
        h, edges = np.histogram(tc, bins=p.n_bins, range=(q_lo, q_hi))
        h = h.astype(np.float64)
        if np.isfinite(p.plateau):
            h = np.minimum(h, p.plateau * h[h > 0].mean())
        cdf = np.concatenate(([0.0], np.cumsum(h))) / h.sum()
        t_he = q_lo + np.interp(tc, edges, cdf) * (q_hi - q_lo)
    else:
        t_he = tc
    v = (p.alpha * t_he + (1 - p.alpha) * tc - r_lo) / (r_hi - r_lo)

    out[ok] = p.out_lo + (p.out_hi - p.out_lo) * v
    return out


def _measured_targets(pairs, step):
    """Per image: temperatures (subsampled) and the curve measured from the JPEG.

    Fitting against the measured characteristic instead of the JPEG itself keeps
    the camera's detail enhancement from disturbing the curve fit.
    """
    out = []
    for pr in pairs:
        j = pr.jpeg
        if j.shape != pr.temp.shape:
            j = cv2.resize(j, pr.temp.shape[::-1], interpolation=cv2.INTER_AREA)
        t = pr.temp[::step, ::step].astype(np.float64)
        g = j[::step, ::step]
        ok = np.isfinite(t)
        tk, gk, _ = fit_tone_curve(t[ok], g[ok])
        out.append((t, ok, apply_curve(t[ok], tk, gk)))
    return out


def fit_agc(pairs, step: int = 2) -> AgcParams:
    """Grid search; out_lo/out_hi per candidate in closed form by least squares.

    Criterion: mean absolute error against the measured characteristic,
    over all pixels of all images.
    """
    data = _measured_targets(pairs, step)
    g_all = np.concatenate([g for _, _, g in data])
    best = None
    for plateau, alpha, p_lo, p_hi, ms in itertools.product(
            PLATEAUS, ALPHAS, P_LOS, P_HIS, MIN_SPANS):
        unit = AgcParams(plateau, alpha, p_lo, p_hi, 0.0, 1.0, min_span=ms)
        v = np.concatenate([agc(t, unit)[ok] for t, ok, _ in data])
        a_mat = np.stack([np.ones_like(v), v], axis=1)
        (a, b), *_ = np.linalg.lstsq(a_mat, g_all, rcond=None)
        mae = float(np.mean(np.abs(a + b * v - g_all)))
        if best is None or mae < best[0]:
            best = (mae, AgcParams(plateau, alpha, p_lo, p_hi, float(a), float(a + b),
                                   min_span=ms))
    return best[1]
