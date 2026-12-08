"""
Approach 2: detail enhancement as a base/detail decomposition (DDE scheme).

    v = G_denoise * u                              noise suppression (0 = off)
    B = bilateral(v; sigma_space, sigma_range)      edge-preserving base
    d = v - B                                      detail layer
    g = B + gain * d * d^2 / (d^2 + coring^2)       amplified, small detail clipped

Unlike the linear kernel (approach 1), this hardly amplifies high edges (the
bilateral filter leaves them in the base) and does not amplify small noise at
all (coring). Whether the camera works this way is decided by the measurement
in fit.py.

The upfront smoothing is there for the H20T: its camera image is smooth where
the re-creation without it visibly lifts the sensor noise at gain ~2.5.
Parameter files without `denoise` load as 0 and thus behave as before.
"""

import itertools
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from thermal_rerender.measures import HP_SIGMA, _highpass, camera_masks, edge_strength, noise_flat

SIGMA_SPACES = (1.0, 1.5, 2.0, 3.0, 4.0)
SIGMA_RANGES = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 1e4)       # 1e4: practically Gaussian, no edge preservation
CORINGS = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)
# Only 0: the pre-smoothing did not help the H20T and drove the gain on the
# Mavic 3T 640 up to 4.3 without any benefit. Add it back for testing, e.g.
# (0, 0.5, 0.75, 1.0, 1.5).
DENOISES = (0.0,)


@dataclass
class DetailParams:
    sigma_space: float
    sigma_range: float
    gain: float
    coring: float
    denoise: float = 0.0
    # Amplitude-dependent gain: G(a) = g_lo + (g_hi - g_lo) a^2 / (a^2 + knee^2).
    # None (g_lo missing) = old formula with constant gain.
    g_lo: float | None = None
    g_hi: float | None = None
    knee: float | None = None

    def __post_init__(self):
        if len({self.g_lo is None, self.g_hi is None, self.knee is None}) != 1:
            raise ValueError('g_lo, g_hi and knee must either all be set or all be missing')

    def to_dict(self):
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _base(u, sigma_space, sigma_range):
    return cv2.bilateralFilter(np.asarray(u, np.float32), d=0,
                               sigmaColor=float(sigma_range),
                               sigmaSpace=float(sigma_space)).astype(np.float64)


def _cored(d, coring):
    if coring <= 0:
        return d
    d2 = d * d
    return d * d2 / (d2 + coring * coring)


def _denoised(u, sigma):
    u = np.asarray(u, np.float64)
    return cv2.GaussianBlur(u, (0, 0), sigma) if sigma > 0 else u


def gain_curve(a: np.ndarray, g_lo: float, g_hi: float, knee: float) -> np.ndarray:
    """G(a) = g_lo + (g_hi - g_lo) * a^2 / (a^2 + knee^2); at a = knee the mean."""
    a2 = np.asarray(a, np.float64) ** 2
    return g_lo + (g_hi - g_lo) * a2 / (a2 + float(knee) ** 2 + 1e-300)


def detail(u: np.ndarray, p: DetailParams) -> np.ndarray:
    u = _denoised(u, p.denoise)
    b = _base(u, p.sigma_space, p.sigma_range)
    if p.g_lo is None:
        return b + p.gain * _cored(u - b, p.coring)
    d = u - b                                  # gain and coring drop out, the curve replaces them
    a = cv2.GaussianBlur(np.abs(d), (0, 0), 1.0)
    return b + gain_curve(a, p.g_lo, p.g_hi, p.knee) * d


def fit_detail(inputs, targets, margin: int = 8) -> DetailParams:
    """Grid search over denoise, sigma_space, sigma_range, coring; gain in closed form.

    The border and saturated target pixels themselves are excluded (as with the
    kernel, see kernel._usable). Criterion: mean squared error.
    """
    masks = []
    for y in targets:
        m = np.zeros(np.shape(y), bool)
        m[margin:-margin, margin:-margin] = True
        masks.append(m & (np.asarray(y) > 0.5) & (np.asarray(y) < 254.5))
    best = None
    for dn in DENOISES:
        vs = [_denoised(u, dn) for u in inputs]
        for ss, sr in itertools.product(SIGMA_SPACES, SIGMA_RANGES):
            bases = [_base(v, ss, sr) for v in vs]
            for c in CORINGS:
                xs, ys = [], []
                for v, y, b, m in zip(vs, targets, bases, masks):
                    xs.append(_cored(v - b, c)[m])
                    ys.append((np.asarray(y, np.float64) - b)[m])
                x, yv = np.concatenate(xs), np.concatenate(ys)
                gain = float(x @ yv / (x @ x + 1e-12))
                mse = float(np.mean((yv - gain * x) ** 2))
                if best is None or mse < best[0]:
                    best = (mse, DetailParams(ss, sr, gain, c, dn))
    return best[1]


# --------------------------------------------------------------------------
# Fitting the amplitude-dependent gain with objective J
# --------------------------------------------------------------------------
#
#   J = MAE + |noise(pred) - noise(camera)| + |edges(pred) - edges(camera)|
#
# per image on the rounded uint8 result on the output grid, without border
# (margin, in fit.py = fit.MARGIN as in evaluate()), masks from the cropped
# camera image; the MAE excludes saturated camera pixels (specification;
# evaluate() and the adoption rule in fit.accept count all pixels instead).
# J is averaged per image, so |noise - camera| is too, per image; fit.accept
# instead compares the medians over the test images. Coarse to fine: first the
# structure (denoise, sigma_space, sigma_range) with a few gain curves on a few
# images, then for the best structures g_lo, g_hi, knee (grid + pattern search,
# fit_detail_adaptive).

ADAPTIVE_DENOISES = (0.0, 0.5)
# Structure stage: (g_lo, g_hi, knee) per structure, on at most COARSE_MAX_IMAGES images;
# the best COARSE_TOP structures go on to the gain stage.
COARSE_GAINS = tuple(itertools.product((0.5, 1.0), (1.5, 3.0), (2.0, 6.0)))
COARSE_TOP = 3
COARSE_MAX_IMAGES = 6
# Gain stage: grid with every other value (edge values always included), then
# pattern search on the full grid (neighbors +-1 per axis) until nothing improves.
G_LOS = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
G_HIS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)          # cap 4 (m3t_sr edges unreachable)
KNEES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
REFINE_MAX_STEPS = 10
LAMBDA_NOISE = 1.0
LAMBDA_EDGE = 1.0


def _crop(x, margin):
    x = np.asarray(x)
    return np.ascontiguousarray(x[margin:-margin, margin:-margin]) if margin > 0 else x


def _cam_terms(cam, masks):
    hp = _highpass(cam)
    return noise_flat(cam, masks[0], hp), edge_strength(cam, masks[1], hp)


def objective(pred_u8, cam, masks, mae_mask) -> float:
    """J of one image:  MAE (on mae_mask) + |noise - camera| + |edges - camera|.

    pred_u8, cam, masks (measures.camera_masks of the camera image) and mae_mask
    on the same, already cropped grid. Noise and edges exactly as in
    measures.image_measures, hence as in fit.evaluate()."""
    cam = np.asarray(cam, np.float64)
    p = np.asarray(pred_u8, np.float64)
    hp = _highpass(p)
    cam_noise, cam_edges = _cam_terms(cam, masks)
    mae = float(np.mean(np.abs(p[mae_mask] - cam[mae_mask]))) if mae_mask.any() else 0.0
    return (mae + LAMBDA_NOISE * abs(noise_flat(p, masks[0], hp) - cam_noise)
            + LAMBDA_EDGE * abs(edge_strength(p, masks[1], hp) - cam_edges))


class _Target:
    """Cropped camera image with masks and reference values; j() computes J like
    objective(), only faster (OpenCV with masks instead of indexing)."""

    def __init__(self, y, margin):
        self.cam = _crop(np.asarray(y, np.float64), margin)
        flat, edge, hot = camera_masks(self.cam)
        mae_mask = (self.cam > 0.5) & (self.cam < 254.5)
        self.masks, self.mae_mask = (flat, edge, hot), mae_mask
        self.noise, self.edges = _cam_terms(self.cam, self.masks)
        self._m = [m.astype(np.uint8) if m.any() else None for m in (mae_mask, flat, edge)]

    def j_u8(self, p_u8):
        p = p_u8.astype(np.float64)
        hp = p - cv2.GaussianBlur(p, (0, 0), HP_SIGMA)
        mae_m, flat_m, edge_m = self._m
        mae = cv2.mean(cv2.absdiff(p, self.cam), mask=mae_m)[0] if mae_m is not None else 0.0
        noise = float(cv2.meanStdDev(hp, mask=flat_m)[1][0, 0]) if flat_m is not None else 0.0
        edges = cv2.mean(np.abs(hp), mask=edge_m)[0] if edge_m is not None else 0.0
        return mae + LAMBDA_NOISE * abs(noise - self.noise) + LAMBDA_EDGE * abs(edges - self.edges)

    def j(self, pred):
        """J for a floating-point image (cropped): rounded, clipped to [0, 255]."""
        return self.j_u8(np.clip(np.round(pred), 0, 255).astype(np.uint8))

    def j_parts(self, bc, lo, hi, g_lo, g_hi):
        """J for bc + g_lo*lo + g_hi*hi (rounded like np.round, saturated)."""
        t = cv2.scaleAdd(lo, float(g_lo), bc)
        return self.j_u8(cv2.addWeighted(t, 1.0, hi, float(g_hi), 0.0, dtype=cv2.CV_8U))


def _amplitude(d):
    """a = Gauss(|d|, 1) as in detail()."""
    return cv2.GaussianBlur(np.abs(d), (0, 0), 1.0)


def _split(dc, ac, knee):
    """d -> (d*(1-w), d*w) with w = a^2/(a^2+knee^2), such that
    b + g_lo*lo + g_hi*hi = b + G(a)*d (G as in gain_curve)."""
    w = gain_curve(ac, 0.0, 1.0, knee)
    hi = dc * w
    return dc - hi, hi


def _eval(inputs, tgts, structs, gains, margin):
    """Mean J per (structure, gain); image as the outer loop to keep memory use low."""
    out = np.zeros((len(structs), len(gains)))
    knees = sorted({g[2] for g in gains})
    for u, tgt in zip(inputs, tgts):
        vs = {}
        for si, (dn, ss, sr) in enumerate(structs):
            if dn not in vs:
                vs[dn] = _denoised(u, dn)
            v = vs[dn]
            b = _base(v, ss, sr)
            d = v - b
            bc, dc, ac = _crop(b, margin), _crop(d, margin), _crop(_amplitude(d), margin)
            for knee in knees:
                lo, hi = _split(dc, ac, knee)
                for gi, (g_lo, g_hi, kn) in enumerate(gains):
                    if kn == knee:
                        out[si, gi] += tgt.j_parts(bc, lo, hi, g_lo, g_hi)
    return out / max(len(tgts), 1)


def _every_other(vals):
    n = len(vals)
    return [vals[i] for i in sorted(set(range(0, n, 2)) | {n - 1})]


def _refine_gains(inputs, tgts, struct, margin):
    """Grid with every other value, then pattern search on the full grid."""
    axes = (tuple(G_LOS), tuple(G_HIS), tuple(KNEES))
    seen = {}

    def run(points):
        new = [p for p in points if p not in seen]
        if new:
            js = _eval(inputs, tgts, [struct], [tuple(ax[i] for ax, i in zip(axes, p)) for p in new],
                       margin)[0]
            seen.update(zip(new, js))

    start = [(i, j, k) for i in range(len(axes[0])) for j in range(len(axes[1]))
             for k in range(len(axes[2]))
             if axes[0][i] in _every_other(axes[0]) and axes[1][j] in _every_other(axes[1])
             and axes[2][k] in _every_other(axes[2])]
    run(start)
    best = min(seen, key=lambda p: (seen[p], p))
    for _ in range(REFINE_MAX_STEPS):
        nb = [tuple(c + o for c, o in zip(best, off))
              for off in itertools.product((-1, 0, 1), repeat=3) if any(off)]
        nb = [p for p in nb if all(0 <= c < len(ax) for c, ax in zip(p, axes))]
        run(nb)
        new_best = min(seen, key=lambda p: (seen[p], p))
        if new_best == best:
            break
        best = new_best
    return seen[best], tuple(ax[i] for ax, i in zip(axes, best))


def fit_detail_adaptive(inputs, targets, margin: int = 8) -> DetailParams:
    """Coarse to fine over denoise, sigma_space, sigma_range, knee, g_lo, g_hi;
    criterion J (objective), averaged over the images.

    1. Structure: every (denoise, sigma_space, sigma_range) with the curves
       COARSE_GAINS on the first COARSE_MAX_IMAGES images, best value per structure.
    2. Gain: for the COARSE_TOP best structures on all images,
       grid + pattern search (_refine_gains).
    """
    inputs = [np.asarray(u, np.float64) for u in inputs]
    tgts = [_Target(y, margin) for y in targets]
    structs = list(itertools.product(ADAPTIVE_DENOISES, SIGMA_SPACES, SIGMA_RANGES))
    n_c = COARSE_MAX_IMAGES
    coarse = _eval(inputs[:n_c], tgts[:n_c], structs, list(COARSE_GAINS), margin)
    order = np.argsort(coarse.min(axis=1), kind='stable')[:COARSE_TOP]
    best = None
    for si in order:
        j, (g_lo, g_hi, knee) = _refine_gains(inputs, tgts, structs[si], margin)
        if best is None or j < best[0]:
            dn, ss, sr = structs[si]
            best = (j, DetailParams(ss, sr, 1.0, 0.0, dn, g_lo=g_lo, g_hi=g_hi, knee=knee))
    return best[1]
