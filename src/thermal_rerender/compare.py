"""
Compare a WhiteHot JPEG from a DJI thermal camera with the radiometric data of
the same capture and split the difference into two parts:

1. a characteristic  gray value = f(temperature), per pixel (AGC, gamma,
   histogram equalization). Fitted as a monotonic curve over equally populated
   temperature quantiles, hence without any assumption about its shape.
2. a spatial residual  JPEG - f(T): sharpening/DDE, noise suppression,
   upscaling, JPEG artifacts -- everything that does not depend on the pixel
   value alone.

For (2) an unsharp-mask model

    residual ~ a * (f(T) - G_sigma * f(T))

is fitted over several sigma, and the transfer function
sqrt(P_JPEG / P_f(T)) is averaged radially (P = power spectrum).

Reading the result
------------------
* Narrow cloud in the scatter plot, small residual  -> pure characteristic.
* a > 0, transfer > 1 at high frequencies            -> sharpening / DDE.
* a < 0, transfer < 1 at high frequencies            -> smoothing / noise suppression.
* Residual shows edges with a one-sided fringe       -> offset between the images.
  The script estimates it by phase correlation and compensates for it before
  it evaluates the residual -- otherwise an offset looks like edge enhancement.

The thresholds in the summary are rules of thumb, not a statistical test.
They do not replace looking at the residual image itself.

Temperature data
----------------
* .npy, .tif/.tiff/.png (via cv2, 16 bit or float32)
* .txt/.csv/.asc (ASCII; non-numeric header lines are skipped,
  separator ; tab space or comma, decimal comma is detected)
* .raw (binary, e.g. from the DJI Thermal SDK: dirp_measure delivers int16 in
  0.1 °C -> --raw-dtype int16 --scale 0.1; dirp_measure_ex delivers float32 in
  °C -> --raw-dtype float32). Without --shape the shape is derived from the
  JPEG (same or half size).

The unit does not matter for the decomposition (the characteristic absorbs any
monotonic conversion); --scale/--offset only serve for the axis labels.

If the temperatures come at a lower resolution than the JPEG (Mavic 3T:
640x512 radiometric, 1280x1024 in super-resolution mode), --grid jpeg
(default) upsamples the temperatures, --grid temp downsamples the JPEG.
In the first case f(T) lacks all components above the Nyquist frequency of the
temperature data; this range is shaded gray in the spectrum and does not enter
the evaluation.

Usage
-----
    thermal-rerender-compare DJI_0001_T.JPG DJI_0001_T.raw \\
        --raw-dtype int16 --scale 0.1
    thermal-rerender-compare image.jpg image.csv --out-dir out/dji_render
    thermal-rerender-compare DJI_0001_T.JPG          # R-JPEG alone: its raw data or SDK degC

Output: <out-dir>/<jpeg-stem>_comparison.png and _summary.txt
"""

import argparse
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

SIGMAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_jpeg_gray(path):
    """Gray image (float64) and the maximum deviation between the channels.

    WhiteHot is gray, R=G=B up to JPEG noise. A large deviation means the image
    was captured in a color palette, and then the comparison measures the
    palette too.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'JPEG not readable: {path}')
    img = img.astype(np.float64)
    spread = float(np.max(img.max(axis=2) - img.min(axis=2)))
    return img.mean(axis=2), spread


def _parse_ascii(path):
    rows = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if re.search(r'[;\t ]', s):
                tokens = [t for t in re.split(r'[;\t ]+', s) if t]
                tokens = [t.replace(',', '.') for t in tokens]
            else:
                tokens = [t for t in s.split(',') if t]
            try:
                rows.append([float(t) for t in tokens])
            except ValueError:
                continue                      # header or comment line
    if not rows:
        raise SystemExit(f'No numeric lines found in: {path}')
    widths = [len(r) for r in rows]
    width = max(set(widths), key=widths.count)
    dropped = sum(w != width for w in widths)
    if dropped:
        print(f'  Note: dropped {dropped} lines with a differing column count')
    return np.array([r for r in rows if len(r) == width], dtype=np.float64)


def load_temperature(path, jpeg_shape, raw_dtype='float32', shape=None,
                     scale=1.0, offset=0.0):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        t = np.load(path)
    elif ext in ('.tif', '.tiff', '.png'):
        t = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if t is None:
            raise SystemExit(f'Temperature image not readable: {path}')
    elif ext in ('.txt', '.csv', '.asc', '.dat'):
        t = _parse_ascii(path)
    elif ext == '.raw':
        flat = np.fromfile(path, dtype=np.dtype(raw_dtype))
        if shape is not None:
            w, h = shape
        else:
            h0, w0 = jpeg_shape
            for h, w in ((h0, w0), (h0 // 2, w0 // 2)):
                if h * w == flat.size:
                    break
            else:
                raise SystemExit(
                    f'{flat.size} values fit neither {w0}x{h0} nor half that '
                    f'size -- give --shape WxH or --raw-dtype')
        t = flat[: w * h].reshape(h, w)
    else:
        raise SystemExit(f'Unknown format: {ext}')
    if t.ndim == 3:
        t = t[..., 0]
    return t.astype(np.float64) * scale + offset


def load_rjpeg(path, source='auto'):
    """Gray image, channel deviation, data and a label from one DJI R-JPEG.

    The data are those of read_rjpeg (SDK degC, approx. degC or raw counts);
    the target is the embedded camera image.
    """
    from thermal_rerender import sdk
    from thermal_rerender.rjpeg import RjpegError, read_rjpeg
    try:
        frame = read_rjpeg(path, source)
    except (RjpegError, sdk.SdkError) as e:
        raise SystemExit(f'R-JPEG not readable: {e}') from None
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR).astype(np.float64)
    spread = float(np.max(bgr.max(axis=2) - bgr.min(axis=2)))
    label = f'{path} (embedded, {frame.source}: {frame.unit})'
    return frame.image.astype(np.float64), spread, frame.data.astype(np.float64), label


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------

def _zscore(a):
    return ((a - a.mean()) / (a.std() + 1e-12)).astype(np.float64)


def estimate_shift(ref, moving):
    """Offset (dx, dy) by which `moving` is shifted relative to `ref`.

    Phase correlation responds to edges, not to absolute values, and therefore
    also works between temperature and gray value, which are separated by an
    unknown monotonic characteristic.
    """
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F)
    (dx, dy), response = cv2.phaseCorrelate(_zscore(ref), _zscore(moving), win)
    return float(dx), float(dy), float(response)


def shift_image(img, dx, dy):
    m = np.float64([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, img.shape[::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------
# Characteristic
# --------------------------------------------------------------------------

def fit_tone_curve(t, g, n_bins=200):
    """Monotonic characteristic g = f(t) as support points (t_k, g_k).

    The pixels are sorted by temperature and split into equally sized groups;
    per group the median of t and g. The median rather than the mean, so that the
    fringes of a sharpening (symmetric about the edge) do not shift the curve.
    Monotonicity is enforced via the running maximum, the direction (WhiteHot
    rising, BlackHot falling) from the correlation.
    """
    tf, gf = t.ravel(), g.ravel()
    order = np.argsort(tf, kind='stable')
    groups = np.array_split(order, n_bins)
    tk = np.array([np.median(tf[i]) for i in groups])
    gk = np.array([np.median(gf[i]) for i in groups])
    rising = np.corrcoef(tf, gf)[0, 1] >= 0
    gk = np.maximum.accumulate(gk) if rising else np.minimum.accumulate(gk)
    tk, idx = np.unique(tk, return_index=True)   # np.interp needs increasing x
    return tk, gk[idx], bool(rising)


def apply_curve(t, tk, gk):
    return np.interp(t, tk, gk)


def r_squared(y, pred, mask=None):
    if mask is not None:
        y, pred = y[mask], pred[mask]
    return 1.0 - np.var(y - pred) / np.var(y)


# --------------------------------------------------------------------------
# Spatial residual
# --------------------------------------------------------------------------

@dataclass
class UnsharpFit:
    sigma: float
    gain: float
    explained: float                      # share of the residual variance
    per_sigma: list = field(default_factory=list)


def fit_unsharp(base, resid, mask, saturated=None, sigmas=SIGMAS):
    """residual ~ a * (base - G_sigma * base), best sigma by explained variance.

    Pixels within ~2 sigma of saturated pixels are dropped. The saturated ones
    are precisely those with the largest overshoot; dropping only them is a
    selection on the target quantity and pushes a toward zero (0.53 instead of
    0.8 in the test).
    """
    best, per = None, []
    for s in sigmas:
        m = mask
        if saturated is not None and saturated.any():
            r = int(np.ceil(2 * s))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            m = mask & ~cv2.dilate(saturated.astype(np.uint8), k).astype(bool)
        y = resid[m]
        vy = np.var(y)
        hp = base - cv2.GaussianBlur(base, (0, 0), s)
        x = hp[m]
        a = float(x @ y / (x @ x + 1e-12))
        expl = float(1.0 - np.var(y - a * x) / (vy + 1e-12))
        per.append((s, a, expl))
        if best is None or expl > best[2]:
            best = (s, a, expl)
    return UnsharpFit(sigma=best[0], gain=best[1], explained=best[2], per_sigma=per)


def radial_power(img, n_bins=60):
    """Radially averaged power spectrum, frequency in cycles/pixel (0..0.5)."""
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fft2((img - img.mean()) * win)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, n_bins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[ok], weights=p.ravel()[ok], minlength=n_bins)
    counts = np.bincount(idx[ok], minlength=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, sums / np.maximum(counts, 1)


def transfer_function(g, base, n_bins=60):
    f, pg = radial_power(g, n_bins)
    _, pb = radial_power(base, n_bins)
    return f, np.sqrt(pg / np.maximum(pb, 1e-12))


def band_mean(f, h, lo, hi):
    sel = (f >= lo) & (f <= hi)
    return float(np.exp(np.mean(np.log(h[sel])))) if sel.any() else float('nan')


# --------------------------------------------------------------------------
# Overall analysis
# --------------------------------------------------------------------------

@dataclass
class Result:
    g: np.ndarray
    t: np.ndarray
    base: np.ndarray
    resid: np.ndarray
    resid_after_unsharp: np.ndarray
    mask: np.ndarray
    tk: np.ndarray
    gk: np.ndarray
    rising: bool
    shift: tuple
    upsample: float
    r2_minmax: float
    r2_linear: float
    r2_curve: float
    sat_black: float
    sat_white: float
    unsharp: UnsharpFit
    freq: np.ndarray
    transfer: np.ndarray
    transfer_low: float
    transfer_high: float
    high_band: tuple


def analyse(g, t, grid='jpeg', align=True, margin=None, n_iter=8):
    """Decompose g (JPEG gray) against t (temperature). Both 2D arrays."""
    upsample = 1.0
    if g.shape != t.shape:
        if grid == 'jpeg':
            upsample = g.shape[0] / t.shape[0]
            t = cv2.resize(t, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
        else:
            g = cv2.resize(g, t.shape[::-1], interpolation=cv2.INTER_AREA)

    dx = dy = 0.0
    if align:
        dx, dy, _ = estimate_shift(t, g)          # offset of the JPEG relative to T
        if abs(dx) > 0.1 or abs(dy) > 0.1:
            t = shift_image(t, dx, dy)

    if margin is None:
        margin = int(2 * max(SIGMAS)) + int(np.ceil(max(abs(dx), abs(dy))))
    mask = np.zeros(g.shape, bool)
    mask[margin:-margin, margin:-margin] = True
    unsat = (g > 0.5) & (g < 254.5)

    # Fit the characteristic and the unsharp mask alternately (backfitting).
    # Fitted separately, the characteristic swallows part of the sharpening: a
    # small warm object of uniform temperature is lifted overall inside by the
    # mask, and the median of its temperature group rises with it.
    # People are small in the image -- exactly this case.
    m = mask & unsat
    us = UnsharpFit(sigma=SIGMAS[0], gain=0.0, explained=0.0)
    hp = np.zeros_like(g)
    for _ in range(n_iter):
        # Do not correct saturated pixels: there the camera has already clipped
        # the sharpening overshoot, subtracting it would push the characteristic
        # down at the warm end.
        target = np.where(unsat, g - us.gain * hp, g)
        tk, gk, rising = fit_tone_curve(t[mask], target[mask])
        base = apply_curve(t, tk, gk)
        resid = g - base
        us_new = fit_unsharp(base, resid, mask, saturated=~unsat)
        hp = base - cv2.GaussianBlur(base, (0, 0), us_new.sigma)
        converged = (us_new.sigma == us.sigma
                     and abs(us_new.gain - us.gain) < 0.01)
        us = us_new
        if converged:
            break
    resid2 = resid - us.gain * hp

    # Comparison: linear min/max scaling, as one would build it oneself
    tm = t[mask]
    lin = (t - tm.min()) / (tm.max() - tm.min() + 1e-12) * 255
    if not rising:
        lin = 255 - lin
    coef = np.polyfit(tm, g[mask], 1)

    # Spectra in the interior, so that the border and filler values do not interfere
    sl = (slice(margin, -margin), slice(margin, -margin))
    freq, tr = transfer_function(g[sl], base[sl])
    nyq = 0.5 / upsample
    high_band = (0.5 * nyq, 0.9 * nyq)

    return Result(
        g=g, t=t, base=base, resid=resid, resid_after_unsharp=resid2, mask=m,
        tk=tk, gk=gk, rising=rising, shift=(dx, dy), upsample=upsample,
        r2_minmax=r_squared(g, lin, m),
        r2_linear=r_squared(g, np.polyval(coef, t), m),
        r2_curve=r_squared(g, base, m),
        sat_black=float(np.mean(g[mask] <= 0.5)),
        sat_white=float(np.mean(g[mask] >= 254.5)),
        unsharp=us, freq=freq, transfer=tr,
        transfer_low=band_mean(freq, tr, 0.01, 0.05),
        transfer_high=band_mean(freq, tr, *high_band),
        high_band=high_band,
    )


def verdict(r):
    lines = []
    resid_share = 1.0 - r.r2_curve
    lines.append(f'Characteristic explains {100 * r.r2_curve:.1f} % of the gray-value variance '
                 f'(linear min/max: {100 * r.r2_minmax:.1f} %, '
                 f'best line: {100 * r.r2_linear:.1f} %).')
    if r.r2_curve - r.r2_linear > 0.02:
        lines.append('-> The characteristic is clearly nonlinear (gamma or '
                     'histogram equalization), see the curve in the scatter plot.')
    if resid_share < 0.01:
        lines.append('-> Spatial residual below 1 %: hardly any spatial processing.')
    else:
        u = r.unsharp
        if u.explained > 0.2 and u.gain > 0.05:
            lines.append(f'-> Sharpening/DDE: unsharp mask with sigma ~ {u.sigma:g} px '
                         f'and gain a ~ {u.gain:.2f} explains '
                         f'{100 * u.explained:.0f} % of the residual.')
        elif u.explained > 0.2 and u.gain < -0.05:
            lines.append(f'-> Smoothing: negative gain a ~ {u.gain:.2f} at '
                         f'sigma ~ {u.sigma:g} px ({100 * u.explained:.0f} % of the residual).')
        else:
            lines.append(f'-> Residual ({100 * resid_share:.1f} % of the variance) does not fit '
                         f'an unsharp mask (best model explains '
                         f'{100 * u.explained:.0f} %). Candidates: local '
                         f'tone equalization (CLAHE-like), JPEG, residual offset -- '
                         f'look at the residual image.')
    lo, hi = r.high_band
    lines.append(f'Transfer at high frequencies ({lo:.2f}-{hi:.2f} cycles/px): '
                 f'{r.transfer_high:.2f}, low: {r.transfer_low:.2f}.')
    if r.transfer_high > 1.15 * r.transfer_low:
        lines.append('-> High frequencies boosted (sharpening).')
    elif r.transfer_high < 0.85 * r.transfer_low:
        lines.append('-> High frequencies attenuated (smoothing/noise suppression).')
    return lines


def summary(r, jpeg_path, temp_path, chan_spread):
    dx, dy = r.shift
    s = [
        f'JPEG:        {jpeg_path}',
        f'Temperature: {temp_path}',
        f'Grid:        {r.g.shape[1]}x{r.g.shape[0]}'
        + (f' (temperatures upsampled {r.upsample:g}x)' if r.upsample != 1 else ''),
        f'Channel deviation in the JPEG: {chan_spread:.0f} gray values'
        + ('  <-- not pure WhiteHot?' if chan_spread > 20 else ''),
        f'Offset (phase correlation): dx={dx:+.2f} px, dy={dy:+.2f} px'
        + ('  <-- compensated' if max(abs(dx), abs(dy)) > 0.1 else ''),
        f'Temperature range: {r.t[r.mask].min():.2f} .. {r.t[r.mask].max():.2f}',
        f'Saturated: {100 * r.sat_black:.2f} % black, {100 * r.sat_white:.2f} % white',
        '',
        'Unsharp mask per sigma (sigma, a, explained residual share):',
    ]
    s += [f'  {sg:5g}  {a:+.3f}  {100 * e:5.1f} %' for sg, a, e in r.unsharp.per_sigma]
    s += ['', 'Assessment (rules of thumb):'] + ['  ' + x for x in verdict(r)]
    return '\n'.join(s)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def has_matplotlib() -> bool:
    """matplotlib is optional (extra [plot]); without it only the images are omitted."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def plot(r, out_png, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    ax = ax.ravel()

    ax[0].imshow(r.g, cmap='gray', vmin=0, vmax=255)
    ax[0].set_title('DJI WhiteHot (JPEG)')
    ax[1].imshow(r.base, cmap='gray', vmin=0, vmax=255)
    ax[1].set_title('f(T): temperature through the fitted characteristic')

    lim = np.percentile(np.abs(r.resid[r.mask]), 99.5) or 1.0
    im = ax[2].imshow(r.resid, cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax[2].set_title('Residual JPEG - f(T)')
    fig.colorbar(im, ax=ax[2], fraction=0.035)

    tm, gm = r.t[r.mask], r.g[r.mask]
    h, xe, ye = np.histogram2d(tm, gm, bins=(200, 128),
                               range=((tm.min(), tm.max()), (0, 256)))
    ax[3].imshow(h.T, origin='lower', aspect='auto', norm=LogNorm(vmin=1),
                 extent=(xe[0], xe[-1], 0, 256), cmap='viridis')
    ax[3].plot(r.tk, r.gk, 'r-', lw=1.5, label='characteristic (median)')
    lin = np.array([0, 255]) if r.rising else np.array([255, 0])
    ax[3].plot([tm.min(), tm.max()], lin, '--', color='C1', lw=1.2,
               label='linear min/max')
    ax[3].set_xlabel('Temperature')
    ax[3].set_ylabel('JPEG gray value')
    ax[3].set_title(f'Gray value vs. temperature  (R² curve {r.r2_curve:.3f})')
    ax[3].legend(loc='upper left', fontsize=8)

    im = ax[4].imshow(r.resid_after_unsharp, cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax[4].set_title(f'Residual after unsharp mask (sigma {r.unsharp.sigma:g}, '
                    f'a {r.unsharp.gain:+.2f})')
    fig.colorbar(im, ax=ax[4], fraction=0.035)

    ax[5].semilogy(r.freq, r.transfer, 'k-')
    ax[5].axhline(1, color='gray', lw=0.8)
    ax[5].axvspan(*r.high_band, color='C1', alpha=0.15, label='evaluation band')
    if r.upsample != 1:
        ax[5].axvspan(0.5 / r.upsample, 0.5, color='gray', alpha=0.3,
                      label='above Nyquist of the temperature data')
    ax[5].set_xlabel('Frequency [cycles/pixel]')
    ax[5].set_ylabel('sqrt(P_JPEG / P_f(T))')
    ax[5].set_title('Transfer function')
    ax[5].legend(fontsize=8)

    for a in (ax[0], ax[1], ax[2], ax[4]):
        a.set_xticks([])
        a.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------

def _parse_shape(s):
    w, h = s.lower().split('x')
    return int(w), int(h)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('jpeg', help='WhiteHot JPEG from the camera, or a DJI R-JPEG on its own')
    p.add_argument('temp', nargs='?', default=None,
                   help='temperature data of the same capture; without it the R-JPEG '
                        'gives both (read_rjpeg data as temperature, embedded image as target)')
    p.add_argument('--source', choices=('auto', 'raw', 'sdk'), default='auto',
                   help='R-JPEG form only: raw counts, DJI SDK, or SDK if configured (default)')
    p.add_argument('--raw-dtype', default='float32',
                   help='.raw only: e.g. int16 (dirp_measure) or float32')
    p.add_argument('--shape', type=_parse_shape, default=None,
                   help='.raw only: image size WxH, e.g. 640x512')
    p.add_argument('--scale', type=float, default=1.0,
                   help='temperature = value * scale + offset (labels only)')
    p.add_argument('--offset', type=float, default=0.0)
    p.add_argument('--grid', choices=('jpeg', 'temp'), default='jpeg',
                   help='common grid when the sizes differ')
    p.add_argument('--no-align', action='store_true',
                   help='do not estimate and compensate the offset')
    p.add_argument('--out-dir', default=os.path.join('out', 'compare'))
    args = p.parse_args(argv)

    if args.temp is None:
        g, spread, t, temp_label = load_rjpeg(args.jpeg, args.source)
    else:
        g, spread = load_jpeg_gray(args.jpeg)
        t = load_temperature(args.temp, g.shape, args.raw_dtype, args.shape,
                             args.scale, args.offset)
        temp_label = args.temp
    print(f'JPEG {g.shape[1]}x{g.shape[0]}, temperature {t.shape[1]}x{t.shape[0]}')

    r = analyse(g, t, grid=args.grid, align=not args.no_align)
    text = summary(r, args.jpeg, temp_label, spread)
    print(text)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.jpeg))[0]
    png = os.path.join(args.out_dir, f'{stem}_comparison.png')
    txt = os.path.join(args.out_dir, f'{stem}_summary.txt')
    written = [txt]
    if has_matplotlib():
        plot(r, png, title=stem)
        written.insert(0, png)
    else:
        print('\nmatplotlib missing, no comparison image (pip install "thermal-rerender[plot]")')
    with open(txt, 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    print('\nWritten: ' + '\n         '.join(written))


if __name__ == '__main__':
    main()
