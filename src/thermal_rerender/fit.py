"""
Fit the WhiteHot re-creation per camera mode and compare the methods.

Per mode: split by time segment (dataset.split_by_flight); on the fit images
AGC, kernel (approach 1) and base/detail (approach 2); on the test images one
row per method:

    camera            the camera JPEG itself (reference for noise, edges, hotspot, saturation)
    sdk               SDK WhiteHot (dirp_process), the current state
    agc               only the re-created brightness curve
    curve_measured    only the curve measured from the JPEG        -> reference for the next two
    kernel_measured   kernel on the curve measured from the JPEG   -> how well approach 1 matches the DDE
    detail_measured   base/detail on the measured curve            -> how well approach 2 matches the DDE
    kernel, detail    complete, on the re-created curve            -> what the tool delivers
    agc_tone          re-created curve with tone correction
    kernel_new        kernel with amplitude-dependent gain, on agc_tone
    detail_new        base/detail with amplitude-dependent gain, on agc_tone

Adoption per method (accept/decide): the new one (with tone curve) replaces the
old one (without) if the MAE is worse by at most 0.1 and noise and edges are
both closer to the camera (medians over the test images). Otherwise the method
keeps the old formula and renders without a tone curve (render_whitehot applies
it only for the new variant).

Fitting and adoption deliberately measure slightly differently: J
(detail.objective) leaves saturated camera pixels out of the MAE (specification)
and averages |noise - camera| per image over the images; evaluate() and accept()
count all pixels and compare medians over the test images.

Measures per image (measures.py): noise, edges, hotspot, saturation (see there);
in addition the mean absolute gray-value error, R², and the transfer
sqrt(P_camera / P_re-creation) in a low (0.01-0.05) and a high
(0.25-0.45 cycles/px) band; 1 means equally sharp.

    thermal-rerender-fit --root <export-dir> --out-dir out
    thermal-rerender-fit --rjpeg-dir DIR --out-dir out [--source raw|sdk] [--min-images 20]
                         [--max-images 200]

--rjpeg-dir reads every R-JPEG of a folder (input: raw counts, or SDK degC with
--source sdk; target: the embedded image), keeps the WhiteHot ones and fits one
file per camera profile, <out-dir>/params/<profile>.json, with camera,
image_size, raw_shape, output_shape and input_unit (approx_celsius for a known
camera from raw, counts for an unknown one, celsius from the SDK).
A profile with more than --max-images WhiteHot images (default 200) is fitted on
an even sample across time order, since the fit keeps all its images in memory.
A profile whose images all lie in one time segment has no test images and is
not fitted.

The parameters end up in <out-dir>/params (or --params-dir), not in the
installed package. A working copy's bundled parameters are renewed by
--params-dir src/thermal_rerender/params.
The comparison images need matplotlib (pip install "thermal-rerender[plot]").
"""

import argparse
import os

import cv2
import numpy as np

from thermal_rerender import dataset as ds
from thermal_rerender import detail as detail_mod
from thermal_rerender import kernel as kernel_mod
from thermal_rerender import sdk
from thermal_rerender.agc import agc, fit_agc
from thermal_rerender.detail import detail, fit_detail, fit_detail_adaptive
from thermal_rerender.measures import image_measures
from thermal_rerender.kernel import apply_kernel, apply_kernel_adaptive, fit_kernel, fit_kernel_gain
from thermal_rerender.profiles import BUILTIN, Profile
from thermal_rerender.render import OUT_SHAPE, render_whitehot, save_params, to_output_grid
from thermal_rerender.tone import apply_tone, fit_tone
from thermal_rerender.compare import (apply_curve, band_mean, fit_tone_curve, has_matplotlib,
                                      transfer_function)

MARGIN = 16
LOW_BAND = (0.01, 0.05)
HIGH_BAND = (0.25, 0.45)
KERNEL_SIZES = {n: p.kernel_size for n, p in BUILTIN.items()}
DETAIL_MAX_IMAGES = 15
RIDGES_REPORTED = (1e-4, 1e-2)
KEYS = ('mae', 'r2', 'tf_low', 'tf_high', 'noise', 'edges', 'hot', 'sat')
ACCEPT_MAE_SLACK = 0.1
MAX_IMAGES = 200


def evaluate(pred: np.ndarray, jpeg: np.ndarray) -> dict:
    sl = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
    p, j = np.asarray(pred, np.float64)[sl], np.asarray(jpeg, np.float64)[sl]
    f, tf = transfer_function(j, p)
    return {
        'mae': float(np.mean(np.abs(p - j))),
        'r2': float(1 - np.var(j - p) / np.var(j)),
        'tf_low': band_mean(f, tf, *LOW_BAND),
        'tf_high': band_mean(f, tf, *HIGH_BAND),
        **image_measures(p, j),
    }


def measured_u(pair: ds.Pair, mode: str) -> np.ndarray:
    """Temperatures on the output grid through the curve measured from the JPEG."""
    t = to_output_grid(pair.temp.astype(np.float64), mode)
    ok = np.isfinite(t)
    tk, gk, _ = fit_tone_curve(t[ok], pair.jpeg[ok])
    u = np.full(t.shape, gk[0])
    u[ok] = apply_curve(t[ok], tk, gk)
    return u


def _finish(u):
    return np.clip(np.round(u), 0, 255)


def _median(rows, key):
    return float(np.median([r[key] for r in rows]))


def accept(old_rows, new_rows, cam_rows) -> bool:
    """Adoption rule (medians over the test images): MAE worse by at most
    ACCEPT_MAE_SLACK, noise and edges both closer to the camera."""
    if _median(new_rows, 'mae') > _median(old_rows, 'mae') + ACCEPT_MAE_SLACK:
        return False
    for key in ('noise', 'edges'):
        cam = _median(cam_rows, key)
        if not abs(_median(new_rows, key) - cam) < abs(_median(old_rows, key) - cam):
            return False
    return True


def decide(rows) -> dict:
    """Decision per method and whether the tone curve is stored.

    Each method on its own (kernel first, then detail): old without tone curve
    (rows kernel / detail) against new with tone curve (kernel_new / detail_new).
    When rendering, the tone curve acts only on a method whose new variant is
    present (render._uses_tone); a discarded one renders exactly as before.
    Each decision thus compares what is finally rendered. The tone curve is
    stored as soon as at least one method has been adopted.
    """
    cam = rows['camera']
    dec = {}
    for m in ('kernel', 'detail'):
        dec[m] = bool(accept(rows[m], rows[f'{m}_new'], cam))
    dec['tone'] = dec['kernel'] or dec['detail']
    return dec


def fit_mode(pairs, mode, kernel_size=None, ridge=1e-3, holdout_frac=0.35, seed=0):
    """Fit on the fit images, one row per method on the test images.

    mode: profile name or Profile (kernel size and output grid come from it).

    params: mode, agc, kernel, detail (old or new depending on the decision), tone and
    kernel_gain (None if not adopted), decisions {'kernel', 'detail'}
    and candidates (the new fits, even if discarded; for the report only).
    """
    if isinstance(mode, Profile):
        kernel_size, name = kernel_size or mode.kernel_size, mode.name
    else:
        kernel_size, name = kernel_size or KERNEL_SIZES[mode], mode
    fit_names, _ = ds.split_by_flight([p.stem for p in pairs], holdout_frac, seed)
    fit_set = [p for p in pairs if p.stem in set(fit_names)]
    hold = [p for p in pairs if p.stem not in set(fit_names)]

    agc_p = fit_agc(fit_set)
    u_fit = [measured_u(p, mode) for p in fit_set]
    y_fit = [p.jpeg for p in fit_set]
    kernel = fit_kernel(u_fit, y_fit, kernel_size, ridge=ridge)
    det = fit_detail(u_fit[:DETAIL_MAX_IMAGES], y_fit[:DETAIL_MAX_IMAGES])
    alt_kernels = {r: fit_kernel(u_fit, y_fit, kernel_size, ridge=r) for r in RIDGES_REPORTED}
    del u_fit
    # New methods: tone curve on all fit images, the detail stage on what
    # rendering gives it (AGC -> tone curve -> output grid), with J on the same
    # crop (MARGIN) as evaluate().
    a_fit = [agc(p.temp, agc_p) for p in fit_set]
    tone = fit_tone([to_output_grid(a, mode) for a in a_fit], y_fit)
    v_fit = [to_output_grid(apply_tone(a, tone), mode) for a in a_fit[:DETAIL_MAX_IMAGES]]
    del a_fit
    y_new = y_fit[:DETAIL_MAX_IMAGES]
    det_neu = fit_detail_adaptive(v_fit, y_new, margin=MARGIN)
    kg = fit_kernel_gain(v_fit, y_new, kernel, margin=MARGIN)
    del v_fit

    rows = {}

    def add(name, pred, jpeg):
        rows.setdefault(name, []).append(evaluate(pred, jpeg))

    for p in hold:
        u_agc = to_output_grid(agc(p.temp, agc_p), mode)
        u_meas = measured_u(p, mode)
        if p.sdk is not None:
            add('sdk', to_output_grid(p.sdk, mode), p.jpeg)
        add('camera', p.jpeg, p.jpeg)
        add('agc', _finish(u_agc), p.jpeg)
        add('curve_measured', _finish(u_meas), p.jpeg)
        add('kernel_measured', _finish(apply_kernel(u_meas, kernel)), p.jpeg)
        add('detail_measured', _finish(detail(u_meas, det)), p.jpeg)
        add('kernel', _finish(apply_kernel(u_agc, kernel)), p.jpeg)
        add('detail', _finish(detail(u_agc, det)), p.jpeg)
        u_tone = to_output_grid(apply_tone(agc(p.temp, agc_p), tone), mode)
        add('agc_tone', _finish(u_tone), p.jpeg)
        add('kernel_new', _finish(apply_kernel_adaptive(u_tone, kernel, kg)), p.jpeg)
        add('detail_new', _finish(detail(u_tone, det_neu)), p.jpeg)
        for r, k in alt_kernels.items():
            add(f'kernel_measured_ridge{r:g}', _finish(apply_kernel(u_meas, k)), p.jpeg)

    dec = decide(rows)
    params = {'mode': name, 'agc': agc_p, 'kernel': kernel,
              'detail': det_neu if dec['detail'] else det,
              'tone': tone if dec['tone'] else None,
              'kernel_gain': kg if dec['kernel'] else None,
              'decisions': {'kernel': dec['kernel'], 'detail': dec['detail']},
              'candidates': {'tone': tone, 'kernel_gain': kg, 'detail': det_neu}}
    return params, rows


def decision_lines(decisions):
    names = {'kernel': 'Approach 1 (kernel)', 'detail': 'Approach 2 (base/detail)'}
    return [f'{names[m]}: {"new adopted" if decisions[m] else "old kept"}'
            for m in ('kernel', 'detail') if m in decisions]


def candidate_lines(cand):
    """The new fits, with a note when a value lies at the grid edge."""
    lines = []
    d = cand.get('detail')
    if d is not None:
        lines.append(f'Detail new: {d}')
        if d.g_hi >= max(detail_mod.G_HIS):
            lines.append(f'  g_hi at the cap ({max(detail_mod.G_HIS):g})')
        if d.g_lo <= min(detail_mod.G_LOS):
            lines.append(f'  g_lo at the lower edge ({min(detail_mod.G_LOS):g})')
        lines += _knee_edge(d.knee, detail_mod.KNEES)
    kg = cand.get('kernel_gain')
    if kg is not None:
        lines.append(f'Kernel gain new: {kg}')
        if kg.g_lo <= min(kernel_mod.KG_G_LOS):
            lines.append(f'  g_lo at the lower edge ({min(kernel_mod.KG_G_LOS):g})')
        lines += _knee_edge(kg.knee, kernel_mod.KG_KNEES)
    return lines


def _knee_edge(knee, grid):
    if knee <= min(grid):
        return [f'  knee at the lower edge ({min(grid):g})']
    if knee >= max(grid):
        return [f'  knee at the upper edge ({max(grid):g})']
    return []


def report_table(mode, rows, n_fit, n_hold, decisions=None):
    lines = [f'== {mode}: {n_fit} fit images, {n_hold} test images (median over test images)',
             f'{"Method":<28}{"MAE":>8}{"R2":>8}{"TF low":>9}{"TF high":>9}'
             f'{"Noise":>10}{"Edges":>8}{"Hotspot":>9}{"Sat.%":>9}']
    for name, rs in rows.items():
        med = {k: np.median([r[k] for r in rs]) for k in KEYS}
        lines.append(f'{name:<28}{med["mae"]:8.2f}{med["r2"]:8.3f}'
                     f'{med["tf_low"]:9.2f}{med["tf_high"]:9.2f}'
                     f'{med["noise"]:10.2f}{med["edges"]:8.2f}{med["hot"]:9.1f}{med["sat"]:9.2f}')
    if decisions:
        lines += decision_lines(decisions)
    return '\n'.join(lines)


def plot_mode(mode, params, pairs_hold, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    p = pairs_hold[len(pairs_hold) // 2]
    imgs = {'Camera JPEG': p.jpeg}
    if p.sdk is not None:
        imgs['SDK-WhiteHot'] = to_output_grid(p.sdk, mode)
    # like render_whitehot: tone curve and kernel gain only if adopted
    imgs['Approach 1: kernel'] = render_whitehot(p.temp, mode, params, 'kernel')
    imgs['Approach 2: base/detail'] = render_whitehot(p.temp, mode, params, 'detail')

    h, w = p.jpeg.shape
    cy, cx, s = h // 2, w // 2, min(h, w) // 4
    fig, ax = plt.subplots(2, len(imgs) + 1, figsize=(4.2 * (len(imgs) + 1), 8.2))
    for i, (title, im) in enumerate(imgs.items()):
        ax[0, i].imshow(im, cmap='gray', vmin=0, vmax=255)
        ax[0, i].set_title(title)
        ax[1, i].imshow(im[cy - s:cy + s, cx - s:cx + s], cmap='gray', vmin=0, vmax=255,
                        interpolation='nearest')
        ax[1, i].set_title('Crop')
        for a in ax[:, i]:
            a.set_xticks([])
            a.set_yticks([])

    sl = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
    for title, im in list(imgs.items())[1:]:
        f, tf = transfer_function(p.jpeg[sl], im[sl])
        ax[0, -1].semilogy(f, tf, label=title)
    ax[0, -1].axhline(1, color='gray', lw=0.8)
    ax[0, -1].set_xlabel('Frequency [cycles/pixel]')
    ax[0, -1].set_title('Camera / re-creation (1 = equally sharp)')
    ax[0, -1].legend(fontsize=8)
    k = params['kernel']
    lim = np.abs(k - (k == k.max())).max()
    ax[1, -1].imshow(k - np.where(k == k.max(), 1, 0), cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax[1, -1].set_title('Kernel minus identity kernel')
    ax[1, -1].set_xticks([])
    ax[1, -1].set_yticks([])
    fig.suptitle(f'{getattr(mode, "name", mode)}: test image {p.stem}')
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def _fit_and_report(pairs, mode, args, params_dir, can_plot, tables, **fields):
    """Fit one mode or profile, write its parameter file and append its report."""
    name = getattr(mode, 'name', mode)
    params, rows = fit_mode(pairs, mode, ridge=args.ridge)
    save_params(os.path.join(params_dir, f'{name}.json'), name,
                params['agc'], params['kernel'], params['detail'],
                tone=params.get('tone'), kernel_gain=params.get('kernel_gain'), **fields)
    fit_names, hold_names = ds.split_by_flight([p.stem for p in pairs])
    tables.append(report_table(name, rows, len(fit_names), len(hold_names),
                               params.get('decisions')))
    tables.append('\n'.join([f'AGC: {params["agc"]}', f'Detail: {params["detail"]}',
                              f'Kernel gain: {params.get("kernel_gain")}',
                              f'Tone curve: {"yes" if params.get("tone") is not None else "no"}',
                              *candidate_lines(params.get('candidates', {}))]) + '\n')
    print(tables[-2], '\n', tables[-1], flush=True)
    if can_plot:
        plot_mode(mode, params, [p for p in pairs if p.stem in set(hold_names)],
                  os.path.join(args.out_dir, f'comparison_{name}.png'))


def sample_evenly(items, n):
    """n items spread evenly over the sequence (first and last included), all if n >= len."""
    if n >= len(items):
        return list(items)
    idx = np.round(np.linspace(0, len(items) - 1, n)).astype(int)
    return [items[i] for i in idx]


def _one_segment_reason(name, pairs):
    """Why a group cannot be split into fit and test images, or None."""
    fit_names, hold_names = ds.split_by_flight([p.stem for p in pairs])
    if fit_names and hold_names:
        return None
    return (f'all {len(pairs)} WhiteHot images of {name} are in one time segment '
            f'(no pause > 3 min); add images from another flight or time of day')


def _fit_rjpeg_dir(args, params_dir, can_plot, tables) -> int:
    """One parameter file per profile found in a folder of R-JPEGs; 1 if none was fitted."""
    if args.source == 'sdk':
        ok, reason = sdk.available()
        if not ok:
            print(f'--source sdk: the DJI Thermal SDK is not available ({reason}); '
                  f'configure it or use --source raw', flush=True)
            tables.append(f'--source sdk: SDK not available, nothing read from {args.rjpeg_dir}')
            return 1
    groups, skipped = ds.load_rjpeg_pairs(args.rjpeg_dir, args.source)
    head = [f'{os.path.basename(f)}: skipped, {reason}' for f, reason in skipped]
    fitted = 0
    for name, pairs in sorted(groups.items()):
        white = [p for p in pairs if p.whitehot]
        line = f'{name}: {len(pairs)} images read, {len(pairs) - len(white)} not WhiteHot'
        if len(white) < args.min_images:
            line += (f'; only {len(white)} WhiteHot images, at least {args.min_images} needed '
                     f'(--min-images), not fitted')
            print(line, flush=True)
            head.append(line)
            continue
        white.sort(key=lambda p: p.stem)
        if len(white) > args.max_images:
            print(line, flush=True)
            head.append(line)
            line = (f'{name}: {len(white)} WhiteHot images, fitting an even sample of '
                    f'{args.max_images} across time order (--max-images)')
            white = sample_evenly(white, args.max_images)
        reason = _one_segment_reason(name, white)
        if reason is not None:
            line += f'; {reason}; not fitted'
            print(line, flush=True)
            head.append(line)
            continue
        print(line + ', fitting ...', flush=True)
        head.append(line)
        prof = white[0].profile
        _fit_and_report(white, prof, args, params_dir, can_plot, tables,
                        camera=prof.model, image_size=prof.image_size, raw_shape=prof.raw_shape,
                        output_shape=prof.output_shape, input_unit=white[0].unit)
        fitted += 1
    for f, reason in skipped:
        print(f'{os.path.basename(f)}: skipped, {reason}', flush=True)
    if not fitted:
        head.append(f'no profile fitted from {args.rjpeg_dir}')
        print(head[-1], flush=True)
    tables.insert(0, '\n'.join(head))
    return 0 if fitted else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--root', help='directory of exported SDK temperatures (layout: see README)')
    src.add_argument('--rjpeg-dir', help='folder of WhiteHot R-JPEGs straight from the card')
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--modes', default=','.join(ds.MODES), help='--root only')
    ap.add_argument('--source', choices=('raw', 'sdk'), default='raw',
                    help='--rjpeg-dir only: raw counts (default) or DJI SDK degC')
    ap.add_argument('--min-images', type=int, default=20,
                    help='--rjpeg-dir only: fewest WhiteHot images per profile (default 20)')
    ap.add_argument('--max-images', type=int, default=MAX_IMAGES,
                    help=f'--rjpeg-dir only: most WhiteHot images fitted per profile; more are '
                         f'sampled evenly across time order (default {MAX_IMAGES})')
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--params-dir', default=None,
                    help='destination of the parameter files (default: <out-dir>/params)')
    args = ap.parse_args(argv)
    if args.max_images < 1:
        ap.error('--max-images must be at least 1')
    params_dir = args.params_dir or os.path.join(args.out_dir, 'params')
    can_plot = has_matplotlib()
    if not can_plot:
        print('matplotlib missing, no comparison images '
              '(pip install "thermal-rerender[plot]")', flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(params_dir, exist_ok=True)
    tables = []
    code = 0
    if args.rjpeg_dir:
        code = _fit_rjpeg_dir(args, params_dir, can_plot, tables)
    else:
        for mode in args.modes.split(','):
            pairs = ds.load_pairs(args.root, mode)
            print(f'{mode}: {len(pairs)} WhiteHot pairs, fitting ...', flush=True)
            _fit_and_report(pairs, mode, args, params_dir, can_plot, tables)
    with open(os.path.join(args.out_dir, 'report.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n\n'.join(tables) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
