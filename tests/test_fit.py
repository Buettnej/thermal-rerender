"""
Tests fuer Anpassung und Messung (fit.py).

Ende-zu-Ende an synthetischen Paaren, deren Kamera-JPEG aus einer bekannten
AGC und einem bekannten Kern entsteht: die Kern-Nachbildung muss naeher am
Ziel liegen als die AGC allein. Die Gitter werden fuer die Laufzeit verkleinert.
"""
import cv2
import numpy as np
import pytest

from thermal_rerender import agc as agc_mod
from thermal_rerender import detail as detail_mod
from thermal_rerender import fit
from thermal_rerender.agc import AgcParams, agc
from thermal_rerender.dataset import Pair
from thermal_rerender.kernel import apply_kernel


def test_evaluate_perfect_prediction():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (128, 160)), (0, 0), 2) + rng.normal(0, 3, (128, 160))
    m = fit.evaluate(img, img)
    assert m['mae'] == 0
    assert m['r2'] == pytest.approx(1)
    assert m['tf_high'] == pytest.approx(1)
    assert m['tf_low'] == pytest.approx(1)


def test_evaluate_has_new_keys():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (128, 160)), (0, 0), 2)
    m = fit.evaluate(img, img)
    assert {'noise', 'edges', 'hot', 'sat'} <= set(m)
    assert all(np.isfinite(m[k]) for k in ('noise', 'edges', 'hot', 'sat'))


def test_report_table_has_new_columns():
    row = {'mae': 1.0, 'r2': 0.9, 'tf_low': 1.0, 'tf_high': 1.0,
           'noise': 2.0, 'edges': 3.0, 'hot': 200.0, 'sat': 0.5}
    out = fit.report_table('m3t_640', {'camera': [row]}, 1, 1)
    for head in ('Noise', 'Edges', 'Hotspot', 'Sat'):
        assert head in out


def _scene(seed):
    rng = np.random.default_rng(seed)
    t = 2.0 + cv2.GaussianBlur(rng.normal(0, 1.5, (128, 160)), (0, 0), 3) * 3
    yy, xx = np.mgrid[0:128, 0:160]
    for _ in range(8):
        cy, cx, r = rng.integers(10, 118), rng.integers(10, 150), rng.integers(3, 9)
        t[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = rng.uniform(15, 30)
    t = cv2.resize(t, (640, 512), interpolation=cv2.INTER_LINEAR)
    return (t + rng.normal(0, 0.05, t.shape)).astype(np.float32)


def test_end_to_end_synthetic(monkeypatch):
    monkeypatch.setattr(agc_mod, 'PLATEAUS', (0.2, np.inf))
    monkeypatch.setattr(agc_mod, 'ALPHAS', (0.5, 1.0))
    monkeypatch.setattr(agc_mod, 'P_LOS', (0.1,))
    monkeypatch.setattr(agc_mod, 'P_HIS', (99.9,))
    monkeypatch.setattr(detail_mod, 'SIGMA_SPACES', (1.5,))
    monkeypatch.setattr(detail_mod, 'SIGMA_RANGES', (1e4,))
    monkeypatch.setattr(detail_mod, 'CORINGS', (0.0,))

    p_true = AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0)
    g = cv2.getGaussianKernel(9, 1.5)
    k_true = -1.0 * (g @ g.T)
    k_true[4, 4] += 2.0                                    # delta + 1.0 * (delta - G)
    pairs = []
    for i in range(8):
        t = _scene(i)
        jpeg = np.clip(np.round(apply_kernel(agc(t, p_true), k_true)), 0, 255)
        stem = f'DJI_20240528{10 + i:02d}0000_{i:04d}_T'   # jede Stunde ein Abschnitt
        pairs.append(Pair(stem, 'm3t_640', t, jpeg, True))

    params, rows = fit.fit_mode(pairs, 'm3t_640', kernel_size=9)
    med = {name: np.median([r['mae'] for r in rs]) for name, rs in rows.items()}
    # Was die Detailverstaerkung allein bringt: gleiche (gemessene) Kurve, mit
    # und ohne Kern. Der volle Durchlauf traegt zusaetzlich den Pegelfehler der
    # AGC-Nachbildung und wird nur auf "besser als ohne Kern" geprueft.
    assert med['kernel_measured'] < 0.6 * med['curve_measured']
    assert med['kernel'] < med['agc']
    assert {'agc', 'curve_measured', 'kernel', 'detail',
            'kernel_measured', 'detail_measured'} <= set(rows)
    assert 'camera' in rows
    assert rows['camera'][0]['mae'] == 0
    assert 'sdk' not in rows                               # Paare ohne SDK-Bild
    assert params['kernel'].shape == (9, 9)


# --------------------------------------------------------------------------
# CLI: wohin die Parameter geschrieben werden, Lauf ohne matplotlib
# --------------------------------------------------------------------------

def _stub_main(monkeypatch, tmp_path):
    """main() ohne echte Daten und ohne Anpassung; das Paketverzeichnis
    der Parameter zeigt auf tmp_path/'pkg', damit ein Schreiben dorthin auffaellt."""
    stems = [f'DJI_20240528{10 + i:02d}0000_{i:04d}_T' for i in range(4)]
    pairs = [Pair(s, 'm3t_640', None, None, True) for s in stems]
    params = {'mode': 'm3t_640', 'agc': AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0),
              'kernel': np.eye(3), 'detail': None}
    monkeypatch.setattr(fit.ds, 'load_pairs', lambda root, mode: pairs)
    monkeypatch.setattr(fit, 'fit_mode', lambda pairs, mode, ridge: (params, {}))
    monkeypatch.setattr(fit, 'report_table', lambda *a: '')
    monkeypatch.setattr(fit, 'PARAMS_DIR', str(tmp_path / 'pkg'), raising=False)


def test_main_writes_params_into_out_dir_not_into_package(monkeypatch, tmp_path):
    _stub_main(monkeypatch, tmp_path)
    monkeypatch.setattr(fit, 'plot_mode', lambda *a: None)
    fit.main(['--root', 'x', '--out-dir', str(tmp_path / 'out'), '--modes', 'm3t_640'])
    assert (tmp_path / 'out' / 'params' / 'm3t_640.json').is_file()
    assert not (tmp_path / 'pkg').exists()


def test_main_params_dir_option(monkeypatch, tmp_path):
    _stub_main(monkeypatch, tmp_path)
    monkeypatch.setattr(fit, 'plot_mode', lambda *a: None)
    fit.main(['--root', 'x', '--out-dir', str(tmp_path / 'out'), '--modes', 'm3t_640',
              '--params-dir', str(tmp_path / 'p')])
    assert (tmp_path / 'p' / 'm3t_640.json').is_file()


def test_main_without_matplotlib_skips_plot(monkeypatch, tmp_path, capsys):
    import sys
    _stub_main(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, 'matplotlib', None)    # import matplotlib -> ImportError
    fit.main(['--root', 'x', '--out-dir', str(tmp_path / 'out'), '--modes', 'm3t_640'])
    assert (tmp_path / 'out' / 'report.txt').is_file()
    assert (tmp_path / 'out' / 'params' / 'm3t_640.json').is_file()
    assert 'matplotlib' in capsys.readouterr().out


# --------------------------------------------------------------------------
# Neue Verfahren (Tonkurve, amplitudenabhaengige Verstaerkung) und Uebernahme
# --------------------------------------------------------------------------

from thermal_rerender import kernel as kernel_mod
from thermal_rerender.detail import detail
from thermal_rerender.render import load_params, render_whitehot, save_params, to_output_grid


def _row(mae, noise, edges):
    return {'mae': mae, 'r2': 0.9, 'tf_low': 1.0, 'tf_high': 1.0,
            'noise': noise, 'edges': edges, 'hot': 200.0, 'sat': 0.0}


CAM = [_row(0.0, 1.5, 20.0)] * 3
OLD = [_row(3.0, 2.8, 17.7)] * 3


@pytest.mark.parametrize('new,expected', [
    ([_row(3.2, 1.5, 20.0)] * 3, False),      # MAE um 0,2 schlechter
    ([_row(3.05, 2.0, 19.0)] * 3, True),      # Rauschen und Kanten besser, MAE +0,05
    ([_row(3.0, 1.6, 15.0)] * 3, False),      # Rauschen besser, Kanten schlechter
])
def test_accept_rule(new, expected):
    assert fit.accept(OLD, new, CAM) is expected


def test_decide_compares_each_method_without_tone_against_new():
    """Jedes Verfahren fuer sich: alt (ohne Tonkurve) gegen neu (mit Tonkurve).
    Ein verworfenes Verfahren rendert ohne Tonkurve weiter (render_whitehot),
    darum gibt es keinen zweiten Vergleich. Tonkurve, sobald eins uebernommen ist."""
    rows = {'camera': CAM,
            'detail': OLD, 'detail_new': [_row(3.0, 1.6, 19.5)] * 3,
            'kernel': OLD, 'kernel_new': [_row(3.0, 3.0, 17.0)] * 3}
    assert fit.decide(rows) == {'kernel': False, 'detail': True, 'tone': True}
    rows['kernel_new'] = [_row(3.0, 2.0, 19.0)] * 3
    assert fit.decide(rows) == {'kernel': True, 'detail': True, 'tone': True}
    rows['kernel_new'] = rows['detail_new'] = [_row(4.0, 1.5, 20.0)] * 3
    assert fit.decide(rows) == {'kernel': False, 'detail': False, 'tone': False}


def _small_grids(monkeypatch):
    monkeypatch.setattr(agc_mod, 'PLATEAUS', (0.2, np.inf))
    monkeypatch.setattr(agc_mod, 'ALPHAS', (0.5, 1.0))
    monkeypatch.setattr(agc_mod, 'P_LOS', (0.1,))
    monkeypatch.setattr(agc_mod, 'P_HIS', (99.9,))
    monkeypatch.setattr(detail_mod, 'SIGMA_SPACES', (1.5,))
    monkeypatch.setattr(detail_mod, 'SIGMA_RANGES', (1e4,))
    monkeypatch.setattr(detail_mod, 'CORINGS', (0.0,))
    monkeypatch.setattr(detail_mod, 'ADAPTIVE_DENOISES', (0.0,))
    monkeypatch.setattr(detail_mod, 'COARSE_GAINS', ((1.0, 2.0, 3.0),))
    monkeypatch.setattr(detail_mod, 'G_LOS', (0.5, 1.0))
    monkeypatch.setattr(detail_mod, 'G_HIS', (1.0, 2.0))
    monkeypatch.setattr(detail_mod, 'KNEES', (3.0,))
    monkeypatch.setattr(kernel_mod, 'KG_G_LOS', (0.5, 1.0))
    monkeypatch.setattr(kernel_mod, 'KG_KNEES', (3.0,))


def _pairs(n=6):
    p_true = AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0)
    g = cv2.getGaussianKernel(9, 1.5)
    k_true = -1.0 * (g @ g.T)
    k_true[4, 4] += 2.0
    pairs = []
    for i in range(n):
        t = _scene(i)
        jpeg = np.clip(np.round(apply_kernel(agc(t, p_true), k_true)), 0, 255)
        pairs.append(Pair(f'DJI_20240528{10 + i:02d}0000_{i:04d}_T', 'm3t_640', t, jpeg, True))
    return pairs


def test_fit_mode_rows_include_new_methods(monkeypatch):
    _small_grids(monkeypatch)
    pairs = _pairs()
    params, rows = fit.fit_mode(pairs, 'm3t_640', kernel_size=9)
    n_hold = len(rows['camera'])
    assert n_hold > 0
    for name in ('camera', 'agc_tone', 'kernel_new', 'detail_new', 'kernel', 'detail'):
        assert len(rows[name]) == n_hold
        assert all(set(fit.KEYS) <= set(r) for r in rows[name])
    assert set(params['decisions']) == {'kernel', 'detail'}
    assert all(type(v) is bool for v in params['decisions'].values())
    cand = params['candidates']
    assert cand['tone'].shape == (256,)
    assert cand['detail'].g_lo is not None and cand['kernel_gain'] is not None


def test_fit_mode_rejected_mode_saves_no_new_keys(monkeypatch, tmp_path):
    _small_grids(monkeypatch)
    monkeypatch.setattr(fit, 'accept', lambda *a: False)
    pairs = _pairs()
    params, rows = fit.fit_mode(pairs, 'm3t_640', kernel_size=9)
    assert params['decisions'] == {'kernel': False, 'detail': False}
    assert params.get('tone') is None
    assert params.get('kernel_gain') is None
    assert params['detail'].g_lo is None
    path = tmp_path / 'm3t_640.json'
    save_params(path, 'm3t_640', params['agc'], params['kernel'], params['detail'],
                tone=params.get('tone'), kernel_gain=params.get('kernel_gain'))
    loaded = load_params(path)
    assert loaded['tone'] is None and loaded['kernel_gain'] is None
    t = pairs[0].temp
    u = to_output_grid(agc(t, params['agc']), 'm3t_640')
    old_d = np.clip(np.round(detail(u, params['detail'])), 0, 255).astype(np.uint8)
    old_k = np.clip(np.round(apply_kernel(u, params['kernel'])), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', loaded, 'detail'), old_d)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', loaded, 'kernel'), old_k)


def test_report_table_prints_decisions():
    out = fit.report_table('m3t_640', {'camera': CAM}, 1, 1,
                           decisions={'kernel': True, 'detail': False})
    assert 'new adopted' in out and 'old kept' in out


def test_objective_matches_evaluate_with_margin():
    """J und Bericht stimmen ueberein: J auf dem um MARGIN beschnittenen Bild
    = MAE + |Rauschen - Kamera| + |Kanten - Kamera| aus evaluate(). Gilt so nur
    ohne gesaettigte Kamerapixel: das MAE in J laesst sie aus (Spezifikation),
    evaluate() und damit accept() zaehlen alle Pixel. Die Kamera hier liegt in [1, 254]."""
    from thermal_rerender.detail import objective
    from thermal_rerender.measures import camera_masks
    rng = np.random.default_rng(5)
    cam = np.clip(np.round(cv2.GaussianBlur(rng.uniform(20, 230, (128, 160)), (0, 0), 3)
                           + rng.normal(0, 2, (128, 160))), 1, 254)
    pred = np.clip(np.round(cam + rng.normal(0, 3, cam.shape) + 1), 0, 255).astype(np.uint8)
    m = fit.MARGIN
    cc = cam[m:-m, m:-m]
    j = objective(pred[m:-m, m:-m], cc, camera_masks(cc), np.ones(cc.shape, bool))
    ev, ref = fit.evaluate(pred, cam), fit.evaluate(cam, cam)
    assert j == pytest.approx(ev['mae'] + abs(ev['noise'] - ref['noise'])
                              + abs(ev['edges'] - ref['edges']), abs=1e-9)


def test_fit_mode_one_accepted_keeps_other_on_old_path(monkeypatch, tmp_path):
    """Nur der Kern wird uebernommen: Tonkurve und kernel_gain werden gespeichert,
    Weg 2 rendert trotzdem byte-gleich wie der alte Weg (ohne Tonkurve)."""
    _small_grids(monkeypatch)
    calls = []

    def only_first(*a):                       # decide fragt erst kernel, dann detail
        calls.append(a)
        return len(calls) == 1

    monkeypatch.setattr(fit, 'accept', only_first)
    pairs = _pairs()
    params, rows = fit.fit_mode(pairs, 'm3t_640', kernel_size=9)
    assert params['decisions'] == {'kernel': True, 'detail': False}
    assert params['tone'] is not None and params['kernel_gain'] is not None
    assert params['detail'].g_lo is None
    path = tmp_path / 'm3t_640.json'
    save_params(path, 'm3t_640', params['agc'], params['kernel'], params['detail'],
                tone=params['tone'], kernel_gain=params['kernel_gain'])
    loaded = load_params(path)
    t = pairs[0].temp
    u = to_output_grid(agc(t, params['agc']), 'm3t_640')
    old_d = np.clip(np.round(detail(u, params['detail'])), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', loaded, 'detail'), old_d)


def test_candidate_lines_flag_knee_at_grid_edge():
    from thermal_rerender.detail import DetailParams
    from thermal_rerender.kernel import KernelGain
    det = DetailParams(2.0, 20.0, 1.0, 0.0, g_lo=0.5, g_hi=2.0, knee=max(detail_mod.KNEES))
    kg = KernelGain(0.5, min(kernel_mod.KG_KNEES))
    text = '\n'.join(fit.candidate_lines({'detail': det, 'kernel_gain': kg}))
    assert text.count('knee at') == 2


# --------------------------------------------------------------------------
# Fit from a folder of R-JPEGs (--rjpeg-dir)
# --------------------------------------------------------------------------

import json
import re

from rjpeg_factory import make_rjpeg

M3T_LINE = (0.02198, -393.5)
NEW_FIELDS = {'camera', 'image_size', 'raw_shape', 'output_shape', 'input_unit'}


def _rjpeg_folder(root, model, n_white, n_ironbow=0, first=0, size=(640, 512)):
    """R-JPEGs one hour apart (one time segment each). The embedded image is a grey,
    rising AGC of the scene (WhiteHot) or its colour-mapped version (ironbow)."""
    p_true = AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0)
    a, b = M3T_LINE
    for i in range(n_white + n_ironbow):
        t = cv2.resize(_scene(first + i), size, interpolation=cv2.INTER_AREA)
        counts = np.round((t - b) / a).astype(np.uint16)
        g = np.clip(np.round(agc(t, p_true)), 0, 255).astype(np.uint8)
        bgr = (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if i < n_white
               else cv2.applyColorMap(g, cv2.COLORMAP_INFERNO))
        k = first + i
        stem = f'DJI_202405{1 + k // 24:02d}{k % 24:02d}0000_{k:04d}_T'
        make_rjpeg(root / f'{stem}.JPG', counts, bgr, model=model)


def _quick_evaluate(pred, jpeg):
    """evaluate() without the spectral and image measures (they dominate the run time)."""
    sl = (slice(fit.MARGIN, -fit.MARGIN), slice(fit.MARGIN, -fit.MARGIN))
    p, j = np.asarray(pred, np.float64)[sl], np.asarray(jpeg, np.float64)[sl]
    return {'mae': float(np.mean(np.abs(p - j))), 'r2': float(1 - np.var(j - p) / np.var(j)),
            'tf_low': 1.0, 'tf_high': 1.0, 'noise': 0.0, 'edges': 0.0, 'hot': 0.0, 'sat': 0.0}


@pytest.fixture(scope='module')
def fitted_dir(tmp_path_factory):
    """One --rjpeg-dir fit over 25 M3T (640x512) and 25 M30T (320x256) WhiteHot files,
    with small search grids and a quick evaluate() to keep the run short."""
    root = tmp_path_factory.mktemp('rjpeg')
    _rjpeg_folder(root / 'in', 'M3T', 25)
    _rjpeg_folder(root / 'in', 'M30T', 25, first=25, size=(320, 256))
    make_rjpeg(root / 'in' / 'DJI_20240601000000_0099_T.JPG', np.zeros((512, 640), np.uint16),
               np.zeros((512, 640, 3), np.uint8), app3=False)
    with pytest.MonkeyPatch.context() as mp:
        _small_grids(mp)
        mp.setattr(fit, 'evaluate', _quick_evaluate)
        mp.setattr(fit, 'RIDGES_REPORTED', ())
        mp.setattr(fit, 'plot_mode', lambda *a: None)
        code = fit.main(['--rjpeg-dir', str(root / 'in'), '--out-dir', str(root / 'out')])
    assert code == 0
    return root


def test_fit_rjpeg_dir_writes_unit_fields(fitted_dir):
    params = fitted_dir / 'out' / 'params'
    assert sorted(p.name for p in params.iterdir()) == ['m30t_320x256.json', 'm3t_640.json']
    m3t = json.loads((params / 'm3t_640.json').read_text(encoding='utf-8'))
    assert NEW_FIELDS <= set(m3t)
    assert m3t['mode'] == 'm3t_640' and m3t['camera'] == 'M3T'
    assert m3t['image_size'] == [640, 512] and m3t['raw_shape'] == [512, 640]
    assert m3t['output_shape'] == [512, 640]
    assert m3t['input_unit'] == 'approx_celsius'
    m30t = json.loads((params / 'm30t_320x256.json').read_text(encoding='utf-8'))
    assert m30t['mode'] == 'm30t_320x256' and m30t['camera'] == 'M30T'
    assert m30t['input_unit'] == 'counts'
    assert m30t['image_size'] == [320, 256] and m30t['raw_shape'] == [256, 320]
    assert m30t['output_shape'] == [256, 320]
    report = (fitted_dir / 'out' / 'report.txt').read_text(encoding='utf-8')
    assert 'm3t_640: 25 images read, 0 not WhiteHot' in report
    assert 'm30t_320x256: 25 images read, 0 not WhiteHot' in report
    assert re.search(r'^DJI_20240601000000_0099_T\.JPG: skipped, .*no radiometric raw data',
                     report, re.M)
    for name in ('m3t_640', 'm30t_320x256'):
        assert re.search(rf'^== {name}: \d+ fit images, \d+ test images', report, re.M)
    assert len(re.findall(r'^camera\s+0\.00\s', report, re.M)) == 2
    assert len(re.findall(r'^detail\s+\d', report, re.M)) == 2
    assert len(re.findall(r'^Approach 2 \(base/detail\): (new adopted|old kept)$', report, re.M)) == 2
    assert len(re.findall(r'^AGC: AgcParams\(', report, re.M)) == 2


def test_rerender_with_fitted_counts_file_on_unknown_camera(fitted_dir):
    from thermal_rerender import rerender
    src = next((fitted_dir / 'in').glob('*_0030_T.JPG'))
    img, info = rerender(src, source='raw', params=fitted_dir / 'out' / 'params' / 'm30t_320x256.json',
                         return_info=True)
    assert img.dtype == np.uint8 and img.shape == (256, 320)
    assert info.unit == 'counts' and info.profile == 'm30t_320x256'
    target = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    assert np.mean(np.abs(img - target)) < 20


def test_fit_rjpeg_dir_sdk_source_records_celsius(monkeypatch, tmp_path):
    monkeypatch.setattr(fit.sdk, 'available', lambda: (True, 'libdirp'))
    def load(folder, source):
        assert source == 'sdk'
        frame_pairs = [Pair(s, 'm3t_640', None, None, True, unit='celsius',
                            profile=fit.BUILTIN['m3t_640'])
                       for s in (f'DJI_20240528{10 + i:02d}0000_{i:04d}_T' for i in range(3))]
        return {'m3t_640': frame_pairs}, []

    monkeypatch.setattr(fit.ds, 'load_rjpeg_pairs', load)
    monkeypatch.setattr(fit, 'fit_mode', lambda pairs, mode, ridge: (
        {'agc': AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0), 'kernel': np.eye(3), 'detail': None}, {}))
    monkeypatch.setattr(fit, 'report_table', lambda *a: '')
    monkeypatch.setattr(fit, 'plot_mode', lambda *a: None)
    code = fit.main(['--rjpeg-dir', 'x', '--out-dir', str(tmp_path), '--source', 'sdk',
                     '--min-images', '3'])
    assert code == 0
    doc = json.loads((tmp_path / 'params' / 'm3t_640.json').read_text(encoding='utf-8'))
    assert doc['input_unit'] == 'celsius'


def test_fit_filters_non_whitehot_and_stops_below_min(tmp_path, capsys):
    _rjpeg_folder(tmp_path / 'in', 'M3T', 5, n_ironbow=20)
    make_rjpeg(tmp_path / 'in' / 'DJI_20240601000000_0099_T.JPG',
               np.zeros((512, 640), np.uint16), np.zeros((512, 640, 3), np.uint8), app3=False)
    code = fit.main(['--rjpeg-dir', str(tmp_path / 'in'), '--out-dir', str(tmp_path / 'out')])
    assert code == 1
    out = capsys.readouterr().out
    assert 'm3t_640: 25 images read, 20 not WhiteHot' in out
    assert 'only 5 WhiteHot images, at least 20 needed' in out
    assert 'DJI_20240601000000_0099_T.JPG' in out and 'no radiometric raw data' in out
    assert 'no profile fitted' in out
    assert not (tmp_path / 'out' / 'params' / 'm3t_640.json').exists()
    report = (tmp_path / 'out' / 'report.txt').read_text(encoding='utf-8')
    assert 'only 5 WhiteHot images' in report and 'DJI_20240601000000_0099_T.JPG' in report


def test_fit_root_unchanged_output_fields(monkeypatch, tmp_path):
    """--root keeps the old file layout: no camera/unit fields."""
    _stub_main(monkeypatch, tmp_path)
    monkeypatch.setattr(fit, 'plot_mode', lambda *a: None)
    fit.main(['--root', 'x', '--out-dir', str(tmp_path / 'out'), '--modes', 'm3t_640'])
    doc = json.loads((tmp_path / 'out' / 'params' / 'm3t_640.json').read_text(encoding='utf-8'))
    assert set(doc) == {'mode', 'agc', 'kernel', 'detail', 'tone', 'kernel_gain'}


def test_fit_needs_root_or_rjpeg_dir(tmp_path):
    with pytest.raises(SystemExit):
        fit.main(['--out-dir', str(tmp_path)])
    with pytest.raises(SystemExit):
        fit.main(['--root', 'x', '--rjpeg-dir', 'y', '--out-dir', str(tmp_path)])


def test_fit_mode_accepts_profile(monkeypatch):
    """An ad-hoc profile gives the kernel size and output grid; mode in params is its name."""
    from thermal_rerender.profiles import adhoc_profile
    _small_grids(monkeypatch)
    prof = adhoc_profile('M30T', 640, 512, (512, 640))
    params, rows = fit.fit_mode(_pairs(), prof)
    assert params['mode'] == 'm30t_640x512'
    assert params['kernel'].shape == (prof.kernel_size, prof.kernel_size)
    assert rows['camera']


def test_fit_sdk_source_without_sdk_stops_once(monkeypatch, tmp_path, capsys):
    """--source sdk without a usable SDK: one message, exit 1, no file is read."""
    monkeypatch.setattr(fit.sdk, 'available', lambda: (False, 'DJI Thermal SDK not configured'))

    def load(*a):
        raise AssertionError('must not read files')

    monkeypatch.setattr(fit.ds, 'load_rjpeg_pairs', load)
    code = fit.main(['--rjpeg-dir', 'x', '--out-dir', str(tmp_path), '--source', 'sdk'])
    assert code == 1
    out = capsys.readouterr().out
    assert out.count('DJI Thermal SDK not configured') == 1
    assert '--source raw' in out


def _small_pair(stem='DJI_20240528100000_0001_T', h=256, w=320):
    t = cv2.resize(_scene(0), (w, h), interpolation=cv2.INTER_AREA)
    p_true = AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0)
    jpeg = np.clip(np.round(agc(t, p_true)), 0, 255)
    return Pair(stem, 'm30t_320x256', t, jpeg, True)


def test_evaluate_on_256x320():
    """The real evaluate() (spectra and image measures) on a non-640 grid."""
    p = _small_pair()
    same = fit.evaluate(p.jpeg, p.jpeg)
    assert same['mae'] == 0 and same['tf_high'] == pytest.approx(1)
    blur = fit.evaluate(cv2.GaussianBlur(p.jpeg, (0, 0), 1.5), p.jpeg)
    assert set(fit.KEYS) <= set(blur) and all(np.isfinite(blur[k]) for k in fit.KEYS)
    assert blur['tf_high'] > 1                   # camera / prediction: the blurred one lacks detail


def test_plot_mode_with_adhoc_profile(tmp_path):
    pytest.importorskip('matplotlib')
    from thermal_rerender.detail import DetailParams
    from thermal_rerender.profiles import adhoc_profile
    prof = adhoc_profile('M30T', 320, 256, (256, 320))
    k = np.zeros((prof.kernel_size, prof.kernel_size))
    k[prof.kernel_size // 2, prof.kernel_size // 2] = 1.0
    params = {'agc': AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0), 'kernel': k,
              'detail': DetailParams.from_dict(load_params(
                  fit.os.path.join(fit.os.path.dirname(fit.__file__), 'params', 'm3t_640.json')
              )['detail'].to_dict()),
              'tone': None, 'kernel_gain': None}
    out = tmp_path / 'comparison_m30t_320x256.png'
    fit.plot_mode(prof, params, [_small_pair()], str(out))
    assert out.is_file() and out.stat().st_size > 0


def _rjpeg_burst(root, model, n, size=(640, 512)):
    """R-JPEGs 10 s apart: all in one time segment."""
    p_true = AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0)
    a, b = M3T_LINE
    for i in range(n):
        t = cv2.resize(_scene(i), size, interpolation=cv2.INTER_AREA)
        counts = np.round((t - b) / a).astype(np.uint16)
        g = np.clip(np.round(agc(t, p_true)), 0, 255).astype(np.uint8)
        s = 10 * i
        stem = f'DJI_2024052810{s // 60:02d}{s % 60:02d}_{i:04d}_T'
        make_rjpeg(root / f'{stem}.JPG', counts, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), model=model)


def _stub_fit(monkeypatch, seen):
    def fake_fit_mode(pairs, mode, ridge):
        seen[getattr(mode, 'name', mode)] = [p.stem for p in pairs]
        return ({'agc': AgcParams(0.2, 0.5, 0.1, 99.9, 15.0, 215.0), 'kernel': np.eye(3),
                 'detail': None}, {})

    monkeypatch.setattr(fit, 'fit_mode', fake_fit_mode)
    monkeypatch.setattr(fit, 'report_table', lambda *a: '')
    monkeypatch.setattr(fit, 'plot_mode', lambda *a: None)


def test_fit_rjpeg_dir_one_time_segment_stops_group(monkeypatch, tmp_path, capsys):
    """All images of a profile in one segment: no hold-out, so that group stops with a
    message; the other group is still fitted."""
    _rjpeg_burst(tmp_path / 'in', 'M3T', 25)
    _rjpeg_folder(tmp_path / 'in', 'M30T', 25, first=25, size=(320, 256))
    seen = {}
    _stub_fit(monkeypatch, seen)
    code = fit.main(['--rjpeg-dir', str(tmp_path / 'in'), '--out-dir', str(tmp_path / 'out')])
    assert code == 0
    assert list(seen) == ['m30t_320x256']
    msg = ('all 25 WhiteHot images of m3t_640 are in one time segment (no pause > 3 min); '
           'add images from another flight or time of day')
    assert msg in capsys.readouterr().out
    assert msg in (tmp_path / 'out' / 'report.txt').read_text(encoding='utf-8')
    assert not (tmp_path / 'out' / 'params' / 'm3t_640.json').exists()
    assert (tmp_path / 'out' / 'params' / 'm30t_320x256.json').exists()


def test_fit_rjpeg_dir_one_time_segment_only_group_exit_1(monkeypatch, tmp_path, capsys):
    _rjpeg_burst(tmp_path / 'in', 'M3T', 25)
    seen = {}
    _stub_fit(monkeypatch, seen)
    code = fit.main(['--rjpeg-dir', str(tmp_path / 'in'), '--out-dir', str(tmp_path / 'out')])
    assert code == 1 and seen == {}
    out = capsys.readouterr().out
    assert 'in one time segment' in out and 'no profile fitted' in out


def test_sample_evenly_count_and_spacing():
    items = list(range(10))
    assert fit.sample_evenly(items, 4) == [0, 3, 6, 9]
    assert fit.sample_evenly(items, 10) == items
    assert fit.sample_evenly(items, 20) == items
    got = fit.sample_evenly(list(range(1000)), 200)
    assert len(got) == 200 and got[0] == 0 and got[-1] == 999
    steps = np.diff(got)
    assert steps.min() >= 4 and steps.max() <= 6


def _hourly_pairs(n):
    return [Pair(f'DJI_202405{1 + k // 24:02d}{k % 24:02d}0000_{k:04d}_T', 'm3t_640', None, None,
                 True, unit='approx_celsius', profile=fit.BUILTIN['m3t_640']) for k in range(n)]


@pytest.mark.parametrize('argv, n_in, n_used', [([], 250, 200), (['--max-images', '12'], 30, 12)])
def test_fit_rjpeg_dir_caps_images_per_group(monkeypatch, tmp_path, capsys, argv, n_in, n_used):
    pairs = _hourly_pairs(n_in)
    monkeypatch.setattr(fit.ds, 'load_rjpeg_pairs', lambda folder, source: ({'m3t_640': pairs}, []))
    seen = {}
    _stub_fit(monkeypatch, seen)
    code = fit.main(['--rjpeg-dir', 'x', '--out-dir', str(tmp_path), '--min-images', '3', *argv])
    assert code == 0
    stems = [p.stem for p in pairs]
    assert seen['m3t_640'] == fit.sample_evenly(sorted(stems), n_used)
    line = (f'm3t_640: {n_in} WhiteHot images, fitting an even sample of {n_used} '
            f'across time order (--max-images)')
    assert line in capsys.readouterr().out
    assert line in (tmp_path / 'report.txt').read_text(encoding='utf-8')


def test_fit_rjpeg_dir_below_cap_has_no_sample_line(monkeypatch, tmp_path, capsys):
    pairs = _hourly_pairs(30)
    monkeypatch.setattr(fit.ds, 'load_rjpeg_pairs', lambda folder, source: ({'m3t_640': pairs}, []))
    seen = {}
    _stub_fit(monkeypatch, seen)
    assert fit.main(['--rjpeg-dir', 'x', '--out-dir', str(tmp_path), '--min-images', '3']) == 0
    assert len(seen['m3t_640']) == 30 and 'even sample' not in capsys.readouterr().out
