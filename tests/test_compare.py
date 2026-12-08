"""
Tests fuer thermal_rerender.compare.

Die echte Kamera-Aufbereitung ist unbekannt -- getestet wird deshalb, ob das
Skript eine BEKANNTE Aufbereitung wiederfindet: synthetische Temperaturen,
durch eine Gammakurve, eine Unschaerfemaske und JPEG geschickt, um einen
Versatz verschoben. Findet es die Parameter dort nicht, ist seiner Bewertung
der echten DJI-Bilder auch nicht zu trauen.
"""
import cv2
import numpy as np
import pytest

from thermal_rerender import compare as cdr


def _scene(h=384, w=480, seed=0):
    """Kalter, leicht strukturierter Hintergrund mit warmen, scharfkantigen Objekten."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    t = -2.0 + 6.0 * xx / w + 2.0 * np.sin(yy / 23.0)
    t += cv2.GaussianBlur(rng.normal(0, 3, (h, w)), (0, 0), 6)
    for _ in range(25):
        cy, cx = rng.integers(20, h - 20), rng.integers(20, w - 20)
        ry, rx = rng.integers(4, 14), rng.integers(3, 8)
        inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        t[inside] = rng.uniform(25, 34)
    for _ in range(6):                         # sonnenwarme Felsen
        y0, x0 = rng.integers(0, h - 40), rng.integers(0, w - 40)
        t[y0:y0 + 30, x0:x0 + 35] = rng.uniform(12, 20)
    return t + rng.normal(0, 0.05, (h, w))


def _render(t, gamma=0.6, sharpen=0.0, sigma=2.0, jpeg_q=92, shift=(0.0, 0.0)):
    lo, hi = np.percentile(t, [1, 99])
    c = 255 * np.clip((t - lo) / (hi - lo), 0, 1) ** gamma
    if sharpen:
        c = c + sharpen * (c - cv2.GaussianBlur(c, (0, 0), sigma))
    if any(shift):
        c = cdr.shift_image(c, *shift)
    g = np.clip(np.round(c), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float64)


def test_pure_tone_curve_is_recognised_as_such():
    t = _scene()
    r = cdr.analyse(_render(t), t)
    assert r.r2_curve > 0.995
    assert r.r2_curve - r.r2_linear > 0.02          # Gamma ist nichtlinear
    assert abs(r.unsharp.gain) < 0.1 or r.unsharp.explained < 0.2


@pytest.mark.parametrize('sigma', [1.0, 2.0, 4.0])
def test_unsharp_mask_parameters_are_recovered(sigma):
    t = _scene()
    r = cdr.analyse(_render(t, sharpen=0.8, sigma=sigma), t)
    assert r.unsharp.explained > 0.6
    assert r.unsharp.sigma == pytest.approx(sigma, rel=0.5)
    assert r.unsharp.gain == pytest.approx(0.8, rel=0.3)
    assert r.transfer_high > 1.15 * r.transfer_low
    assert any('sharpening' in line for line in cdr.verdict(r))


def test_saturated_hot_end_is_not_pulled_down_by_sharpening():
    """Warme Objekte sind gesaettigt; die Kennlinie muss dort bei ~255 enden."""
    t = _scene()
    r = cdr.analyse(_render(t, sharpen=0.8, sigma=2.0), t)
    assert r.gk[-1] > 250


def test_smoothing_is_reported_as_negative_gain():
    t = _scene()
    g = cv2.GaussianBlur(_render(t), (0, 0), 1.0)
    r = cdr.analyse(g, t)
    assert r.unsharp.gain < -0.05
    assert r.transfer_high < 0.85 * r.transfer_low


def test_shift_is_found_and_removed_before_judging_the_residual():
    """Ohne Ausgleich saehe ein Versatz im Rest aus wie Kantenverstaerkung."""
    t = _scene()
    g = _render(t, shift=(1.5, -2.0))
    r = cdr.analyse(g, t)
    assert r.shift[0] == pytest.approx(1.5, abs=0.3)
    assert r.shift[1] == pytest.approx(-2.0, abs=0.3)
    unaligned = cdr.analyse(g, t, align=False)
    assert r.r2_curve > unaligned.r2_curve + 0.05


def test_lower_resolution_temperatures_are_upsampled():
    t = _scene(h=512, w=640)
    g = cv2.resize(_render(t), (1280, 1024), interpolation=cv2.INTER_CUBIC)
    t_small = t
    r = cdr.analyse(g, t_small, grid='jpeg')
    assert r.upsample == pytest.approx(2.0)
    assert r.g.shape == (1024, 1280)
    assert r.high_band[1] < 0.25                    # Bewertung unter Nyquist der Temperatur


def test_ascii_with_header_and_decimal_comma(tmp_path):
    p = tmp_path / 'irbis.txt'
    p.write_text('[Settings]\nEmissivity=0,98\n[Data]\n'
                 '20,5;21,0;22,5\n23,0;24,5;25,0\n', encoding='utf-8')
    t = cdr._parse_ascii(str(p))
    np.testing.assert_allclose(t, [[20.5, 21.0, 22.5], [23.0, 24.5, 25.0]])


def test_raw_shape_is_inferred_from_half_jpeg_size(tmp_path):
    p = tmp_path / 'm.raw'
    (np.arange(8 * 6, dtype=np.int16) * 10).tofile(p)
    t = cdr.load_temperature(str(p), (12, 16), raw_dtype='int16', scale=0.1)
    assert t.shape == (6, 8)
    assert t[0, 1] == pytest.approx(1.0)


def test_main_without_matplotlib_writes_summary(monkeypatch, tmp_path, capsys):
    import sys
    monkeypatch.setattr(cdr, 'load_jpeg_gray', lambda path: (np.zeros((4, 4)), 0.0))
    monkeypatch.setattr(cdr, 'load_temperature', lambda *a: np.zeros((4, 4)))
    monkeypatch.setattr(cdr, 'analyse', lambda g, t, grid, align: None)
    monkeypatch.setattr(cdr, 'summary', lambda *a: 'Zusammenfassung')
    monkeypatch.setitem(sys.modules, 'matplotlib', None)    # import matplotlib -> ImportError
    cdr.main(['bild.JPG', 'bild.raw', '--out-dir', str(tmp_path)])
    assert (tmp_path / 'bild_summary.txt').read_text(encoding='utf-8') == 'Zusammenfassung\n'
    assert not (tmp_path / 'bild_comparison.png').exists()
    assert 'matplotlib' in capsys.readouterr().out


def test_compare_single_rjpeg(monkeypatch, tmp_path, capsys):
    """One argument: temperatures from read_rjpeg, the embedded image as the target."""
    import sys
    from rjpeg_factory import make_rjpeg
    from thermal_rerender.rjpeg import read_rjpeg
    t = _scene(h=512, w=640)
    counts = np.round((t + 393.5) / 0.02198).astype(np.uint16)
    g = _render(t).astype(np.uint8)
    src = make_rjpeg(tmp_path / 'DJI_0001_T.JPG', counts, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    seen = {}
    real = cdr.analyse

    def spy(g, t, grid, align):
        seen['g'], seen['t'] = g, t
        return real(g, t, grid=grid, align=align)

    monkeypatch.setattr(cdr, 'analyse', spy)
    monkeypatch.setitem(sys.modules, 'matplotlib', None)
    cdr.main([str(src), '--out-dir', str(tmp_path / 'out')])
    frame = read_rjpeg(src, 'raw')
    np.testing.assert_array_equal(seen['t'], frame.data.astype(np.float64))
    np.testing.assert_array_equal(seen['g'], frame.image.astype(np.float64))
    text = (tmp_path / 'out' / 'DJI_0001_T_summary.txt').read_text(encoding='utf-8')
    assert 'raw' in text and 'approx_celsius' in text


def test_compare_single_file_without_raw_exits(tmp_path):
    from rjpeg_factory import make_rjpeg
    src = make_rjpeg(tmp_path / 'a.JPG', np.zeros((512, 640), np.uint16),
                     np.zeros((512, 640, 3), np.uint8), app3=False)
    with pytest.raises(SystemExit, match='no radiometric raw data'):
        cdr.main([str(src), '--source', 'raw', '--out-dir', str(tmp_path / 'out')])
