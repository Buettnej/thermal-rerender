"""
Tests fuer die Tonkorrektur (Kurve nach der AGC).
"""
import numpy as np

from thermal_rerender.tone import apply_tone, fit_tone


def _ramp(h=64, w=256):
    return np.tile(np.arange(w, dtype=np.float64), (h, 1))


def test_fit_tone_identity_when_camera_equals_input():
    u = _ramp()
    lut = fit_tone([u], [u.copy()], step=1, margin=0)
    assert lut.shape == (256,)
    np.testing.assert_allclose(lut, np.arange(256), atol=1.0)


def test_fit_tone_monotone_with_noisy_targets():
    rng = np.random.default_rng(1)
    u = _ramp(128, 256)
    t = np.clip(u + 20 * rng.normal(size=u.shape), 0, 255)
    lut = fit_tone([u], [t], step=1, margin=0)
    assert np.all(np.diff(lut) >= 0)
    assert lut.min() >= 0 and lut.max() <= 255


def test_fit_tone_fills_empty_bins_and_covers_0_255():
    u = np.tile(np.array([10.0, 100.0, 200.0]), (32, 11))
    lut = fit_tone([u], [u.copy()], step=1, margin=0)
    assert lut.shape == (256,)
    assert np.all(np.isfinite(lut))
    assert np.all(np.diff(lut) >= 0)
    assert lut[0] >= 0 and lut[255] <= 255
    assert abs(lut[50] - 50) < 60


def test_fit_tone_reaches_255_when_camera_saturates_hot_end():
    u = _ramp()
    t = np.clip(u * 255.0 / 180.0, 0, 255)
    lut = fit_tone([u], [t], step=1, margin=0)
    assert lut[200] == 255


def test_fit_tone_excludes_margin():
    u = _ramp(64, 256)
    t = u.copy()
    t[:8] = 255.0
    lut = fit_tone([u], [t], step=1, margin=8)
    np.testing.assert_allclose(lut[20:200], np.arange(20, 200), atol=1.0)


def test_apply_tone_interpolates():
    lut = np.arange(256, dtype=np.float64) * 0.5
    out = apply_tone(np.array([0.0, 10.5, 255.0]), lut)
    np.testing.assert_allclose(out, [0.0, 5.25, 127.5])
    assert out.dtype == np.float64
