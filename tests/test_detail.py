"""
Tests fuer die Basis/Detail-Detailverstaerkung (Weg 2).
"""
import cv2
import numpy as np
import pytest

from thermal_rerender.detail import DetailParams, detail, fit_detail, gain_curve


def _images(n=3, h=96, w=128, seed=0):
    """Flaechen mit Kanten plus feine Struktur, Werte etwa 40..210."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = cv2.resize(rng.uniform(60, 190, (6, 8)), (w, h), interpolation=cv2.INTER_NEAREST)
        fine = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 1.0)
        out.append(base + 6 * fine / fine.std())
    return out


def test_gain1_coring0_is_identity():
    u = _images(n=1)[0]
    np.testing.assert_allclose(detail(u, DetailParams(2.0, 20.0, 1.0, 0.0)), u, atol=1e-4)


def test_recovers_known_params():
    true = DetailParams(sigma_space=2.0, sigma_range=20.0, gain=1.5, coring=2.0)
    u = _images()
    got = fit_detail(u, [detail(x, true) for x in u])
    assert got.sigma_space == true.sigma_space
    assert got.sigma_range == true.sigma_range
    assert got.coring == true.coring
    assert got.gain == pytest.approx(true.gain, abs=0.1)


def test_coring_suppresses_small_detail():
    rng = np.random.default_rng(3)
    flat = 128 + rng.normal(0, 0.5, (96, 128))           # nur Rauschen
    plain = detail(flat, DetailParams(2.0, 20.0, 2.0, 0.0))
    cored = detail(flat, DetailParams(2.0, 20.0, 2.0, 4.0))
    assert np.std(cored - 128) < 0.3 * np.std(plain - 128)


def test_edge_is_not_haloed_like_a_linear_filter():
    """Kantenerhaltung: an einer hohen Kante kein Ueberschwinger wie bei der Unschaerfemaske."""
    u = np.full((64, 64), 60.0)
    u[:, 32:] = 190.0
    g = detail(u, DetailParams(2.0, 20.0, 2.0, 0.0))
    assert g.max() < 195 and g.min() > 55


def test_denoise_zero_keeps_previous_behaviour():
    u = _images(n=1)[0]
    p_old = DetailParams(2.0, 20.0, 1.5, 2.0)
    p_new = DetailParams(2.0, 20.0, 1.5, 2.0, denoise=0.0)
    np.testing.assert_array_equal(detail(u, p_old), detail(u, p_new))


def test_denoise_keeps_sensor_noise_out_of_the_enhancement():
    """H20T: die Kamera glaettet vor dem Schaerfen; ohne das hebt gain 2,5 das
    Sensorrauschen sichtbar mit an."""
    rng = np.random.default_rng(4)
    noisy = 128 + rng.normal(0, 1.0, (96, 128))
    plain = detail(noisy, DetailParams(2.0, 1e4, 2.5, 0.0))
    smooth = detail(noisy, DetailParams(2.0, 1e4, 2.5, 0.0, denoise=1.0))
    assert np.std(smooth - 128) < 0.5 * np.std(plain - 128)


def test_default_grid_has_no_denoise():
    """Vorglaettung bleibt aus dem Gitter: sie half der H20T nicht (Koernung
    7,4 -> 7,0, Kamera 3,1) und an der Mavic 3T 640 zog sie die Verstaerkung
    auf 4,3 hoch, ohne die Pruefbilder zu verbessern."""
    from thermal_rerender import detail as detail_mod
    assert detail_mod.DENOISES == (0.0,)


def test_recovers_denoise(monkeypatch):
    from thermal_rerender import detail as detail_mod
    monkeypatch.setattr(detail_mod, 'DENOISES', (0.0, 0.5, 0.75, 1.0, 1.5))
    true = DetailParams(sigma_space=2.0, sigma_range=1e4, gain=2.0, coring=0.0, denoise=1.0)
    u = _images()
    got = fit_detail(u, [detail(x, true) for x in u])
    assert got.denoise == true.denoise
    assert got.gain == pytest.approx(true.gain, abs=0.15)


def test_params_without_denoise_key_load_as_zero():
    """Parameterdateien von vor der Rauschunterdrueckung bleiben lesbar."""
    p = DetailParams.from_dict({'sigma_space': 2.0, 'sigma_range': 1e4, 'gain': 2.2, 'coring': 4.0})
    assert p.denoise == 0.0


def test_gain_curve_limits():
    assert gain_curve(np.array([0.0]), 0.5, 3.0, 4.0)[0] == pytest.approx(0.5)
    assert gain_curve(np.array([1e6]), 0.5, 3.0, 4.0)[0] == pytest.approx(3.0, abs=1e-6)
    assert gain_curve(np.array([4.0]), 0.5, 3.0, 4.0)[0] == pytest.approx(1.75)


def test_adaptive_detail_damps_small_and_boosts_large():
    rng = np.random.default_rng(1)
    flat = 100 + rng.normal(0, 1.0, (96, 128))
    step = np.full((96, 128), 80.0)
    step[:, 64:] = 120.0
    const = DetailParams(2.0, 1e4, 1.5, 0.0)
    adapt = DetailParams(2.0, 1e4, 1.5, 0.0, g_lo=0.5, g_hi=2.5, knee=4.0)
    assert np.std(detail(flat, adapt) - 100) < np.std(detail(flat, const) - 100)
    e_const = np.abs(detail(step, const)[:, 60:68] - step[:, 60:68]).max()
    e_adapt = np.abs(detail(step, adapt)[:, 60:68] - step[:, 60:68]).max()
    assert e_adapt > e_const


def test_adaptive_detail_ignores_coring_and_gain():
    u = _images(n=1)[0]
    p4 = DetailParams(2.0, 20.0, 1.3, 4.0, g_lo=0.5, g_hi=2.0, knee=3.0)
    p0 = DetailParams(2.0, 20.0, 9.9, 0.0, g_lo=0.5, g_hi=2.0, knee=3.0)
    b = cv2.bilateralFilter(u.astype(np.float32), d=0, sigmaColor=20.0,
                            sigmaSpace=2.0).astype(np.float64)
    d = u - b
    ref = b + gain_curve(cv2.GaussianBlur(np.abs(d), (0, 0), 1.0), 0.5, 2.0, 3.0) * d
    np.testing.assert_allclose(detail(u, p4), ref, atol=1e-9)
    np.testing.assert_array_equal(detail(u, p4), detail(u, p0))


def test_partial_gain_fields_raise():
    with pytest.raises(ValueError, match='g_lo'):
        DetailParams(2.0, 20.0, 1.0, 0.0, g_lo=0.5)


def test_detail_params_without_new_fields_unchanged():
    u = _images(n=1)[0]
    p = DetailParams(2.0, 20.0, 1.3, 1.0)
    assert p.g_lo is None and p.g_hi is None and p.knee is None
    assert 'g_lo' not in p.to_dict() and 'knee' not in p.to_dict()
    b = cv2.bilateralFilter(u.astype(np.float32), d=0, sigmaColor=20.0,
                            sigmaSpace=2.0).astype(np.float64)
    dd = u - b
    d2 = dd * dd
    ref = b + 1.3 * (dd * d2 / (d2 + 1.0))
    np.testing.assert_array_equal(detail(u, p), ref)
    q = DetailParams(2.0, 20.0, 1.3, 1.0, g_lo=0.5, g_hi=2.0, knee=3.0)
    assert DetailParams.from_dict(q.to_dict()) == q


# --------------------------------------------------------------------------
# Zielfunktion J und Anpassung der amplitudenabhaengigen Verstaerkung
# --------------------------------------------------------------------------

from thermal_rerender.detail import fit_detail_adaptive, objective
from thermal_rerender.measures import camera_masks


def test_objective_penalises_noise_mismatch():
    rng = np.random.default_rng(1)
    cam = np.round(_images(n=1, h=128, w=160)[0]).clip(0, 255)
    masks = camera_masks(cam)
    mae_mask = np.ones(cam.shape, bool)
    shifted = np.clip(cam + 2, 0, 255).astype(np.uint8)           # MAE 2, Rauschen gleich
    sign = rng.choice([-2.0, 2.0], cam.shape)
    noisy = np.clip(cam + sign, 0, 255).astype(np.uint8)          # MAE 2, mehr Rauschen
    assert np.mean(np.abs(shifted - cam)) == pytest.approx(np.mean(np.abs(noisy - cam)), abs=0.05)
    assert objective(noisy, cam, masks, mae_mask) > objective(shifted, cam, masks, mae_mask) + 0.2


def test_objective_zero_for_identical_image():
    cam = np.round(_images(n=1)[0]).clip(0, 255)
    assert objective(cam.astype(np.uint8), cam, camera_masks(cam),
                     np.ones(cam.shape, bool)) == pytest.approx(0.0, abs=1e-9)


def test_fit_detail_adaptive_recovers_g_lo_below_1():
    rng = np.random.default_rng(2)
    true = DetailParams(2.0, 20.0, 1.0, 0.0, 0.0, g_lo=0.5, g_hi=2.0, knee=4.0)
    u = [x + rng.normal(0, 1.0, x.shape) for x in _images(n=3, h=128, w=160)]
    y = [np.clip(np.round(detail(x, true)), 0, 255) for x in u]
    got = fit_detail_adaptive(u, y)
    assert got.g_lo is not None
    assert got.g_lo <= 0.75
    assert got.g_hi >= 1.5


def test_fast_objective_matches_reference_and_detail():
    """Die schnelle Rechnung in der Anpassung (_Target, Zerlegung b + g_lo*lo + g_hi*hi)
    gibt dasselbe J wie objective() auf dem gerundeten detail()-Ergebnis."""
    from thermal_rerender import detail as D
    rng = np.random.default_rng(4)
    u = _images(n=1, h=128, w=160)[0] + rng.normal(0, 1.0, (128, 160))
    cam = np.clip(np.round(u + rng.normal(0, 2.0, u.shape)), 0, 255)
    cam[:20, :20] = 255                                          # gesaettigt: aus dem MAE
    p = DetailParams(2.0, 20.0, 1.0, 0.0, 0.5, g_lo=0.5, g_hi=2.0, knee=3.0)
    pred = np.clip(np.round(detail(u, p)), 0, 255).astype(np.uint8)
    m = 8
    cc = cam[m:-m, m:-m]
    ref = objective(pred[m:-m, m:-m], cc, camera_masks(cc), (cc > 0.5) & (cc < 254.5))
    tgt = D._Target(cam, m)
    assert tgt.j(detail(u, p)[m:-m, m:-m]) == pytest.approx(ref, abs=1e-9)
    got = D._eval([u], [tgt], [(0.5, 2.0, 20.0)], [(0.5, 2.0, 3.0)], m)[0, 0]
    assert got == pytest.approx(ref, abs=1e-6)
