"""
Tests fuer die AGC-Nachbildung (Plateau-Histogrammausgleich).

Geprueft wird, dass die Abbildung die Grenzfaelle uebersteht, die echte
Waermebilder liefern -- Schneefeld fast ohne Spanne, einzelne heisse Pixel,
Fuellwerte -- und dass die Anpassung bekannte Parameter wiederfindet.
"""
import cv2
import numpy as np
import pytest

from thermal_rerender.agc import AgcParams, agc, fit_agc
from thermal_rerender.dataset import Pair


def _scene(seed=0, h=128, w=160):
    """Viel kalter Hintergrund, wenig Warmes: ein schiefes Histogramm."""
    rng = np.random.default_rng(seed)
    t = 2.0 + cv2.GaussianBlur(rng.normal(0, 1.5, (h, w)), (0, 0), 4) * 3
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(8):
        cy, cx, r = rng.integers(10, h - 10), rng.integers(10, w - 10), rng.integers(3, 9)
        t[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = rng.uniform(15, 30)
    return t.astype(np.float32)


P = AgcParams(plateau=2.0, alpha=0.5, p_lo=1.0, p_hi=99.0, out_lo=10.0, out_hi=240.0)


def test_agc_monotone():
    t = _scene()
    u = agc(t, P)
    order = np.argsort(t.ravel())
    assert np.all(np.diff(u.ravel()[order]) >= -1e-9)
    assert u.min() >= P.out_lo - 1e-9 and u.max() <= P.out_hi + 1e-9


def test_plateau_inf_alpha1_is_plain_he():
    t = _scene()
    p = AgcParams(plateau=np.inf, alpha=1.0, p_lo=0.0, p_hi=100.0, out_lo=0.0, out_hi=1.0)
    u = agc(t, p)
    rank = np.argsort(np.argsort(t.ravel())) / (t.size - 1)
    assert np.abs(u.ravel() - rank).max() < 0.02


def test_alpha0_is_linear_stretch():
    t = _scene().astype(np.float64)
    p = AgcParams(plateau=2.0, alpha=0.0, p_lo=0.0, p_hi=100.0, out_lo=0.0, out_hi=255.0)
    expected = (t - t.min()) / (t.max() - t.min()) * 255
    np.testing.assert_allclose(agc(t, p), expected, atol=1e-6)


def test_constant_scene_is_finite():
    u = agc(np.full((64, 80), 5.0, np.float32), P)
    assert np.isfinite(u).all()
    assert np.ptp(u) == 0


def test_nan_ignored():
    t = _scene()
    t_nan = t.copy()
    t_nan[:5, :5] = np.nan
    t_nan[10, 10] = np.inf
    u, u_nan = agc(t, P), agc(t_nan, P)
    ok = np.isfinite(t_nan)
    assert np.isfinite(u_nan).all()
    assert np.abs(u[ok] - u_nan[ok]).max() < 1.0      # Rest kaum veraendert
    assert (u_nan[~ok] == P.out_lo).all()


def test_hot_outlier_does_not_compress():
    t = _scene()
    hot = t.copy()
    hot[0, 0] = t.max() + 200
    p = AgcParams(plateau=2.0, alpha=0.0, p_lo=0.1, p_hi=99.9, out_lo=0.0, out_hi=255.0)
    rest = np.ones(t.shape, bool)
    rest[0, 0] = False
    assert np.ptp(agc(hot, p)[rest]) > 0.9 * np.ptp(agc(t, p)[rest])


def test_fitted_agc_survives_hot_outliers():
    """Auch wenn die Trainingsbilder keinen Ausreisser haben und bis zum Maximum
    gestreckt sind, darf die angepasste AGC an vier 400-°C-Pixeln nicht den
    Rest des Bildes zusammendruecken (Review: H20T verlor 43 % Kontrast)."""
    p_max = AgcParams(plateau=np.inf, alpha=0.5, p_lo=1.0, p_hi=100.0, out_lo=50.0, out_hi=200.0)

    def with_warm_spot(s):                     # 9 px ueber dem 99,9-%-Perzentil
        t = _scene(s)
        t[60:63, 70:73] = 45.0
        return t

    got = fit_agc([_pair(with_warm_spot(s), p_max, s) for s in range(4)])
    t = _scene(9)
    hot = t.copy()
    hot[:2, :2] = 400.0
    rest = np.ones(t.shape, bool)
    rest[:2, :2] = False
    assert np.std(agc(hot, got)[rest]) > 0.9 * np.std(agc(t, got)[rest])


def _pair(t, p, k=0):
    return Pair(stem=f'syn{k}', mode='m3t_640', temp=t,
                jpeg=np.round(agc(t, p)), whitehot=True)


def test_fit_agc_recovers_known_params():
    pairs = [_pair(_scene(s), P, s) for s in range(6)]
    got = fit_agc(pairs)
    assert got.plateau == P.plateau
    assert got.alpha == P.alpha
    assert got.out_lo == pytest.approx(P.out_lo, abs=3)
    assert got.out_hi == pytest.approx(P.out_hi, abs=3)


def test_min_span_zero_keeps_previous_behaviour():
    t = _scene()
    np.testing.assert_array_equal(agc(t, P), agc(t, AgcParams(**{**P.__dict__, 'min_span': 0.0})))


def _narrow(seed=0, span=4.0):
    """Szene mit nur `span` K Temperaturspanne (Wald am Abend, H20T)."""
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.normal(0, 1, (128, 160)), (0, 0), 3)
    t = (t - t.min()) / (t.max() - t.min()) * span + 10.0
    return t.astype(np.float32)


def test_min_span_keeps_narrow_scene_from_full_stretch():
    """Die H20T nutzt fuer 9,6 K Bildspanne im Mittel 13 K: eine schmale Szene
    wird nicht auf den vollen Grauwertbereich gezogen."""
    p = AgcParams(plateau=np.inf, alpha=0.0, p_lo=0.0, p_hi=100.0,
                  out_lo=0.0, out_hi=255.0, min_span=13.0)
    u = agc(_narrow(span=4.0), p)
    assert np.ptp(u) == pytest.approx(255 * 4.0 / 13.0, rel=0.02)


def test_min_span_leaves_wide_scene_alone():
    t = _scene()                                   # Spanne ~30 K
    p0 = AgcParams(plateau=2.0, alpha=0.5, p_lo=1.0, p_hi=99.0, out_lo=0.0, out_hi=255.0)
    p13 = AgcParams(**{**p0.__dict__, 'min_span': 13.0})
    np.testing.assert_allclose(agc(t, p0), agc(t, p13))


def test_default_grid_has_no_min_span():
    """Mindestspanne bleibt aus dem Gitter: bei der H20T waehlte die Anpassung
    0 K, bei der Mavic 3T 640 10 K, und das verschlechterte die Pruefbilder
    (Weg 2: 3,48 -> 3,99 Grauwerte)."""
    from thermal_rerender import agc as agc_mod
    assert agc_mod.MIN_SPANS == (0.0,)


def test_fit_agc_recovers_min_span(monkeypatch):
    from thermal_rerender import agc as agc_mod
    monkeypatch.setattr(agc_mod, 'MIN_SPANS', (0.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0))
    true = AgcParams(plateau=np.inf, alpha=0.0, p_lo=1.0, p_hi=99.0,
                     out_lo=40.0, out_hi=220.0, min_span=12.0)
    # Spannen unter UND ueber 12 K: liegen alle Szenen unter der Mindestspanne,
    # gleichen out_lo/out_hi jede Mindestspanne exakt aus (alle Kandidaten haben
    # denselben Fehler) und die Wahl haengt nur vom Rundungsrauschen der Plattform ab.
    spans = (4.0, 8.0, 11.0, 13.0, 16.0, 20.0)
    pairs = [_pair(_narrow(s, span=sp), true, s) for s, sp in enumerate(spans)]
    got = fit_agc(pairs)
    assert got.min_span == true.min_span


def test_params_without_min_span_key_load_as_zero():
    d = P.to_dict()
    d.pop('min_span', None)
    assert AgcParams.from_dict(d).min_span == 0.0
