"""
Tests fuer den gelernten Detailkern (Weg 1).

Ein bekannter Kern muss aus Bildpaaren wiedergefunden werden -- auch wenn das
Ziel wie bei der Kamera auf 0..255 gekappt ist. Am Kappen ist die erste
Fassung von thermal_rerender.compare gescheitert (Verstaerkung um ein Drittel zu
klein), deshalb steht es hier eigens.
"""
import cv2
import numpy as np

from thermal_rerender.kernel import KernelGain, apply_kernel, apply_kernel_adaptive, fit_kernel


def _images(n=4, h=96, w=128, seed=0, scale=40.0, offset=128.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.normal(0, 1, (h, w))
        x = 0.6 * cv2.GaussianBlur(x, (0, 0), 1.0) + 0.4 * cv2.GaussianBlur(x, (0, 0), 4.0) * 3
        out.append(offset + scale * x / x.std())
    return out


def _unsharp(size=9, sigma=1.5, gain=0.8):
    r = size // 2
    g = cv2.getGaussianKernel(size, sigma)
    blur = g @ g.T
    delta = np.zeros((size, size))
    delta[r, r] = 1
    return delta + gain * (delta - blur)


def test_recovers_known_unsharp_kernel():
    k_true = _unsharp()
    u = _images()
    # ohne Rauschen: Ridge nur als Rechenstuetze; schon 1e-6 daempft hier die
    # in den weichen Testbildern fehlenden hohen Frequenzen um ~0,01
    k = fit_kernel(u, [apply_kernel(x, k_true) for x in u], size=9, ridge=1e-8)
    assert np.abs(k - k_true).max() < 1e-2


def test_kernel_sums_to_one():
    u = _images()
    k = fit_kernel(u, [1.05 * apply_kernel(x, _unsharp()) for x in u], size=9)
    assert abs(k.sum() - 1) < 1e-9


def test_kernel_point_symmetric():
    rng = np.random.default_rng(1)
    k_skew = _unsharp() + 0.02 * rng.normal(size=(9, 9))
    u = _images()
    k = fit_kernel(u, [apply_kernel(x, k_skew) for x in u], size=9)
    np.testing.assert_allclose(k, k[::-1, ::-1], atol=1e-12)


def test_saturated_targets_excluded():
    k_true = _unsharp(gain=1.2)
    u = _images(n=6, scale=40.0)                        # ~3 % gesaettigt
    targets = [np.clip(apply_kernel(x, k_true), 0, 255) for x in u]
    sat = np.mean([np.mean((t <= 0) | (t >= 255)) for t in targets])
    assert sat > 0.02                                   # Test greift ueberhaupt
    k = fit_kernel(u, targets, size=9, ridge=1e-6)
    assert np.abs(k - k_true).max() < 5e-2


def test_noisy_saturated_targets_keep_gain():
    """Mit Rauschen im Ziel (wie JPEG) darf der Ausschluss den Kern nicht daempfen.

    Ein Ausschluss des Umkreises gesaettigter Pixel kam hier auf 0,82, der
    Ausschluss nur der Pixel selbst auf 0,92.
    """
    k_true = _unsharp(gain=1.2)
    rng = np.random.default_rng(5)
    u = _images(n=12, scale=40.0)
    targets = [np.clip(apply_kernel(x, k_true) + rng.normal(0, 8, x.shape), 0, 255)
               for x in u]
    k = fit_kernel(u, targets, size=9, ridge=1e-6)
    assert (k[4, 4] - 1) / (k_true[4, 4] - 1) > 0.88


def test_apply_kernel_keeps_shape():
    u = _images(n=1)[0]
    assert apply_kernel(u, _unsharp()).shape == u.shape


def test_apply_kernel_adaptive_g_lo_1_equals_kernel():
    u = _images(n=1)[0]
    k = _unsharp()
    k = k / k.sum()
    np.testing.assert_allclose(apply_kernel_adaptive(u, k, KernelGain(1.0, 5.0)),
                               apply_kernel(u, k), atol=1e-9)


def test_kernel_gain_damps_small_detail_and_roundtrips():
    rng = np.random.default_rng(0)
    u = 100 + rng.normal(0, 0.5, (64, 64))
    k = _unsharp()
    k = k / k.sum()
    kg = KernelGain(0.2, 4.0)
    assert np.std(apply_kernel_adaptive(u, k, kg) - 100) < np.std(apply_kernel(u, k) - 100)
    assert KernelGain.from_dict(kg.to_dict()) == kg


def test_fit_kernel_gain_g_lo_1_when_target_is_plain_kernel():
    from thermal_rerender.kernel import fit_kernel_gain
    rng = np.random.default_rng(3)
    k = _unsharp()
    k = k / k.sum()
    u = [x + rng.normal(0, 1.0, x.shape) for x in _images(n=3, scale=30.0)]
    y = [np.clip(np.round(apply_kernel(x, k)), 0, 255) for x in u]
    kg = fit_kernel_gain(u, y, k)
    assert isinstance(kg, KernelGain)
    assert kg.g_lo == 1.0
