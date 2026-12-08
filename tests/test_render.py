"""
Tests fuer den WhiteHot-Renderer und die Parameterdateien.
"""
import numpy as np
import pytest

from thermal_rerender.agc import AgcParams, agc
from thermal_rerender.kernel import KernelGain, apply_kernel, apply_kernel_adaptive
from thermal_rerender.tone import apply_tone
from thermal_rerender.detail import DetailParams, detail
from thermal_rerender.render import OUT_SHAPE, to_output_grid, load_params, render_whitehot, save_params

AGC = AgcParams(plateau=0.2, alpha=0.5, p_lo=0.1, p_hi=99.9, out_lo=12.0, out_hi=208.0)
KERNEL = np.zeros((5, 5))
KERNEL[2, 2] = 1.0
DETAIL = DetailParams(2.0, 20.0, 1.3, 1.0)


def _params(mode):
    return {'mode': mode, 'agc': AGC, 'kernel': KERNEL, 'detail': DETAIL}


def _temp():
    rng = np.random.default_rng(0)
    return (5 + 3 * rng.normal(size=(512, 640))).astype(np.float32)


@pytest.mark.parametrize('mode', list(OUT_SHAPE))
@pytest.mark.parametrize('method', ['kernel', 'detail', 'agc'])
def test_output_shape_and_dtype(mode, method):
    g = render_whitehot(_temp(), mode, _params(mode), method=method)
    assert g.shape == OUT_SHAPE[mode]
    assert g.dtype == np.uint8


def test_m3t_sr_is_upscaled():
    assert OUT_SHAPE['m3t_sr'] == (1024, 1280)


def test_params_roundtrip(tmp_path):
    path = tmp_path / 'm3t_640.json'
    save_params(path, 'm3t_640', AGC, KERNEL, DETAIL)
    p = load_params(path)
    assert p['mode'] == 'm3t_640'
    assert p['agc'] == AGC
    assert p['detail'] == DETAIL
    np.testing.assert_array_equal(p['kernel'], KERNEL)


def test_params_roundtrip_keeps_infinite_plateau(tmp_path):
    a = AgcParams(np.inf, 1.0, 0.0, 100.0, 0.0, 255.0)
    save_params(tmp_path / 'x.json', 'h20t_640', a, None, None)
    p = load_params(tmp_path / 'x.json')
    assert np.isinf(p['agc'].plateau)
    assert p['kernel'] is None and p['detail'] is None


def test_default_method_is_base_detail():
    """Weg 2 ist in allen drei Modi mindestens so gut wie Weg 1; bei der H20T
    war der Kern sogar schlechter als die AGC allein (MAE 8,65 gegen 7,85)."""
    t = _temp()
    for mode in OUT_SHAPE:
        np.testing.assert_array_equal(
            render_whitehot(t, mode, _params(mode)),
            render_whitehot(t, mode, _params(mode), method='detail'))


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        render_whitehot(_temp(), 'm3t_640', _params('m3t_640'), method='cnn')


def test_agc_method_equals_agc_rounded():
    t = _temp()
    g = render_whitehot(t, 'm3t_640', _params('m3t_640'), method='agc')
    np.testing.assert_array_equal(g, np.clip(np.round(agc(t, AGC)), 0, 255).astype(np.uint8))


def test_params_may_be_given_as_file_path(tmp_path):
    path = tmp_path / 'eigene.json'
    save_params(path, 'm3t_640', AGC, KERNEL, DETAIL)
    t = _temp()
    expected = render_whitehot(t, 'm3t_640', _params('m3t_640'))
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', path), expected)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', str(path)), expected)


def _old_pipeline(t, mode, p, method):
    from thermal_rerender.detail import detail
    from thermal_rerender.kernel import apply_kernel
    from thermal_rerender.render import to_output_grid
    u = to_output_grid(agc(t, p['agc']), mode)
    u = apply_kernel(u, p['kernel']) if method == 'kernel' else detail(u, p['detail'])
    return np.clip(np.round(u), 0, 255).astype(np.uint8)


@pytest.mark.parametrize('mode', ['m3t_640', 'm3t_sr'])
@pytest.mark.parametrize('method', ['kernel', 'detail'])
def test_old_params_render_byte_identical(mode, method):
    t = _temp()
    p = _params(mode)
    assert 'tone' not in p and 'kernel_gain' not in p
    np.testing.assert_array_equal(render_whitehot(t, mode, p, method=method),
                                  _old_pipeline(t, mode, p, method))


def test_params_roundtrip_with_tone(tmp_path):
    tone = np.linspace(0, 255, 256) ** 1.1 / 255 ** 0.1
    save_params(tmp_path / 'x.json', 'm3t_640', AGC, KERNEL, DETAIL, tone=tone,
                kernel_gain=KernelGain(0.3, 4.0))
    p = load_params(tmp_path / 'x.json')
    np.testing.assert_allclose(p['tone'], tone)
    assert p['kernel_gain'] == KernelGain(0.3, 4.0)


def test_old_files_load_without_tone(tmp_path):
    save_params(tmp_path / 'x.json', 'm3t_640', AGC, KERNEL, DETAIL)
    p = load_params(tmp_path / 'x.json')
    assert p['tone'] is None and p['kernel_gain'] is None


def test_tone_is_applied_after_agc():
    t = _temp()
    tone = np.arange(256, dtype=np.float64) * 0.5
    # Einheitskern: die neue Variante (kernel_gain) aendert nichts, schaltet aber die Tonkurve zu
    p = dict(_params('m3t_640'), tone=tone, kernel_gain=KernelGain(0.5, 4.0))
    g = render_whitehot(t, 'm3t_640', p, method='kernel')
    ref = np.clip(np.round(np.interp(agc(t, AGC), np.arange(256), tone)), 0, 255)
    np.testing.assert_array_equal(g, ref.astype(np.uint8))


def test_agc_method_ignores_tone():
    t = _temp()
    p = dict(_params('m3t_640'), tone=np.zeros(256))
    np.testing.assert_array_equal(
        render_whitehot(t, 'm3t_640', p, method='agc'),
        render_whitehot(t, 'm3t_640', _params('m3t_640'), method='agc'))


def test_params_roundtrip_with_kernel_gain_and_detail_gain(tmp_path):
    det = DetailParams(2.0, 20.0, 1.3, 1.0, g_lo=0.4, g_hi=2.0, knee=3.0)
    save_params(tmp_path / 'a.json', 'm3t_640', AGC, KERNEL, det, kernel_gain=KernelGain(0.3, 4.0))
    p = load_params(tmp_path / 'a.json')
    assert p['detail'] == det
    assert p['kernel_gain'] == KernelGain(0.3, 4.0)
    save_params(tmp_path / 'b.json', 'm3t_640', AGC, KERNEL, det, kernel_gain={'g_lo': 0.3, 'knee': 4.0})
    assert load_params(tmp_path / 'b.json')['kernel_gain'] == KernelGain(0.3, 4.0)


def test_render_m3t_sr_tone_before_upscale():
    t = _temp()
    lut = 255.0 * (np.arange(256) / 255.0) ** 2
    det = DetailParams(2.0, 20.0, 1.3, 1.0, g_lo=0.5, g_hi=2.0, knee=3.0)
    p = dict(_params('m3t_sr'), detail=det, tone=lut)
    g = render_whitehot(t, 'm3t_sr', p)
    assert g.shape == (1024, 1280)
    ref = detail(to_output_grid(apply_tone(agc(t, AGC), lut), 'm3t_sr'), det)
    np.testing.assert_array_equal(g, np.clip(np.round(ref), 0, 255).astype(np.uint8))
    late = detail(apply_tone(to_output_grid(agc(t, AGC), 'm3t_sr'), lut), det)
    assert not np.array_equal(g, np.clip(np.round(late), 0, 255).astype(np.uint8))


def test_kernel_method_uses_kernel_gain():
    t = _temp()
    k = -0.05 * np.ones((5, 5))
    k[2, 2] = 1.0 + 0.05 * 24 + 0.0
    k = k / k.sum()
    kg = KernelGain(0.3, 4.0)
    p = dict(_params('m3t_640'), kernel=k, tone=np.arange(256) * 0.9, kernel_gain=kg)
    u = to_output_grid(apply_tone(agc(t, AGC), p['tone']), 'm3t_640')
    ref = np.clip(np.round(apply_kernel_adaptive(u, k, kg)), 0, 255).astype(np.uint8)
    g = render_whitehot(t, 'm3t_640', p, method='kernel')
    np.testing.assert_array_equal(g, ref)
    plain = np.clip(np.round(apply_kernel(u, k)), 0, 255).astype(np.uint8)
    assert not np.array_equal(g, plain)


# Tonkurve nur fuer ein Verfahren, dessen neue Variante vorliegt (Kern: kernel_gain
# gesetzt; Detail: g_lo/g_hi/knee gesetzt). Ein verworfenes Verfahren rendert
# genau wie vorher, ohne Tonkurve.

TONE = 255.0 * (np.arange(256) / 255.0) ** 0.7


def test_tone_skipped_for_plain_detail_when_only_kernel_is_new():
    t = _temp()
    kg = KernelGain(0.5, 4.0)
    p = dict(_params('m3t_640'), tone=TONE, kernel_gain=kg)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', p, 'detail'),
                                  _old_pipeline(t, 'm3t_640', p, 'detail'))
    u = to_output_grid(apply_tone(agc(t, AGC), TONE), 'm3t_640')
    ref = np.clip(np.round(apply_kernel_adaptive(u, KERNEL, kg)), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', p, 'kernel'), ref)


def test_tone_skipped_for_plain_kernel_when_only_detail_is_new():
    t = _temp()
    det = DetailParams(2.0, 20.0, 1.0, 0.0, g_lo=0.5, g_hi=2.0, knee=3.0)
    p = dict(_params('m3t_640'), detail=det, tone=TONE)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', p, 'kernel'),
                                  _old_pipeline(t, 'm3t_640', p, 'kernel'))
    u = to_output_grid(apply_tone(agc(t, AGC), TONE), 'm3t_640')
    ref = np.clip(np.round(detail(u, det)), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(render_whitehot(t, 'm3t_640', p, 'detail'), ref)
