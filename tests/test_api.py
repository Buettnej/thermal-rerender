import json
import os
import sys
import warnings

import cv2
import numpy as np
import pytest

from rjpeg_factory import make_rjpeg
from thermal_rerender import (Frame, Info, NoParameters, ParamsMismatch, RjpegError, UnitMismatch,
                              read_rjpeg, render_whitehot, rerender)
from thermal_rerender.agc import AgcParams
from thermal_rerender.render import PARAMS_DIR, load_params, save_params


def _ramp(shape=(512, 640)):
    h, w = shape
    return np.tile(np.linspace(15000, 20000, w), (h, 1)).astype(np.uint16)


def _grey(shape):
    h, w = shape
    g = np.tile(np.linspace(20, 230, w), (h, 1)).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _file(tmp_path, model='M3T', size=(640, 512), name='a.JPG'):
    w, h = size
    return make_rjpeg(tmp_path / name, _ramp(), _grey((h, w)), model=model)


def _agc(min_span=0.0):
    return AgcParams(0.1, 1.0, 0.0, 99.9, 10.0, 220.0, 1024, min_span)


def _params(tmp_path, name='p.json', min_span=0.0, **kw):
    from thermal_rerender.detail import DetailParams
    p = tmp_path / name
    save_params(p, 'x', _agc(min_span), detail_params=DetailParams.from_dict(
        load_params(os.path.join(PARAMS_DIR, 'm3t_640.json'))['detail'].to_dict()), **kw)
    return p


def test_rerender_known_camera_equals_render_whitehot_of_frame(tmp_path):
    p = _file(tmp_path)
    f = read_rjpeg(p)
    got = rerender(p)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got, render_whitehot(f.data, 'm3t_640'))
    np.testing.assert_array_equal(rerender(f), got)


def test_rerender_super_res_output_1280x1024(tmp_path):
    p = _file(tmp_path, size=(1280, 1024))
    assert rerender(p).shape == (1024, 1280)


def test_info_reports_source_profile_params(tmp_path):
    p = _file(tmp_path)
    img, info = rerender(p, return_info=True, method='agc')
    assert isinstance(info, Info)
    assert (info.source, info.unit, info.profile, info.method) == ('raw', 'approx_celsius', 'm3t_640', 'agc')
    assert info.params_path == '<shipped>/m3t_640.json'
    assert info.sdk_error is None
    _, info = rerender(p, params=_params(tmp_path), return_info=True)
    assert info.params_path == str(tmp_path / 'p.json')


def test_unknown_camera_without_params_names_fit_command(tmp_path):
    p = _file(tmp_path, model='XYZ9')
    with pytest.raises(NoParameters) as e:
        rerender(p)
    assert isinstance(e.value, ValueError) and not isinstance(e.value, RjpegError)
    msg = str(e.value)
    assert 'XYZ9' in msg and '640x512' in msg
    assert 'thermal-rerender-fit --rjpeg-dir <folder> --out-dir params/' in msg


def test_unknown_camera_with_counts_params_renders(tmp_path):
    p = _file(tmp_path, model='XYZ9')
    pp = _params(tmp_path, camera='XYZ9', image_size=(640, 512), input_unit='counts')
    img = rerender(p, params=pp, method='agc')
    assert img.shape == (512, 640)


def test_counts_file_on_known_camera_raises_unit_mismatch(tmp_path):
    p = _file(tmp_path)
    pp = _params(tmp_path, input_unit='counts')
    with pytest.raises(UnitMismatch) as e:
        rerender(p, params=pp)
    msg = str(e.value)
    assert 'counts' in msg and 'approx_celsius' in msg
    assert 'refit with thermal-rerender-fit --rjpeg-dir … --source …' in msg


def test_celsius_file_on_approx_frame_ok(tmp_path):
    p = _file(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert rerender(p, params=_params(tmp_path, input_unit='celsius')).shape == (512, 640)
        assert rerender(p, params=_params(tmp_path, input_unit='approx_celsius')).shape == (512, 640)


def test_min_span_mixed_units_warns(tmp_path):
    p = _file(tmp_path)
    with pytest.warns(UserWarning, match='min_span'):
        rerender(p, params=_params(tmp_path, min_span=5.0, input_unit='celsius'))


def test_camera_mismatch_raises(tmp_path):
    p = _file(tmp_path)
    with pytest.raises(ParamsMismatch, match='camera'):
        rerender(p, params=_params(tmp_path, camera='ZH20T'))
    with pytest.raises(ParamsMismatch, match='image size'):
        rerender(p, params=_params(tmp_path, image_size=(1280, 1024)))


def test_params_roundtrip_new_fields(tmp_path):
    p = _params(tmp_path, camera='M3T', image_size=(640, 512), raw_shape=(512, 640),
                output_shape=(512, 640), input_unit='approx_celsius')
    d = load_params(p)
    assert d['camera'] == 'M3T' and d['image_size'] == (640, 512)
    assert d['raw_shape'] == (512, 640) and d['output_shape'] == (512, 640)
    assert d['input_unit'] == 'approx_celsius'
    doc = json.loads(p.read_text())
    plain = json.loads(_params(tmp_path, 'q.json').read_text())
    assert not {'camera', 'image_size', 'raw_shape', 'output_shape', 'input_unit'} & set(plain)
    d = load_params(tmp_path / 'q.json')
    assert d['input_unit'] == 'celsius' and d['camera'] is None and d['output_shape'] is None
    assert doc['input_unit'] == 'approx_celsius'


@pytest.mark.parametrize('name', ['h20t_640', 'm3t_640', 'm3t_sr'])
def test_shipped_params_rewrite_equal(tmp_path, name):
    src = os.path.join(PARAMS_DIR, f'{name}.json')
    d = load_params(src)
    save_params(tmp_path / 'o.json', d['mode'], d['agc'], d['kernel'], d['detail'], d['tone'],
                d['kernel_gain'])
    with open(src, encoding='utf-8') as a, open(tmp_path / 'o.json', encoding='utf-8') as b:
        assert json.load(a) == json.load(b)


def test_params_output_shape_wins(tmp_path):
    t = np.random.default_rng(0).uniform(10, 30, (512, 640)).astype(np.float32)
    d = load_params(os.path.join(PARAMS_DIR, 'm3t_640.json'))
    d['output_shape'] = (1024, 1280)
    assert render_whitehot(t, 'm3t_640', d, 'agc').shape == (1024, 1280)


def test_out_png_and_jpg_written_non_ascii_path(tmp_path):
    p = _file(tmp_path)
    d = tmp_path / 'äöü'
    d.mkdir()
    img = rerender(p, out=d / 'bild.png')
    back = cv2.imdecode(np.fromfile(d / 'bild.png', np.uint8), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(back, img)
    rerender(p, out=d / 'bild.jpeg')
    assert cv2.imdecode(np.fromfile(d / 'bild.jpeg', np.uint8), cv2.IMREAD_GRAYSCALE).shape == (512, 640)
    with pytest.raises(ValueError):
        rerender(p, out=d / 'bild.bmp')


def test_camera_jpg_needs_pillow(tmp_path, monkeypatch):
    p = _file(tmp_path)
    monkeypatch.setitem(sys.modules, 'PIL', None)
    with pytest.raises(ImportError, match=r"thermal-rerender\[jpeg\]"):
        rerender(p, out=tmp_path / 'o.jpg', fmt='camera-jpg')


def test_camera_jpg_keeps_quant_tables(tmp_path):
    Image = pytest.importorskip('PIL.Image')
    p = _file(tmp_path)
    rerender(p, out=tmp_path / 'o.jpg', fmt='camera-jpg')
    from PIL import JpegImagePlugin
    with Image.open(p) as a, Image.open(tmp_path / 'o.jpg') as b:
        assert a.quantization == b.quantization
        assert JpegImagePlugin.get_sampling(a) == JpegImagePlugin.get_sampling(b)


def test_profile_without_params_file_and_no_params_raises():
    from thermal_rerender.profiles import adhoc_profile
    prof = adhoc_profile('XYZ9', 640, 512, (512, 640))
    with pytest.raises(ValueError, match='no bundled parameters'):
        render_whitehot(np.zeros((512, 640), np.float32), prof)


def test_camera_jpg_on_bytes_frame_raises(tmp_path):
    pytest.importorskip('PIL.Image')
    p = _file(tmp_path)
    f = read_rjpeg(p.read_bytes())
    assert f.path is None
    with pytest.raises(ValueError, match='camera-jpg'):
        rerender(f, out=tmp_path / 'o.jpg', fmt='camera-jpg')


def test_unknown_fmt_raises(tmp_path):
    with pytest.raises(ValueError, match='fmt must be'):
        rerender(_file(tmp_path), out=tmp_path / 'o.png', fmt='tiff')


@pytest.mark.parametrize('unit', ['celsius', 'approx_celsius'])
def test_counts_frame_with_celsius_params_raises_unit_mismatch(tmp_path, unit):
    f = read_rjpeg(_file(tmp_path, model='XYZ9'))
    assert f.unit == 'counts'
    doc = load_params(_params(tmp_path, camera='XYZ9', input_unit=unit))
    with pytest.raises(UnitMismatch, match='counts'):
        rerender(f, params=doc)


def test_approx_params_on_celsius_frame_renders(tmp_path):
    from dataclasses import replace
    f = read_rjpeg(_file(tmp_path))
    f = replace(f, unit='celsius', source='sdk')
    doc = load_params(_params(tmp_path, input_unit='approx_celsius'))
    img, info = rerender(f, params=doc, return_info=True)
    assert img.shape == (512, 640) and info.unit == 'celsius'


@pytest.mark.parametrize('params_name, model, size', [
    ('h20t_640', 'M3T', (640, 512)),
    ('m3t_640', 'M3T', (1280, 1024)),
    ('m3t_sr', 'ZH20T', (640, 512)),
])
def test_builtin_mode_params_on_other_builtin_frame_raise(tmp_path, params_name, model, size):
    """Files without a camera field (shipped, --root fits) are checked by their mode."""
    p = _file(tmp_path, model=model, size=size)
    frame_profile = read_rjpeg(p).profile.name
    with pytest.raises(ParamsMismatch) as e:
        rerender(p, params=os.path.join(PARAMS_DIR, f'{params_name}.json'))
    assert params_name in str(e.value) and frame_profile in str(e.value)
    assert isinstance(e.value, ValueError)


@pytest.mark.parametrize('name, model, size', [
    ('m3t_640', 'M3T', (640, 512)), ('m3t_sr', 'M3T', (1280, 1024)), ('h20t_640', 'ZH20T', (640, 512))])
def test_builtin_mode_params_matching_frame_render(tmp_path, name, model, size):
    p = _file(tmp_path, model=model, size=size)
    rerender(p, method='agc')                                         # shipped default never trips
    rerender(p, params=os.path.join(PARAMS_DIR, f'{name}.json'), method='agc')
    doc = load_params(os.path.join(PARAMS_DIR, 'h20t_640.json' if name != 'h20t_640' else 'm3t_640.json'))
    del doc['mode']
    rerender(p, params=doc, method='agc')                             # mode-less dict stays allowed


def test_package_exports_public_names():
    import thermal_rerender as tr
    want = {'rerender', 'read_rjpeg', 'render_whitehot', 'Frame', 'Info', 'RjpegError',
            'UnitMismatch', 'NoParameters', 'ParamsMismatch', 'SdkError', 'sdk', '__version__'}
    assert set(tr.__all__) == want
    assert all(hasattr(tr, n) for n in tr.__all__)
    assert issubclass(tr.NoParameters, ValueError) and issubclass(tr.ParamsMismatch, ValueError)
    doc = tr.__doc__
    assert 'R-JPEG' in doc and 'WhiteHot' in doc and 'docs/' not in doc
