import os
from pathlib import Path

import numpy as np
import pytest

from rjpeg_factory import make_rjpeg
from thermal_rerender import dataset, sdk
from thermal_rerender.rjpeg import read_rjpeg

PAIRS_VAR = 'THERMAL_RERENDER_PAIRS'
_REAL_TSDK = os.environ.get('DJI_TSDK_DIR')   # before the fixture clears it


@pytest.fixture(autouse=True)
def clean_sdk(monkeypatch):
    monkeypatch.delenv('DJI_TSDK_DIR', raising=False)
    sdk.configure(None)
    yield
    sdk.configure(None)


def _synthetic(tmp_path):
    counts = np.full((512, 640), 30000, np.uint16)
    counts[100:200, 100:200] = 35000
    img = np.full((512, 640, 3), 100, np.uint8)
    img[100:200, 100:200] = 200
    return make_rjpeg(tmp_path / 'a.jpg', counts, img)


def test_not_configured_reports_reason():
    ok, reason = sdk.available()
    assert not ok
    assert 'DJI_TSDK_DIR' in reason


def test_bad_dir_reports_reason_and_sdk_source_raises(tmp_path):
    bad = tmp_path / 'nosdk'
    sdk.configure(bad)
    ok, reason = sdk.available()
    assert not ok
    assert str(bad) in reason
    assert 'release_x64' in reason
    p = _synthetic(tmp_path)
    with pytest.raises(sdk.SdkError, match='release_x64'):
        read_rjpeg(p, 'sdk')


def test_sdk_source_without_configuration_raises(tmp_path):
    with pytest.raises(sdk.SdkError, match='DJI_TSDK_DIR'):
        read_rjpeg(_synthetic(tmp_path), 'sdk')


def test_auto_without_configuration_is_plain_raw(tmp_path):
    f = read_rjpeg(_synthetic(tmp_path), 'auto')
    assert f.source == 'raw' and f.sdk_error is None


def test_auto_falls_back_to_raw_with_reason(tmp_path):
    sdk.configure(tmp_path / 'nosdk')
    f = read_rjpeg(_synthetic(tmp_path), 'auto')
    assert f.source == 'raw'
    assert f.sdk_error and 'release_x64' in f.sdk_error


def test_env_variable_configures(tmp_path, monkeypatch):
    monkeypatch.setenv('DJI_TSDK_DIR', str(tmp_path / 'envsdk'))
    ok, reason = sdk.available()
    assert not ok and 'envsdk' in reason
    f = read_rjpeg(_synthetic(tmp_path), 'auto')
    assert f.source == 'raw' and 'envsdk' in f.sdk_error


def test_configure_resets_cached_failure(tmp_path):
    sdk.configure(tmp_path / 'one')
    assert 'one' in sdk.available()[1]
    sdk.configure(tmp_path / 'two')
    assert 'two' in sdk.available()[1]


def test_measure_rejects_non_bytes():
    with pytest.raises(TypeError):
        sdk.measure('file.jpg')


def _pairs_root():
    """Maintainers only: a folder of exported pairs (index.csv, <stem>.JPG, <stem>_temp.raw)."""
    c = os.environ.get(PAIRS_VAR)
    if c and (Path(c) / 'index.csv').exists():
        return Path(c)
    return None


def test_sdk_measure_matches_export(monkeypatch):
    tsdk = _REAL_TSDK
    root = _pairs_root()
    if not tsdk or root is None:
        pytest.skip(f'needs DJI_TSDK_DIR and {PAIRS_VAR} (a folder of exported pairs with index.csv)')
    sdk.configure(tsdk)
    index = dataset._read_index(root)
    seen = {}
    for stem, row in sorted(index.items()):
        mode = dataset.mode_of(row['model'], row['width'], row['height'])
        if seen.get(mode, 0) >= 3:
            continue
        seen[mode] = seen.get(mode, 0) + 1
        f = read_rjpeg(root / f'{stem}.JPG', 'sdk')
        ref = np.fromfile(root / f'{stem}_temp.raw', '<f4').reshape(dataset.TEMP_SHAPE)
        assert f.source == 'sdk' and f.unit == 'celsius'
        np.testing.assert_array_equal(f.data, ref)


# ---- fakes: no real SDK needed ----

class FakeLib:
    def __init__(self, shape=(4, 5), create=0, resolution=0, measure=0, fill=21.5):
        self.shape, self.fill = shape, fill
        self.codes = dict(create=create, resolution=resolution, measure=measure)
        self.destroyed = 0

    def dirp_create_from_rjpeg(self, data, size, handle):
        handle._obj.value = 1234
        return self.codes['create']

    def dirp_get_rjpeg_resolution(self, handle, res):
        res._obj.height, res._obj.width = self.shape
        return self.codes['resolution']

    def dirp_measure_ex(self, handle, buf, size):
        import ctypes
        n = self.shape[0] * self.shape[1]
        assert size == n * 4
        ctypes.memmove(buf, (ctypes.c_float * n)(*([self.fill] * n)), size)
        return self.codes['measure']

    def dirp_destroy(self, handle):
        self.destroyed += 1
        return 0


@pytest.fixture
def fake_lib(monkeypatch):
    def install(**kw):
        lib = FakeLib(**kw)
        monkeypatch.setattr(sdk, '_load', lambda: lib)
        return lib
    return install


def test_measure_with_fake_lib(fake_lib):
    lib = fake_lib()
    out = sdk.measure(b'abc')
    assert out.shape == (4, 5) and out.dtype == np.float32 and (out == 21.5).all()
    assert lib.destroyed == 1


@pytest.mark.parametrize('which,fn', [('create', 'dirp_create_from_rjpeg'),
                                      ('resolution', 'dirp_get_rjpeg_resolution'),
                                      ('measure', 'dirp_measure_ex')])
def test_nonzero_code_names_function_and_code(fake_lib, which, fn):
    lib = fake_lib(**{which: -7})
    with pytest.raises(sdk.SdkError, match=fn) as e:
        sdk.measure(b'abc')
    assert '-7' in str(e.value)
    assert lib.destroyed == (0 if which == 'create' else 1)


def test_destroy_called_when_measure_fails(fake_lib):
    lib = fake_lib(measure=5)
    with pytest.raises(sdk.SdkError):
        sdk.measure(b'abc')
    assert lib.destroyed == 1


def test_invalid_resolution_raises_and_destroys(fake_lib):
    lib = fake_lib(shape=(0, 5))
    with pytest.raises(sdk.SdkError, match='resolution'):
        sdk.measure(b'abc')
    assert lib.destroyed == 1


def test_unsupported_platform_and_arch(monkeypatch):
    monkeypatch.setattr(sdk.platform, 'machine', lambda: 'arm64')
    with pytest.raises(sdk.SdkError, match='x64'):
        sdk._platform_layout()
    monkeypatch.setattr(sdk.platform, 'machine', lambda: 'AMD64')
    monkeypatch.setattr(sdk.sys, 'platform', 'darwin')
    with pytest.raises(sdk.SdkError, match='Windows and Linux'):
        sdk._platform_layout()
    sdk.configure('/x')
    ok, reason = sdk.available()
    assert not ok and 'Windows and Linux' in reason


def test_env_set_after_failed_call_takes_effect(tmp_path, monkeypatch):
    assert not sdk.available()[0]
    monkeypatch.setenv('DJI_TSDK_DIR', str(tmp_path / 'later'))
    assert 'later' in sdk.available()[1]


def test_sdk_frame_fields(tmp_path, fake_lib, monkeypatch):
    p = _synthetic(tmp_path)
    temp = np.full((512, 640), 20, np.float32)
    temp[100:200, 100:200] = 60       # hot where the image is bright: WhiteHot
    monkeypatch.setattr(sdk, 'measure', lambda data: temp)
    monkeypatch.setenv('DJI_TSDK_DIR', 'x')
    f = read_rjpeg(p, 'sdk')
    assert (f.source, f.unit, f.raw_shape) == ('sdk', 'celsius', (512, 640))
    assert f.data is temp and f.whitehot and f.profile is not None
    cold = temp.copy()
    cold[100:200, 100:200] = -10      # falling: BlackHot against the same image
    monkeypatch.setattr(sdk, 'measure', lambda data: cold)
    assert not read_rjpeg(p, 'sdk').whitehot


def test_sdk_profile_dropped_on_shape_mismatch(tmp_path, monkeypatch):
    p = _synthetic(tmp_path)
    monkeypatch.setattr(sdk, 'measure', lambda data: np.zeros((256, 320), np.float32))
    f = read_rjpeg(p, 'sdk')
    assert f.profile is None and f.raw_shape == (256, 320)


def test_auto_prefers_sdk_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv('DJI_TSDK_DIR', 'x')
    monkeypatch.setattr(sdk, 'measure', lambda data: np.full((512, 640), 30, np.float32))
    f = read_rjpeg(_synthetic(tmp_path), 'auto')
    assert f.source == 'sdk' and f.sdk_error is None


def test_auto_falls_back_when_measure_fails(tmp_path, monkeypatch):
    monkeypatch.setenv('DJI_TSDK_DIR', 'x')
    def boom(data):
        raise sdk.SdkError('boom')
    monkeypatch.setattr(sdk, 'measure', boom)
    f = read_rjpeg(_synthetic(tmp_path), 'auto')
    assert f.source == 'raw' and f.sdk_error == 'boom'
