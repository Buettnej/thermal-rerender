import cv2
import numpy as np
import pytest

from rjpeg_factory import make_rjpeg
from thermal_rerender import dataset
from thermal_rerender.profiles import adhoc_profile, profile_for
from thermal_rerender import rjpeg
from thermal_rerender.rjpeg import RjpegError, read_rjpeg


def _counts(shape=(512, 640), seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(15000, 20000, shape).astype(np.uint16)


def _grey(shape, rising=True):
    h, w = shape
    g = np.tile(np.linspace(20, 230, w), (h, 1))
    if not rising:
        g = g[:, ::-1]
    return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _ramp_counts(shape=(512, 640)):
    h, w = shape
    return np.tile(np.linspace(15000, 20000, w), (h, 1)).astype(np.uint16)


def test_reads_counts_model_size(tmp_path):
    c = _counts()
    p = make_rjpeg(tmp_path / 'DJI_0001_T.JPG', c, _grey((512, 640)))
    f = read_rjpeg(p)
    assert f.camera == 'M3T'
    assert f.image_size == (640, 512)
    assert f.raw_shape == (512, 640)
    assert f.source == 'raw'
    assert f.profile is profile_for('M3T', 640, 512)
    assert f.image.shape == (512, 640) and f.image.dtype == np.uint8
    assert f.data.dtype == np.float32 and f.data.shape == (512, 640)
    assert f.sdk_error is None
    assert f.path == str(p)


def test_known_profile_gives_approx_celsius(tmp_path):
    c = _counts()
    f = read_rjpeg(make_rjpeg(tmp_path / 'a.JPG', c, _grey((512, 640))))
    assert f.unit == 'approx_celsius'
    expected = (0.02198 * c.astype(np.float64) - 393.5).astype(np.float32)
    np.testing.assert_allclose(f.data, expected, atol=1e-3)


def test_accepts_file_content_as_bytes(tmp_path):
    p = make_rjpeg(tmp_path / 'a.JPG', _counts(), _grey((512, 640)))
    f = read_rjpeg(p.read_bytes())
    assert f.path is None
    assert f.camera == 'M3T'
    f2 = read_rjpeg(bytearray(p.read_bytes()))
    assert f2.path is None and f2.camera == 'M3T'


def test_bytes_without_app3_raises_naming_bytes(tmp_path):
    p = make_rjpeg(tmp_path / 'a.JPG', _counts(), _grey((512, 640)), app3=False)
    with pytest.raises(RjpegError, match='<bytes>') as e:
        read_rjpeg(p.read_bytes())
    assert 'no radiometric raw data' in str(e.value)


def test_undecodable_embedded_jpeg_raises(tmp_path):
    p = make_rjpeg(tmp_path / 'DJI_bad.JPG', _counts(), _grey((512, 640)))
    data = p.read_bytes()
    p.write_bytes(data[:data.index(bytes([0xFF, 0xDA]))])      # headers and raw block, no scan
    with pytest.raises(RjpegError, match='DJI_bad.JPG') as e:
        read_rjpeg(p)
    assert 'cannot be decoded' in str(e.value)


def test_raw_block_of_other_size_gets_no_count_line(tmp_path):
    c = _counts((1024, 1280))
    f = read_rjpeg(make_rjpeg(tmp_path / 'm.JPG', c, _grey((512, 640)), model='M3T'))
    assert f.profile is None
    assert f.unit == 'counts'
    assert f.raw_shape == (1024, 1280)
    np.testing.assert_array_equal(f.data, c.astype(np.float32))


def test_super_res_file_has_640x512_raw_and_1280x1024_image(tmp_path):
    c = _counts()
    f = read_rjpeg(make_rjpeg(tmp_path / 'sr.JPG', c, _grey((1024, 1280))))
    assert f.image_size == (1280, 1024)
    assert f.raw_shape == (512, 640)
    assert f.image.shape == (1024, 1280)
    assert f.profile.name == 'm3t_sr'
    assert f.data.shape == (512, 640)


def test_unknown_camera_gives_counts_and_adhoc_profile(tmp_path):
    c = _counts()
    f = read_rjpeg(make_rjpeg(tmp_path / 'm30.JPG', c, _grey((512, 640)), model='M30T'))
    assert f.profile is None
    assert f.unit == 'counts'
    np.testing.assert_array_equal(f.data, c.astype(np.float32))
    prof = adhoc_profile(f.camera, *f.image_size, f.raw_shape)
    assert prof.model == 'M30T' and prof.raw_shape == (512, 640)


def test_padded_model_is_stripped(tmp_path):
    f = read_rjpeg(make_rjpeg(tmp_path / 'p.JPG', _counts(), _grey((512, 640)), model='M30T  '))
    assert f.camera == 'M30T'
    assert adhoc_profile(f.camera, *f.image_size, f.raw_shape).name.startswith('m30t_')


def test_unknown_camera_other_sensor_size(tmp_path):
    c = _counts((1024, 1280))
    f = read_rjpeg(make_rjpeg(tmp_path / 'big.JPG', c, _grey((1024, 1280)), model='X'))
    assert f.raw_shape == (1024, 1280)
    np.testing.assert_array_equal(f.data, c.astype(np.float32))


def test_big_endian_exif(tmp_path):
    f = read_rjpeg(make_rjpeg(tmp_path / 'be.JPG', _counts(), _grey((512, 640)), byteorder='>'))
    assert f.camera == 'M3T'


def test_missing_app3_raises(tmp_path):
    p = make_rjpeg(tmp_path / 'DJI_noraw.JPG', _counts(), _grey((512, 640)), app3=False)
    with pytest.raises(RjpegError, match='DJI_noraw.JPG') as e:
        read_rjpeg(p)
    assert 'no radiometric raw data' in str(e.value)


def test_truncated_app3_raises(tmp_path):
    p = make_rjpeg(tmp_path / 'DJI_trunc.JPG', _counts(), _grey((512, 640)), truncate=True)
    with pytest.raises(RjpegError, match='DJI_trunc.JPG') as e:
        read_rjpeg(p)
    assert 'no radiometric raw data' in str(e.value)


def test_not_a_jpeg_raises(tmp_path):
    p = tmp_path / 'x.JPG'
    p.write_bytes(b'not a jpeg at all')
    with pytest.raises(RjpegError, match='x.JPG'):
        read_rjpeg(p)


def test_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_rjpeg(tmp_path / 'nope.JPG')


def test_unsupported_source_raises(tmp_path):
    p = make_rjpeg(tmp_path / 'a.JPG', _counts(), _grey((512, 640)))
    with pytest.raises(ValueError, match='source'):
        read_rjpeg(p, source='bogus')


def test_auto_behaves_like_raw(tmp_path):
    p = make_rjpeg(tmp_path / 'a.JPG', _counts(), _grey((512, 640)))
    assert read_rjpeg(p, source='auto').source == 'raw'


def test_whitehot_flag(tmp_path):
    counts = _ramp_counts()
    rising = read_rjpeg(make_rjpeg(tmp_path / 'r.JPG', counts, _grey((512, 640))))
    falling = read_rjpeg(make_rjpeg(tmp_path / 'f.JPG', counts, _grey((512, 640), rising=False)))
    iron = cv2.applyColorMap(_grey((512, 640))[:, :, 0], cv2.COLORMAP_INFERNO)
    colour = read_rjpeg(make_rjpeg(tmp_path / 'c.JPG', counts, iron))
    assert rising.whitehot is True
    assert falling.whitehot is False
    assert colour.whitehot is False


def test_is_whitehot_matches_dataset_filter():
    t = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (48, 1))
    bgr = cv2.cvtColor((t * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    assert rjpeg.is_whitehot(bgr, t) is True
    assert rjpeg.is_whitehot(255 - bgr, t) is False
    assert rjpeg.is_whitehot(np.zeros_like(bgr), t) is True      # constant: not falling


def test_non_ascii_path(tmp_path):
    p = make_rjpeg(tmp_path / 'Übung' / 'DJI_0001_T.JPG', _counts(), _grey((512, 640)))
    assert read_rjpeg(p).camera == 'M3T'


def test_jpeg_segments_and_helpers(tmp_path):
    p = make_rjpeg(tmp_path / 'a.JPG', _counts(), _grey((512, 640)))
    data = p.read_bytes()
    segs = rjpeg.jpeg_segments(data)
    assert 0xE1 in segs and 0xE3 in segs
    assert rjpeg.exif_model(segs[0xE1][0]) == 'M3T'
    assert rjpeg.sof_size(data) == (640, 512)
    c = rjpeg.raw_counts(segs[0xE3], ((512, 640),))
    assert c.dtype == np.uint16 and c.shape == (512, 640)


def test_exif_model_none_without_exif():
    assert rjpeg.exif_model(b'Exif\0\0') is None
    assert rjpeg.exif_model(b'junk') is None


def test_sof_size_without_sof_raises():
    with pytest.raises(RjpegError):
        rjpeg.sof_size(b'\xff\xd8\xff\xd9')


def test_raw_counts_too_short_raises():
    with pytest.raises(RjpegError, match='no radiometric raw data'):
        rjpeg.raw_counts([b'\0' * 100], ((512, 640),))
