import numpy as np
import pytest

from irb_factory import make_irb, ramp_ck
from thermal_rerender.irb import IrbError, is_irb, read_irb


def test_single_frame_is_celsius_at_sensor_size(tmp_path):
    ck = ramp_ck((48, 64))
    p = make_irb(tmp_path / 'a.irb', [ck])
    f = read_irb(p)
    assert f.data.dtype == np.float32 and f.data.shape == (48, 64)
    np.testing.assert_allclose(f.data, ck / 100.0 - 273.15, atol=1e-4)
    assert (f.unit, f.source, f.path) == ('celsius', 'irb', str(p))
    assert f.image_size == (64, 48) and f.raw_shape == (48, 64)
    assert f.profile.output_shape == (48, 64) and f.profile.params_file is None
    assert f.image is None and f.whitehot is False


def test_microscan_four_frames_are_averaged():
    frames = [ramp_ck((48, 64)) + d for d in (0, 10, 20, 30)]
    f = read_irb(make_irb(None, frames))
    np.testing.assert_allclose(f.data, (ramp_ck((48, 64)) + 15) / 100.0 - 273.15, atol=1e-4)
    assert f.path is None


def test_frames_in_chained_index_are_found():
    frames = [ramp_ck((48, 64)) + d for d in (0, 40, 0, 40)]
    f = read_irb(make_irb(None, frames, chained=True))
    np.testing.assert_allclose(f.data, (ramp_ck((48, 64)) + 20) / 100.0 - 273.15, atol=1e-4)


def test_is_irb_checks_the_signature():
    assert is_irb(make_irb(None, [ramp_ck()]))
    assert not is_irb(b'\xff\xd8\xff\xe0' + b'\0' * 40)
    assert not is_irb(b'')


def test_not_an_irb_raises():
    with pytest.raises(IrbError, match='not an IRB'):
        read_irb(b'\xff\xd8\xff\xe0' + b'\0' * 40)


def test_emissivity_other_than_one_raises():
    with pytest.raises(IrbError, match='emissivity'):
        read_irb(make_irb(None, [ramp_ck()], eps=0.95))


@pytest.mark.parametrize('kw', [{'comp': 1}, {'bpp': 1}])
def test_unsupported_block_raises(kw):
    with pytest.raises(IrbError, match='not supported'):
        read_irb(make_irb(None, [ramp_ck()], **kw))


@pytest.mark.parametrize('n', [2, 3, 5])
def test_frame_counts_other_than_one_or_four_raise(n):
    with pytest.raises(IrbError, match=f'{n} IR frames'):
        read_irb(make_irb(None, [ramp_ck()] * n))


def test_frames_of_different_size_raise():
    with pytest.raises(IrbError, match='size'):
        read_irb(make_irb(None, [ramp_ck((48, 64))] * 3 + [ramp_ck((24, 32))]))


def test_irb_error_is_a_value_error():
    assert issubclass(IrbError, ValueError)
