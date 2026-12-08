import pytest

from thermal_rerender import dataset, fit, profiles, render


def test_builtin_profiles_match_spec_table():
    b = profiles.BUILTIN
    assert set(b) == {'m3t_640', 'm3t_sr', 'h20t_640'}
    p = b['m3t_640']
    assert (p.name, p.model, p.image_size, p.raw_shape, p.output_shape) == \
        ('m3t_640', 'M3T', (640, 512), (512, 640), (512, 640))
    assert p.count_line == (0.02198, -393.5)
    assert p.params_file == 'm3t_640.json' and p.kernel_size == 15
    p = b['m3t_sr']
    assert (p.model, p.image_size, p.raw_shape, p.output_shape) == \
        ('M3T', (1280, 1024), (512, 640), (1024, 1280))
    assert p.count_line == (0.02134, -381.8)
    assert p.params_file == 'm3t_sr.json' and p.kernel_size == 21
    p = b['h20t_640']
    assert (p.model, p.image_size, p.raw_shape, p.output_shape) == \
        ('ZH20T', (640, 512), (512, 640), (512, 640))
    assert p.count_line == (0.00724, -111.8)
    assert p.params_file == 'h20t_640.json' and p.kernel_size == 15


def test_profile_for_known_and_unknown():
    assert profiles.profile_for('M3T', 1280, 1024).name == 'm3t_sr'
    assert profiles.profile_for(' ZH20T ', 640, 512).name == 'h20t_640'
    assert profiles.profile_for('M30T', 640, 512) is None


def test_adhoc_profile_name_and_fields():
    p = profiles.adhoc_profile('M30T', 640, 512, (512, 640))
    assert p.name == 'm30t_640x512'
    assert p.model == 'M30T' and p.image_size == (640, 512)
    assert p.output_shape == (512, 640) and p.raw_shape == (512, 640)
    assert p.count_line is None and p.params_file is None and p.kernel_size == 15
    q = profiles.adhoc_profile('X', 1280, 1024, (512, 640))
    assert q.output_shape == (1024, 1280) and q.kernel_size == 21


def test_get_profile_accepts_name_and_profile():
    p = profiles.BUILTIN['m3t_sr']
    assert profiles.get_profile('m3t_sr') is p
    assert profiles.get_profile(p) is p


def test_get_profile_unknown_raises_with_names():
    with pytest.raises(ValueError) as e:
        profiles.get_profile('nope')
    for n in ('m3t_640', 'm3t_sr', 'h20t_640'):
        assert n in str(e.value)


def test_plausible_raw_shapes():
    assert profiles.PLAUSIBLE_RAW_SHAPES == ((512, 640), (1024, 1280), (256, 320))


def test_legacy_aliases():
    assert render.OUT_SHAPE == {'m3t_640': (512, 640), 'm3t_sr': (1024, 1280), 'h20t_640': (512, 640)}
    assert dataset.mode_of('M3T', 640, 512) == 'm3t_640'
    assert fit.KERNEL_SIZES == {'m3t_640': 15, 'm3t_sr': 21, 'h20t_640': 15}


def test_to_output_grid_accepts_profile():
    import numpy as np
    g = render.to_output_grid(np.zeros((512, 640), np.float32), profiles.BUILTIN['m3t_sr'])
    assert g.shape == (1024, 1280)


def test_adhoc_profile_name_is_sanitised(tmp_path):
    """The EXIF model reaches file names (params/<name>.json); only the name is cleaned."""
    import os
    p = profiles.adhoc_profile('../evil', 640, 512, (512, 640))
    assert p.model == '../evil'
    target = os.path.realpath(os.path.join(tmp_path, f'{p.name}.json'))
    assert os.path.dirname(target) == os.path.realpath(tmp_path)
    assert '/' not in p.name and os.sep not in p.name and not p.name.startswith('.')
    assert profiles.adhoc_profile('', 640, 512, (512, 640)).name == 'unknown_640x512'
    assert profiles.adhoc_profile('..', 320, 256, (256, 320)).name == 'unknown_320x256'
    assert profiles.adhoc_profile('M30T', 640, 512, (512, 640)).name == 'm30t_640x512'
    assert profiles.adhoc_profile('a:b*c?', 640, 512, (512, 640)).name == 'a_b_c_640x512'
