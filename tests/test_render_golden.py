"""Byte-for-byte guard: render_whitehot output must not change across refactors."""

import os

import cv2
import numpy as np
import pytest

from thermal_rerender.render import render_whitehot

GOLDEN = os.path.join(os.path.dirname(__file__), 'data', 'render_golden.npz')


def _temp():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), 'make_render_golden.py')
    spec = importlib.util.spec_from_file_location('make_render_golden', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.synthetic_temp()


@pytest.mark.parametrize('mode', ['m3t_640', 'm3t_sr', 'h20t_640'])
@pytest.mark.parametrize('method', ['detail', 'kernel', 'agc'])
def test_render_matches_golden(mode, method):
    golden = np.load(GOLDEN)
    if str(golden['numpy_version']) != np.__version__:
        pytest.skip(f"golden made with numpy {golden['numpy_version']}, installed {np.__version__}")
    if str(golden['cv2_version']) != cv2.__version__:
        pytest.skip(f"golden made with cv2 {golden['cv2_version']}, installed {cv2.__version__}")
    out = render_whitehot(_temp(), mode, method=method)
    assert np.array_equal(out, golden[f'{mode}__{method}'])
