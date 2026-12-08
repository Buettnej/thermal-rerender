"""Generate tests/data/render_golden.npz: shipped render output for synthetic temperatures.

Run once before refactoring, from the repository root:

    python tests/make_render_golden.py

tests/test_render_golden.py guards the output byte for byte. The golden file records
the NumPy and OpenCV versions it was made with; with other versions the test skips.
"""

import os

import cv2
import numpy as np

from thermal_rerender.render import render_whitehot

MODES = ('m3t_640', 'm3t_sr', 'h20t_640')
METHODS = ('detail', 'kernel', 'agc')
OUT = os.path.join(os.path.dirname(__file__), 'data', 'render_golden.npz')


def synthetic_temp():
    rng = np.random.default_rng(7)
    h, w = 512, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    temp = 10.0 + 8.0 * np.sin(xx / 90.0) * np.cos(yy / 70.0) + 6.0 * (xx / w)
    temp = temp + rng.normal(0.0, 0.3, (h, w))
    for cy, cx, amp, sig in ((120, 150, 18.0, 6.0), (300, 400, 14.0, 9.0), (430, 550, 10.0, 4.0)):
        temp = temp + amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2))
    temp = temp.astype(np.float32)
    temp[200, 300] = np.nan
    return temp


def main():
    temp = synthetic_temp()
    data = {'numpy_version': np.array(np.__version__), 'cv2_version': np.array(cv2.__version__),
            'temp_min': np.array(np.nanmin(temp)), 'temp_max': np.array(np.nanmax(temp))}
    for mode in MODES:
        for method in METHODS:
            data[f'{mode}__{method}'] = render_whitehot(temp, mode, method=method)
    np.savez_compressed(OUT, **data)
    print(f'{OUT}: numpy {np.__version__}, cv2 {cv2.__version__}, range {data["temp_min"]:.1f}..{data["temp_max"]:.1f}')


if __name__ == '__main__':
    main()
