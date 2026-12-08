"""
WhiteHot as the DJI camera produces it, from SDK temperatures.

    T (float32, 512x640, dji_irp -a measure --measurefmt float32)
      -> agc()                          camera brightness curve
      -> apply_tone()                   tone correction (only for the new variant of a method, see _uses_tone)
      -> [m3t_sr: bilinear to 1280x1024]
      -> detail() | apply_kernel()     detail enhancement (approach 2, default | approach 1)
      -> uint8

Because the temperatures do not depend on the capture palette, this works for
captures in any palette. Only numpy and OpenCV.

    from thermal_rerender.render import render_whitehot
    g = render_whitehot(temp, 'm3t_640')            # parameters from params/m3t_640.json
    g = render_whitehot(temp, 'm3t_640', 'out/params/m3t_640.json')   # own fit
"""

import json
import os
from dataclasses import replace

import cv2
import numpy as np

from thermal_rerender.agc import AgcParams, agc
from thermal_rerender.detail import DetailParams, detail
from thermal_rerender.profiles import BUILTIN, Profile, get_profile
from thermal_rerender.kernel import KernelGain, apply_kernel, apply_kernel_adaptive
from thermal_rerender.tone import apply_tone

OUT_SHAPE = {n: p.output_shape for n, p in BUILTIN.items()}
METHODS = ('kernel', 'detail', 'agc')
PARAMS_DIR = os.path.join(os.path.dirname(__file__), 'params')


def save_params(path, mode, agc_params: AgcParams, kernel=None, detail_params: DetailParams = None,
                tone=None, kernel_gain=None, camera=None, image_size=None, raw_shape=None,
                output_shape=None, input_unit=None):
    """Write a parameter file. The optional fields (camera, image_size, raw_shape,
    output_shape, input_unit) are written only if given."""
    doc = {
        'mode': mode,
        'agc': agc_params.to_dict(),
        'kernel': None if kernel is None else np.asarray(kernel).tolist(),
        'detail': None if detail_params is None else detail_params.to_dict(),
        'tone': None if tone is None else np.asarray(tone, np.float64).tolist(),
        'kernel_gain': kernel_gain.to_dict() if isinstance(kernel_gain, KernelGain) else kernel_gain,
    }
    for key, val in (('camera', camera), ('image_size', image_size), ('raw_shape', raw_shape),
                     ('output_shape', output_shape), ('input_unit', input_unit)):
        if val is not None:
            doc[key] = list(val) if isinstance(val, (tuple, np.ndarray)) else val
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, indent=1)


def load_params(path) -> dict:
    with open(path, encoding='utf-8') as fh:
        doc = json.load(fh)
    def _shape(key):
        v = doc.get(key)
        return None if v is None else tuple(int(x) for x in v)

    return {
        'mode': doc['mode'],
        'camera': doc.get('camera'),
        'image_size': _shape('image_size'),
        'raw_shape': _shape('raw_shape'),
        'output_shape': _shape('output_shape'),
        'input_unit': doc.get('input_unit') or 'celsius',
        'agc': AgcParams.from_dict(doc['agc']),
        'kernel': None if doc['kernel'] is None else np.array(doc['kernel'], np.float64),
        'detail': None if doc['detail'] is None else DetailParams.from_dict(doc['detail']),
        'tone': None if doc.get('tone') is None else np.array(doc['tone'], np.float64),
        'kernel_gain': None if doc.get('kernel_gain') is None else KernelGain.from_dict(doc['kernel_gain']),
    }


def to_output_grid(u: np.ndarray, mode) -> np.ndarray:
    """Resize to the output grid of a profile name or a Profile."""
    h, w = get_profile(mode).output_shape
    if u.shape != (h, w):
        u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
    return u


def _uses_tone(params, method) -> bool:
    """The tone curve belongs to the new variant of a method: it only acts
    when that method's new parameters are present (kernel: kernel_gain; detail: g_lo/g_hi/knee).
    A discarded method thus renders exactly as before; 'agc' stays the raw AGC."""
    if method == 'kernel':
        return params.get('kernel_gain') is not None
    if method == 'detail':
        det = params.get('detail')
        return det is not None and det.g_lo is not None
    return False


def render_whitehot(temp: np.ndarray, mode, params=None,
                    method: str = 'detail') -> np.ndarray:
    """mode: profile name or Profile. params: None (the profile's bundled parameters),
    path to a parameter file (save_params, thermal-rerender-fit) or a dict like
    load_params. An `output_shape` in params wins over the profile's."""
    if method not in METHODS:
        raise ValueError(f'Unknown method {method!r}, allowed: {METHODS}')
    if not isinstance(mode, Profile) and mode not in OUT_SHAPE:
        raise ValueError(f'Unknown mode {mode!r}, allowed: {tuple(OUT_SHAPE)}')
    if params is None:
        name = mode.params_file[:-5] if isinstance(mode, Profile) and mode.params_file else mode
        if isinstance(mode, Profile) and not mode.params_file:
            raise ValueError(f'Profile {mode.name!r} has no bundled parameters; pass params')
        params = load_params(os.path.join(PARAMS_DIR, f'{name}.json'))
    elif isinstance(params, (str, os.PathLike)):
        params = load_params(params)
    u = agc(temp, params['agc'])
    if params.get('tone') is not None and _uses_tone(params, method):
        u = apply_tone(u, params['tone'])
    u = to_output_grid(u, mode if params.get('output_shape') is None
                       else replace(get_profile(mode), output_shape=params['output_shape']))
    if method == 'kernel':
        kg = params.get('kernel_gain')
        u = apply_kernel(u, params['kernel']) if kg is None else apply_kernel_adaptive(u, params['kernel'], kg)
    elif method == 'detail':
        u = detail(u, params['detail'])
    return np.clip(np.round(u), 0, 255).astype(np.uint8)
