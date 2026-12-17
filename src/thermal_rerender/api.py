"""High-level entry point: R-JPEG or IRB in, WhiteHot image out.

    from thermal_rerender import rerender
    img = rerender('DJI_0001_T.JPG')                       # uint8 gray
    img, info = rerender('DJI_0001_T.JPG', out='a.png', return_info=True)
    img = rerender('AA070700.IRB', params='h20t_640')      # InfraTec IRB with shipped DJI parameters

The file format follows the file content (signature), not the suffix.
"""
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from thermal_rerender.profiles import BUILTIN, adhoc_profile
from thermal_rerender.render import PARAMS_DIR, load_params, render_whitehot
from thermal_rerender.irb import is_irb, read_irb
from thermal_rerender.rjpeg import Frame, read_rjpeg

_CELSIUS_KINDS = ('celsius', 'approx_celsius')
_PILLOW_HINT = "pip install 'thermal-rerender[jpeg]'"


class UnitMismatch(ValueError):
    """The frame's data unit does not fit the unit the parameters were fitted on."""


class ParamsMismatch(ValueError):
    """The parameters were fitted for another camera, image size or camera mode."""


class NoParameters(ValueError):
    """No parameters given and none shipped for the frame's camera and image size."""


@dataclass
class Info:
    source: str                  # 'raw', 'sdk' or 'irb'
    unit: str                    # unit of the frame data
    profile: str                 # profile name
    params_path: str             # path, or '<shipped>/<name>.json'
    method: str
    sdk_error: Optional[str] = None


def _check_units(file_unit: str, frame_unit: str, min_span: float) -> None:
    if file_unit == frame_unit:
        return
    if file_unit in _CELSIUS_KINDS and frame_unit in _CELSIUS_KINDS:
        if min_span > 0:
            warnings.warn(f'parameters were fitted on {file_unit} data but the frame holds {frame_unit}; '
                          f'min_span={min_span} is in kelvin and may not fit', stacklevel=3)
        return
    raise UnitMismatch(f'parameters expect {file_unit} data but the frame holds {frame_unit}; '
                       f'refit with thermal-rerender-fit --rjpeg-dir … --source …')


def _check_geometry(params: dict, frame: Frame) -> None:
    if params.get('camera') is not None and params['camera'] != frame.camera:
        raise ParamsMismatch(f"parameters are for camera {params['camera']!r}, frame is {frame.camera!r}")
    if params.get('image_size') is not None and tuple(params['image_size']) != tuple(frame.image_size):
        raise ParamsMismatch(f"parameters are for image size {tuple(params['image_size'])}, "
                             f"frame is {tuple(frame.image_size)}")
    # Files without a camera field (shipped, --root fits) carry only their mode.
    mode = params.get('mode')
    if (isinstance(mode, str) and mode in BUILTIN and frame.profile is not None
            and frame.profile.name in BUILTIN and mode != frame.profile.name):
        raise ParamsMismatch(f'parameters are for camera mode {mode!r}, frame is {frame.profile.name!r}')


def read_frame(src, source: str = 'auto') -> Frame:
    """Read an R-JPEG or an InfraTec IRB (path or bytes); the format follows the file signature."""
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    else:
        with open(src, 'rb') as fh:
            data = fh.read(8)
    return read_irb(src, source) if is_irb(data) else read_rjpeg(src, source)


def _shipped_name(params):
    """Name of a shipped parameter file if `params` names a built-in mode and no file exists."""
    if isinstance(params, str) and params in BUILTIN and not os.path.exists(params):
        return f'{params}.json'
    return None


def resolve_params(params):
    """(path label, parameter dict) for None-free `params`: mode name, file path or dict."""
    shipped = _shipped_name(params)
    if shipped is not None:
        return f'<shipped>/{shipped}', load_params(os.path.join(PARAMS_DIR, shipped))
    if isinstance(params, (str, os.PathLike)):
        return os.fspath(params), load_params(params)
    return '<dict>', params


def _write(img: np.ndarray, out, fmt, frame: Frame) -> None:
    out = os.fspath(out)
    suffix = os.path.splitext(out)[1].lower()
    if fmt is None:
        if suffix == '.png':
            fmt = 'png'
        elif suffix in ('.jpg', '.jpeg'):
            fmt = 'jpg'
        else:
            raise ValueError(f'cannot infer the format from {out!r}; use .png, .jpg or fmt=')
    if fmt == 'png':
        cv2.imencode('.png', img)[1].tofile(out)
    elif fmt == 'jpg':
        cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(out)
    elif fmt == 'camera-jpg':
        try:
            from PIL import Image, JpegImagePlugin
        except ImportError:
            raise ImportError(_PILLOW_HINT) from None
        if frame.path is None:
            raise ValueError("fmt='camera-jpg' needs a frame read from a file (quantisation tables of the source)")
        if frame.source == 'irb':
            raise ValueError("fmt='camera-jpg' needs a DJI R-JPEG as source; an IRB has no JPEG to copy")
        with Image.open(frame.path) as src:
            qtables = src.quantization
            sampling = JpegImagePlugin.get_sampling(src)
        rgb = Image.fromarray(np.ascontiguousarray(img)).convert('RGB')
        with open(out, 'wb') as fh:
            rgb.save(fh, 'JPEG', qtables=qtables, subsampling=sampling)
    else:
        raise ValueError(f"fmt must be None, 'png', 'jpg' or 'camera-jpg', got {fmt!r}")


def rerender(src, *, source: str = 'auto', params=None, method: str = 'detail', out=None, fmt=None,
             return_info: bool = False):
    """WhiteHot image of an R-JPEG or InfraTec IRB (path, bytes or `Frame`) as uint8.

    params: None (the shipped file of a known camera), the name of a shipped mode
    ('h20t_640', 'm3t_640', 'm3t_sr'; an existing file of that name wins), a parameter
    file or a dict like `load_params`. IRB files have no shipped parameters. `out` writes the image; the format follows the suffix (.png, .jpg) or
    `fmt` ('png', 'jpg', 'camera-jpg'; the last copies the source file's quantisation
    tables and subsampling and needs Pillow).
    """
    frame = src if isinstance(src, Frame) else read_frame(src, source)
    profile = frame.profile
    if params is None and frame.source == 'irb':
        raise NoParameters(f'no shipped parameters for {frame.camera} files; pass parameters, '
                           f"e.g. params='h20t_640' (shipped DJI H20T parameters) "
                           f'or a file fitted with thermal-rerender-fit')
    if profile is None and params is None:
        raise NoParameters(f'no parameters for camera {frame.camera!r} at image size '
                         f'{frame.image_size[0]}x{frame.image_size[1]}; fit them with '
                         f'thermal-rerender-fit --rjpeg-dir <folder> --out-dir params/')
    if params is None:
        params_path = f'<shipped>/{profile.params_file}'
        doc = load_params(os.path.join(PARAMS_DIR, profile.params_file))
    else:
        params_path, doc = resolve_params(params)
    _check_geometry(doc, frame)
    if profile is None:
        profile = adhoc_profile(frame.camera, *frame.image_size, frame.raw_shape)
    _check_units(doc.get('input_unit') or 'celsius', frame.unit, float(doc['agc'].min_span))
    img = render_whitehot(frame.data, profile, doc, method)
    if out is not None:
        _write(img, out, fmt, frame)
    if return_info:
        return img, Info(frame.source, frame.unit, profile.name, params_path, method, frame.sdk_error)
    return img
