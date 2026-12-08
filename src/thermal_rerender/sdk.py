"""Optional exact temperatures through the DJI Thermal SDK.

The SDK is never bundled. Point the package at an SDK you downloaded yourself
with `configure(path)` or the environment variable DJI_TSDK_DIR. The library is
looked up in the SDK's own layout, `utility/bin/<os>/release_x64/`, where <os>
is `windows` (libdirp.dll) or `linux` (libdirp.so); other platforms are not
supported by the SDK build this module expects.
"""
import ctypes
import os
import platform
import sys
from pathlib import Path

import numpy as np

ENV_VAR = 'DJI_TSDK_DIR'


class SdkError(RuntimeError):
    """The DJI SDK is not configured, cannot be loaded, or failed on a file."""


class _Resolution(ctypes.Structure):
    _fields_ = [('width', ctypes.c_int32), ('height', ctypes.c_int32)]


_configured = None      # path given to configure()
_lib = None             # loaded library
_lib_path = None
_lib_error = None       # cached load failure (message)
_key = None             # directory the cached state belongs to
_dll_dir_handle = None  # keeps the os.add_dll_directory registration alive


def configure(path) -> None:
    """Set the SDK directory (None: fall back to DJI_TSDK_DIR) and drop any loaded library."""
    global _configured, _lib, _lib_path, _lib_error, _key
    _configured = None if path is None else os.fspath(path)
    _lib = _lib_path = _lib_error = _key = None


def configured_dir():
    """The configured SDK directory (argument first, then environment), or None."""
    return _configured or os.environ.get(ENV_VAR) or None


def is_configured() -> bool:
    return configured_dir() is not None


def _platform_layout():
    machine = platform.machine().lower()
    if machine not in ('amd64', 'x86_64'):
        raise SdkError(f'the DJI SDK supports x64 only, this machine is {machine or "unknown"}')
    if sys.platform == 'win32':
        return 'windows', 'libdirp.dll'
    if sys.platform.startswith('linux'):
        return 'linux', 'libdirp.so'
    raise SdkError(f'the DJI SDK supports Windows and Linux only, this platform is {sys.platform}')


def _load():
    global _lib, _lib_path, _lib_error, _dll_dir_handle, _key
    root = configured_dir()
    if root is None:        # not cached: the environment may be set later
        raise SdkError(f'DJI SDK not configured: call sdk.configure(path) or set {ENV_VAR}')
    if root != _key:        # the resolved directory changed (e.g. the environment variable)
        _lib = _lib_path = _lib_error = None
        _key = root
    if _lib is not None:
        return _lib
    if _lib_error is not None:
        raise SdkError(_lib_error)
    try:
        osname, libname = _platform_layout()
        libdir = Path(root) / 'utility' / 'bin' / osname / 'release_x64'
        libpath = libdir / libname
        if not libpath.is_file():
            raise SdkError(f'{libname} not found in {libdir} (searched below {root}; expected '
                           f'utility/bin/{osname}/release_x64/{libname})')
        try:
            if sys.platform == 'win32':
                _dll_dir_handle = os.add_dll_directory(str(libdir))
            lib = ctypes.CDLL(str(libpath))
            lib.dirp_create_from_rjpeg.argtypes = [ctypes.c_char_p, ctypes.c_int32,
                                                   ctypes.POINTER(ctypes.c_void_p)]
            lib.dirp_create_from_rjpeg.restype = ctypes.c_int32
            lib.dirp_get_rjpeg_resolution.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Resolution)]
            lib.dirp_get_rjpeg_resolution.restype = ctypes.c_int32
            lib.dirp_measure_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                            ctypes.c_int32]
            lib.dirp_measure_ex.restype = ctypes.c_int32
            lib.dirp_destroy.argtypes = [ctypes.c_void_p]
            lib.dirp_destroy.restype = ctypes.c_int32
        except (OSError, AttributeError) as e:
            raise SdkError(f'cannot load {libpath}: {e}') from None
    except SdkError as e:
        _lib_error = str(e)
        raise
    _lib, _lib_path = lib, str(libpath)
    return lib


def available() -> tuple:
    """(True, library path) if the SDK loads, else (False, reason)."""
    try:
        _load()
    except SdkError as e:
        return False, str(e)
    return True, _lib_path


def _check(code: int, what: str) -> None:
    if code != 0:
        raise SdkError(f'{what} failed with code {code}')


def measure(data: bytes) -> np.ndarray:
    """Temperatures in degrees C (float32, shape (h, w)) of an R-JPEG given as file content."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError('measure() takes the file content as bytes')
    lib = _load()
    data = bytes(data)
    handle = ctypes.c_void_p()
    _check(lib.dirp_create_from_rjpeg(data, len(data), ctypes.byref(handle)),
           'dirp_create_from_rjpeg')
    try:
        res = _Resolution()
        _check(lib.dirp_get_rjpeg_resolution(handle, ctypes.byref(res)),
               'dirp_get_rjpeg_resolution')
        if res.width <= 0 or res.height <= 0:
            raise SdkError(f'SDK reports an invalid resolution {res.width}x{res.height}')
        out = np.empty((res.height, res.width), np.float32)
        _check(lib.dirp_measure_ex(handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                   out.nbytes), 'dirp_measure_ex')
        return out
    finally:
        lib.dirp_destroy(handle)
