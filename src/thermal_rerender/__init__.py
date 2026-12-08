"""
Re-render DJI thermal images in the camera's own WhiteHot look.

R-JPEG in, WhiteHot image out: `rerender` reads a DJI radiometric JPEG, takes
its data from the raw sensor counts or from the DJI Thermal SDK (`sdk`) and
renders it like the camera's WhiteHot JPEG (AGC plus detail enhancement).
`read_rjpeg` exposes the reader, `render_whitehot` the array renderer.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version('thermal-rerender')
except PackageNotFoundError:          # not installed, e.g. run straight from src/
    __version__ = '0+unknown'

from thermal_rerender import sdk
from thermal_rerender.api import Info, NoParameters, ParamsMismatch, UnitMismatch, rerender
from thermal_rerender.render import render_whitehot
from thermal_rerender.rjpeg import Frame, RjpegError, read_rjpeg
from thermal_rerender.sdk import SdkError

__all__ = ['rerender', 'read_rjpeg', 'render_whitehot', 'Frame', 'Info', 'RjpegError',
           'UnitMismatch', 'NoParameters', 'ParamsMismatch', 'SdkError', 'sdk', '__version__']
