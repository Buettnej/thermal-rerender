"""
Re-render DJI thermal images in the camera's own WhiteHot look.

R-JPEG in, WhiteHot image out: `rerender` reads a DJI radiometric JPEG, takes
its data from the raw sensor counts or from the DJI Thermal SDK (`sdk`) and
renders it like the camera's WhiteHot JPEG (AGC plus detail enhancement).
InfraTec IRB files are recognised by their signature and rendered with given
parameters, e.g. `rerender('x.IRB', params='h20t_640')`.
`read_frame` reads either format, `read_rjpeg` and `read_irb` one of them,
`render_whitehot` is the array renderer.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version('thermal-rerender')
except PackageNotFoundError:          # not installed, e.g. run straight from src/
    __version__ = '0+unknown'

from thermal_rerender import sdk
from thermal_rerender.api import Info, NoParameters, ParamsMismatch, UnitMismatch, read_frame, rerender
from thermal_rerender.irb import IrbError, read_irb
from thermal_rerender.render import render_whitehot
from thermal_rerender.rjpeg import Frame, RjpegError, read_rjpeg
from thermal_rerender.sdk import SdkError

__all__ = ['rerender', 'read_rjpeg', 'render_whitehot', 'Frame', 'Info', 'RjpegError',
           'UnitMismatch', 'NoParameters', 'ParamsMismatch', 'SdkError', 'sdk', '__version__',
           'read_irb', 'read_frame', 'IrbError']
