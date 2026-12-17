"""Read an InfraTec IRB file (e.g. VarioCAM HD): temperatures in degC, no embedded image.

Layout, checked against IRBIS TIFF exports: the file starts with b'\\xffIRB\\x00'; the block
index starts at the offset stored at byte 25 (entry count at byte 29) and has 32-byte
entries (type, version, frame number, offset, length, ...). Type 4 points to a further
index table. IR frames are type-1 blocks: a 1728-byte header (bytes per pixel,
compression, width, height as uint16 from byte 0; emissivity as float32 at byte 24),
then uint16 pixels in centi-kelvin. With emissivity 1 these are temperatures without
further correction.

With MicroScan the VarioCAM HD stores four sub-frames per file, which IRBIS combines
into a 2048x1536 image. That step cannot be reproduced exactly; the reader returns the
mean of the four frames at sensor size instead. Single-frame files match the IRBIS
export exactly.
"""
import os
import struct

import numpy as np

from thermal_rerender.profiles import adhoc_profile
from thermal_rerender.rjpeg import Frame

SIGNATURE = b'\xffIRB\x00'
CAMERA = 'InfraTec IRB'
IR_HEADER = 1728
FRAME_COUNTS = (1, 4)          # single frame or MicroScan; longer recordings are sequences
KELVIN = 273.15


class IrbError(ValueError):
    """The file is not a readable InfraTec IRB still image."""


def is_irb(data: bytes) -> bool:
    return bytes(data[:len(SIGNATURE)]) == SIGNATURE


def _entries(buf: bytes):
    if len(buf) < 33 or not is_irb(buf):
        raise IrbError('not an IRB file (no \\xffIRB signature)')
    _, off, n = struct.unpack_from('<3I', buf, 21)
    out, seen, todo = [], set(), [(off, n)]
    while todo:
        off, n = todo.pop(0)
        if off in seen or off <= 0 or n <= 0 or off + 32 * n > len(buf):
            continue
        seen.add(off)
        for i in range(n):
            e = struct.unpack_from('<8I', buf, off + 32 * i)
            out.append(e)
            if e[0] == 4 and e[3] and e[4] >= 32:
                todo.append((e[3], e[4] // 32))
    return out


def ir_frames(buf: bytes) -> list:
    """IR frames as uint16 arrays in centi-kelvin, sorted by frame number."""
    frames = []
    for kind, _, idx, off, size, *_ in _entries(buf):
        if kind != 1 or not off or not size or off + size > len(buf):
            continue
        bpp, comp, w, h = struct.unpack_from('<4H', buf, off)
        eps = struct.unpack_from('<f', buf, off + 24)[0]
        if bpp != 2 or comp != 0 or size < IR_HEADER + 2 * w * h:
            raise IrbError(f'IR block not supported (bytes per pixel {bpp}, compression {comp}, {w}x{h})')
        if abs(eps - 1.0) > 1e-6:
            raise IrbError(f'emissivity {eps:g} is not 1; the stored values would need a correction')
        a = np.frombuffer(buf, '<u2', w * h, off + IR_HEADER).reshape(h, w)
        frames.append((idx, a.astype(np.uint16)))
    if not frames:
        raise IrbError('no IR frame in the IRB file')
    return [a for _, a in sorted(frames, key=lambda x: x[0])]


def read_irb(path, source: str = 'auto') -> Frame:
    """Read an IRB from a file path or from the file content as bytes.

    Frame.data is float32 degC at sensor size (mean of the MicroScan frames); there is no
    embedded camera image, so Frame.image is None and Frame.whitehot False. source 'auto'
    and 'raw' are accepted; the DJI Thermal SDK ('sdk') does not read IRB files.
    """
    if source not in ('auto', 'raw', 'sdk'):
        raise ValueError(f"source must be 'auto', 'raw' or 'sdk', got {source!r}")
    if source == 'sdk':
        raise ValueError("the DJI Thermal SDK does not read IRB files; use source='auto' or 'raw'")
    if isinstance(path, (bytes, bytearray)):
        buf, name = bytes(path), None
    else:
        buf, name = np.fromfile(path, np.uint8).tobytes(), os.fspath(path)
    frames = ir_frames(buf)
    if len(frames) not in FRAME_COUNTS:
        raise IrbError(f'{len(frames)} IR frames; only single frames and MicroScan (4) are '
                       f'supported, not sequences')
    if len({f.shape for f in frames}) != 1:
        raise IrbError(f'IR frames differ in size: {sorted({f.shape for f in frames})}')
    ck = np.mean(np.stack([f.astype(np.float64) for f in frames]), axis=0)
    data = (ck / 100.0 - KELVIN).astype(np.float32)
    h, w = data.shape
    return Frame(path=name, data=data, unit='celsius', source='irb', camera=CAMERA,
                 image_size=(w, h), profile=adhoc_profile(CAMERA, w, h, (h, w)), raw_shape=(h, w),
                 image=None, whitehot=False)

