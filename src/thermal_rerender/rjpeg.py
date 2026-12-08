"""Read a DJI R-JPEG: radiometric raw counts, camera model and the embedded image.

The raw source is pure Python: it walks the JPEG segments, reads the camera
model from the Exif block and joins the APP3 chunks into the uint16 sensor
counts. Without the DJI SDK the counts map to temperature only through the
built-in count line of a known camera ("approx_celsius").
"""
import os
import struct
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from thermal_rerender import sdk
from thermal_rerender.profiles import PLAUSIBLE_RAW_SHAPES, Profile, adhoc_profile, profile_for

# WhiteHot is gray. JPEG color noise stays at 0 for genuine WhiteHot images
# (measured on the baseline); 2 leaves headroom but rules out any palette.
WHITEHOT_MAX_SPREAD = 2

_SOF = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_NO_RAW = 'no radiometric raw data'


class RjpegError(ValueError):
    """The file is not a readable radiometric DJI R-JPEG."""


@dataclass
class Frame:
    path: Optional[str]
    data: np.ndarray            # float32, raw_shape
    unit: str                   # 'approx_celsius', 'counts' (or 'celsius' from the SDK)
    source: str                 # 'raw' or 'sdk'
    camera: str                 # EXIF model, stripped of whitespace and NUL padding
    image_size: tuple           # (w, h) of the embedded JPEG
    profile: Optional[Profile]  # None for an unknown camera
    raw_shape: tuple            # (h, w)
    image: np.ndarray           # uint8 gray of the embedded JPEG, at image size
    whitehot: bool
    sdk_error: Optional[str] = None


def _falling(temp, jpeg):
    """True if the gray value falls with temperature (BlackHot).

    BlackHot is just as gray as WhiteHot and would otherwise pass the filter;
    but fit_agc fits one common out_lo/out_hi across all images, and a single
    BlackHot image would silently bend it. Without a measurable relationship
    (constant image) the image does not count as falling.
    """
    if jpeg.shape != temp.shape:
        jpeg = cv2.resize(jpeg, temp.shape[::-1], interpolation=cv2.INTER_AREA)
    ok = np.isfinite(temp)
    t, g = temp[ok].astype(np.float64), jpeg[ok]
    if t.size == 0 or t.std() == 0 or g.std() == 0:
        return False
    return np.corrcoef(t, g)[0, 1] < 0


def is_whitehot(bgr: np.ndarray, data: np.ndarray) -> bool:
    """Gray image (channel spread <= WHITEHOT_MAX_SPREAD) whose brightness rises with `data`."""
    spread = int((bgr.max(axis=2).astype(int) - bgr.min(axis=2)).max())
    gray = bgr.astype(np.float64).mean(axis=2)
    return bool(spread <= WHITEHOT_MAX_SPREAD and not _falling(data, gray))


def jpeg_segments(data: bytes) -> dict:
    """Marker segments before the scan, as {marker: [payload, ...]} (payload without length)."""
    if data[:2] != b'\xff\xd8':
        raise RjpegError('not a JPEG (no SOI marker)')
    segs, i, n = {}, 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            break
        m = data[i + 1]
        if m == 0xFF:               # fill byte
            i += 1
            continue
        if m == 0xDA or m == 0xD9:  # start of scan / end of image
            break
        if m == 0x01 or 0xD0 <= m <= 0xD7:   # markers without payload
            i += 2
            continue
        ln = struct.unpack('>H', data[i + 2:i + 4])[0]
        segs.setdefault(m, []).append(data[i + 4:i + 2 + ln])
        i += 2 + ln
    return segs


def exif_model(app1: bytes) -> Optional[str]:
    """Camera model (TIFF tag 0x0110 in IFD0) of an APP1 Exif payload, or None."""
    if app1[:6] != b'Exif\0\0':
        return None
    t = app1[6:]
    if t[:2] == b'II':
        e = '<'
    elif t[:2] == b'MM':
        e = '>'
    else:
        return None
    try:
        ifd = struct.unpack(e + 'I', t[4:8])[0]
        count = struct.unpack(e + 'H', t[ifd:ifd + 2])[0]
        for k in range(count):
            o = ifd + 2 + 12 * k
            tag, typ, cnt = struct.unpack(e + 'HHI', t[o:o + 8])
            if tag != 0x0110 or typ != 2:
                continue
            raw = t[o + 8:o + 12] if cnt <= 4 else t[struct.unpack(e + 'I', t[o + 8:o + 12])[0]:][:cnt]
            if cnt > 4 and len(raw) < cnt:
                return None
            return raw[:cnt].split(b'\0')[0].decode('ascii', 'replace').strip()
    except struct.error:
        return None
    return None


def sof_size(data: bytes) -> tuple:
    """(width, height) of the main image from its start-of-frame segment."""
    segs = jpeg_segments(data)
    for m in sorted(_SOF):
        if m in segs and len(segs[m][0]) >= 5:
            h, w = struct.unpack('>HH', segs[m][0][1:5])
            return w, h
    raise RjpegError('no start-of-frame segment')


def raw_counts(app3_chunks, plausible=PLAUSIBLE_RAW_SHAPES) -> np.ndarray:
    """uint16 sensor counts from the joined APP3 chunks.

    The byte count must equal one plausible shape exactly: a truncated block must
    not pass as a smaller sensor.
    """
    buf = b''.join(app3_chunks)
    for h, w in plausible:
        if h * w * 2 == len(buf):
            return np.frombuffer(buf, '<u2').reshape(h, w).copy()
    raise RjpegError(f'{_NO_RAW}: {len(buf)} bytes in APP3, expected one of '
                     f'{[h * w * 2 for h, w in plausible]}')


def _read_raw(data: bytes, path) -> Frame:
    name = '<bytes>' if path is None else os.path.basename(path)
    try:
        segs = jpeg_segments(data)
        w, h = sof_size(data)
        model = next((m for a in segs.get(0xE1, []) if (m := exif_model(a)) is not None), '')
        counts = raw_counts(segs.get(0xE3, []))
    except RjpegError as e:
        raise RjpegError(f'{name}: {e}') from None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RjpegError(f'{name}: embedded JPEG cannot be decoded')
    profile = profile_for(model, w, h)
    if profile is not None and tuple(counts.shape) != tuple(profile.raw_shape):
        profile = None          # raw block does not fit the profile: its count line would be wrong
    raw_shape = counts.shape
    if profile is not None:
        a, b = profile.count_line
        values = (a * counts.astype(np.float64) + b).astype(np.float32)
        unit = 'approx_celsius'
    else:
        values = counts.astype(np.float32)
        unit = 'counts'
    return Frame(path=None if path is None else str(path), data=values, unit=unit, source='raw',
                 camera=model, image_size=(w, h), profile=profile, raw_shape=tuple(raw_shape),
                 image=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), whitehot=is_whitehot(img, values))


def _read_sdk(data: bytes, path) -> Frame:
    """Frame whose data are the SDK's temperatures; image and camera come from the JPEG itself."""
    temp = sdk.measure(data)                       # SdkError on any failure
    frame = _read_raw(data, path)
    shape = tuple(temp.shape)
    profile = frame.profile
    if profile is not None and tuple(profile.raw_shape) != shape:
        profile = None
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return Frame(path=frame.path, data=temp, unit='celsius', source='sdk', camera=frame.camera,
                 image_size=frame.image_size, profile=profile, raw_shape=shape, image=frame.image,
                 whitehot=is_whitehot(bgr, temp))


def read_rjpeg(path, source: str = 'auto') -> Frame:
    """Read an R-JPEG from a file path or from the file content as bytes.

    source 'raw' reads the sensor counts without the DJI SDK. 'sdk' measures with
    the configured SDK and raises `sdk.SdkError` on any failure. 'auto' uses the
    SDK only if one is configured; if it then fails, the raw source is used and
    `Frame.sdk_error` holds the reason. For bytes input `Frame.path` is None.
    """
    if source not in ('auto', 'raw', 'sdk'):
        raise ValueError(f"source must be 'auto', 'raw' or 'sdk', got {source!r}")
    if isinstance(path, (bytes, bytearray)):
        data, name = bytes(path), None
    else:
        data, name = np.fromfile(path, np.uint8).tobytes(), path
    if source == 'sdk':
        return _read_sdk(data, name)
    error = None
    if source == 'auto' and sdk.is_configured():
        try:
            return _read_sdk(data, name)
        except sdk.SdkError as e:
            error = str(e)
    frame = _read_raw(data, name)
    frame.sdk_error = error
    return frame
