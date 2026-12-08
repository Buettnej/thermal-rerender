"""Build synthetic R-JPEGs for tests: JPEG + Exif model + raw counts in APP3 chunks."""
import struct
from pathlib import Path

import cv2
import numpy as np

CHUNK = 65533


def _exif_app1(model: str, byteorder: str = '<') -> bytes:
    e = byteorder
    value = model.encode('ascii') + b'\0'
    # TIFF header, IFD0 with one entry (Model, ASCII), value stored after the IFD
    header = (b'II' if e == '<' else b'MM') + struct.pack(e + 'HI', 42, 8)
    if len(value) <= 4:       # TIFF stores values of up to 4 bytes inside the entry
        entry = struct.pack(e + 'HHI', 0x0110, 2, len(value)) + value.ljust(4, b'\0')
        tail = b''
    else:
        entry = struct.pack(e + 'HHII', 0x0110, 2, len(value), 8 + 2 + 12 + 4)
        tail = value
    ifd = struct.pack(e + 'H', 1) + entry + struct.pack(e + 'I', 0)
    return b'Exif\0\0' + header + ifd + tail


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack('>H', len(payload) + 2) + payload


def make_rjpeg(path, counts: np.ndarray, image_bgr: np.ndarray, model='M3T', app3=True,
               truncate=False, byteorder='<') -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, jpg = cv2.imencode('.jpg', image_bgr)
    assert ok
    jpg = jpg.tobytes()
    extra = _segment(0xE1, _exif_app1(model, byteorder))
    if app3:
        raw = np.ascontiguousarray(counts, dtype='<u2').tobytes()
        if truncate:
            raw = raw[:len(raw) // 2]
        for i in range(0, len(raw), CHUNK):
            extra += _segment(0xE3, raw[i:i + CHUNK])
    path.write_bytes(jpg[:2] + extra + jpg[2:])
    return path
