"""Build synthetic InfraTec IRB files for tests: block index + IR blocks in centi-kelvin."""
import struct
from pathlib import Path

import numpy as np

IR_HEADER = 1728


def ramp_ck(shape=(48, 64), lo=29315, hi=31315):
    """uint16 centi-kelvin ramp from lo to hi along the width (default 20 to 40 degC)."""
    h, w = shape
    return np.tile(np.linspace(lo, hi, w), (h, 1)).astype(np.uint16)


def _ir_block(ck, eps=1.0, bpp=2, comp=0):
    h, w = ck.shape
    head = bytearray(IR_HEADER)
    struct.pack_into('<4H', head, 0, bpp, comp, w, h)
    struct.pack_into('<f', head, 24, eps)
    return bytes(head) + np.ascontiguousarray(ck, '<u2').tobytes()


def make_irb(path, frames, eps=1.0, bpp=2, comp=0, chained=False):
    """Write an IRB with one type-1 block per frame (frame numbers in reverse block order).

    chained=True puts the IR entries into a second index table that a type-4 entry of the
    main table points to, as longer recordings do.
    """
    blocks = [_ir_block(f, eps, bpp, comp) for f in frames]
    main_n = 2 if chained else len(blocks)
    main_off = 64
    sub_off = main_off + 32 * main_n
    data_off = (sub_off + 32 * len(blocks)) if chained else sub_off
    entries, off = [], data_off
    for i, b in enumerate(blocks):
        entries.append(struct.pack('<8I', 1, 100, len(blocks) - 1 - i, off, len(b), 0, 0, 0))
        off += len(b)
    head = bytearray(main_off)
    head[:5] = b'\xffIRB\x00'
    struct.pack_into('<3I', head, 21, 0, main_off, main_n)
    if chained:
        table = (struct.pack('<8I', 2, 100, 0, 0, 0, 0, 0, 0)
                 + struct.pack('<8I', 4, 100, 0, sub_off, 32 * len(blocks), 0, 0, 0)
                 + b''.join(entries))
    else:
        table = b''.join(entries)
    data = bytes(head) + table + b''.join(blocks)
    if path is None:
        return data
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
