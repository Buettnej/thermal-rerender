"""
Image pairs (SDK temperatures, camera JPEG) for fitting and testing.

A folder of R-JPEGs straight from the card is read with load_rjpeg_pairs.

Layout of an export directory (SDK temperatures exported per image, see the README):

    <root>/index.csv            stem,model,width,height
    <root>/<stem>.JPG           camera JPEG, as it was on the card
    <root>/<stem>_temp.raw      float32 640x512, dji_irp -a measure --measurefmt float32
    <root>/<stem>_sdk.raw       RGB888 640x512, dji_irp -a process -p white_hot (optional)

The split is by time segment (pause > 3 min), not by image: images taken in
quick succession show the same scene under the same AGC state, and a model
fitted on one and tested on the other measures itself. Splitting by flight
is not possible with the baseline, since each mode comes from a single day; the
test is therefore more optimistic than one across different flights.
"""

import csv
import os
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from thermal_rerender import sdk
from thermal_rerender.profiles import Profile, adhoc_profile, profile_for
from thermal_rerender.rjpeg import WHITEHOT_MAX_SPREAD, RjpegError, is_whitehot, read_rjpeg  # noqa: F401

MODES = ('m3t_640', 'm3t_sr', 'h20t_640')
TEMP_SHAPE = (512, 640)


def mode_of(model: str, width: int, height: int) -> Optional[str]:
    p = profile_for(model, width, height)
    return None if p is None else p.name


def flight_key(filename: str) -> str:
    m = re.match(r'DJI_(\d{8})\d{6}_', os.path.basename(filename))
    return m.group(1) if m else 'unknown'


def _timestamp(name):
    m = re.match(r'DJI_(\d{14})_', os.path.basename(name))
    if not m:
        return None
    s = m.group(1)
    return np.datetime64(f'{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}:{s[12:14]}')


def segments(names, gap_s=180):
    """Segment ID per name: a pause > gap_s starts a new one.

    In the baseline every camera mode comes from a single day, so a day
    separates nothing. Segments are the finest unit in which neighboring
    (nearly identical) images stay together. Names without a timestamp each
    form their own segment.
    """
    stamped = sorted((t, n) for n in names if (t := _timestamp(n)) is not None)
    seg, k, prev = {}, 0, None
    for t, n in stamped:
        if prev is not None and (t - prev) > np.timedelta64(gap_s, 's'):
            k += 1
        seg[n] = f's{k:03d}'
        prev = t
    for n in names:
        if n not in seg:
            seg[n] = f'x_{os.path.basename(n)}'
    return seg


def split_by_flight(names, holdout_frac=0.35, seed=0, gap_s=180):
    """Split names so that every time segment lies entirely on one side."""
    seg = segments(names, gap_s)
    keys = sorted(set(seg.values()))
    size = {k: sum(v == k for v in seg.values()) for k in keys}
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    # Take segments in random order until the image share is reached; one that
    # would overshoot the target by a wide margin is skipped.
    target = holdout_frac * len(names)
    hold_keys, n_hold = set(), 0
    if len(keys) > 1:
        for k in keys:
            if n_hold >= target:
                break
            if n_hold and n_hold + size[k] > 1.5 * target:
                continue
            if n_hold + size[k] >= len(names):
                continue                              # fit set never empty
            hold_keys.add(k)
            n_hold += size[k]
    fit = [n for n in names if seg[n] not in hold_keys]
    hold = [n for n in names if seg[n] in hold_keys]
    return fit, hold


@dataclass
class Pair:
    stem: str
    mode: str
    temp: Optional[np.ndarray]       # float32 on the raw grid: SDK °C (export), or R-JPEG frame data
                                     # (°C, approx. °C or counts, see unit); None for a skipped R-JPEG
    jpeg: Optional[np.ndarray]       # gray values of the camera JPEG: float64 (export), float32
                                     # (R-JPEG, to halve the memory); None as temp
    whitehot: bool
    sdk: Optional[np.ndarray] = None  # float64, gray values of the SDK WhiteHot
    unit: Optional[str] = None       # R-JPEG pairs: unit of temp ('celsius', 'approx_celsius', 'counts')
    profile: Optional[Profile] = None  # R-JPEG pairs: built-in or ad-hoc profile


def _read_index(root):
    with open(os.path.join(root, 'index.csv'), newline='') as fh:
        return {r['stem']: r for r in csv.DictReader(fh)}


def load_pair(stem: str, root: str, index=None) -> Pair:
    row = (index or _read_index(root))[stem]
    bgr = cv2.imread(os.path.join(root, f'{stem}.JPG'), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(os.path.join(root, f'{stem}.JPG'))
    temp = np.fromfile(os.path.join(root, f'{stem}_temp.raw'),
                       dtype='<f4').reshape(TEMP_SHAPE)
    sdk = None
    sdk_path = os.path.join(root, f'{stem}_sdk.raw')
    if os.path.exists(sdk_path):
        sdk = np.fromfile(sdk_path, np.uint8).reshape(*TEMP_SHAPE, 3).mean(axis=2)
    jpeg = bgr.astype(np.float64).mean(axis=2)
    return Pair(stem=stem, mode=mode_of(row['model'], row['width'], row['height']),
                temp=temp, jpeg=jpeg,
                whitehot=is_whitehot(bgr, temp),
                sdk=sdk)


def load_pairs(root: str, mode: str):
    """All WhiteHot pairs of a mode, sorted by name."""
    index = _read_index(root)
    stems = sorted(s for s, r in index.items()
                   if mode_of(r['model'], r['width'], r['height']) == mode)
    pairs = [load_pair(s, root, index) for s in stems]
    return [p for p in pairs if p.whitehot]


def load_rjpeg_pairs(folder, source: str = 'raw'):
    """Pairs (frame data, embedded image) of all R-JPEGs in a folder, grouped by profile name.

    source 'raw' gives counts (unknown camera) or approx. degC (known camera), 'sdk' the
    SDK's degC. Non-WhiteHot images are only counted: their pairs have whitehot=False and
    temp = jpeg = None, so a folder of other palettes does not fill the memory.
    Returns (groups, skipped): skipped lists (path, reason) of files that cannot be read.
    """
    if source not in ('raw', 'sdk'):
        raise ValueError(f"source must be 'raw' or 'sdk', got {source!r}")
    files = sorted(f for f in os.listdir(folder)
                   if os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg'))
    groups, skipped = {}, []
    for f in files:
        path = os.path.join(folder, f)
        try:
            frame = read_rjpeg(path, source)
        except (RjpegError, sdk.SdkError) as e:
            skipped.append((path, str(e)))
            continue
        profile = frame.profile or adhoc_profile(frame.camera, *frame.image_size, frame.raw_shape)
        white = frame.whitehot
        groups.setdefault(profile.name, []).append(Pair(
            stem=os.path.splitext(f)[0], mode=profile.name, temp=frame.data if white else None,
            jpeg=frame.image.astype(np.float32) if white else None, whitehot=white, sdk=None,
            unit=frame.unit, profile=profile))
        del frame
    return groups, skipped
