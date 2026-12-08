"""Camera profiles: which image geometry belongs to which camera mode.

A profile ties the EXIF model and image size to the raw sensor shape, the
output grid, the counts-to-degC line and the packaged parameter file.
"""
import re
from dataclasses import dataclass
from typing import Optional, Union

PLAUSIBLE_RAW_SHAPES = ((512, 640), (1024, 1280), (256, 320))


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    image_size: tuple          # (w, h)
    raw_shape: tuple           # (h, w)
    output_shape: tuple        # (h, w)
    count_line: Optional[tuple]  # (a, b): degC = a * counts + b
    params_file: Optional[str]
    kernel_size: int           # 15 when output == raw, 21 when upscaled


def _kernel_size(output_shape, raw_shape) -> int:
    return 15 if tuple(output_shape) == tuple(raw_shape) else 21


def _builtin(name, model, image_size, raw_shape, count_line) -> Profile:
    out = (image_size[1], image_size[0])
    return Profile(name, model, image_size, raw_shape, out, count_line, f'{name}.json',
                   _kernel_size(out, raw_shape))


BUILTIN = {p.name: p for p in (
    _builtin('m3t_640', 'M3T', (640, 512), (512, 640), (0.02198, -393.5)),
    _builtin('m3t_sr', 'M3T', (1280, 1024), (512, 640), (0.02134, -381.8)),
    _builtin('h20t_640', 'ZH20T', (640, 512), (512, 640), (0.00724, -111.8)),
)}


def profile_for(model: str, width: int, height: int) -> Optional[Profile]:
    """Built-in profile for an EXIF model and image size, or None."""
    model = model.strip()
    for p in BUILTIN.values():
        if p.model == model and p.image_size == (int(width), int(height)):
            return p
    return None


def get_profile(name_or_profile: Union[str, Profile]) -> Profile:
    if isinstance(name_or_profile, Profile):
        return name_or_profile
    try:
        return BUILTIN[name_or_profile]
    except KeyError:
        raise ValueError(f'Unknown profile {name_or_profile!r}, known: {tuple(BUILTIN)}') from None


def adhoc_profile(model: str, width: int, height: int, raw_shape) -> Profile:
    """Profile for an unknown camera: no count line and no packaged parameters.

    The name goes into file names (params/<name>.json), so it keeps only
    [a-z0-9._-] of the model; `model` stays the raw EXIF value.
    """
    width, height = int(width), int(height)
    safe = re.sub(r'[^a-z0-9._-]+', '_', model.lower()).strip('._') or 'unknown'
    out = (height, width)
    raw_shape = tuple(raw_shape)
    return Profile(f'{safe}_{width}x{height}', model, (width, height), raw_shape, out,
                   None, None, _kernel_size(out, raw_shape))
