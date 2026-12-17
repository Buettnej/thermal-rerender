"""Command line: `thermal-rerender` (batch WhiteHot rendering) and `thermal-rerender-info`."""
import argparse
import glob
import os
import sys
from collections import Counter

from thermal_rerender import sdk
from thermal_rerender.api import _PILLOW_HINT, NoParameters, ParamsMismatch, UnitMismatch, rerender, resolve_params
from thermal_rerender.irb import IrbError, ir_frames, is_irb, read_irb
from thermal_rerender.render import METHODS
from thermal_rerender.rjpeg import RjpegError, exif_model, jpeg_segments, read_rjpeg, sof_size

# Errors that skip a file with their message; any other exception fails it.
_EXPECTED = (RjpegError, IrbError, UnitMismatch, sdk.SdkError, NoParameters, ParamsMismatch)
_EXT = {'png': '.png', 'jpg': '.jpg', 'camera-jpg': '.jpg'}
_GLOB_CHARS = '*?['


def _expand(patterns):
    """(path, None) per file; (pattern, reason) for a pattern that matches nothing."""
    for pat in patterns:
        if any(c in pat for c in _GLOB_CHARS) and not os.path.exists(pat):
            hits = sorted(glob.glob(pat))
            if not hits:
                yield pat, 'no files match'
            for h in hits:
                yield h, None
        else:
            yield pat, None


def _counts(counter):
    return ', '.join(f'{k}×{v}' for k, v in sorted(counter.items())) or '-'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='thermal-rerender',
                                 description='Render DJI R-JPEGs (and InfraTec IRB files, with --params) '
                                             'to the camera WhiteHot look.')
    ap.add_argument('files', nargs='+', help='R-JPEG or IRB files or glob patterns')
    ap.add_argument('--out', required=True, metavar='DIR', help='output folder')
    ap.add_argument('--source', default='auto', choices=['auto', 'raw', 'sdk'])
    ap.add_argument('--method', default='detail', choices=METHODS)
    ap.add_argument('--params', default=None, help='parameter file or shipped mode name (h20t_640, m3t_640, m3t_sr); '
                         'default: shipped, by camera; IRB files need it')
    ap.add_argument('--format', default='png', choices=['png', 'jpg', 'camera-jpg'])
    ap.add_argument('--sdk-dir', default=None, help='folder of the DJI Thermal SDK')
    ap.add_argument('--overwrite', action='store_true', help='replace existing outputs')
    args = ap.parse_args(argv)
    if args.sdk_dir:
        sdk.configure(args.sdk_dir)
    if args.source == 'sdk':
        ok, reason = sdk.available()
        if not ok:
            print(f'--source sdk: the DJI Thermal SDK is not available ({reason}); '
                  f'use --sdk-dir, or --source auto or raw')
            return 2
    if args.format == 'camera-jpg':
        try:
            import PIL.Image  # noqa: F401
        except ImportError:
            print(f'--format camera-jpg needs Pillow: {_PILLOW_HINT}')
            return 2
    if args.params is not None:
        try:
            resolve_params(args.params)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f'cannot use --params {args.params}: {type(e).__name__}: {e}')
            return 2
    os.makedirs(args.out, exist_ok=True)

    sources, profiles, params, fallbacks = Counter(), Counter(), Counter(), Counter()
    rendered, skipped, failed = 0, [], []
    written = {}                                    # output path -> input that wrote it
    for path, reason in _expand(args.files):
        if reason is not None:
            skipped.append((path, reason))
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.out, f'{stem}_whitehot{_EXT[args.format]}')
        key = os.path.normcase(os.path.abspath(out))
        if key in written:
            skipped.append((path, f'same output name as {written[key]}'))
            continue
        if os.path.exists(out) and not args.overwrite:
            skipped.append((path, f'output exists: {out} (use --overwrite)'))
            continue
        try:
            with open(path, 'rb'):
                pass
        except OSError as e:
            skipped.append((path, f'cannot read: {e}'))
            continue
        try:
            _, info = rerender(path, source=args.source, params=args.params, method=args.method,
                               out=out, fmt=args.format, return_info=True)
        except _EXPECTED as e:
            skipped.append((path, str(e)))
        except Exception as e:  # noqa: BLE001 - reported per file, exit code 1
            failed.append((path, f'{type(e).__name__}: {e}'))
        else:
            written[key] = path
            rendered += 1
            sources[info.source] += 1
            profiles[info.profile] += 1
            params[info.params_path] += 1
            if info.sdk_error:
                fallbacks[info.sdk_error] += 1

    head = f'{rendered} rendered, {len(skipped)} skipped'
    if failed:
        head += f', {len(failed)} failed'
    print(f'{head} (source: {_counts(sources)}; profiles: {_counts(profiles)}; params: {_counts(params)})')
    for reason, n in fallbacks.items():
        print(f'SDK fallback ({n} file{"" if n == 1 else "s"}): {reason}')
    for path, why in skipped:
        print(f'skipped {path}: {why}')
    for path, why in failed:
        print(f'failed {path}: {why}')
    return 0 if rendered and not failed else 1


def info_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='thermal-rerender-info',
                                 description='Show what thermal-rerender finds in R-JPEGs.')
    ap.add_argument('files', nargs='+', help='R-JPEG files or glob patterns')
    ap.add_argument('--sdk-dir', default=None, help='folder of the DJI Thermal SDK')
    args = ap.parse_args(argv)
    if args.sdk_dir:
        sdk.configure(args.sdk_dir)
    ok, detail = sdk.available()
    sdk_line = f'sdk: {"yes" if ok else "no"} ({detail})'
    for path, reason in _expand(args.files):
        print(path)
        if reason is not None:
            print(f'  {reason}')
            continue
        try:
            with open(path, 'rb') as fh:
                irb = is_irb(fh.read(8))
        except OSError:
            irb = False
        if irb:
            _info_irb(path, sdk_line)
            continue
        camera = size = profile = whitehot = None
        try:
            frame = read_rjpeg(path, 'raw')
            camera, size, whitehot = frame.camera, frame.image_size, frame.whitehot
            profile = frame.profile.name if frame.profile else None
            raw = 'OK'
        except (RjpegError, OSError) as e:
            raw = str(e)
            try:
                with open(path, 'rb') as fh:
                    data = fh.read()
                segs = jpeg_segments(data)
                camera = next((m for m in map(exif_model, segs.get(0xE1, [])) if m), None)
                size = sof_size(data)
            except (OSError, RjpegError):
                pass
        print(f'  camera: {camera or "unknown"}')
        print(f'  image size: {f"{size[0]}x{size[1]}" if size else "unknown"}')
        print(f'  profile: {profile or "unknown"}')
        print(f'  raw: {raw}')
        print(f'  whitehot: {"unknown" if whitehot is None else "yes" if whitehot else "no"}')
        print(f'  {sdk_line}')
    return 0


def _info_irb(path, sdk_line):
    print('  format: InfraTec IRB')
    try:
        with open(path, 'rb') as fh:
            n = len(ir_frames(fh.read()))
        frame = read_irb(path)
        w, h = frame.image_size
        print(f'  image size: {w}x{h}')
        print(f'  frames: {n}')
        print('  raw: OK')
    except (IrbError, OSError) as e:
        print(f'  raw: {e}')
    print('  profile: none shipped (use --params)')
    print(f'  {sdk_line}')


if __name__ == '__main__':
    sys.exit(main())
