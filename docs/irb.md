# InfraTec IRB files

`thermal-rerender` also reads radiometric still images of InfraTec cameras (`.IRB`,
for example from a VarioCAM HD) and renders them in the DJI WhiteHot look. This page
describes what the reader supports, how to render IRB files and what to watch out for.

## What is supported

| | supported |
|---|---|
| single-frame IRB | yes; temperatures match the IRBIS export exactly |
| MicroScan IRB (4 sub-frames) | yes, as the mean of the four frames at sensor size |
| any other number of IR frames (2, 3, 5 or more, e.g. sequences) | no, `IrbError` |
| emissivity other than 1 in the file | no, `IrbError` (the stored values would need a correction) |
| compressed IR blocks, other than 2 bytes per pixel | no, `IrbError` |

The format is recognised by the file signature (`\xffIRB\x00`), not by the suffix, so
`a.IRB`, `a.irb` or a renamed file all work.

**MicroScan:** with MicroScan the camera stores four sub-frames shifted by half a pixel,
which IRBIS combines into one image at twice the resolution (for example 2048x1536 from
a 1024x768 sensor). That step cannot be reproduced exactly; the reader returns the mean
of the four sub-frames at sensor size instead (1024x768 in this example). The rendered
image therefore has the sensor size, not the IRBIS export size.

An IRB contains no camera-rendered image. `Frame.image` is `None` and `Frame.whitehot` is
`False`; there is nothing to compare against or fit to (see [Parameters](#parameters)).

## Rendering

IRB files have no shipped parameters, so `params` is required. The name of a shipped
DJI mode (`h20t_640`, `m3t_640`, `m3t_sr`) or a parameter file both work:

```python
from thermal_rerender import rerender

img = rerender("AA070700.IRB", params="h20t_640")                 # uint8 WhiteHot, sensor size
img, info = rerender("AA070700.IRB", params="h20t_640", return_info=True)
info.source        # 'irb'
info.params_path   # '<shipped>/h20t_640.json'
rerender("AA070700.IRB", params="h20t_640", out="AA070700_whitehot.png")
```

Without `params`, `rerender` raises `NoParameters` with a hint. If a file named like a
mode exists in the working directory (for example `h20t_640`), the file wins over the
shipped parameters.

Command line:

```bash
thermal-rerender data/*.IRB --params h20t_640 --out whitehot/    # [--format png|jpg] [--method detail|kernel]
thermal-rerender-info AA070700.IRB
```

`thermal-rerender-info` prints for an IRB:

```
  format: InfraTec IRB
  image size: 1024x768
  frames: 4
  raw: OK
  profile: none shipped (use --params)
```

R-JPEGs and IRB files can be mixed in one batch; R-JPEGs keep their shipped parameters
only if `--params` is not given, so render the two kinds in separate calls when they need
different parameters.

Restrictions for IRB input:

- `source` may be `'auto'` or `'raw'`; `'sdk'` raises `ValueError` (the DJI Thermal SDK
  does not read IRB files).
- `fmt='camera-jpg'` raises `ValueError`: there is no camera JPEG whose quantisation
  tables could be copied. Use `png` or `jpg`.

## Reading temperatures only

```python
from thermal_rerender import read_irb, read_frame

frame = read_irb("AA070700.IRB")   # path or the file content as bytes
frame.data         # float32 degC, shape (height, width) of the sensor
frame.unit         # 'celsius'
frame.source       # 'irb'
frame.camera       # 'InfraTec IRB'
frame.image_size   # (width, height)

frame = read_frame("any_file")     # R-JPEG or IRB, chosen by the file signature
```

The stored values are centi-kelvin; the reader converts them to degC
(`value / 100 - 273.15`). With emissivity 1 these are the temperatures without further
correction.

## Parameters

The shipped parameters were fitted on DJI cameras, so an IRB rendered with
`params="h20t_640"` gets the H20T's WhiteHot look, not the InfraTec IRBIS look. This is
the intended use: making InfraTec recordings look like DJI camera images, for example to
use them as training data next to DJI images. The AGC adapts to each image's temperature
range, so the parameters do not depend on the sensor's resolution or absolute temperatures;
the detail enhancement, however, is tuned to the pixel scale of a 640x512 DJI sensor and
acts relatively finer on a 1024x768 IRB.

There is no fit for IRB files: `thermal-rerender-fit` needs the camera's own WhiteHot image
next to the temperatures, which IRB files do not contain. All three shipped modes are
accepted for IRB frames. A parameter file that records a camera or an image size (files
from `thermal-rerender-fit --rjpeg-dir`) is checked against the frame and stops with
`ParamsMismatch`, since the frame's camera is `InfraTec IRB`; a file fitted on `counts`
stops with `UnitMismatch`, since IRB data are in degC.

## Errors

`IrbError` (a `ValueError`, importable from `thermal_rerender`) is raised when the file
is not a readable IRB still image: no signature, no IR frame, a sequence, frames of
different size, an unsupported pixel format or an emissivity other than 1. The batch
command skips such a file with the reason.
