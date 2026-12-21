# thermal-rerender

Re-render DJI thermal images so that they look like the WhiteHot JPEG the
camera itself would have saved, whatever palette the photo was taken in. The
input is a DJI radiometric JPEG (R-JPEG); the output is a grey-scale image with
the camera's brightness curve (AGC) and its digital detail enhancement. The
data can come from the raw sensor counts stored in the file (no DJI software
needed) or from the DJI Thermal SDK, which you download yourself.

Fitted parameters ship for the **DJI Mavic 3T** (640x512, and 1280x1024 in
super-resolution mode) and the **DJI Zenmuse H20T** (640x512). Other DJI
cameras that write R-JPEGs can be added by fitting parameters on about 60 of
their own WhiteHot photos ([Fit a new camera](#fit-a-new-camera)).

**Status: alpha (0.1.0).** Python 3.10 or newer; runtime dependencies are
NumPy and OpenCV only.

- [Examples](#examples)
- [Install](#install)
- [Quick start](#quick-start)
- [Raw counts vs. DJI SDK](#raw-counts-vs-dji-sdk)
- [DJI Thermal SDK setup](#dji-thermal-sdk-setup-optional)
- [Fit a new camera](#fit-a-new-camera)
- [Errors](#errors)
- [Limitations](#limitations)
- [Build from source](#build-from-source)
- [Run the tests](#run-the-tests)
- [Release a new version](#release-a-new-version)
- [License, patent and DJI notes](#license)

## Examples

Left: the WhiteHot JPEG the camera saved. Right: `thermal-rerender` output
computed from the raw sensor counts in the same R-JPEG, without the DJI SDK
(`rerender("DJI_..._T.JPG")` with the shipped parameters).

**DJI Mavic 3T, 640x512**

![Camera WhiteHot JPEG and thermal-rerender output, Mavic 3T 640x512](docs/images/example_m3t_640.png)

**DJI Mavic 3T, super-resolution 1280x1024**

![Camera WhiteHot JPEG and thermal-rerender output, Mavic 3T super-resolution](docs/images/example_m3t_sr.png)

**DJI Zenmuse H20T, 640x512**

![Camera WhiteHot JPEG and thermal-rerender output, Zenmuse H20T 640x512](docs/images/example_h20t_640.png)

The images are scaled down for this page. On held-out test images the mean
absolute difference to the camera JPEG is about 4 (Mavic 3T) to 9 (H20T) grey
levels out of 255 (see [Raw counts vs. DJI SDK](#raw-counts-vs-dji-sdk)).

## Install

The package is not on PyPI. Install it from a GitHub Release, from the
repository, or from a local checkout.

**From the release wheel** (replace the version as needed):

```bash
pip install https://github.com/buettnej/thermal-rerender/releases/download/v0.1.0/thermal_rerender-0.1.0-py3-none-any.whl
```

With extras, name the package in front of the URL:

```bash
pip install "thermal-rerender[jpeg,plot] @ https://github.com/buettnej/thermal-rerender/releases/download/v0.1.0/thermal_rerender-0.1.0-py3-none-any.whl"
```

While the repository is private, release downloads need a login. Download the
wheel with the GitHub CLI and install the file:

```bash
gh release download v0.1.0 --repo buettnej/thermal-rerender --pattern "*.whl"
pip install thermal_rerender-0.1.0-py3-none-any.whl
```

**From the repository** (needs git; for a private repository, git must be able
to log in):

```bash
pip install "git+https://github.com/buettnej/thermal-rerender.git@v0.1.0"
```

**From a local checkout:**

```bash
git clone https://github.com/buettnej/thermal-rerender.git
cd thermal-rerender
pip install .
```

**Extras:**

| extra | installs | needed for |
|---|---|---|
| `jpeg` | Pillow | `fmt="camera-jpg"` / `--format camera-jpg` (JPEG with the source file's quantisation tables) |
| `plot` | matplotlib | comparison plots of `thermal-rerender-fit` and `thermal-rerender-compare` |
| `dev` | pytest, build, Pillow, matplotlib | running the tests and building the package |

For example `pip install ".[jpeg,plot]"` from a checkout.

## Quick start

### Python

```python
from thermal_rerender import rerender

img = rerender("DJI_0001_T.JPG")                        # uint8 numpy array, camera-like WhiteHot
img = rerender("DJI_0001_T.JPG", source="sdk")          # degC from the DJI SDK (see below)
img = rerender("DJI_0001_T.JPG", params="my_m30t.json") # parameters you fitted yourself
img, info = rerender("DJI_0001_T.JPG", return_info=True)
print(info.source, info.unit, info.profile, info.params_path, info.method, info.sdk_error)
rerender("DJI_0001_T.JPG", out="DJI_0001_whitehot.png") # also writes the file
```

`rerender(src, *, source="auto", params=None, method="detail", out=None, fmt=None, return_info=False)`
reads the file (a path or a `Frame` from `read_rjpeg`), identifies the camera
from the EXIF model and the image size, takes the data from the raw counts or
the SDK and renders it. The output is 640x512, or 1280x1024 for Mavic 3T
super-resolution.

- `source`: `"auto"` (SDK if one is configured, otherwise raw counts),
  `"raw"` or `"sdk"`.
- `method`: `"detail"` (default: base/detail split with gain and coring),
  `"kernel"` (learned linear kernel) or `"agc"` (brightness curve only, no
  detail enhancement).
- `out` writes the image; the format follows the suffix (`.png`, `.jpg`/`.jpeg`)
  or `fmt` (`"png"`, `"jpg"`, `"camera-jpg"`). `"jpg"` is OpenCV quality 95;
  `"camera-jpg"` copies the source file's quantisation tables and chroma
  subsampling and needs the `jpeg` extra.

The reader is public as well:

```python
from thermal_rerender import read_rjpeg

frame = read_rjpeg("DJI_0001_T.JPG", source="auto")   # "auto" | "raw" | "sdk"; path or bytes
frame.data        # float32 on the sensor grid: degC (sdk), approximate degC or counts (raw)
frame.unit        # "celsius" | "approx_celsius" | "counts"
frame.source      # "raw" | "sdk"
frame.camera      # EXIF model, e.g. "M3T" or "ZH20T"
frame.image_size  # (width, height) of the embedded JPEG
frame.profile     # camera profile (name "m3t_640", "m3t_sr", "h20t_640"), None for an unknown camera
frame.image       # uint8 grey of the embedded camera JPEG
frame.whitehot    # True if that embedded image is WhiteHot
```

If you already have temperatures as an array, render them directly:

```python
from thermal_rerender import render_whitehot

img = render_whitehot(temp, "m3t_640", params=None, method="detail")   # temp: degC, 512x640
```

### Command line

```bash
thermal-rerender DJI_*_T.JPG --out whitehot/
```

writes `whitehot/<name>_whitehot.png` for every input. Options:

| option | default | meaning |
|---|---|---|
| `--out DIR` | required | output folder (created if missing) |
| `--source auto\|raw\|sdk` | `auto` | data source |
| `--method detail\|kernel\|agc` | `detail` | detail enhancement |
| `--params FILE` | shipped file of the camera | parameter file |
| `--format png\|jpg\|camera-jpg` | `png` | output format (`camera-jpg` needs the `jpeg` extra) |
| `--sdk-dir DIR` | `DJI_TSDK_DIR` | folder of the DJI Thermal SDK |
| `--overwrite` | off | replace existing outputs |

Glob patterns are expanded by the tool as well, so they also work in shells
that do not expand them (Windows). The command prints one summary line with the
number of rendered, skipped and failed files, the source, profile and parameter
file used, and then the reason for every skipped or failed file. It never
switches source silently: with `--source auto`, a failed SDK load falls back to
raw counts and says so; with `--source sdk` it stops before the first file with
exit code 2 if the SDK is not available. `--format camera-jpg` without Pillow
and an unreadable `--params` file also stop with exit code 2. Two inputs with
the same file name (from different folders) would write the same output; the
second is skipped. Exit code 0 means at least one file was rendered and none
failed, otherwise 1.

```bash
thermal-rerender-info DJI_0001_T.JPG
```

prints, per file, the camera, image size, profile, whether the raw data are
readable, whether the embedded image is WhiteHot and whether the SDK was found.

Two more tools: `thermal-rerender-fit` fits a new camera (below), and
`thermal-rerender-compare DJI_0001_T.JPG` diagnoses one R-JPEG against its
embedded image (brightness curve, residual, sharpening spectrum; output in
`out/compare/`, change with `--out-dir`; the plot needs the `plot` extra).

## Raw counts vs. DJI SDK

A DJI R-JPEG stores the raw 16-bit counts of the 640x512 sensor in its APP3
segments (also for Mavic 3T super-resolution files). Without the SDK the
package reads them directly. Both sources feed the same renderer:

| source | input | unit | needs |
|---|---|---|---|
| `raw` | sensor counts, converted with one straight line per camera profile | `approx_celsius` for a known camera, `counts` for an unknown one | nothing |
| `sdk` | `dirp_measure_ex` of the DJI Thermal SDK | `celsius`, with the file's own distance, emissivity, humidity and reflected temperature | the DJI Thermal SDK, Windows or Linux x64 |

Why raw counts are enough for the render:

- Plateau histogram equalisation is invariant to any monotone mapping of the
  input, and the linear stretch to any affine mapping. Only the AGC's minimum
  span (`min_span`) is in kelvin, and it is 0 in all shipped parameters.
- On the author's 180 image pairs (60 per camera mode, not published), the raw
  counts are close to linear in SDK temperature: R^2 >= 0.99995 per image for
  the Mavic 3T (both modes) and >= 0.9925 for the H20T; the largest deviation
  from a straight line is below 0.6 K.
- Mean absolute grey-level difference (0-255) between rendering from raw
  counts and rendering from SDK temperatures, on held-out WhiteHot images: 1.0
  (Mavic 3T), 1.1-1.2 (Mavic 3T super-resolution) and 1.7-1.9 (H20T). The error
  against the camera's own JPEG hardly changes, for example 3.65 vs. 3.66 on
  the Mavic 3T and 8.64 vs. 8.82 on the H20T.

What raw counts do not give you is absolute temperature. The approximate degC
are a straight line fitted on the author's data; absolute values can be several
kelvin off (H20T spread about +-5 K). Use `source="sdk"` if you need real
temperatures.

### Parameter files and units

A parameter file records the camera, image size and input unit it was fitted
on. `rerender` checks them against the frame and stops on a mismatch. Files
without a camera field (the shipped ones) are checked by their camera mode: an
`h20t_640` file on a Mavic 3T frame stops. Files without a unit (the shipped
ones) count as `celsius`. `celsius` and `approx_celsius` mix freely, since the
render is invariant to the near-affine difference; if such a file has
`min_span` > 0, a warning says the span is only approximate. A `counts` file
works only with raw frames of an unknown camera. There is no conversion between
counts and degC at render time.

`params` can also name a shipped mode (`h20t_640`, `m3t_640`, `m3t_sr`), in
Python and with `--params`; an existing file of that name takes precedence.

### InfraTec IRB files

`rerender` and `thermal-rerender` also read InfraTec IRB still images (e.g.
VarioCAM HD). The format is recognised from the file content, not the suffix,
so no flag is needed. IRB files hold temperatures (emissivity 1) but no camera
image, so there are no shipped parameters for them; pass some explicitly:

```python
img = rerender('AA070700.IRB', params='h20t_640')
```

```
thermal-rerender data/*.IRB --out out/ --params h20t_640
```

The H20T parameters were fitted on DJI images; they are a starting point, not a
reproduction of an InfraTec camera image. MicroScan
files (four sub-frames) are averaged to sensor size (1024x768 on the VarioCAM HD)
instead of the 2048x1536 image IRBIS builds. Sequences, compressed blocks and
emissivity other than 1 are rejected with `IrbError`. `fmt="camera-jpg"` needs a
DJI R-JPEG as source.

More on supported files, MicroScan and parameters in [docs/irb.md](docs/irb.md).

## DJI Thermal SDK setup (optional)

The package does **not** bundle or redistribute the DJI Thermal SDK. Download
it from DJI yourself and accept DJI's licence. Point the package at the SDK
folder that contains `utility/bin/<os>/release_x64/` (`windows/libdirp.dll` or
`linux/libdirp.so`; x64 only):

```python
from thermal_rerender import sdk

sdk.configure("C:/tools/dji_thermal_sdk_v1.9")   # or set the environment variable DJI_TSDK_DIR
ok, detail = sdk.available()                      # (True, library path) or (False, reason)
```

```bash
export DJI_TSDK_DIR=/opt/dji_thermal_sdk          # or pass --sdk-dir to the command-line tools
```

`sdk.configure(path)` wins over `DJI_TSDK_DIR`; `sdk.configure(None)` falls
back to the environment variable. The library is loaded with `ctypes`. With
`source="sdk"` any SDK failure raises `SdkError`; with `source="auto"` the
package falls back to raw counts and records the reason in `Info.sdk_error`
(and `Frame.sdk_error`). Overriding the measurement parameters (distance,
emissivity and so on) is not supported.

## Fit a new camera

For a DJI camera without shipped parameters, fit a parameter file from that
camera's own WhiteHot photos. No SDK is needed.

1. Collect about 60 R-JPEGs taken in **WhiteHot**, straight from the card,
   from several flights or times of day and with varied scenes. The fit uses
   only the WhiteHot images and stops for a camera profile with fewer than 20
   (`--min-images`). It holds out whole time segments (separated by a pause of
   more than 3 minutes, read from the original `DJI_YYYYMMDDhhmmss_...` file
   names, so keep them) as test images, so a profile whose images all lie in
   one segment is not fitted.
2. Put them in one folder and run:

   ```bash
   thermal-rerender-fit --rjpeg-dir m30t_whitehot/ --out-dir out
   ```

   | option | default | meaning |
   |---|---|---|
   | `--rjpeg-dir DIR` | required (or `--root`) | folder of R-JPEGs (`.jpg`/`.jpeg`, not recursive) |
   | `--out-dir DIR` | `out` | report and plots |
   | `--params-dir DIR` | `<out-dir>/params` | where the parameter files go |
   | `--source raw\|sdk` | `raw` | input: raw counts or SDK degC |
   | `--min-images N` | 20 | fewest WhiteHot images per profile |
   | `--max-images N` | 200 | most WhiteHot images fitted per profile |
   | `--ridge X` | 0.001 | regularisation of the learned kernel |

   The target is the image embedded in each file. Files without readable raw
   data are skipped with a reason. One parameter file per camera profile
   (`<model>_<width>x<height>.json` for an unknown camera) goes to the
   parameter folder, together with `out/report.txt`, which gives the error
   against the camera on the held-out time segments (and comparison plots with
   the `plot` extra). The exit code is 0 if at least one profile was fitted.

   **Memory:** loading reads every image in the folder and keeps every
   WhiteHot one in memory: about 3 MB per 640x512 image and about 7 MB per
   1280x1024 super-resolution image. `--max-images` only bounds how many of
   them the fit itself uses (with more, it takes an even sample across time
   order and says so in the report); it does not bound what loading holds. To
   limit memory, put fewer images in the folder.
3. Use the file:

   ```python
   rerender("DJI_0001_T.JPG", params="out/params/m30t_640x512.json")
   ```

   or `thermal-rerender ... --params out/params/m30t_640x512.json`.

Parameters fitted from raw counts of an unknown camera (unit `counts`) are
valid for that camera only.

The fit tool also has a `--root DIR` mode (with `--modes`) for a folder of
exported SDK temperatures: `index.csv` (`stem,model,width,height`),
`<stem>.JPG` and `<stem>_temp.raw` (float32 640x512 degC, as written by the
SDK's `dji_irp -a measure --measurefmt float32`). It fits the shipped profiles
`m3t_640`, `m3t_sr` and `h20t_640` and is mainly for maintainers.

## Errors

All errors of the package are importable from `thermal_rerender`:

| error | base | raised when |
|---|---|---|
| `RjpegError` | `ValueError` | the file is not a readable DJI R-JPEG (no raw data, truncated, ...) |
| `IrbError` | `ValueError` | an IRB file is not supported (sequence, compressed, emissivity other than 1, ...) |
| `NoParameters` | `ValueError` | no `params` given and none shipped for the camera and image size |
| `ParamsMismatch` | `ValueError` | the parameters are for another camera, image size or camera mode |
| `UnitMismatch` | `ValueError` | the parameters' input unit does not fit the frame (counts vs. degC) |
| `SdkError` | `RuntimeError` | `source="sdk"` and the DJI SDK cannot be loaded or fails |

`thermal-rerender` skips a file on these errors and prints the reason; any
other error counts as failed.

## Limitations

- The shipped parameters were fitted on one aircraft per camera model and one
  flight day per mode, and tested on later time segments of the same day.
  Other units of the same model, other conditions and other camera models are
  not measured.
- The H20T brightness curve does not depend on the single image alone (the
  temperatures mapped to grey 0 and 255 vary by 11-15 K between frames).
  The H20T is reproduced less well than the Mavic 3T.
- The largest remaining error is the brightness curve (AGC), not the detail
  enhancement.
- In super-resolution mode the camera creates detail above the native sensor's
  Nyquist frequency; neither method reproduces it.
- Without the SDK, temperatures are approximate (see above).
- Only DJI R-JPEGs and InfraTec IRB still images are supported, not other
  manufacturers' cameras or video. IRB files have no shipped parameters.
  Rendering a photo that was not taken in WhiteHot works; fitting needs
  WhiteHot photos.

## Build from source

```bash
pip install build
python -m build
```

writes `dist/thermal_rerender-0.1.0-py3-none-any.whl` and
`dist/thermal_rerender-0.1.0.tar.gz`. The wheel holds only the
`thermal_rerender` package (with its `params/*.json`) and its metadata; the
sdist holds `src/`, `pyproject.toml`, `LICENSE` and `README.md`, not the tests.
Check both files with:

```bash
python tests/test_packaging.py dist 0.1.0
```

## Run the tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use synthetic data only. Some skip by design:

- `test_render_golden.py` compares the render byte for byte with
  `tests/data/render_golden.npz` and skips unless the installed NumPy and
  OpenCV versions are the ones the golden file was made with. Regenerate it
  with `python tests/make_render_golden.py` (only when a change of the output
  is intended).
- `test_packaging.py` builds the wheel and sdist and skips without the `build`
  package; it needs network access for the isolated build environment.
- `test_sdk.py::test_sdk_measure_matches_export` compares the SDK reader with
  an SDK export and runs only with `DJI_TSDK_DIR` and `THERMAL_RERENDER_PAIRS`
  (a folder in the `--root` layout above) set.
- A few tests skip without Pillow or matplotlib.

## Release a new version

1. Update `version` in `pyproject.toml` and add an entry to `CHANGELOG.md`.
2. Commit, then tag and push the tag:

   ```bash
   git tag v0.1.1
   git push origin main v0.1.1
   ```

3. The `Release` workflow checks that the tag is `v` plus the package
   version, runs the tests, builds the wheel and sdist, checks their contents
   and creates a GitHub Release with both files attached. Users then install
   the wheel from the release URL above.

The `CI` workflow runs the tests on every push and pull request (Ubuntu and
Windows, Python 3.10-3.12).

## License

MIT, see [`LICENSE`](LICENSE).

## Patent note

**Patent check still open.** A first, non-professional patent search found no
patent in Germany or the EU that covers the method, but it has not yet examined
claim 1 of Seek Thermal's US11276152B2 (adaptive histogram-equalisation gain)
in the original document. Nothing here says that the method is free of
third-party rights (no freedom-to-operate claim), and nothing here is legal
advice. If you use the package commercially, in particular in the USA, get your
own assessment.

## DJI note

DJI and the DJI Thermal SDK are not affiliated with this project. The package
contains no DJI code, no DJI SDK and no DJI images; the SDK is optional and
must be obtained from DJI under DJI's own terms.
