# Changelog

## 0.2.0 (2026-12-21)

- InfraTec IRB still images (e.g. VarioCAM HD): `read_irb`, and `rerender` and
  `thermal-rerender` recognise them by their file signature. No shipped
  parameters; pass e.g. `params='h20t_640'`. New error `IrbError`.
- `read_frame` reads an R-JPEG or an IRB.
- `params` / `--params` accept the name of a shipped mode.
- `thermal-rerender-info` reports IRB files.

## 0.1.0 (2026-12-08)

First release.

- `rerender`: DJI R-JPEG in, camera-like WhiteHot image out, from raw sensor
  counts (no DJI software needed) or from the DJI Thermal SDK.
- `read_rjpeg`, `render_whitehot` and the `sdk` module as public API.
- Shipped parameters for the Mavic 3T (640x512 and 1280x1024 super-resolution)
  and the Zenmuse H20T.
- Command-line tools `thermal-rerender`, `thermal-rerender-info`,
  `thermal-rerender-fit` (fit a new camera from its own WhiteHot images) and
  `thermal-rerender-compare`.
