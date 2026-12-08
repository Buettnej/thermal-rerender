# Changelog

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
