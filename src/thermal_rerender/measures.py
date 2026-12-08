"""
Image measures for the comparison with the camera JPEG.

Masks always come from the camera image (camera_masks, once per image); the
measures themselves (image_measures) are cheap and called often.

    Noise     standard deviation of the high-pass (image - Gaussian 1.5) on the flat areas
    Edges     mean magnitude of the same high-pass on the strongest edges
    Hotspot   mean of the image over the brightest 0.2 % of the camera image
    Sat.      share of pixels >= 250 in percent

Empty mask -> 0.0 for the measure, never NaN.
"""

import cv2
import numpy as np

HP_SIGMA = 1.5
GRAD_SIGMA = 2.0
FLAT_FRAC = 1 / 3
EDGE_FRAC = 0.05
HOT_FRAC = 0.002
SAT_LEVEL = 250


def camera_masks(cam):
    """(flat, edge, hot) as bool masks from the camera image."""
    cam = np.asarray(cam, np.float64)
    b = cv2.GaussianBlur(cam, (0, 0), GRAD_SIGMA)
    grad = np.hypot(cv2.Sobel(b, cv2.CV_64F, 1, 0), cv2.Sobel(b, cv2.CV_64F, 0, 1)).ravel()
    n = grad.size
    order = np.argsort(grad, kind='stable')
    flat = np.zeros(n, bool)
    edge = np.zeros(n, bool)
    flat[order[:int(n * FLAT_FRAC)]] = True
    edge[order[n - int(np.ceil(n * EDGE_FRAC)):]] = True
    hot = np.zeros(n, bool)
    k = max(1, int(round(n * HOT_FRAC))) if n else 0
    if k:
        hot[np.argsort(cam.ravel(), kind='stable')[n - k:]] = True
    return flat.reshape(cam.shape), edge.reshape(cam.shape), hot.reshape(cam.shape)


def _highpass(img):
    img = np.asarray(img, np.float64)
    return img - cv2.GaussianBlur(img, (0, 0), HP_SIGMA)


def noise_flat(img, flat, hp=None):
    if not flat.any():
        return 0.0
    hp = _highpass(img) if hp is None else hp
    return float(np.std(hp[flat]))


def edge_strength(img, edge, hp=None):
    if not edge.any():
        return 0.0
    hp = _highpass(img) if hp is None else hp
    return float(np.mean(np.abs(hp[edge])))


def hot_spot(img, hot):
    if not hot.any():
        return 0.0
    return float(np.mean(np.asarray(img, np.float64)[hot]))


def saturated_pct(img):
    img = np.asarray(img)
    if img.size == 0:
        return 0.0
    return float(100.0 * np.mean(img >= SAT_LEVEL))


def image_measures(img, cam, masks=None):
    flat, edge, hot = camera_masks(cam) if masks is None else masks
    img = np.asarray(img, np.float64)
    hp = _highpass(img)
    return {'noise': noise_flat(img, flat, hp), 'edges': edge_strength(img, edge, hp),
            'hot': hot_spot(img, hot), 'sat': saturated_pct(img)}
