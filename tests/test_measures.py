"""Tests fuer die Bildmasse (measures.py)."""
import warnings

import cv2
import numpy as np
import pytest

from thermal_rerender import measures as ms


def _step(width_sigma, shape=(128, 160)):
    img = np.zeros(shape)
    img[:, shape[1] // 2:] = 100.0
    return cv2.GaussianBlur(img, (0, 0), width_sigma) + 60 if width_sigma > 0 else img + 60


def test_noise_flat_measures_added_noise():
    rng = np.random.default_rng(0)
    cam = np.full((128, 160), 100.0)
    cam[:, 80:] = 140.0
    cam = cv2.GaussianBlur(cam, (0, 0), 1.0)
    img = cam + rng.normal(0, 2, cam.shape)
    flat, edge, hot = ms.camera_masks(cam)
    assert ms.noise_flat(img, flat) == pytest.approx(2.0, abs=0.2)


def test_edge_strength_higher_for_sharper_step():
    cam = _step(1.0)
    flat, edge, hot = ms.camera_masks(cam)
    sharp = ms.edge_strength(_step(0.5), edge)
    soft = ms.edge_strength(_step(3.0), edge)
    assert sharp > soft > 0


def test_hot_spot_is_mean_of_brightest_camera_pixels():
    rng = np.random.default_rng(1)
    cam = rng.uniform(0, 200, (100, 100))
    img = rng.uniform(0, 255, (100, 100))
    flat, edge, hot = ms.camera_masks(cam)
    k = 20                                                  # 0,2 % von 10000
    assert hot.sum() == k
    expect = img.ravel()[np.argsort(cam.ravel())[-k:]].mean()
    assert ms.hot_spot(img, hot) == pytest.approx(expect)


def test_saturated_pct():
    img = np.zeros((10, 10))
    img[0, :5] = 250
    assert ms.saturated_pct(img) == pytest.approx(5.0)


def test_measures_degenerate_images_are_finite():
    for cam in (np.full((64, 64), 100.0), np.full((64, 64), 255.0)):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            m = ms.image_measures(cam.copy(), cam)
        assert set(m) == {'noise', 'edges', 'hot', 'sat'}
        assert all(np.isfinite(v) for v in m.values())
    empty = np.zeros((0, 0), bool)
    assert ms.noise_flat(np.zeros((4, 4)), np.zeros((4, 4), bool)) == 0.0
    assert ms.edge_strength(np.zeros((4, 4)), np.zeros((4, 4), bool)) == 0.0
    assert ms.hot_spot(np.zeros((4, 4)), np.zeros((4, 4), bool)) == 0.0


def test_image_measures_uses_given_masks():
    rng = np.random.default_rng(2)
    cam = cv2.GaussianBlur(rng.uniform(0, 255, (64, 64)), (0, 0), 2)
    masks = ms.camera_masks(cam)
    a, b = ms.image_measures(cam, cam), ms.image_measures(cam, cam, masks)
    assert a == b
