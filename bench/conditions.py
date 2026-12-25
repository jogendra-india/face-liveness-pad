"""Synthetic capture conditions: random ones to train with, fixed ones to stress-test with. Applied to the whole frame."""
import cv2
import numpy as np


def _gamma(img, g):
    return cv2.LUT(img, (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8))


def _noise(img, s, rng):
    return np.clip(img + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)


def _shade(img, lo, hi, horizontal=True):
    h, w = img.shape[:2]
    ramp = np.linspace(lo, hi, w if horizontal else h)
    return np.clip(img * (ramp[None, :, None] if horizontal else ramp[:, None, None]), 0, 255).astype(np.uint8)


def _jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], 1)


def _small(img, f):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h))


STRESS = {
    "dark": lambda im, r: _noise(np.clip(_gamma(im, 1.6) * 0.35, 0, 255).astype(np.uint8), 5, r),
    "bright_sun": lambda im, r: np.clip(im.astype(np.float32) * 1.5 + 25, 0, 255).astype(np.uint8),
    "uneven_light": lambda im, r: _shade(im, 0.3, 1.35),
    "blur": lambda im, r: cv2.GaussianBlur(im, (0, 0), max(1.0, im.shape[1] / 400)),
    "poor_camera": lambda im, r: _jpeg(_noise(_small(im, 0.4), 4, r), 40),
}


def augment(img, rng):
    if rng.random() < 0.5: img = _gamma(img, np.exp(rng.uniform(-0.6, 0.6)))
    if rng.random() < 0.5: img = np.clip(img.astype(np.float32) * rng.uniform(0.4, 1.5) * rng.uniform(0.9, 1.1, 3), 0, 255).astype(np.uint8)
    if rng.random() < 0.3: img = _shade(img, rng.uniform(0.3, 1), rng.uniform(0.6, 1.4), rng.random() < 0.5)
    if rng.random() < 0.3: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.3: img = _small(img, rng.uniform(0.35, 0.9))
    if rng.random() < 0.3: img = _noise(img, rng.uniform(1, 8), rng)
    if rng.random() < 0.4: img = _jpeg(img, rng.uniform(30, 90))
    return img
